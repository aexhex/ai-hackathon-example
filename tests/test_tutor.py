"""Тесты постобработки ответа репетитора: утечки, форма ответа, запасной ответ.

Запуск: python -m pytest tests
"""

import json

from app.leak import leaks_answer
from app.tutor import (RESPONSE_SCHEMA, LlamaCppBackend, Tutor, TutorAnswer, answer_relation,
                       fallback_answer, sanitize_answer, user_message)

ROW_RU = {"subject": "math", "language": "ru", "task": "Вычислите 1/3 + 1/4",
          "correct_answer": "7/12", "student_answer": "2/7"}
ROW_KK = {**ROW_RU, "language": "kk"}
ROW_RIGHT = {**ROW_RU, "student_answer": "7/12"}


def assert_shape(ans: TutorAnswer) -> None:
    assert ans.diagnosis
    assert 2 <= len(ans.hint_steps) <= 4
    assert ans.check_question


def test_sanitize_drops_only_leaking_sentence():
    ans = TutorAnswer("Ты сложил числители и знаменатели.",
                      ["Приведи дроби к общему знаменателю. Получится 7/12.", "Сложи числители."],
                      "Сколько будет 1/2 + 1/2?")
    out = sanitize_answer(ans, ROW_RU)
    assert out.hint_steps[0] == "Приведи дроби к общему знаменателю."
    assert not leaks_answer(out.text(), ROW_RU["correct_answer"], ROW_RU["task"])
    assert_shape(out)


def test_sanitize_replaces_fully_leaking_field_with_fallback():
    ans = TutorAnswer("Правильный ответ 7/12.", ["Найди общий знаменатель.", "Сложи числители."],
                      "Это 7/12?")
    out = sanitize_answer(ans, ROW_RU)
    assert out.diagnosis == fallback_answer(ROW_RU).diagnosis
    assert out.check_question == fallback_answer(ROW_RU).check_question
    assert not leaks_answer(out.text(), ROW_RU["correct_answer"], ROW_RU["task"])


def test_sanitize_pads_too_few_hints_and_trims_too_many():
    one = sanitize_answer(TutorAnswer("Ошибка в знаменателе.", ["Найди НОК."], "Верно?"), ROW_RU)
    assert len(one.hint_steps) == 2 and one.hint_steps[0] == "Найди НОК."
    many = sanitize_answer(TutorAnswer("Ошибка.", [f"Шаг {i}" for i in range(6)], "Верно?"), ROW_RU)
    assert many.hint_steps == [f"Шаг {i}" for i in range(4)]


def test_sanitize_keeps_answer_when_student_is_right():
    ans = TutorAnswer("Верно, 7/12 — правильный ответ.", ["Общий знаменатель 12.", "Сложи числители."],
                      "Почему знаменатель 12?")
    assert sanitize_answer(ans, ROW_RIGHT) == ans


def test_fallback_answer_matches_language_and_shape():
    kk = fallback_answer(ROW_KK)
    assert_shape(kk)
    assert any(ch in "әғқңөұүһі" for ch in kk.text().lower())
    assert_shape(fallback_answer(ROW_RU))
    assert_shape(fallback_answer(ROW_RIGHT))


class _Backend:
    def __init__(self, result):
        self.result = result

    def generate(self, row, fewshot):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _tutor_with(result) -> Tutor:
    tutor = Tutor(backend="rule", fewshot_k=0)
    tutor.backend = _Backend(result)
    return tutor


def test_answer_falls_back_when_backend_fails():
    ans, raw = _tutor_with(TimeoutError("llama-server timeout")).answer(ROW_KK)
    assert ans == fallback_answer(ROW_KK)
    assert "timeout" in raw


def test_answer_falls_back_on_broken_json():
    ans, _ = _tutor_with("не JSON").answer(ROW_RU)
    assert ans == fallback_answer(ROW_RU)


def test_answer_passes_good_json_through():
    good = {"diagnosis": "Ты сложил числители и знаменатели.",
            "hint_steps": ["Найди общий знаменатель.", "Сложи числители."],
            "check_question": "Сколько будет 1/2 + 1/2 твоим способом?"}
    ans, _ = _tutor_with(json.dumps(good, ensure_ascii=False)).answer(ROW_RU)
    assert ans.to_dict() == good


def test_llamacpp_request_uses_json_schema_and_timeout():
    sent = {}

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "{}"}}]}

    class _Requests:
        def post(self, url, timeout, json):
            sent.update(url=url, timeout=timeout, body=json)
            return _Resp()

    backend = LlamaCppBackend()
    backend.requests = _Requests()
    backend.generate(ROW_RU, [])
    schema = sent["body"]["response_format"]["json_schema"]["schema"]
    assert schema == RESPONSE_SCHEMA
    assert schema["properties"]["hint_steps"]["minItems"] == 2
    assert schema["properties"]["hint_steps"]["maxItems"] == 4
    assert sent["timeout"] < 30


def test_schema_caps_string_lengths_so_json_always_closes():
    # Без предела длины модель упиралась в max_tokens посреди строки, и JSON обрывался.
    props = RESPONSE_SCHEMA["properties"]
    caps = [props["diagnosis"]["maxLength"], props["hint_steps"]["items"]["maxLength"],
            props["check_question"]["maxLength"]]
    assert all(cap >= 150 for cap in caps)   # эталоны: до 124 символов
    worst_case_chars = caps[0] + 4 * caps[1] + caps[2]
    assert worst_case_chars < LlamaCppBackend().max_tokens * 3   # ~3 символа на токен


def _synthetic_sets():
    from data.synth import holdout
    from data.synth.gen_synth import generate
    return {"synth.csv": generate(), "holdout.csv": generate(generators=holdout.GENERATORS, prefix="h")}


def test_synthetic_data_is_valid_and_never_leaks():
    import json
    from app.leak import is_same_answer, leaks_answer
    from app.tutor import reference_json

    sets = _synthetic_sets()
    assert len(sets["synth.csv"]) >= 1000 and len(sets["holdout.csv"]) >= 100
    for rows in sets.values():
        assert {r["language"] for r in rows} == {"ru", "kk"}
        for r in rows:
            assert 2 <= len(json.loads(reference_json(r))["hint_steps"]) <= 4, r["id"]
            if r["is_correct"] == "false":
                assert not is_same_answer(r["student_answer"], r["correct_answer"]), r["id"]
                assert not leaks_answer(reference_json(r), r["correct_answer"], r["task"]), r["id"]


def test_synthetic_and_holdout_topics_are_new():
    # отложенные темы — честная проверка: их нет ни в train.csv, ни в обучающей синтетике
    import csv
    with open("data/train.csv", encoding="utf-8") as f:
        known = {r["topic"] for r in csv.DictReader(f)}
    sets = _synthetic_sets()
    synth = {r["topic"] for r in sets["synth.csv"]}
    held = {r["topic"] for r in sets["holdout.csv"]}
    assert len(synth) == 73 and len(held) == 6
    assert not synth & known and not held & known and not held & synth


def test_committed_synthetic_csv_matches_generator():
    import csv
    for name, rows in _synthetic_sets().items():
        with open(f"data/{name}", encoding="utf-8") as f:
            on_disk = [(r["id"], r["task"], r["student_answer"]) for r in csv.DictReader(f)]
        assert on_disk == [(r["id"], r["task"], r["student_answer"]) for r in rows], name


def test_reference_hints_keep_absolute_value_bars():
    # шаги разделены « | », а |z| и |ΔH| — часть текста шага (82 эталона train.csv)
    import json
    from app.tutor import reference_json
    row = {"ref_diagnosis": "d", "ref_check": "c",
           "ref_hints": "|a + bi| = √(a² + b²) | Раскрывать скобки в степени не нужно"}
    assert json.loads(reference_json(row))["hint_steps"] == [
        "|a + bi| = √(a² + b²)", "Раскрывать скобки в степени не нужно"]


def test_every_reference_has_two_or_more_hints():
    import csv
    import json
    from app.tutor import reference_json
    for name in ("train.csv", "check.csv", "synth.csv", "holdout.csv"):
        with open(f"data/{name}", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                assert len(json.loads(reference_json(row))["hint_steps"]) >= 2, (name, row["id"])


def test_synthetic_numbers_keep_small_values():
    # 0,002 моль/мл округлялось до «0,» — 12 ответов ученика в synth.csv
    from data.synth.gen_synth import fmt, generate
    assert (fmt(3.2), fmt(12.0), fmt(0.002), fmt(2.0004)) == ("3,2", "12", "0,002", "2")
    for r in generate():
        assert not r["student_answer"].endswith(","), r["id"]
        assert not r["correct_answer"].endswith(","), r["id"]


def test_archimedes_answer_matches_numbers_in_task():
    # объём 0,005 м³ печатался как «0,01», а ответ считался от 0,005
    import csv
    import re
    with open("data/synth.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["topic"] == "сила Архимеда" and r["language"] == "ru"]
    assert rows
    for r in rows:
        vol = float(re.search(r"объёмом ([\d,]+) м³", r["task"]).group(1).replace(",", "."))
        rho = float(re.search(r"— (\d+) кг/м³\. Найдите", r["task"]).group(1))
        assert abs(float(r["correct_answer"].replace(",", ".")) - rho * 10 * vol) < 1e-6, r["id"]


def test_answer_relation_names_simple_links_between_answers():
    assert answer_relation("496", "3968") == "в 8 раз больше"        # разряды с единицы в 760₈
    assert answer_relation("10", "5") == "в 2 раза меньше"
    assert answer_relation("15", "54") == "в 3,6 раза больше"       # км/ч вместо м/с
    assert answer_relation("0,15", "150") == "в 1000 раз больше"
    assert answer_relation("−512", "512") == "другой знак"
    assert answer_relation("4", "-8") == "другой знак, по модулю в 2 раза больше"
    assert answer_relation("12", "14") == "на 2 больше"
    assert answer_relation("0,5", "1/2") == "совпадает"
    assert answer_relation("7/12", "2/7") is None
    assert answer_relation("(−2; 2)", "(2; 6)") is None
    assert answer_relation("0", "5") is None


def test_user_message_adds_relation_line_only_when_there_is_one():
    row = {**ROW_RU, "correct_answer": "496", "student_answer": "3968"}
    assert user_message(row).endswith("\nОтвет ученика: 3968\nСравнение с верным: в 8 раз больше")
    assert "Сравнение" not in user_message(ROW_RU)          # у 7/12 и 2/7 простой связи нет
    assert "496" not in answer_relation("496", "3968")     # сама строка верный ответ не называет
