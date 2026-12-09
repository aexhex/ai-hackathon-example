import pytest

from bench.holdout_eval import score


def _row(rid, is_correct, language="ru", topic="сила Лоренца"):
    return {"id": rid, "topic": topic, "language": language, "is_correct": is_correct}


def test_error_counts_as_named_only_when_diagnosis_mentions_it():
    rows = [_row("1", "false"), _row("2", "false")]
    answers = {"1": {"diagnosis": "Ты не учёл угол между скоростью и линиями индукции."},
               "2": {"diagnosis": "Ты поменял местами заряд и скорость."}}
    result = score(rows, answers)
    assert (result["named"], result["n_wrong"]) == (1, 2)
    assert result["per_topic"] == {"сила Лоренца": (1, 2)}


def test_verdict_mistakes_are_counted_both_ways():
    rows = [_row("1", "true"), _row("2", "false", "kk"), _row("3", "false", "kk")]
    answers = {"1": {"diagnosis": "Ты ошибся в формуле."},                   # верный ответ назван неверным
               "2": {"diagnosis": "Дұрыс: сен бұрышты ескердің."},           # неверный назван верным
               "3": {"diagnosis": "Жауап дұрыс емес: sin α ескерілмеген."}}  # «дұрыс емес» — это «неверно»
    result = score(rows, answers)
    assert (result["false_wrong"], result["n_right"]) == (1, 1)
    assert (result["false_ok"], result["named"]) == (1, 1)


def test_missing_answer_is_not_named():
    assert score([_row("1", "false")], {"1": None})["named"] == 0


def test_topic_without_keywords_is_rejected():
    with pytest.raises(ValueError, match="дроби"):
        score([_row("1", "false", topic="дроби")], {})
