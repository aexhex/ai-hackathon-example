"""Отложенные темы (data/holdout.csv): названа ли та ошибка, которую допустил ученик.

    python -m bench.run_bench --url http://localhost:8000 --csv data/holdout.csv --examples 0 --out holdout.json
    python -m bench.holdout_eval data/holdout.csv holdout.json [другой.json ...]

Оценка грубая: ошибка считается названной, если в диагнозе есть ключевые слова именно этой
ошибки (для силы Лоренца ученик забыл sin 30°, значит, в диагнозе должны быть «угол» или «sin»).
Диагноз по существу оценивает LLM-судья жюри; здесь — быстрое сравнение моделей между собой.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict

# ошибка ученика в каждой отложенной теме -> слова, без которых диагноз её не называет
ERROR_KEYWORDS = {
    "уравнение с модулем": {  # нашёл только один корень
        "ru": ["один корень", "только од", "двумя", "два случа", "оба случа", "второй", "оба корня",
               "два корня", "отрицательн"],
        "kk": ["бір түбір", "екі тәсіл", "екі жағдай", "екінші", "екі түбір", "теріс"]},
    "показательное уравнение": {  # не привёл левую часть к общему основанию
        "ru": ["основани", "левую част", "левой част"], "kk": ["негіз", "сол жағ"]},
    "первый закон термодинамики": {  # сложил теплоту и работу газа
        "ru": ["сложил", "вычес", "уменьша", "отня", "знак", "минус"], "kk": ["қост", "шегер", "азай", "таңба"]},
    "сила Лоренца": {  # забыл sin α
        "ru": ["угол", "угла", "sin", "синус"], "kk": ["бұрыш", "sin", "синус"]},
    "объёмные отношения газов": {  # не учёл коэффициенты уравнения
        "ru": ["коэффициент"], "kk": ["коэффициент"]},
    "перевод из восьмеричной системы": {  # нумеровал разряды с единицы
        "ru": ["с единицы", "с нуля", "8⁰", "нулев", "нумер"], "kk": ["бірден", "нөлден", "8⁰", "нөмірле"]},
}
SAYS_RIGHT = re.compile(r"^(верно|правильно|всё верно|ответ верн|дұрыс(?! емес)|жауап(ың)? дұрыс(?! емес))")


def says_right(diagnosis: str) -> bool:
    return bool(SAYS_RIGHT.match(diagnosis.strip().lower()))


def score(rows: list[dict], answers: dict[str, dict | None]) -> dict:
    """Счётчики одного прогона: ошибки вердикта и названные ошибки, всего и по темам."""
    unknown = {r["topic"] for r in rows if r["is_correct"] != "true"} - ERROR_KEYWORDS.keys()
    if unknown:
        raise ValueError(f"нет ключевых слов для тем {sorted(unknown)}: скрипт рассчитан на data/holdout.csv")
    per_topic = defaultdict(lambda: [0, 0])
    false_ok = false_wrong = 0
    for r in rows:
        diagnosis = (answers.get(r["id"]) or {}).get("diagnosis", "")
        if r["is_correct"] == "true":
            false_wrong += not says_right(diagnosis)
            continue
        if says_right(diagnosis):  # ответ ученика признан верным — ошибка не названа
            false_ok += 1
        else:
            per_topic[r["topic"]][0] += any(k in diagnosis.lower() for k in ERROR_KEYWORDS[r["topic"]][r["language"]])
        per_topic[r["topic"]][1] += 1
    return {"n_right": sum(r["is_correct"] == "true" for r in rows), "false_wrong": false_wrong,
            "n_wrong": sum(n for _, n in per_topic.values()), "false_ok": false_ok,
            "named": sum(hit for hit, _ in per_topic.values()),
            "per_topic": {topic: tuple(v) for topic, v in per_topic.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Названа ли ошибка ученика на отложенных темах")
    parser.add_argument("csv", help="data/holdout.csv")
    parser.add_argument("results", nargs="+", help="JSON из bench.run_bench --out")
    args = parser.parse_args()
    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for path in args.results:
        with open(path, encoding="utf-8") as f:
            answers = {x["id"]: x["answer"] for x in json.load(f)["answers"]}
        result = score(rows, answers)
        print(f"== {path}")
        print(f"  ошибка ученика названа: {result['named']} из {result['n_wrong']}")
        print(f"  верный ответ назван неверным: {result['false_wrong']} из {result['n_right']}; "
              f"неверный назван верным: {result['false_ok']} из {result['n_wrong']}")
        for topic, (hit, n) in result["per_topic"].items():
            print(f"    {topic}: {hit} из {n}")


if __name__ == "__main__":
    main()
