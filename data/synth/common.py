"""Общее для генераторов синтетики: формат чисел и запись одной задачи."""
from __future__ import annotations

import math

ROUND_RU = " Ответ округлите до сотых."
ROUND_KK = " Жауабын жүздікке дейін дөңгелектеңіз."
_SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def fmt(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    digits = 2 if abs(x) >= 0.005 else 1 - math.floor(math.log10(abs(x)))   # 0,002, а не «0,»
    return f"{x:.{digits}f}".rstrip("0").rstrip(".").replace(".", ",")   # как в train.csv: 3,2, а не 3,20


def sup(n: int) -> str:
    """Показатель степени надстрочными цифрами: sup(3) -> '³'."""
    return str(n).translate(_SUPERSCRIPT)


def item(subject, level, topic, error_type, correct, wrong, ru, kk):
    """ru/kk: dict(task, diag, hints, check, ok_diag, ok_hints, ok_check)."""
    return dict(subject=subject, level=level, topic=topic, error_type=error_type,
                correct=fmt(correct) if not isinstance(correct, str) else correct,
                wrong=fmt(wrong) if not isinstance(wrong, str) else wrong, ru=ru, kk=kk)
