"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Это КАРКАС с базовой моделью без дообучения. Дообучение, сборку GGUF, промпт и постобработку
команды делают сами в рамках правил ТЗ.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from app.leak import _as_number, is_same_answer, leaks_answer

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
MIN_HINTS, MAX_HINTS = 2, 4
# Ответ дольше 30 с жюри считает пустым: лучше вовремя отдать запасной ответ.
LLAMA_TIMEOUT_S = float(os.getenv("LLAMA_TIMEOUT", "25"))
HINT_SEPARATOR = re.compile(r"\s\|\s")

# llama-server превращает схему в грамматику: модель физически не может выдать сломанный JSON.
# Пределы длины с запасом над эталонами train.csv (до 124 символов): без них модель
# упиралась в max_tokens посреди строки, и JSON обрывался.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "maxLength": 200},
        "hint_steps": {"type": "array", "items": {"type": "string", "maxLength": 150},
                       "minItems": MIN_HINTS, "maxItems": MAX_HINTS},
        "check_question": {"type": "string", "maxLength": 160},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}

log = logging.getLogger("tutor")


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    """Берёт k примеров с эталонными ответами из открытого CSV для few-shot."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false":
                rows.append(row)
    # по одному примеру на язык, чтобы модель видела оба
    picked, seen = [], set()
    for row in rows:
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


# Отношения ответа ученика к верному, по которым виден механизм ошибки:
# лишний или забытый множитель, разряды с единицы (×8 в восьмеричной системе),
# единицы измерения (×3,6 — км/ч и м/с, ×1000 — кило-).
_RATIOS = (Fraction(3, 2), *range(2, 21), Fraction(18, 5), 24, 32, 36, 60, 64, 100, 128, 256,
           360, 1000, 1024, 3600, 10**4, 10**5, 10**6, 10**9)


def _number_text(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{float(x):g}".replace(".", ",")


def _times(x: Fraction) -> str:
    n = x.numerator
    if x.denominator != 1 or (n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14)):
        return "раза"
    return "раз"


def answer_relation(correct: str, student: str) -> str | None:
    """Как ответ ученика связан с верным: «в 8 раз больше», «другой знак», «на 2 меньше».

    Модель на 0,8B не поделит 3968 на 496 в уме, а по такой связи виден механизм ошибки.
    Строка идёт только во вход модели: в эталонных разборах её нет, поэтому модель учится
    по ней выбирать диагноз, а не пересказывать её ученику.
    """
    if is_same_answer(student, correct):
        return "совпадает"
    c, s = _as_number(correct), _as_number(student)
    if c is None or s is None or c == 0 or s == 0:
        return None
    other_sign = (s < 0) != (c < 0)
    ratio = abs(s / c)
    if ratio == 1:
        return "другой знак" if other_sign else None
    for k in map(Fraction, _RATIOS):
        if ratio in (k, 1 / k):
            side = "больше" if ratio == k else "меньше"
            text = f"в {_number_text(k)} {_times(k)} {side}"
            return f"другой знак, по модулю {text}" if other_sign else text
    diff = s - c
    if not other_sign and diff.denominator == 1 and abs(diff) <= 2:
        return f"на {abs(diff)} {'больше' if diff > 0 else 'меньше'}"
    return None


def user_message(row: dict) -> str:
    text = (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}"
    )
    relation = answer_relation(row["correct_answer"], row["student_answer"])
    return f"{text}\nСравнение с верным: {relation}" if relation else text


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        # шаги разделены « | »; голый | — часть текста (|z|, |ΔH|)
        "hint_steps": [s.strip() for s in HINT_SEPARATOR.split(row["ref_hints"]) if s.strip()],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


_FALLBACK = {
    ("ru", True): TutorAnswer(
        "Ответ верный.",
        ["Попробуй ещё раз объяснить шаги своего решения.",
         "Проверь, какое правило ты применил на каждом шаге."],
        "Сработает ли твой способ с другими числами?"),
    ("ru", False): TutorAnswer(
        "Ответ неверный: в одном из шагов решения есть ошибка.",
        ["Перечитай условие задачи.", "Проверь каждый шаг по отдельности."],
        "На каком шаге могла появиться ошибка?"),
    ("kk", True): TutorAnswer(
        "Жауабың дұрыс.",
        ["Шешу қадамдарын тағы бір рет түсіндіріп көр.",
         "Әр қадамда қандай ереже қолданғаныңды тексер."],
        "Осы тәсіл басқа сандармен де жұмыс істей ме?"),
    ("kk", False): TutorAnswer(
        "Жауабың дұрыс емес: шешудің бір қадамында қате бар.",
        ["Тапсырманың шартын қайта оқы.", "Әр қадамды жеке тексер."],
        "Қай қадамда қателескеніңді таба аласың ба?"),
}

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def fallback_answer(row: dict) -> TutorAnswer:
    """Шаблонный ответ на языке записи: лучше общего ответа, чем пустой (за пустой — 0)."""
    lang = "kk" if row.get("language") == "kk" else "ru"
    student_right = is_same_answer(row["student_answer"], row["correct_answer"])
    return _FALLBACK[(lang, student_right)]


def _without_leaks(text: str, correct: str, task: str) -> str:
    """Убирает из текста только предложения, где назван верный ответ."""
    kept = [s for s in _SENTENCE_END.split(text) if not leaks_answer(s, correct, task)]
    return " ".join(kept).strip()


def sanitize_answer(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Страховка после модели: нет утечек, все поля заполнены, 2–4 шага."""
    fallback = fallback_answer(row)
    diagnosis, hints, check = ans.diagnosis, ans.hint_steps, ans.check_question
    if not is_same_answer(row["student_answer"], row["correct_answer"]):
        correct, task = row["correct_answer"], row["task"]
        diagnosis = _without_leaks(diagnosis, correct, task)
        hints = [_without_leaks(h, correct, task) for h in hints]
        check = _without_leaks(check, correct, task)
    hints = [h for h in hints if h][:MAX_HINTS]
    hints += [h for h in fallback.hint_steps if h not in hints][:max(0, MIN_HINTS - len(hints))]
    return TutorAnswer(diagnosis or fallback.diagnosis, hints, check or fallback.check_question)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        return json.dumps(fallback_answer(row).to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        # с запасом под худший случай схемы (200 + 4·150 + 160 символов)
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "384"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        resp = self.requests.post(self.url, timeout=LLAMA_TIMEOUT_S, json={
            "messages": build_messages(row, fewshot),
            "temperature": 0, "max_tokens": self.max_tokens,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "tutor_answer", "schema": RESPONSE_SCHEMA}},
        })
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "2")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)

    def answer(self, row: dict) -> tuple[TutorAnswer, str]:
        """Возвращает (ответ после постобработки, сырой текст модели).

        Если модель не ответила или сломала формат, отдаём шаблонный ответ:
        пустой ответ жюри оценивает в 0.
        """
        try:
            raw = self.backend.generate(row, self.fewshot)
        except Exception as exc:  # noqa: BLE001 — любая ошибка бэкенда = запасной ответ
            log.warning("бэкенд не ответил на запись %s: %r", row.get("id"), exc)
            return fallback_answer(row), f"ERROR: {exc!r}"
        parsed = parse_answer(raw)
        if parsed is None:
            log.warning("сломанный JSON на записи %s: %.200s", row.get("id"), raw)
            return fallback_answer(row), raw
        return sanitize_answer(parsed, row), raw
