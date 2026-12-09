"""Обрезка словаря GGUF-модели Qwen3.5 до токенов русского, казахского и формул.

Выходной слой Qwen3.5-0.8B — матрица на 248 тыс. токенов словаря (она же — эмбеддинги):
это треть данных, которые модель читает на каждом сгенерированном токене. Китайские,
арабские и прочие токены в ответах репетитора не встречаются, поэтому их строки убираются
из матрицы вместе с записями словаря. Русский и казахский текст токенизируется как раньше,
а жадная генерация выбирает тот же токен, что и полная модель, если он остался в словаре.

Остаются: служебные токены, 256 байтовых токенов, токены из кириллицы, цифр, знаков
и греческих букв, латинские куски до 3 букв, латинские токены с id < 50 000 (самые частые,
среди них служебные слова JSON и кода), слова шаблона чата (system, user, assistant)
и всё, из чего эти токены склеиваются (merges).

    python scripts/trim_vocab.py model-Q5_K_M.gguf model.gguf
"""
from __future__ import annotations

import math
import re
import struct
import sys
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

NORMAL, CONTROL, UNUSED = 1, 3, 5      # типы токенов llama.cpp (llama_token_type)
FREQUENT_LATIN_IDS = 50_000            # id в BPE растут с убыванием частоты
SHORT_LATIN = 3                        # латинские куски до 3 букв остаются всегда

STRING, ARRAY = 8, 9                   # типы значений метаданных GGUF
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# ggml-тип тензора -> (элементов в блоке, байт в блоке)
BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
         10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 30: (1, 2)}
DEFAULT_ALIGNMENT = 32
SPECIAL_ID = re.compile(r"tokenizer\.ggml\.\w+_token_id")


@dataclass(frozen=True)
class Kv:
    key: str
    vtype: int
    value: object          # скаляр, строка или (тип элементов, список) для массива


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple[int, ...]  # dims[0] — длина строки, dims[1] — число строк
    ggml_type: int
    data: bytes | memoryview


@dataclass(frozen=True)
class Gguf:
    version: int
    kvs: tuple[Kv, ...]
    tensors: tuple[Tensor, ...]

    def get(self, key: str) -> object:
        return next((kv.value for kv in self.kvs if kv.key == key), None)


# ------------------------------------------------------------------ чтение и запись GGUF

def tensor_nbytes(dims: tuple[int, ...], ggml_type: int) -> int:
    if ggml_type not in BLOCK:
        raise ValueError(f"неизвестный ggml-тип {ggml_type}")
    per_block, block_bytes = BLOCK[ggml_type]
    return math.prod(dims) // per_block * block_bytes


def _align(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


def _alignment(kvs: tuple[Kv, ...]) -> int:
    return next((kv.value for kv in kvs if kv.key == "general.alignment"), DEFAULT_ALIGNMENT)


class _Cursor:
    def __init__(self, buf: memoryview, pos: int):
        self.buf, self.pos = buf, pos

    def take(self, fmt: str):
        value = struct.unpack_from("<" + fmt, self.buf, self.pos)[0]
        self.pos += struct.calcsize("<" + fmt)
        return value

    def string(self) -> str:
        n = self.take("Q")
        self.pos += n
        return bytes(self.buf[self.pos - n:self.pos]).decode("utf-8", "surrogateescape")

    def value(self, vtype: int) -> object:
        if vtype == STRING:
            return self.string()
        if vtype != ARRAY:
            return self.take(SCALAR[vtype])
        item_type, n = self.take("I"), self.take("Q")
        if item_type == STRING:
            return item_type, [self.string() for _ in range(n)]
        items = list(struct.unpack_from(f"<{n}{SCALAR[item_type]}", self.buf, self.pos))
        self.pos += n * struct.calcsize(SCALAR[item_type])
        return item_type, items


def read_gguf(path: str | Path) -> Gguf:
    buf = memoryview(Path(path).read_bytes())
    if bytes(buf[:4]) != b"GGUF":
        raise ValueError(f"{path}: это не GGUF")
    cur = _Cursor(buf, 4)
    version, n_tensors, n_kv = cur.take("I"), cur.take("Q"), cur.take("Q")
    kvs = []
    for _ in range(n_kv):
        key = cur.string()
        vtype = cur.take("I")
        kvs.append(Kv(key, vtype, cur.value(vtype)))
    infos = []
    for _ in range(n_tensors):
        name = cur.string()
        dims = tuple(cur.take("Q") for _ in range(cur.take("I")))
        ggml_type, offset = cur.take("I"), cur.take("Q")
        infos.append((name, dims, ggml_type, offset))
    start = _align(cur.pos, _alignment(tuple(kvs)))
    tensors = tuple(Tensor(name, dims, t, buf[start + off:start + off + tensor_nbytes(dims, t)])
                    for name, dims, t, off in infos)
    return Gguf(version, tuple(kvs), tensors)


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8", "surrogateescape")
    return struct.pack("<Q", len(raw)) + raw


def _pack_value(vtype: int, value: object) -> bytes:
    if vtype == STRING:
        return _pack_str(value)
    if vtype != ARRAY:
        return struct.pack("<" + SCALAR[vtype], value)
    item_type, items = value
    head = struct.pack("<IQ", item_type, len(items))
    if item_type == STRING:
        return head + b"".join(map(_pack_str, items))
    return head + struct.pack(f"<{len(items)}{SCALAR[item_type]}", *items)


def write_gguf(path: str | Path, model: Gguf) -> None:
    alignment = _alignment(model.kvs)
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", model.version, len(model.tensors), len(model.kvs)))
        for kv in model.kvs:
            f.write(_pack_str(kv.key) + struct.pack("<I", kv.vtype) + _pack_value(kv.vtype, kv.value))
        offset = 0
        for t in model.tensors:
            f.write(_pack_str(t.name) + struct.pack(f"<I{len(t.dims)}QIQ", len(t.dims), *t.dims, t.ggml_type, offset))
            offset = _align(offset + len(t.data), alignment)
        f.write(b"\0" * (_align(f.tell(), alignment) - f.tell()))
        for t in model.tensors:
            f.write(t.data)
            f.write(b"\0" * (_align(len(t.data), alignment) - len(t.data)))


# ------------------------------------------------------------------ какие токены оставить

def _bytes_to_unicode() -> dict[int, str]:
    """Байт -> символ byte-level BPE (как в GPT-2 и Qwen): так токены хранятся в словаре."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    extra = [b for b in range(256) if b not in printable]
    return {**{b: chr(b) for b in printable}, **{b: chr(256 + i) for i, b in enumerate(extra)}}


BYTE_TO_CHAR = _bytes_to_unicode()
CHAR_TO_BYTE = {c: b for b, c in BYTE_TO_CHAR.items()}


SPACE = BYTE_TO_CHAR[ord(" ")]          # «Ġ»: так byte-level BPE хранит пробел


def byte_level(text: str) -> str:
    return "".join(BYTE_TO_CHAR[b] for b in text.encode("utf-8"))


def template_words(chat_template: str) -> frozenset[str]:
    """Латинские слова шаблона чата. Без токена «assistant» (id 77 091) llama.cpp режет его
    на «ass» + «istant», и модель видит разметку диалога не такой, на какой училась."""
    return frozenset(re.findall(r"[A-Za-z]+", chat_template))


def _allowed_char(ch: str) -> bool:
    """Символы русского и казахского текста и формул."""
    cp = ord(ch)
    if cp < 0x80 or 0x370 <= cp <= 0x52F or 0x2100 <= cp <= 0x214F:   # ASCII, греческий, кириллица, ℓ ℝ №
        return True
    category = unicodedata.category(ch)
    if category == "Lm":                                               # над- и подстрочные буквы: xˣ, 8ᵏ, aₙ
        return 0x2B0 <= cp <= 0x2FF or 0x1D00 <= cp <= 0x1DBF or 0x2070 <= cp <= 0x209F
    return cp <= 0x2BFF and category[0] in "PSNZM"                     # знаки, индексы, ×, −, ≤, √, стрелки


def _allowed_partial_tail(tail: bytes) -> bool:
    """Токен кончается началом многобайтового символа: допустим ли этот символ."""
    lead = tail[0]
    if 0xC2 <= lead <= 0xD4:                    # U+0080–U+053F: знаки Latin-1, греческий, кириллица
        return True
    if lead == 0xE2:                            # U+2000–U+2BFF: пунктуация, индексы, математика
        return len(tail) < 2 or tail[1] <= 0xAF
    return lead == 0xE1 and len(tail) >= 2 and 0xB4 <= tail[1] <= 0xB6   # U+1D00–U+1DBF


def _split_utf8(raw: bytes) -> tuple[str, bytes] | None:
    """(целые символы, начало символа в конце токена); хвост символа в начале отбрасывается."""
    start = 0
    while start < len(raw) and 0x80 <= raw[start] <= 0xBF:
        start += 1
    end = lead = len(raw)
    while lead > start and 0x80 <= raw[lead - 1] <= 0xBF:
        lead -= 1
    if lead > start and raw[lead - 1] >= 0xC0:
        need = 2 if raw[lead - 1] < 0xE0 else 3 if raw[lead - 1] < 0xF0 else 4
        if end - (lead - 1) < need:
            end = lead - 1
    try:
        return raw[start:end].decode("utf-8"), raw[end:]
    except UnicodeDecodeError:
        return None


def keep_token(token: str, token_id: int, token_type: int, protected: frozenset[str] = frozenset()) -> bool:
    """Остаётся ли токен в словаре (то, из чего он склеивается, добавит close_over_merges)."""
    if token_type != NORMAL:
        return token_type != UNUSED
    if token.lstrip(SPACE) in protected:       # слова шаблона чата
        return True
    if len(token) == 1:                         # 256 байтовых токенов — запасной путь токенизатора
        return True
    if any(c not in CHAR_TO_BYTE for c in token):
        return True                             # не byte-level строка: не трогаем
    parts = _split_utf8(bytes(CHAR_TO_BYTE[c] for c in token))
    if parts is None or parts == ("", b""):     # только хвосты чужих символов
        return False
    text, tail = parts                          # «âĪ» = E2 88: начало знаков −, √ — тоже нужен
    if not all(map(_allowed_char, text)) or (tail and not _allowed_partial_tail(tail)):
        return False
    latin = sum(ch.isascii() and ch.isalpha() for ch in text)
    return latin <= SHORT_LATIN or token_id < FREQUENT_LATIN_IDS


def close_over_merges(keep: set[str], merges: list[str]) -> set[str]:
    """Добавляет всё, из чего склеиваются оставленные токены: иначе BPE их не соберёт."""
    parts: dict[str, list[tuple[str, str]]] = {}
    for merge in merges:
        left, right = merge.split(" ", 1)
        parts.setdefault(left + right, []).append((left, right))
    result, stack = set(keep), list(keep)
    while stack:
        for pair in parts.get(stack.pop(), ()):
            for piece in pair:
                if piece not in result:
                    result.add(piece)
                    stack.append(piece)
    return result


# ------------------------------------------------------------------ обрезка модели

def _trim_kv(kv: Kv, kept_ids: list[int], new_id: dict[int, int], keep: set[str], n_vocab: int) -> Kv:
    if kv.key == "tokenizer.ggml.merges":
        item_type, merges = kv.value
        pairs = (m.split(" ", 1) for m in merges)
        return replace(kv, value=(item_type, [f"{a} {b}" for a, b in pairs if a in keep and b in keep and a + b in keep]))
    if SPECIAL_ID.fullmatch(kv.key):
        return replace(kv, value=new_id[kv.value])
    if kv.vtype == ARRAY and kv.key.startswith("tokenizer.ggml.") and len(kv.value[1]) == n_vocab:
        item_type, items = kv.value
        return replace(kv, value=(item_type, [items[i] for i in kept_ids]))
    if kv.key.endswith(".vocab_size"):
        return replace(kv, value=len(kept_ids))
    return kv


def _trim_tensor(t: Tensor, kept_ids: list[int], n_vocab: int) -> Tensor:
    if n_vocab not in t.dims:
        return t
    if len(t.dims) != 2 or t.dims[1] != n_vocab:
        raise ValueError(f"{t.name}: словарь не во втором измерении {t.dims}")
    row = tensor_nbytes(t.dims[:1], t.ggml_type)
    data = b"".join(t.data[i * row:(i + 1) * row] for i in kept_ids)
    return replace(t, dims=(t.dims[0], len(kept_ids)), data=data)


def trim(model: Gguf) -> Gguf:
    tokens = model.get("tokenizer.ggml.tokens")[1]
    types = model.get("tokenizer.ggml.token_type")[1]
    merges = model.get("tokenizer.ggml.merges")[1]
    special_ids = {kv.value for kv in model.kvs if SPECIAL_ID.fullmatch(kv.key)}
    protected = template_words(model.get("tokenizer.chat_template") or "")
    keep = {t for i, (t, ty) in enumerate(zip(tokens, types))
            if i in special_ids or keep_token(t, i, ty, protected)}
    keep = close_over_merges(keep, merges)
    kept_ids = [i for i, t in enumerate(tokens) if t in keep]
    new_id = {old: new for new, old in enumerate(kept_ids)}
    return replace(model,
                   kvs=tuple(_trim_kv(kv, kept_ids, new_id, keep, len(tokens)) for kv in model.kvs),
                   tensors=tuple(_trim_tensor(t, kept_ids, len(tokens)) for t in model.tensors))


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python scripts/trim_vocab.py <model.gguf> <trimmed.gguf>")
    src, dst = map(Path, sys.argv[1:])
    model = read_gguf(src)
    trimmed = trim(model)
    write_gguf(dst, trimmed)
    sizes = [len(m.get(k)[1]) for k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges") for m in (model, trimmed)]
    print(f"токенов {sizes[0]} -> {sizes[1]}, склеек {sizes[2]} -> {sizes[3]}; "
          f"файл {src.stat().st_size / 2**20:.0f} -> {dst.stat().st_size / 2**20:.0f} МиБ")


if __name__ == "__main__":
    main()
