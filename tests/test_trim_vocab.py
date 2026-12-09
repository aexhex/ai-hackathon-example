import csv
import struct
from pathlib import Path

import pytest

from scripts import trim_vocab
from scripts.trim_vocab import (BYTE_TO_CHAR, CONTROL, NORMAL, UNUSED, Gguf, Kv, Tensor, byte_level,
                                close_over_merges, keep_token, read_gguf, template_words, trim, write_gguf)

F32, UINT32, INT32, BOOL, STRING, ARRAY = 0, 4, 5, 7, 8, 9
# так llama-server размечает диалог для Qwen3.5 (enable_thinking=false)
CHATML = ("<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
          "<|im_start|>assistant\n<think>\n\n</think>\n\n{}<|im_end|>\n")


def _token(raw: bytes) -> str:
    return "".join(BYTE_TO_CHAR[b] for b in raw)


@pytest.mark.parametrize("text", [" привет", "қ", " ×", "²", " π", "8ᵏ", "aₙ", " −", "≤", "«"])
def test_keeps_russian_kazakh_and_formula_tokens(text):
    assert keep_token(byte_level(text), 100_000, NORMAL)


@pytest.mark.parametrize("text", ["中文", " مرحبا", "é"])
def test_drops_other_scripts(text):
    assert not keep_token(byte_level(text), 100_000, NORMAL)


def test_all_single_byte_tokens_are_kept():
    # к ним llama.cpp откатывается, если кусок текста не нашёлся в словаре
    assert all(keep_token(BYTE_TO_CHAR[b], 100_000, NORMAL) for b in range(256))


def test_long_latin_tokens_are_kept_only_when_frequent():
    # служебные слова JSON и кода частые (малый id), редкие английские слова — нет
    assert keep_token(byte_level(" diagnosis"), 22_267, NORMAL)
    assert not keep_token(byte_level(" fibonacci"), 200_000, NORMAL)
    assert keep_token(byte_level(" the"), 200_000, NORMAL)


def test_special_tokens_are_kept_and_padding_dropped():
    assert keep_token("<|im_end|>", 248_046, CONTROL)
    assert not keep_token("[PAD248300]", 248_300, UNUSED)


def test_token_ending_inside_cyrillic_letter_is_kept_but_inside_chinese_is_not():
    assert keep_token(_token(" а".encode() + b"\xd0"), 100_000, NORMAL)
    assert not keep_token(_token(b"a\xe4\xb8"), 100_000, NORMAL)


def test_first_bytes_of_formula_signs_are_kept():
    # «−» (E2 88 92) в наших текстах токенизируется как E2 88 + 92: кусок E2 88 обязан остаться
    assert keep_token(_token("−".encode()[:2]), 21_033, NORMAL)
    assert not keep_token(_token("中".encode()[:2]), 21_033, NORMAL)


def test_words_of_chat_template_are_kept():
    assert not keep_token("assistant", 77_091, NORMAL)
    protected = template_words("<|im_start|>assistant\n")
    assert keep_token("assistant", 77_091, NORMAL, protected)
    assert keep_token(byte_level(" assistant"), 77_092, NORMAL, protected)


def test_trim_takes_protected_words_from_the_models_chat_template(monkeypatch):
    monkeypatch.setattr(trim_vocab, "FREQUENT_LATIN_IDS", 0)   # всякое длинное латинское слово — «редкое»
    model = Gguf(version=3, kvs=(
        Kv("tokenizer.chat_template", STRING, "<|im_start|>assistant\n"),
        Kv("tokenizer.ggml.tokens", ARRAY, (STRING, ["user", "assistant", "<|im_start|>"])),
        Kv("tokenizer.ggml.token_type", ARRAY, (INT32, [NORMAL, NORMAL, CONTROL])),
        Kv("tokenizer.ggml.merges", ARRAY, (STRING, [])),
    ), tensors=(Tensor("token_embd.weight", (1, 3), F32, struct.pack("<3f", 0, 1, 2)),))
    assert trim(model).get("tokenizer.ggml.tokens") == (STRING, ["assistant", "<|im_start|>"])


def test_closure_keeps_everything_a_kept_token_is_merged_from():
    assert close_over_merges({"abc"}, ["a b", "ab c", "x y"]) == {"abc", "ab", "a", "b", "c"}


def _tiny_model() -> Gguf:
    tokens = ["a", "b", "ab", byte_level("中"), "<|im_end|>", "[PAD5]"]
    rows = b"".join(struct.pack("<2f", i, i + 0.5) for i in range(len(tokens)))
    return Gguf(version=3, kvs=(
        Kv("general.architecture", STRING, "qwen35"),
        Kv("tokenizer.ggml.tokens", ARRAY, (STRING, tokens)),
        Kv("tokenizer.ggml.token_type", ARRAY, (INT32, [NORMAL, NORMAL, NORMAL, NORMAL, CONTROL, UNUSED])),
        Kv("tokenizer.ggml.merges", ARRAY, (STRING, ["a b", "ä ¸"])),
        Kv("tokenizer.ggml.eos_token_id", UINT32, 4),
        Kv("tokenizer.ggml.add_bos_token", BOOL, False),
    ), tensors=(
        Tensor("token_embd.weight", (2, len(tokens)), F32, rows),
        Tensor("output_norm.weight", (2,), F32, struct.pack("<2f", 7, 8)),
    ))


def test_trim_removes_rows_and_remaps_special_ids(tmp_path):
    write_gguf(tmp_path / "full.gguf", _tiny_model())
    write_gguf(tmp_path / "trimmed.gguf", trim(read_gguf(tmp_path / "full.gguf")))
    model = read_gguf(tmp_path / "trimmed.gguf")
    kv = {k.key: k.value for k in model.kvs}
    assert kv["tokenizer.ggml.tokens"] == (STRING, ["a", "b", "ab", "<|im_end|>"])
    assert kv["tokenizer.ggml.token_type"] == (INT32, [NORMAL, NORMAL, NORMAL, CONTROL])
    assert kv["tokenizer.ggml.merges"] == (STRING, ["a b"])
    assert kv["tokenizer.ggml.eos_token_id"] == 3
    assert kv["general.architecture"] == "qwen35" and kv["tokenizer.ggml.add_bos_token"] is False
    embd, norm = model.tensors
    assert embd.dims == (2, 4)
    assert struct.unpack("<8f", bytes(embd.data)) == (0, 0.5, 1, 1.5, 2, 2.5, 4, 4.5)
    assert bytes(norm.data) == struct.pack("<2f", 7, 8)


def test_every_token_of_our_dialogs_is_kept():
    # весь размеченный диалог, как его видит модель: разметка, условие, ответ
    tokenizer_path = Path("bench/qwen_tokenizer.json")
    if not tokenizer_path.exists():
        pytest.skip("нет bench/qwen_tokenizer.json")
    from tokenizers import Tokenizer

    from app.tutor import SYSTEM_PROMPT, reference_json, user_message
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    texts = []
    for name in ("train", "check", "synth", "holdout"):
        with open(f"data/{name}.csv", encoding="utf-8") as f:
            texts += [CHATML.format(SYSTEM_PROMPT, user_message(row), reference_json(row)) for row in csv.DictReader(f)]
    special = set(tokenizer.get_added_tokens_decoder())
    protected = template_words(CHATML)
    dropped = {(t, i) for enc in tokenizer.encode_batch(texts, add_special_tokens=False)
               for t, i in zip(enc.tokens, enc.ids) if i not in special and not keep_token(t, i, NORMAL, protected)}
    assert not dropped
    assert "assistant" in {t for t in tokenizer.encode(CHATML).tokens}
