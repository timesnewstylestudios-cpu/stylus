"""Byte tokenizer plus a handful of special tokens.

Bytes keep the vocabulary small and let the network see whatever Unicode
shows up on screen, without a shipped word list.
"""

from __future__ import annotations

SPECIALS = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<sep>",
    "<user>",
    "<stylus>",
    "<good>",
    "<less>",
    "<bad>",
    "<dom:english>",
    "<dom:ai_ml>",
    "<dom:python_opt>",
    "<dom:desktop>",
    "<dom:other>",
)

PAD, BOS, EOS, SEP, USER, STYLUS, GOOD, LESS, BAD = range(9)
BYTE_OFFSET = len(SPECIALS)
VOCAB = BYTE_OFFSET + 256

DOMAIN_ID = {
    "english": 9,
    "ai_ml": 10,
    "python_opt": 11,
    "desktop": 12,
    "other": 13,
}

RATING_ID = {"good": GOOD, "less_good": LESS, "bad": BAD}


def encode(text: str, domain: str = "other", rating: str | None = None) -> list[int]:
    ids = [BOS, DOMAIN_ID.get(domain, DOMAIN_ID["other"])]
    if rating in RATING_ID:
        ids.append(RATING_ID[rating])
    ids.append(USER)
    ids.extend(BYTE_OFFSET + byte for byte in text.encode("utf-8"))
    ids.append(EOS)
    return ids


def decode(ids: list[int]) -> str:
    raw = bytes(token - BYTE_OFFSET for token in ids if token >= BYTE_OFFSET)
    return raw.decode("utf-8", errors="replace")
