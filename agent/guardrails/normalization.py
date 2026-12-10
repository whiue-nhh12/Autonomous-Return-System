"""Text normalization helpers for inspection."""
import re
import unicodedata


def normalize_for_inspection(text: str) -> str:
    """Normalize compatibility forms, invisible controls, and whitespace."""
    value = unicodedata.normalize("NFKC", text)
    value = "".join(ch for ch in value if not (
        "\u200b" <= ch <= "\u200f" or "\u202a" <= ch <= "\u202e"
        or "\u2060" <= ch <= "\u206f" or ch == "\ufeff"
    ))
    return re.sub(r"\s+", " ", value).strip()


def strip_vietnamese_diacritics(text: str) -> str:
    """Remove combining marks and normalize Vietnamese đ/Đ."""
    value = unicodedata.normalize("NFD", text).replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
