import re


def normalize_social_text(text: str) -> str:
    """Lightweight normalization that preserves useful sarcasm cues."""
    if not isinstance(text, str):
        return ""

    normalized = text.lower()
    normalized = re.sub(r"https?://\S+|www\.\S+", " URL ", normalized)
    normalized = re.sub(r"@\w+", " USER ", normalized)
    normalized = re.sub(r"#(\w+)", r"\1", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()

