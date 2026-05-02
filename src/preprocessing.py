import re
import string
from functools import lru_cache

import nltk
from contractions import fix
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
}


def ensure_nltk_resources() -> None:
    """Make sure required NLTK datasets are available before preprocessing."""
    for package_name, resource_path in NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


@lru_cache(maxsize=1)
def get_text_processing_tools() -> tuple[set[str], WordNetLemmatizer]:
    """Load NLTK resources once and reuse them for future predictions."""
    ensure_nltk_resources()
    return set(stopwords.words("english")), WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Normalize user text into the format expected by the trained model."""
    if not text:
        return ""

    normalized_text = fix(text)
    normalized_text = re.sub(r"http\S+", "", normalized_text)
    normalized_text = re.sub(r"<.*?>", "", normalized_text)
    normalized_text = normalized_text.lower()
    normalized_text = normalized_text.translate(str.maketrans("", "", string.punctuation))

    tokens = word_tokenize(normalized_text)
    stop_words, lemmatizer = get_text_processing_tools()
    cleaned_tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in stop_words
    ]

    return re.sub(r"\s+", " ", " ".join(cleaned_tokens)).strip()
