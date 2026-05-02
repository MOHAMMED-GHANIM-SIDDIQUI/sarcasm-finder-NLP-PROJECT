import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import DATASET_PATH, PIPELINE_PATH, REPORTS_DIR, SARCASM_PROBABILITY_THRESHOLD
from src.text_features import normalize_social_text


RANDOM_STATE = 42


def load_training_data() -> tuple[pd.Series, pd.Series]:
    dataset = pd.read_csv(DATASET_PATH)
    required_columns = {"tweet", "sarcastic"}
    missing_columns = required_columns - set(dataset.columns)

    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {sorted(missing_columns)}")

    dataset = dataset.dropna(subset=["tweet", "sarcastic"])
    texts = dataset["tweet"].astype(str)
    labels = dataset["sarcastic"].astype(int)
    return texts, labels


def build_pipeline() -> Pipeline:
    """Create a stronger sparse-text model for short social-media text."""
    word_features = TfidfVectorizer(
        preprocessor=normalize_social_text,
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=30000,
        sublinear_tf=True,
    )
    character_features = TfidfVectorizer(
        preprocessor=normalize_social_text,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
    )

    return Pipeline(
        steps=[
            (
                "features",
                FeatureUnion(
                    transformer_list=[
                        ("word_tfidf", word_features),
                        ("char_tfidf", character_features),
                    ]
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    random_state=RANDOM_STATE,
                    max_iter=2000,
                    solver="liblinear",
                ),
            ),
        ]
    )


def save_report(y_test, predictions) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)

    report = classification_report(y_test, predictions, digits=4)
    matrix = confusion_matrix(y_test, predictions).tolist()
    metadata = {
        "model": "LogisticRegression",
        "features": [
            "word TF-IDF unigrams/bigrams",
            "character TF-IDF 3-5 grams",
        ],
        "class_weight": None,
        "sarcasm_probability_threshold": SARCASM_PROBABILITY_THRESHOLD,
        "pipeline_path": str(PIPELINE_PATH),
        "confusion_matrix": matrix,
    }

    (REPORTS_DIR / "model_report.txt").write_text(report, encoding="utf-8")
    (REPORTS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    texts, labels = load_training_data()
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    sarcasm_probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (sarcasm_probabilities >= SARCASM_PROBABILITY_THRESHOLD).astype(int)
    save_report(y_test, predictions)

    PIPELINE_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, PIPELINE_PATH)
    print(f"Saved improved pipeline to {PIPELINE_PATH}")
    print(f"Saved evaluation report to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
