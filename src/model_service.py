import pickle
from dataclasses import dataclass
from pathlib import Path

import joblib

from src.config import (
    ADVANCED_MODEL_NAME,
    ADVANCED_NOT_SARCASM_THRESHOLD,
    ADVANCED_SARCASM_THRESHOLD,
    MODEL_PATH,
    PIPELINE_PATH,
    SARCASM_PROBABILITY_THRESHOLD,
    VECTORIZER_PATH,
)


@dataclass(frozen=True)
class PredictionResult:
    label: str
    raw_prediction: int
    confidence: float | None = None
    sarcasm_probability: float | None = None
    model_name: str = "classical"


@dataclass(frozen=True)
class ModelArtifacts:
    model: object
    vectorizer: object | None = None
    tokenizer: object | None = None
    fallback_model: object | None = None
    model_name: str = "classical"
    uses_advanced_model: bool = False
    uses_combined_pipeline: bool = False


def load_pickle(path: Path):
    """Load a trusted local model artifact."""
    with path.open("rb") as artifact:
        return pickle.load(artifact)


def load_advanced_model() -> ModelArtifacts:
    """Load the transformer model used for stronger sarcasm/irony detection."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(ADVANCED_MODEL_NAME, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            ADVANCED_MODEL_NAME,
            local_files_only=True,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(ADVANCED_MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(ADVANCED_MODEL_NAME)

    fallback_model = joblib.load(PIPELINE_PATH) if PIPELINE_PATH.exists() else None
    model.eval()
    return ModelArtifacts(
        model=model,
        tokenizer=tokenizer,
        fallback_model=fallback_model,
        model_name=ADVANCED_MODEL_NAME,
        uses_advanced_model=True,
    )


def load_model_artifacts() -> ModelArtifacts:
    """Load the best available trusted local model artifact."""
    try:
        return load_advanced_model()
    except Exception:
        # Keep the app usable if the transformer model cannot be loaded.
        pass

    if PIPELINE_PATH.exists():
        pipeline = joblib.load(PIPELINE_PATH)
        return ModelArtifacts(
            model=pipeline,
            model_name="tfidf_logistic_regression",
            uses_combined_pipeline=True,
        )

    model = load_pickle(MODEL_PATH)
    vectorizer = load_pickle(VECTORIZER_PATH)
    return ModelArtifacts(model=model, vectorizer=vectorizer, model_name="legacy_svm")


def predict_sarcasm(text: str, artifacts: ModelArtifacts) -> PredictionResult:
    """Run sarcasm prediction through the improved or legacy pipeline."""
    if artifacts.uses_advanced_model:
        import torch

        if artifacts.tokenizer is None:
            raise ValueError("Advanced model inference requires a tokenizer.")

        inputs = artifacts.tokenizer(
            [text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        with torch.no_grad():
            logits = artifacts.model(**inputs).logits
            sarcasm_probability = float(torch.softmax(logits, dim=-1)[0][1])

        if sarcasm_probability >= ADVANCED_SARCASM_THRESHOLD:
            label = "Sarcastic"
            prediction = 1
            confidence = sarcasm_probability
        elif sarcasm_probability <= ADVANCED_NOT_SARCASM_THRESHOLD:
            label = "Not Sarcastic"
            prediction = 0
            confidence = 1.0 - sarcasm_probability
        else:
            fallback_probability = None
            if artifacts.fallback_model is not None:
                fallback_probability = float(artifacts.fallback_model.predict_proba([text])[0][1])

            if fallback_probability is not None and fallback_probability < SARCASM_PROBABILITY_THRESHOLD:
                label = "Not Sarcastic"
                prediction = 0
                confidence = 1.0 - fallback_probability
            else:
                label = "Uncertain"
                prediction = -1
                confidence = abs(sarcasm_probability - 0.5) * 2

        return PredictionResult(
            label=label,
            raw_prediction=prediction,
            confidence=confidence,
            sarcasm_probability=sarcasm_probability,
            model_name=artifacts.model_name,
        )

    if artifacts.uses_combined_pipeline:
        sarcasm_probability = float(artifacts.model.predict_proba([text])[0][1])
        prediction = int(sarcasm_probability >= SARCASM_PROBABILITY_THRESHOLD)
        label = "Sarcastic" if prediction == 1 else "Not Sarcastic"
        confidence = sarcasm_probability if prediction == 1 else 1.0 - sarcasm_probability
        return PredictionResult(
            label=label,
            raw_prediction=prediction,
            confidence=confidence,
            sarcasm_probability=sarcasm_probability,
            model_name=artifacts.model_name,
        )

    if artifacts.vectorizer is None:
        raise ValueError("Legacy model inference requires a vectorizer.")

    from src.preprocessing import clean_text

    cleaned_text = clean_text(text)
    transformed_text = artifacts.vectorizer.transform([cleaned_text])
    prediction = int(artifacts.model.predict(transformed_text)[0])
    label = "Sarcastic" if prediction == 1 else "Not Sarcastic"

    return PredictionResult(
        label=label,
        raw_prediction=prediction,
        model_name=artifacts.model_name,
    )
