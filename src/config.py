from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "Sarcasm.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf.pkl"
PIPELINE_PATH = PROJECT_ROOT / "models" / "sarcasm_pipeline.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
SARCASM_PROBABILITY_THRESHOLD = 0.55
ADVANCED_MODEL_NAME = "cardiffnlp/twitter-roberta-base-irony"
ADVANCED_SARCASM_THRESHOLD = 0.85
ADVANCED_NOT_SARCASM_THRESHOLD = 0.40

SUPPORTED_FILE_TYPES = ["pdf", "txt", "docx"]
