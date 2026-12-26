<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/sarcasm-dark.svg"><img src="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/sarcasm-light.svg" width="100%" alt="Sarcasm Detector. Classifies text as sarcastic or not."></picture>

# Sarcasm Detector

A Streamlit app that predicts whether a piece of text is sarcastic. Text can be typed in or uploaded as a TXT, PDF or DOCX file. The result is shown with a confidence value.

It uses a Transformers model when one is available, and otherwise falls back to a scikit-learn pipeline that is included in the repository.

## How it works

```mermaid
flowchart TD
    A["User Input"] --> B{"Input Mode"}
    B -->|Typed Text| C["Validate Text"]
    B -->|Uploaded File| D["Extract Text"]
    D --> C
    C --> E["Load Model Artifacts"]
    E --> F["Predict Sarcasm"]
    F --> G["Format Result"]
    G --> H["Streamlit Result Card"]
```

## Setup

```bash
git clone https://github.com/MOHAMMED-GHANIM-SIDDIQUI/sarcasm-finder-NLP-PROJECT.git
cd sarcasm-finder-NLP-PROJECT
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To retrain the scikit-learn pipeline, run `python train_pipeline.py`. It saves the model in `models/` and the evaluation results in `reports/`.

## Project structure

```text
sarcasm-finder-NLP-PROJECT/
├── app.py                     # Streamlit UI and app orchestration
├── train_pipeline.py          # Reproducible training workflow
├── requirements.txt           # Runtime dependencies
├── Sarcasm.csv                # Training dataset
├── code.ipynb                 # Original exploration notebook
├── README.md                  # Project documentation
├── models/
│   ├── sarcasm_pipeline.joblib # Improved classical ML pipeline artifact
│   ├── model.pkl              # Legacy classifier fallback
│   └── tfidf.pkl              # Legacy vectorizer fallback
├── reports/
│   ├── model_report.txt       # Evaluation metrics
│   └── model_metadata.json    # Model metadata
└── src/
    ├── __init__.py
    ├── config.py              # Shared paths and constants
    ├── file_extractors.py     # PDF, TXT, and DOCX extraction helpers
    ├── model_service.py       # Model loading and prediction service
    ├── preprocessing.py       # Legacy preprocessing fallback
    └── text_features.py       # Text normalization and feature helpers
```

## Limitations

- Sarcasm depends on context, and the model only sees the text it is given. The predictions should be treated as an estimate.
- There are no automated tests yet.
