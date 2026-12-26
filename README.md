<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/sarcasm-dark.svg"><img src="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/sarcasm-light.svg" width="100%" alt="Sarcasm detector"></picture>

# AI Sarcasm Detector

> Understand tone beyond words with an AI-powered NLP app for detecting sarcasm in text and documents.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![NLP](https://img.shields.io/badge/NLP-Sarcasm%20Detection-7C3AED?style=for-the-badge)](#)
[![License](https://img.shields.io/badge/Project-Academic%20ML-06B6D4?style=for-the-badge)](#)

AI Sarcasm Detector is a modern Streamlit NLP application that analyzes typed text or uploaded documents and predicts whether the tone is sarcastic or not. The project combines a premium SaaS-style interface with a cleaner modular Python backend and an improved inference pipeline.

## Preview

The application is designed to feel like a polished AI writing assistant:

- Dark glassmorphism interface
- Text and document analysis
- Confidence-focused result display
- Input validation and readable text preview
- Advanced sarcasm detection model with fallback support

## What It Does

AI Sarcasm Detector helps users identify sarcastic tone in written content. It accepts either direct text input or uploaded files, extracts usable text, validates the input, runs the prediction pipeline, and displays a clean result with confidence information.

Supported input types:

- Plain text typed into the app
- `.txt` documents
- `.pdf` documents
- `.docx` documents

## Core Features

| Area | Feature |
| --- | --- |
| UI/UX | Premium Streamlit interface with gradient background, glass cards, animated result states, and clear validation feedback |
| NLP | Sarcasm classification using an advanced model path with classical ML fallback |
| Documents | Text extraction from PDF, TXT, and DOCX uploads |
| Reliability | Safer validation, cached loading, cleaner error handling, and modular code organization |
| Reproducibility | Training script, model artifacts, reports, and metadata included |
| Deployment | Ready for Streamlit Community Cloud from the root `app.py` entrypoint |

## Architecture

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

## Project Structure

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

## Execution Flow

1. Streamlit starts from `app.py`.
2. The UI renders the hero section, sidebar, input card, and action button.
3. The user enters text or uploads a supported document.
4. Uploaded files are processed through `extract_text_from_upload()`.
5. Text is checked by `validate_text()` before prediction.
6. Model artifacts are loaded through `load_model_artifacts()`.
7. `predict_sarcasm()` runs inference and returns:
   - predicted label
   - probability score
   - model details
8. The app displays a polished result card with confidence feedback.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/MOHAMMED-GHANIM-SIDDIQUI/sarcasm-finder-NLP-PROJECT.git
cd sarcasm-finder-NLP-PROJECT
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python -m streamlit run app.py
```

The app will open locally at:

```text
http://localhost:8501
```

## Train the Pipeline

To rebuild the improved classical ML pipeline:

```bash
python train_pipeline.py
```

This generates:

```text
models/sarcasm_pipeline.joblib
reports/model_report.txt
reports/model_metadata.json
```

## Deployment on Streamlit Community Cloud

This repository is ready to deploy on Streamlit Community Cloud.

Use these deployment settings:

| Setting | Value |
| --- | --- |
| Repository | `MOHAMMED-GHANIM-SIDDIQUI/sarcasm-finder-NLP-PROJECT` |
| Branch | `main` |
| Main file path | `app.py` |
| Dependency file | `requirements.txt` |

Deploy from:

[https://share.streamlit.io](https://share.streamlit.io)

## Model Notes

Sarcasm is highly contextual. A sentence can look sarcastic only because of shared background, speaker intent, or surrounding conversation. This project improves the baseline pipeline, but real-world sarcasm detection is still probabilistic rather than perfect.

For stronger production accuracy, future versions can add:

- Fine-tuned transformer models on sarcasm-specific datasets
- Conversation context support
- Calibration and confidence thresholds
- Human feedback collection
- Continuous evaluation on real user examples

## Production Readiness Checklist

- [x] Modular code structure
- [x] Safer file extraction paths
- [x] Streamlit resource caching
- [x] Clean dependency file
- [x] Modern UI redesign
- [x] Advanced model support
- [x] GitHub-ready README
- [ ] Hosted Streamlit URL
- [ ] CI checks
- [ ] Automated tests
- [ ] Model monitoring

## Tech Stack

- Python
- Streamlit
- scikit-learn
- Transformers
- PyTorch
- NLTK
- PyPDF2
- python-docx

## Author

Built by **Mohammed Ghanim Siddiqui**.

## Acknowledgement

This project was rebuilt from an academic sarcasm detection prototype into a cleaner, more maintainable NLP application with a modern AI SaaS-style user experience.
