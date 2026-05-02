# Sarcasm Detection App

This is the improved version of the sarcasm detection project.

## What it does

- Accepts direct text input or uploaded PDF, TXT, and DOCX files.
- Extracts text from supported files.
- Predicts whether the text is `Sarcastic` or `Not Sarcastic`.
- Uses a refactored Streamlit UI and modular Python code.
- Prefers the improved combined model pipeline at `models/sarcasm_pipeline.joblib`.
- Falls back to the legacy `models/model.pkl` and `models/tfidf.pkl` artifacts if needed.

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Train the improved pipeline

```bash
python train_pipeline.py
```

This creates:

- `models/sarcasm_pipeline.joblib`
- `reports/model_report.txt`
- `reports/model_metadata.json`

## Project structure

```text
app.py                    Streamlit UI
train_pipeline.py         Reproducible training script
Sarcasm.csv               Training dataset
code.ipynb                Original exploration notebook
src/
  config.py               Shared paths and constants
  file_extractors.py      PDF, TXT, and DOCX text extraction
  model_service.py        Model loading and prediction
  preprocessing.py        Legacy preprocessing fallback
  text_features.py        Improved social text normalization
models/
  sarcasm_pipeline.joblib Improved combined ML pipeline
  model.pkl               Legacy classifier
  tfidf.pkl               Legacy vectorizer
reports/
  model_report.txt        Evaluation metrics
  model_metadata.json     Model metadata
```
