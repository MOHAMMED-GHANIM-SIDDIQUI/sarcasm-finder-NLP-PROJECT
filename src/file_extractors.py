from io import BytesIO

import docx
import PyPDF2


class TextExtractionError(Exception):
    """Raised when text cannot be extracted from an uploaded file."""


def extract_text_from_pdf(uploaded_file) -> str:
    try:
        pdf_reader = PyPDF2.PdfReader(BytesIO(uploaded_file.read()))
        page_text = [page.extract_text() or "" for page in pdf_reader.pages]
    except Exception as exc:
        raise TextExtractionError("Could not read the uploaded PDF file.") from exc

    return "\n".join(page_text).strip()


def extract_text_from_docx(uploaded_file) -> str:
    try:
        document = docx.Document(uploaded_file)
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
    except Exception as exc:
        raise TextExtractionError("Could not read the uploaded DOCX file.") from exc

    return "\n".join(paragraphs).strip()


def extract_text_from_txt(uploaded_file) -> str:
    raw_bytes = uploaded_file.read()

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw_bytes.decode(encoding).strip()
        except UnicodeDecodeError:
            continue

    raise TextExtractionError("Could not decode the uploaded text file.")


def extract_text_from_upload(uploaded_file) -> str:
    """Route a Streamlit upload to the correct text extractor."""
    if uploaded_file.type == "application/pdf":
        return extract_text_from_pdf(uploaded_file)

    if uploaded_file.type == "text/plain":
        return extract_text_from_txt(uploaded_file)

    if uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return extract_text_from_docx(uploaded_file)

    raise TextExtractionError("Unsupported file type.")
