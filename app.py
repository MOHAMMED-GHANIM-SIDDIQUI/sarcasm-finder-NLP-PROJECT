import html
import time

import streamlit as st

from src.config import SUPPORTED_FILE_TYPES
from src.file_extractors import TextExtractionError, extract_text_from_upload
from src.model_service import load_model_artifacts, predict_sarcasm


MIN_TEXT_LENGTH = 8
MAX_TEXT_LENGTH = 20000
PREVIEW_LENGTH = 1200


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg-navy: #08111f;
    --bg-purple: #2a145f;
    --card: rgba(255, 255, 255, 0.09);
    --card-strong: rgba(255, 255, 255, 0.14);
    --stroke: rgba(255, 255, 255, 0.18);
    --text: #f8fbff;
    --muted: rgba(235, 242, 255, 0.72);
    --cyan: #67e8f9;
    --pink: #fb7185;
    --purple: #a78bfa;
    --green: #34d399;
    --orange: #fbbf24;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    color: var(--text);
    background:
        radial-gradient(circle at 15% 10%, rgba(103, 232, 249, 0.18), transparent 26%),
        radial-gradient(circle at 85% 8%, rgba(251, 113, 133, 0.18), transparent 28%),
        linear-gradient(135deg, #07111f 0%, #14133a 48%, #2d145f 100%);
}

.block-container {
    max-width: 1060px;
    padding-top: 2.4rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: rgba(5, 10, 24, 0.72);
    border-right: 1px solid rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(18px);
}

[data-testid="stSidebar"] * {
    color: var(--text);
}

[data-testid="stSidebar"] .stMarkdown {
    color: var(--muted);
}

.hero {
    text-align: center;
    margin: 1.2rem auto 2rem;
    animation: fadeUp 700ms ease both;
}

.hero-kicker {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.42rem 0.8rem;
    border: 1px solid rgba(103, 232, 249, 0.24);
    border-radius: 999px;
    background: rgba(103, 232, 249, 0.08);
    color: #c9fbff;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    margin-bottom: 1.1rem;
}

.hero-title {
    margin: 0;
    font-size: clamp(2.5rem, 7vw, 5.4rem);
    line-height: 1.02;
    font-weight: 800;
    letter-spacing: 0;
    background: linear-gradient(90deg, #ffffff 0%, #a78bfa 45%, #67e8f9 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.hero-tagline {
    margin: 1rem auto 0;
    max-width: 640px;
    color: var(--muted);
    font-size: clamp(1.04rem, 2vw, 1.28rem);
    line-height: 1.7;
}

.glass-card {
    border: 1px solid var(--stroke);
    border-radius: 24px;
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.13), rgba(255, 255, 255, 0.055));
    box-shadow: 0 24px 70px rgba(0, 0, 0, 0.34);
    backdrop-filter: blur(22px);
    padding: 1.35rem;
    animation: fadeUp 600ms ease both;
}

.glass-card:hover {
    border-color: rgba(103, 232, 249, 0.34);
    box-shadow: 0 30px 90px rgba(0, 0, 0, 0.42);
}

.section-title {
    font-size: 1.18rem;
    font-weight: 800;
    margin: 0 0 0.35rem;
}

.section-subtitle {
    color: var(--muted);
    margin: 0 0 1.15rem;
    line-height: 1.55;
}

.sidebar-card {
    border: 1px solid rgba(255, 255, 255, 0.13);
    border-radius: 18px;
    background: rgba(255, 255, 255, 0.07);
    padding: 1rem;
    margin: 0.75rem 0;
}

.sidebar-card h4 {
    margin: 0 0 0.5rem;
    font-size: 0.96rem;
}

.sidebar-card p, .sidebar-card li {
    color: var(--muted);
    font-size: 0.9rem;
    line-height: 1.55;
}

.builder-badge {
    display: inline-flex;
    padding: 0.55rem 0.8rem;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(167, 139, 250, 0.22), rgba(103, 232, 249, 0.14));
    border: 1px solid rgba(255, 255, 255, 0.16);
    color: #eef5ff;
    font-weight: 700;
    font-size: 0.86rem;
}

.helper-text {
    color: var(--muted);
    font-size: 0.92rem;
    margin-top: -0.3rem;
}

.char-counter {
    text-align: right;
    color: #a7f3d0;
    font-size: 0.82rem;
    font-weight: 700;
    margin-top: -0.55rem;
}

.upload-shell {
    border: 1px dashed rgba(103, 232, 249, 0.38);
    border-radius: 20px;
    padding: 1rem;
    background: rgba(103, 232, 249, 0.055);
}

.upload-title {
    font-weight: 800;
    margin-bottom: 0.28rem;
}

.upload-meta {
    color: var(--muted);
    font-size: 0.9rem;
}

.upload-success {
    margin-top: 0.85rem;
    border: 1px solid rgba(52, 211, 153, 0.32);
    background: rgba(52, 211, 153, 0.1);
    border-radius: 16px;
    padding: 0.78rem 0.95rem;
    color: #d1fae5;
    font-weight: 700;
}

.alert-card {
    border-radius: 18px;
    padding: 1rem 1.1rem;
    border: 1px solid rgba(255, 255, 255, 0.15);
    box-shadow: 0 18px 55px rgba(0, 0, 0, 0.26);
    animation: fadeUp 480ms ease both;
    font-weight: 700;
}

.alert-error {
    background: linear-gradient(135deg, rgba(244, 63, 94, 0.2), rgba(127, 29, 29, 0.18));
    border-color: rgba(251, 113, 133, 0.38);
    color: #ffe4e6;
}

.alert-warning {
    background: linear-gradient(135deg, rgba(251, 191, 36, 0.18), rgba(120, 53, 15, 0.16));
    border-color: rgba(251, 191, 36, 0.34);
    color: #fef3c7;
}

.preview-card {
    border: 1px solid var(--stroke);
    border-radius: 22px;
    background: rgba(255, 255, 255, 0.075);
    padding: 1.1rem;
    margin-top: 1rem;
    animation: fadeUp 520ms ease both;
}

.result-card {
    margin-top: 1.2rem;
    border-radius: 26px;
    padding: 1.35rem;
    border: 1px solid rgba(255, 255, 255, 0.16);
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.14), rgba(255, 255, 255, 0.06));
    backdrop-filter: blur(22px);
    animation: fadeUp 520ms ease both;
}

.result-card.sarcastic {
    box-shadow: 0 0 0 1px rgba(251, 113, 133, 0.22), 0 26px 80px rgba(251, 113, 133, 0.2);
}

.result-card.not-sarcastic {
    box-shadow: 0 0 0 1px rgba(52, 211, 153, 0.22), 0 26px 80px rgba(52, 211, 153, 0.16);
}

.result-card.uncertain {
    box-shadow: 0 0 0 1px rgba(251, 191, 36, 0.22), 0 26px 80px rgba(251, 191, 36, 0.14);
}

.result-eyebrow {
    color: var(--muted);
    font-size: 0.86rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.result-label {
    font-size: clamp(2rem, 5vw, 3.4rem);
    font-weight: 800;
    line-height: 1.05;
    margin: 0.4rem 0 0.75rem;
}

.result-label.sarcastic {
    color: #fb7185;
    text-shadow: 0 0 28px rgba(251, 113, 133, 0.48);
}

.result-label.not-sarcastic {
    color: #34d399;
    text-shadow: 0 0 28px rgba(52, 211, 153, 0.34);
}

.result-label.uncertain {
    color: #fbbf24;
    text-shadow: 0 0 28px rgba(251, 191, 36, 0.34);
}

.confidence-track {
    height: 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.12);
    overflow: hidden;
    margin-top: 0.55rem;
}

.confidence-fill {
    height: 100%;
    border-radius: inherit;
    background: linear-gradient(90deg, #a78bfa, #67e8f9);
    animation: fillBar 900ms ease both;
}

.model-card {
    margin-top: 0.95rem;
    border: 1px solid rgba(103, 232, 249, 0.18);
    border-radius: 18px;
    padding: 0.95rem 1rem;
    background: rgba(103, 232, 249, 0.07);
    color: var(--muted);
    line-height: 1.6;
}

.footer {
    text-align: center;
    color: rgba(235, 242, 255, 0.52);
    font-size: 0.86rem;
    margin: 2.4rem 0 0.8rem;
}

div.stButton > button {
    border: 0;
    border-radius: 999px;
    min-height: 3.25rem;
    font-weight: 800;
    color: white;
    background: linear-gradient(90deg, #7c3aed 0%, #db2777 55%, #06b6d4 100%);
    box-shadow: 0 16px 40px rgba(124, 58, 237, 0.32);
    transition: transform 180ms ease, box-shadow 180ms ease, filter 180ms ease;
}

div.stButton > button:hover {
    transform: translateY(-2px) scale(1.01);
    filter: brightness(1.08);
    box-shadow: 0 22px 60px rgba(103, 232, 249, 0.28);
}

div[role="radiogroup"] {
    gap: 0.55rem;
}

div[role="radiogroup"] label {
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.07);
    padding: 0.56rem 0.86rem;
}

textarea, input {
    border-radius: 18px !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    background: rgba(2, 6, 23, 0.34) !important;
    color: #f8fbff !important;
}

[data-testid="stFileUploader"] {
    border-radius: 18px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 18px;
    background: rgba(255, 255, 255, 0.07);
    padding: 0.85rem;
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fillBar {
    from { width: 0; }
}

@media (max-width: 680px) {
    .glass-card, .result-card {
        padding: 1rem;
        border-radius: 20px;
    }

    .hero {
        margin-top: 0.3rem;
    }
}
</style>
"""


@st.cache_resource
def get_model_artifacts():
    """Cache model artifacts so Streamlit reruns do not reload pickle files."""
    return load_model_artifacts()


def configure_page() -> None:
    st.set_page_config(
        page_title="AI Sarcasm Detector",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_sidebar() -> None:
    st.sidebar.markdown(
        """
        <div class="sidebar-card">
            <h4>📘 About</h4>
            <p>AI-powered tone analysis for detecting sarcasm, irony, and conversational intent.</p>
        </div>
        <div class="sidebar-card">
            <h4>⚙️ Features</h4>
            <p>Transformer inference, fallback scoring, confidence visualization, and document analysis.</p>
        </div>
        <div class="sidebar-card">
            <h4>📄 Supported Formats</h4>
            <p>Direct text, PDF, TXT, and DOCX uploads.</p>
        </div>
        <div class="builder-badge">Built by Mohammed Ghanim Siddiqui</div>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <section class="hero">
            <div class="hero-kicker">Premium NLP Tone Intelligence</div>
            <h1 class="hero-title">🧠 AI Sarcasm Detector</h1>
            <p class="hero-tagline">Understand tone beyond words</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def get_input_text(input_mode: str, uploaded_file, typed_text: str) -> tuple[str, str]:
    """Return text and source label from either upload or direct input."""
    if input_mode == "Upload file":
        if uploaded_file is None:
            return "", "uploaded file"

        extracted_text = extract_text_from_upload(uploaded_file)
        return extracted_text, "uploaded file"

    return typed_text.strip(), "input text"


def validate_text(text: str) -> str | None:
    if not text:
        return "Please provide text before running detection."

    if len(text.strip()) < MIN_TEXT_LENGTH:
        return f"Please enter at least {MIN_TEXT_LENGTH} characters."

    if len(text) > MAX_TEXT_LENGTH:
        return (
            f"Input is too long. Please keep it under {MAX_TEXT_LENGTH:,} "
            "characters or analyze a smaller section."
        )

    return None


def render_alert(message: str, alert_type: str = "warning") -> None:
    icon = "❌" if alert_type == "error" else "⚠️"
    css_class = "alert-error" if alert_type == "error" else "alert-warning"
    st.markdown(
        f"""
        <div class="alert-card {css_class}">
            {icon} {html.escape(message)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_text_preview(text: str) -> None:
    preview = text[:PREVIEW_LENGTH]
    if len(text) > PREVIEW_LENGTH:
        preview = f"{preview}\n\n..."

    st.markdown('<div class="preview-card">', unsafe_allow_html=True)
    with st.expander("Preview Extracted Text", expanded=False):
        st.text_area(
            "Extracted text",
            value=preview,
            height=240,
            disabled=True,
            label_visibility="collapsed",
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_result(result, source: str) -> None:
    label = result.label
    if label == "Sarcastic":
        result_class = "sarcastic"
        status = "Sarcastic tone detected"
    elif label == "Not Sarcastic":
        result_class = "not-sarcastic"
        status = "No sarcastic tone detected"
    else:
        result_class = "uncertain"
        status = "Uncertain result"

    probability_percent = 0
    if result.sarcasm_probability is not None:
        probability_percent = max(0, min(100, result.sarcasm_probability * 100))

    st.markdown(
        f"""
        <div class="result-card {result_class}">
            <div class="result-eyebrow">🧠 AI Result from {html.escape(source)}</div>
            <div class="result-label {result_class}">{html.escape(label)}</div>
            <div class="section-subtitle">{html.escape(status)}</div>
            <div class="confidence-track">
                <div class="confidence-fill" style="width: {probability_percent:.1f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.metric(
        label="Prediction",
        value=label,
        help=f"Prediction generated from {source}.",
    )


def render_model_details(result) -> None:
    if result.sarcasm_probability is None:
        return

    probability_percent = max(0, min(100, result.sarcasm_probability * 100))
    st.markdown(
        f"""
        <div class="model-card">
            <strong>Sarcasm probability</strong>: {probability_percent:.1f}%<br>
            <strong>Model</strong>: {html.escape(result.model_name)}<br>
            <div class="confidence-track">
                <div class="confidence-fill" style="width: {probability_percent:.1f}%;"></div>
            </div>
            <span>Borderline scores are handled carefully instead of forcing a weak label.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        '<div class="footer">AI Sarcasm Detection • Built with NLP Intelligence</div>',
        unsafe_allow_html=True,
    )


def render_loading_sequence():
    messages = [
        "🧠 Analyzing linguistic patterns...",
        "⚡ Detecting tone and intent...",
        "📊 Evaluating sarcasm probability...",
    ]
    placeholder = st.empty()
    for message in messages:
        placeholder.markdown(
            f'<div class="model-card"><strong>{message}</strong></div>',
            unsafe_allow_html=True,
        )
        time.sleep(0.35)
    return placeholder


def main() -> None:
    configure_page()
    render_sidebar()
    render_header()

    model_artifacts = get_model_artifacts()

    st.markdown(
        """
        <div class="glass-card">
            <div class="section-title">Provide Text for Analysis</div>
            <p class="section-subtitle">Enter conversational text or upload a document to analyze tone with AI.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container():
        input_mode = st.radio(
            "Choose input method",
            ["Type text", "Upload file"],
            horizontal=True,
        )

        uploaded_file = None
        typed_text = ""

        if input_mode == "Type text":
            if "sample_text" not in st.session_state:
                st.session_state.sample_text = ""

            sample_col, helper_col = st.columns([1, 2])
            with sample_col:
                if st.button("✨ Try Sample Text", use_container_width=True):
                    st.session_state.sample_text = (
                        "Oh great, another meeting that could have been an email."
                    )
            with helper_col:
                st.markdown(
                    '<p class="helper-text">Enter natural conversational text for best results.</p>',
                    unsafe_allow_html=True,
                )

            typed_text = st.text_area(
                "Text to analyze",
                value=st.session_state.sample_text,
                placeholder="Example: Oh great, another meeting that could have been an email.",
                height=210,
            )
            st.markdown(
                f'<div class="char-counter">{len(typed_text):,} / {MAX_TEXT_LENGTH:,} characters</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="upload-shell">
                    <div class="upload-title">📄 Upload Document</div>
                    <div class="upload-meta">Drag and drop a PDF, TXT, or DOCX file for tone analysis.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            uploaded_file = st.file_uploader(
                "Upload a PDF, TXT, or DOCX file",
                type=SUPPORTED_FILE_TYPES,
                help="Scanned PDFs may not contain extractable text.",
                label_visibility="collapsed",
            )
            if uploaded_file is not None:
                st.markdown(
                    f"""
                    <div class="upload-success">
                        Uploaded: {html.escape(uploaded_file.name)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    detect_clicked = st.button(
        "✨ Analyze Tone",
        type="primary",
        use_container_width=True,
    )
    if not detect_clicked:
        render_footer()
        return

    try:
        input_text, input_source = get_input_text(input_mode, uploaded_file, typed_text)
    except TextExtractionError as exc:
        render_alert(str(exc), "error")
        render_footer()
        return

    validation_error = validate_text(input_text)
    if validation_error:
        render_alert(validation_error, "warning")
        render_footer()
        return

    render_text_preview(input_text)

    loading_placeholder = render_loading_sequence()
    result = predict_sarcasm(input_text, model_artifacts)
    loading_placeholder.empty()

    render_result(result, input_source)
    render_model_details(result)
    render_footer()


if __name__ == "__main__":
    main()
