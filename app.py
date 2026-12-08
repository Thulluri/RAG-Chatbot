import logging
import os

import streamlit as st

from config import INDEX_PATH
from groq import Groq
from rag import PAGE_CITATION, RAG

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Gale Study Chat | Ashok Thulluri",
    page_icon="📘",
    layout="centered",
    initial_sidebar_state="expanded",
)

THEME_CSS = """
<style>
    .stApp {
        background:
            radial-gradient(ellipse at 88% 90%, #E8DEFF 0%, transparent 46%),
            radial-gradient(ellipse at 10% 94%, #CBE5FF 0%, transparent 52%),
            #EFF7FF;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: #F7FAFF;
        border-right: 1px solid #DCE7FA;
    }

    .gale-hero {
        text-align: center;
        padding: clamp(2rem, 7vw, 4rem) 0.5rem 1.6rem;
    }

    .gale-hero .gale-icon {
        display: grid;
        place-items: center;
        width: 72px;
        height: 72px;
        margin: 0 auto 1.1rem;
        border: 1px solid #D3DFFE;
        border-radius: 24px;
        background: linear-gradient(145deg, #FFFFFF, #E2E7FF);
        box-shadow: 0 10px 24px rgba(60, 79, 160, 0.13);
        font-size: 2rem;
    }

    .gale-hero h1 {
        color: #182B55;
        font-size: clamp(2rem, 5vw, 3.2rem);
        letter-spacing: -0.045em;
        line-height: 1.12;
        margin: 0 0 0.6rem;
        padding: 0;
    }

    .gale-hero p {
        color: #384E72;
        margin: 0;
    }

    .gale-hero .gale-credit {
        margin-top: 0.65rem;
        color: #4546A5;
        font-size: 0.9rem;
        font-weight: 600;
    }

    [data-testid="stChatMessage"] {
        background: #F9FBFF;
        border: 1px solid #DEE8FA;
        border-radius: 18px;
        padding: 1rem;
        margin-bottom: 0.55rem;
    }
</style>
"""

st.markdown(THEME_CSS, unsafe_allow_html=True)

STARTERS = {
    "Asthma": "How does the encyclopedia define asthma?",
    "Sleep apnea": "How does the encyclopedia describe sleep apnea?",
    "Migraine": "What does the encyclopedia say about migraines?",
}


@st.cache_resource
def load_pipeline(index_modified_at: int) -> RAG:
    return RAG(INDEX_PATH)


def render_message(message: dict) -> None:
    role = message["role"]
    avatar = "📘" if role == "assistant" else None

    with st.chat_message(role, avatar=avatar):
        if role == "user":
            st.text(message["text"])
        elif message.get("error"):
            st.error(message["text"])
        else:
            answer = PAGE_CITATION.sub("", message["text"]).strip()
            st.markdown(answer)


messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.subheader("📘 Gale Study Chat")
    st.caption("Built by Ashok Thulluri")

    if st.button("＋ New chat", type="primary", use_container_width=True):
        messages.clear()

    st.divider()
    st.markdown("**Questions in this chat**")
    questions = [item["text"] for item in messages if item["role"] == "user"]

    if questions:
        for previous_question in reversed(questions[-6:]):
            preview = previous_question[:65]
            if len(previous_question) > 65:
                preview += "…"
            st.text(preview)
    else:
        st.caption("Your questions will appear here.")

    st.divider()
    st.caption("The Gale Encyclopedia of Medicine, Second Edition")
    st.caption("For educational reference.")

if not INDEX_PATH.is_file():
    st.warning("The PDF index is missing. Run `ingest.py` to build it.")
    st.stop()

if not os.getenv("GROQ_API_KEY", "").strip():
    st.error(
        "Add GROQ_API_KEY to .env next to app.py, "
        "or to Streamlit Community Cloud Secrets."
    )
    st.stop()

try:
    pipeline = load_pipeline(INDEX_PATH.stat().st_mtime_ns)
except Exception:
    logger.exception("Could not load the PDF index.")
    st.error("Could not load the PDF index. Check the terminal for details.")
    st.stop()

if pipeline.metadata.get("max_pages") is not None:
    st.warning("This index covers part of the book. Run `ingest.py` to index the full PDF.")

selected_question = None
welcome = st.empty()

if not messages:
    with welcome.container():
        st.markdown(
            """
            <section class="gale-hero" aria-labelledby="gale-heading">
                <div class="gale-icon" aria-hidden="true">📘</div>
                <h1 id="gale-heading">What would you like to look up?</h1>
                <p>Ask the Gale Medical Encyclopedia and see the pages behind each answer.</p>
                <p class="gale-credit">Built by Ashok Thulluri</p>
            </section>
            """,
            unsafe_allow_html=True,
        )

        columns = st.columns(len(STARTERS))
        for column, (label, prompt) in zip(columns, STARTERS.items()):
            if column.button(label, use_container_width=True):
                selected_question = prompt

for message in messages:
    render_message(message)
submission = st.chat_input(
    "Type a question or use the microphone…",
    max_chars=1000,
    accept_audio=True,
    audio_sample_rate=16000,
)

# A starter button can also supply the question.
question = selected_question or ""

if submission is not None:
    question = submission.text.strip()

    # Transcribe the recording when the user submits audio only.
    if not question and submission.audio is not None:
        try:
            with st.spinner("Turning your recording into text…"):
                client = Groq(timeout=30.0)
                transcript = client.audio.transcriptions.create(
                    model="whisper-large-v3-turbo",
                    file=("question.wav", submission.audio.getvalue(), "audio/wav"),
                    response_format="json",
                )
                question = transcript.text.strip()

            if not question:
                st.warning("No speech was detected. Try recording again.")
            elif len(question) > 1000:
                st.warning("Your question is too long. Try a shorter recording.")
                question = ""

        except Exception as exc:
            logger.warning("Voice transcription failed: %s", type(exc).__name__)
            st.error("Could not transcribe your recording. Try again or type your question.")

if question:
    welcome.empty()
    user_message = {"role": "user", "text": question}
    messages.append(user_message)
    render_message(user_message)

    try:
        greeting = question.lower().rstrip("!?.").strip()

        if greeting in {"hi", "hello", "hey"}:
            answer = "Hi! What would you like to look up in the Gale Medical Encyclopedia?"
        else:
            with st.spinner("Searching the encyclopedia…"):
                answer, _ = pipeline.answer(question)

        reply = {"role": "assistant", "text": answer}

    except Exception as exc:
        logger.error("Question failed with %s", type(exc).__name__)
        status = getattr(exc, "status_code", None)

        if status == 401:
            error = "Groq rejected the API key. Check GROQ_API_KEY and restart."
        elif status == 429:
            error = "The Groq usage limit was reached. Try again later."
        else:
            error = "Could not generate an answer. Check your connection and try again."

        reply = {"role": "assistant", "text": error, "error": True}

    messages.append(reply)
    st.rerun()