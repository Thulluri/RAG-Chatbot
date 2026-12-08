import logging
import os

import streamlit as st

from config import INDEX_PATH
from groq import Groq
from rag import PAGE_CITATION, RAG

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Chat With Ashok | Ashok Thulluri",
    page_icon="📘",
    layout="centered",
    initial_sidebar_state="expanded",
)

THEME_CSS = """
<style>
    [data-testid="stSidebar"] {
        border-right: 1px solid #DCE5E2;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 800px;
        padding-top: 2.5rem;
    }

    .gale-hero {
        text-align: center;
        padding: clamp(2rem, 8vh, 5rem) 0.5rem 1.5rem;
    }

    .gale-hero .gale-icon {
        display: grid;
        place-items: center;
        width: 60px;
        height: 60px;
        margin: 0 auto 1rem;
        border-radius: 18px;
        background: #D9EEE7;
        font-size: 1.7rem;
    }

    .gale-hero h1 {
        font-size: clamp(1.9rem, 5vw, 2.75rem);
        line-height: 1.15;
        margin: 0 0 0.5rem;
        padding: 0;
    }

    .gale-hero p {
        color: #45615A;
        margin: 0.35rem 0;
    }

    .gale-hero .gale-credit {
        font-size: 0.875rem;
    }

    [data-testid="stChatMessage"] {
        background: transparent;
        border: 0;
        padding: 0.7rem 0;
    }
   
</style>
"""

st.markdown(THEME_CSS, unsafe_allow_html=True)




@st.cache_resource
def load_pipeline(index_modified_at: int) -> RAG:
    return RAG(INDEX_PATH)


def render_message(message: dict) -> None:
    role = message["role"]
    avatar = "📘" if role == "assistant" else None

    with st.chat_message(role, avatar=avatar):
        if role == "user":
            st.text(message["text"])
            if "image" in message:
                st.image(message["image"], width=280)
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
            <h1 id="gale-heading">Happy Tuesday</h1>
            <p>What's on your mind today?</p>
            </section>
            """,
            unsafe_allow_html=True,
        )

     

for message in messages:
    render_message(message)
submission = st.chat_input(
    "Type a question, attach a photo, or use the microphone…",
    max_chars=1000,
    accept_file=True,
    file_type=["jpg", "jpeg", "png"],
    accept_audio=True,
    audio_sample_rate=16000,
)

photo = submission.files[0] if submission is not None and submission.files else None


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
    if question or photo is not None:
        welcome.empty()
    user_message = {"role": "user", "text": question or "Uploaded a photo"}

    if photo is not None:
        user_message["image"] = photo.getvalue()

    messages.append(user_message)
    render_message(user_message)

    try:
        greeting = question.lower().rstrip("!?.").strip()

        if not question:
            answer = "Photo uploaded. Type or record a question to continue."
        elif greeting in {"hi", "hello", "hey"}:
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