import streamlit as st
import streamlit.components.v1 as components

from config import CHUNK_SIZE, CHUNK_OVERLAP
from backend.youtube_loader import (
    extract_video_id,
    fetch_transcript
)

from backend.text_processor import create_chunks
from backend.vector_store import index_video
from backend.rag_chain import stream_question
from backend.video_analyzer import stream_analyze_video


st.set_page_config(
    page_title="YouTube AI Assistant",
    page_icon="🎓",
    layout="wide"
)


# ---------------- SESSION STATE ----------------

defaults = {
    "video_id": None,
    "video_url": "",
    "video_language": "",
    "indexed": False,
    "messages": [],
    "video_title": "YouTube Video"
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ---------------- HEADER ----------------

st.title("🎓 YouTube AI Assistant")

st.caption(
    "Understand, analyze and chat with any supported YouTube video."
)


# ---------------- URL INPUT ----------------

with st.form("video_form"):

    url = st.text_input(
        "YouTube Video URL",
        placeholder="Paste your YouTube video URL..."
    )

    submit = st.form_submit_button(
        "Load Video & Process Transcript",
        use_container_width=True
    )


if submit:

    try:

        video_id = extract_video_id(url)

        with st.spinner("Extracting video transcript..."):

            transcript_data = fetch_transcript(video_id)
            segments = transcript_data["transcript"]

        with st.spinner("Creating transcript chunks..."):

            chunks = create_chunks(
                transcript_segments=segments,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP
            )

        with st.spinner("Generating embeddings and indexing..."):

            index_video(
                video_id,
                chunks
            )

        st.session_state.video_id = video_id
        st.session_state.video_url = url
        st.session_state.video_language = transcript_data.get("language", "unknown")
        st.session_state.indexed = True
        st.session_state.messages = []

        for analysis_key in ("summary", "important_questions", "mcqs"):
            st.session_state.pop(analysis_key, None)

        st.success(
            f"Video indexed successfully! "
            f"{len(chunks)} chunks created."
        )

    except Exception as error:

        st.error(f"Unable to process video: {error}")


st.divider()


# ---------------- MAIN LAYOUT ----------------

video_col, chat_col = st.columns(
    [1, 1],
    gap="large"
)


# ---------------- LEFT PANEL ----------------

with video_col:

    st.subheader("📺 Video Player")

    if st.session_state.video_id:

        video_id = st.session_state.video_id

        components.html(
            f"""
            <iframe
                width="100%"
                height="380"
                src="https://www.youtube.com/embed/{video_id}"
                title="YouTube Player"
                frameborder="0"
                allow="accelerometer; autoplay; clipboard-write;
                encrypted-media; gyroscope; picture-in-picture"
                allowfullscreen>
            </iframe>
            """,
            height=390
        )

        st.markdown("### Video Information")

        st.write(
            f"Video ID: `{video_id}` · "
            f"Language: `{st.session_state.video_language or 'unknown'}`"
        )

        st.link_button(
            "Open on YouTube",
            f"https://www.youtube.com/watch?v={video_id}"
        )

        st.divider()

        st.subheader("📚 Video Analysis")

        if st.button(
            "Generate Video Summary",
            use_container_width=True
        ):

            try:
                st.session_state.summary = st.write_stream(
                    stream_analyze_video(video_id, "summary")
                )
            except Exception as error:
                st.error(f"Analysis error: {error}")

        elif "summary" in st.session_state:

            st.markdown(st.session_state.summary)

        if st.button(
            "Generate Important Questions",
            use_container_width=True
        ):

            try:
                st.session_state.important_questions = st.write_stream(
                    stream_analyze_video(video_id, "questions")
                )
            except Exception as error:
                st.error(f"Analysis error: {error}")

        elif "important_questions" in st.session_state:

            st.markdown(
                st.session_state.important_questions
            )

        if st.button(
            "Generate MCQs",
            use_container_width=True
        ):

            try:
                st.session_state.mcqs = st.write_stream(
                    stream_analyze_video(video_id, "mcq", count=5)
                )
            except Exception as error:
                st.error(f"Analysis error: {error}")

        elif "mcqs" in st.session_state:

            st.markdown(st.session_state.mcqs)

    else:

        st.info(
            "Paste a YouTube URL to display the video."
        )


# ---------------- RIGHT PANEL ----------------

with chat_col:

    st.subheader("🤖 Chat with Video")

    if st.session_state.indexed:

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

        question = st.chat_input(
            "Ask anything about this video..."
        )

        if question:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                try:

                    answer = st.write_stream(
                        stream_question(
                            st.session_state.video_id,
                            question
                        )
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:

                    st.error(
                        f"Chatbot error: {error}"
                    )

    else:

        st.info(
            "Load and index a video to start chatting."
        )

        st.markdown(
            """
            **Try asking:**

            - What is the purpose of this video?
            - Explain the main topic.
            - What are the important concepts?
            - Give me examples from the video.
            - What did the instructor explain?
            """
        )


st.divider()

st.caption(
    "Powered by Ollama · Qwen 2.5 · Nomic Embeddings "
    "· LangChain · ChromaDB"
)
