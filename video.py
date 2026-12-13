import re
import tempfile
import streamlit as st
import yt_dlp
from dotenv import load_dotenv
from groq import Groq
from markdown_pdf import MarkdownPdf, Section
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
st.set_page_config(page_title="Topper")
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_retries=8)

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_data(show_spinner=False)
def get_transcript(video_id):
    try:
        data = YouTubeTranscriptApi().fetch(video_id, languages=["en", "hi", "ur"])
        return " ".join(s.text for s in data)
    except Exception:
        pass  # captions failed, so use the audio

    with tempfile.TemporaryDirectory() as folder:
        opts = {"format": "worstaudio[ext=webm]/worstaudio[ext=m4a]",
                "outtmpl": f"{folder}/audio.%(ext)s", "quiet": True}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(
                f"https://www.youtube.com/watch?v={video_id}", download=True)
            path = ydl.prepare_filename(info)
        with open(path, "rb") as f:
            audio = f.read()
        if len(audio) > 25 * 1024 * 1024:
            raise ValueError("Audio is over 25 MB. Try a shorter video.")
        return Groq().audio.transcriptions.create(
            file=(path, audio), model="whisper-large-v3-turbo").text

def stream_notes(text):
    for i in range(0, len(text), 12000):
        yield from llm.stream(
            "Write study notes in English for every topic in this transcript. "
            "For each topic give a heading, a 2-3 line explanation and one "
            "example. Do not use emojis.\n\n" + text[i:i + 12000])
        yield "\n\n"

@st.cache_data(show_spinner=False)
def make_pdf(notes):
    pdf = MarkdownPdf(toc_level=0)
    pdf.add_section(Section(notes, toc=False))
    with tempfile.TemporaryDirectory() as folder:
        path = f"{folder}/notes.pdf"
        pdf.save(path)
        with open(path, "rb") as f:
            return f.read()

st.title("Topper")
st.caption("Turn any YouTube video into notes and ask questions about it.")
url = st.text_input("Video link")

if st.button("Make notes"):
    match = re.search(r"(?:v=|youtu\.be/|shorts/|live/)([\w-]{11})", url)
    if not match:
        st.error("That doesn't look like a video link.")
        st.stop()

    with st.spinner("Getting transcript..."):
        try:
            text = get_transcript(match.group(1))
        except Exception as e:
            st.error(f"Couldn't get the transcript: {e}")
            st.stop()

    live = st.empty()
    with live.container():
        notes = st.write_stream(stream_notes(text))

    with st.spinner("Preparing Q&A..."):
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        store = InMemoryVectorStore(get_embeddings())
        store.add_texts(splitter.split_text(text) + splitter.split_text(notes))
        st.session_state.update(notes=notes, store=store, chat=[])
    live.empty()  # the saved notes are shown below

if "notes" in st.session_state:
    st.markdown(st.session_state.notes)
    st.download_button(
        "Download PDF",
        make_pdf(st.session_state.notes),
        "topper_notes.pdf",
        "application/pdf",
    )

    for role, message in st.session_state.chat:
        st.chat_message(role).write(message)

    if question := st.chat_input("Ask about the video"):
        st.chat_message("user").write(question)
        docs = st.session_state.store.similarity_search(question, k=5)
        context = "\n\n".join(d.page_content for d in docs)
        with st.chat_message("assistant"):
            answer = st.write_stream(llm.stream(
                "Answer using this context. If it isn't there, say so. "
                f"Do not use emojis.\n\n{context}\n\n"
                f"Recent chat: {st.session_state.chat[-4:]}\n\nQuestion: {question}"))
        st.session_state.chat += [("user", question), ("assistant", answer)]