import re
import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_retries=8)

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

st.title("YouTube Video Notes + Q&A")
url = st.text_input("Video link")

if st.button("Make notes"):
    match = re.search(r"(?:v=|youtu\.be/|shorts/|live/)([\w-]{11})", url)
    if not match:
        st.error("That doesn't look like a video link.")
        st.stop()

    with st.spinner("Writing notes..."):
        try:
            transcript = YouTubeTranscriptApi().fetch(
                match.group(1), languages=["en", "hi", "ur"])
        except Exception as e:
            st.error(f"Couldn't get the transcript: {type(e).__name__}")
            st.stop()

        text = " ".join(s.text for s in transcript)
        notes = ""
        for i in range(0, len(text), 12000):
            notes += llm.invoke(
                "Write study notes in English for every topic in this transcript. "
                "For each topic give a heading, a 2-3 line explanation and one "
                "example.\n\n" + text[i:i + 12000]).content + "\n\n"

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        store = InMemoryVectorStore(get_embeddings())
        store.add_texts(splitter.split_text(text) + splitter.split_text(notes))
        st.session_state.update(notes=notes, store=store, chat=[])

if "notes" in st.session_state:
    st.markdown(st.session_state.notes)
    st.download_button("Download notes", st.session_state.notes, "notes.md")

    for role, message in st.session_state.chat:
        st.chat_message(role).write(message)

    if question := st.chat_input("Ask about the video"):
        st.chat_message("user").write(question)
        docs = st.session_state.store.similarity_search(question, k=5)
        context = "\n\n".join(d.page_content for d in docs)
        answer = llm.invoke(
            f"Answer using this context. If it isn't there, say so.\n\n{context}\n\n"
            f"Recent chat: {st.session_state.chat[-4:]}\n\nQuestion: {question}"
        ).content
        st.chat_message("assistant").write(answer)
        st.session_state.chat += [("user", question), ("assistant", answer)]