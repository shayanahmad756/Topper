import streamlit as st
from agent import agent, ask

st.title("Playlist Notes + Q&A")
url = st.text_input("Playlist link")

if st.button("Make notes") and url:
    with st.spinner("Reading videos and writing notes..."):
        st.session_state.result = agent.invoke({"url": url})
        st.session_state.chat = []

if "result" in st.session_state:
    result = st.session_state.result
    if result["skipped"]:
        st.warning("Skipped: " + ", ".join(result["skipped"]))
    with st.expander("Notes", expanded=True):
        st.markdown(result["notes"])
    st.download_button("Download notes", result["notes"], "notes.md")

    for m in st.session_state.chat:
        st.chat_message(m["role"]).write(m["content"])

    if question := st.chat_input("Ask a follow-up question"):
        st.chat_message("user").write(question)
        answer = ask(result["store"], question, st.session_state.chat)
        st.chat_message("assistant").write(answer)
        st.session_state.chat += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]