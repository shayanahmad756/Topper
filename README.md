# Topper

Topper turns a YouTube video into study notes and lets you ask questions about it.

Paste a video link, get structured notes you can download as a PDF, then ask follow-up questions about the video. If the video has no captions, Topper transcribes the audio with Whisper.

## Features

- Generates structured study notes from a YouTube video
- Answers questions about the video using retrieval-augmented generation (RAG)
- Downloads the notes as a PDF
- Falls back to Whisper transcription when a video has no captions

## How it works

1. Get the video transcript from YouTube captions. If none exist, download the audio and transcribe it with Whisper.
2. Split the transcript into chunks and embed them for retrieval.
3. Send the transcript to an LLM through the Groq API to write the notes.
4. For questions, retrieve the most relevant chunks and pass them to the LLM to answer.

## Tech stack

Python, Streamlit, LangChain, Groq API, Whisper, Hugging Face

## Setup

Requirements: Python 3.10 or newer and [ffmpeg](https://ffmpeg.org/download.html) (needed for audio transcription).

```bash
git clone https://github.com/shayanahmad756/Topper.git
cd Topper
pip install -r requirements.txt
```

Create a `.env` file in the project folder and add your Groq API key. You can get one from the [Groq console](https://console.groq.com/keys).

```
GROQ_API_KEY=your_key_here
```

## Run

```bash
streamlit run app.py
```

Open the local URL that Streamlit prints, paste a YouTube link, and click the button to generate notes.

## Limitations

- Very long videos take longer to process, especially when Whisper has to transcribe the audio.
- Note and answer quality depends on the transcript. Videos with poor audio or heavy background noise give weaker results.
- Answers are limited to what is said in the video.

## Author

Shayan Ahmad
[LinkedIn](https://linkedin.com/in/shayan-ahmad-se) | [GitHub](https://github.com/shayanahmad756)
