# YouTube RAG Chatbot

A Retrieval-Augmented Generation (RAG) app that answers questions about a YouTube video using only its transcript — with multilingual support.

## How it works

1. **Ingestion** – fetches the video transcript via `youtube-transcript-api` (auto-detects whichever language track is available)
2. **Splitting** – chunks the transcript with `RecursiveCharacterTextSplitter`
3. **Embedding** – embeds chunks with HuggingFace `intfloat/multilingual-e5-large` (local, supports 100+ languages)
4. **Retrieval** – stores embeddings in a FAISS vector store, retrieves top-k relevant chunks per query
5. **Generation** – passes retrieved context + question to Groq's `llama-3.3-70b-versatile` via an LCEL chain, with instructions to respond in the same language as the question

## Stack

- LangChain (LCEL chains, FAISS, HuggingFace embeddings, Groq LLM)
- Streamlit (UI)
- Groq API (LLM inference)

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env  # add your GROQ_API_KEY
streamlit run app.py
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

## Usage

1. Paste a YouTube URL (any language with available captions/subtitles)
2. Wait for indexing to complete
3. Ask questions in any language — answers are grounded strictly in the transcript and returned in the question's language

## Multilingual support

- Transcript language is auto-detected — the app picks whichever transcript track YouTube has available for the video (manual or auto-generated), not just English.
- `multilingual-e5-large` embeddings provide reasonable semantic search quality across 100+ languages, so retrieval works even when the question and transcript are in different languages.
- The prompt explicitly instructs the LLM to answer in the same language the question was asked in.

## Performance / latency

- **First load**: `multilingual-e5-large` is a ~2.2GB model. First run downloads and loads it, which can take 1–3+ minutes depending on connection and hardware. Subsequent runs load from local cache, faster but still noticeably slower than smaller embedding models.
- **Per-video indexing**: embedding all transcript chunks on CPU takes roughly 30 seconds to a couple of minutes depending on video length. This is cached per video (`st.cache_resource`), so it only happens once per video per session.
- **Per-question**: once indexed, retrieval is near-instant and the Groq LLM call typically returns in 1–3 seconds.

This is an accepted tradeoff for multilingual quality. See "Production considerations" below for how this would be addressed at scale.

## Production considerations

This app is structured for clarity and learning, not production traffic. If scaling this up:

- **Persistent vector storage**: currently FAISS is rebuilt in memory per session. A real deployment would persist embeddings (disk-backed FAISS, or a hosted vector DB like Pinecone/Qdrant) keyed by video ID, so popular videos are indexed once and reused across all users.
- **Faster/hosted embeddings**: CPU-based local embedding doesn't scale well under concurrent load. Options include GPU inference, a smaller multilingual model (`multilingual-e5-small`/`base`), or a hosted embedding API.
- **Async indexing**: new videos could be indexed as a background job rather than blocking the request, with a "processing" state shown to the user.
- **Backend separation**: Streamlit is great for prototypes but isn't built for high-concurrency production use. A FastAPI backend with a separate frontend would handle multiple users better.

## Limitations

- Depends on the video having *any* captions (manual or auto-generated) — videos with captions fully disabled aren't supported
- No conversation memory — each question is independent
- Multilingual embedding quality, while broad, is not as strong as English-only models for English-heavy content

## Possible extensions

- Conversational memory (multi-turn chat)
- Source/timestamp citations in answers
- Let user pick transcript language if multiple are available
- Persistent vector store across sessions
