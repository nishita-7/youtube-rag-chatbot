import os
import streamlit as st
from dotenv import load_dotenv

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎥")
st.title("🎥 YouTube Video Q&A (RAG)")
st.caption("Ask questions about a YouTube video's transcript using LangChain + FAISS + Groq")


# Helper Functions

# Handles 3 types of input - Full link, short link or ID typed directly
def extract_video_id(url_or_id: str) -> str:
    """Extract video ID from a full URL or return as-is if already an ID."""
    url_or_id = url_or_id.strip()
    if "youtube.com/watch" in url_or_id:
        return url_or_id.split("v=")[-1].split("&")[0]
    if "youtu.be/" in url_or_id:
        return url_or_id.split("youtu.be/")[-1].split("?")[0]
    return url_or_id


@st.cache_resource(show_spinner=False) # Makes the streamlit run this function once per unique video id & reuse the results on subsequent calls (e.g. when the user asks a second question about the same video): avoids re-fetching / re-embedding every time.
def build_chain(video_id: str):
    """Builds the full RAG chain for a given video. Cached per video_id."""
    try:
        ytt_api = YouTubeTranscriptApi()
        transcript_list_obj = ytt_api.list(video_id)

        # Try to find a transcript in any available language
        # (manually created first, then auto-generated, in whatever order the API lists them)
        available = list(transcript_list_obj)
        if not available:
            return None, "No transcripts available for this video."

        transcript_obj = available[0]
        fetched = transcript_obj.fetch()
    except TranscriptsDisabled:
        return None, "Transcripts are disabled for this video."
    except NoTranscriptFound:
        return None, "No transcript found for this video."
    except Exception as e:
        return None, f"Could not fetch transcript: {e}"

    transcript = " ".join(snippet.text for snippet in fetched)

    # Chunking using Recursive Character Splitting - Returns a list of Document objects
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    # Create embeddings for all the chunks
    embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-large")
    
    # Store the embeddings in vector store
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Search strategy 
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)

    # Define prompt template 
    prompt = PromptTemplate(
        template="""
          You are a helpful assistant.
          Answer ONLY from the provided transcript context.
          If the context is insufficient, just say you don't know.
          Respond in the same language as the question.

          {context}
          Question: {question}
        """,
        input_variables=["context", "question"],
    )

    # Concatenates the page content of the Document objects returned into a single string
    def format_docs(retrieved_docs):
        return "\n\n".join(doc.page_content for doc in retrieved_docs)

    # Parallel Chain
    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })

    parser = StrOutputParser()
    chain = parallel_chain | prompt | llm | parser

    return chain, None


# ---------- UI ----------

if "GROQ_API_KEY" not in os.environ:
    st.warning("GROQ_API_KEY not found. Set it in a .env file or environment variable.")

video_input = st.text_input("YouTube video URL or ID", placeholder="e.g. https://www.youtube.com/watch?v=Gfr50f6ZBvo")

if video_input:
    video_id = extract_video_id(video_input)

    with st.spinner("Fetching transcript and building index..."):
        chain, error = build_chain(video_id)

    if error:
        st.error(error)
    else:
        st.success("Video indexed. Ask away!")

        question = st.text_input("Your question")

        if question:
            with st.spinner("Thinking..."):
                try:
                    answer = chain.invoke(question)
                    st.markdown("### Answer")
                    st.write(answer)
                except Exception as e:
                    st.error(f"Something went wrong: {e}")