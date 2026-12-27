"""RAG document Q&A: Ollama embeddings, FAISS search, Groq or local Llama 3 answers."""

import io
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

GROQ_MODEL = "openai/gpt-oss-20b"
OLLAMA_MODEL = "llama3"
GROQ_LABEL = f"Groq: {GROQ_MODEL}"
OLLAMA_LABEL = f"Local: {OLLAMA_MODEL}"
EMBEDDING_MODEL = "nomic-embed-text"

HISTORY_TURNS = 5  # past question/answer pairs sent to the model

# Rewrites "tell me more about that" into a question that can be searched on its own.
REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the chat history, rewrite the latest user question so it makes "
            "sense without the history. Do not answer it. Return only the question.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only the context below. "
            "If the answer is not in the context, say you don't know.\n\n"
            "<context>\n{context}\n</context>",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


def show_sources(docs: list[Document]) -> None:
    with st.expander("Sources"):
        for doc in docs:
            st.caption(f"{doc.metadata['source']}, page {doc.metadata['page']}")
            st.text(doc.page_content)


@st.cache_resource(show_spinner="Reading and indexing your documents...")
def build_vector_store(files: tuple[tuple[str, bytes], ...]) -> FAISS | None:
    """Turn (name, bytes) PDF pairs into a searchable index. Cached per upload set."""
    pages = [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": name, "page": number},
        )
        for name, data in files
        for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, start=1)
    ]
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)
    if not chunks:
        return None
    return FAISS.from_documents(chunks, OllamaEmbeddings(model=EMBEDDING_MODEL))


st.title("Document Q&A")

model_choice = st.sidebar.radio("Answer model", [GROQ_LABEL, OLLAMA_LABEL])

if model_choice == GROQ_LABEL and not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing. Add it to your .env file.")
    st.stop()

uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
if not uploads:
    st.info("Upload at least one PDF to start.")
    st.stop()

files = tuple((f.name, f.getvalue()) for f in uploads)
store = build_vector_store(files)
if store is None:
    st.warning("No text found. Scanned PDFs need OCR first.")
    st.stop()

# Start a new conversation when the set of documents changes.
if st.session_state.get("files") != files:
    st.session_state.files = files
    st.session_state.messages = []

if st.sidebar.button("Clear chat"):
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if "sources" in message:
            show_sources(message["sources"])

question = st.chat_input("Ask a question about your documents")
if question:
    st.chat_message("user").write(question)

    history = [
        (HumanMessage if m["role"] == "user" else AIMessage)(content=m["content"])
        for m in st.session_state.messages[-2 * HISTORY_TURNS :]
    ]
    if model_choice == GROQ_LABEL:
        llm = ChatGroq(model=GROQ_MODEL)
    else:
        # A larger context window leaves room for the passages and chat history.
        llm = ChatOllama(model=OLLAMA_MODEL, num_ctx=8192)
    retriever = create_history_aware_retriever(
        llm, store.as_retriever(search_kwargs={"k": 4}), REWRITE_PROMPT
    )
    chain = create_retrieval_chain(
        retriever, create_stuff_documents_chain(llm, PROMPT)
    )
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = chain.invoke({"input": question, "chat_history": history})
        st.write(result["answer"])
        show_sources(result["context"])

    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": result["answer"], "sources": result["context"]},
    ]
