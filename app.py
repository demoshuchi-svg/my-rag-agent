import os
from io import BytesIO
from typing import Any

from dotenv import load_dotenv
import streamlit as st
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import numpy as np
import faiss
from PyPDF2 import PdfReader

load_dotenv()


def get_api_key() -> str:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "The GOOGLE_API_KEY environment variable is required to use Gemini."
        )
    return api_key


@st.cache_resource
def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    api_key = get_api_key()
    return GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview",
        google_api_key=api_key,
    )


@st.cache_resource
def get_chat_model() -> ChatGoogleGenerativeAI:
    api_key = get_api_key()
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        google_api_key=api_key,
    )


def load_documents(files: list[Any]) -> list[Document]:
    docs: list[Document] = []
    for uploaded_file in files:
        file_name = uploaded_file.name
        raw_bytes = uploaded_file.read()

        if file_name.lower().endswith(".pdf"):
            pdf = PdfReader(BytesIO(raw_bytes))
            for page_number, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""
                docs.append(
                    Document(
                        page_content=page_text,
                        metadata={"source": file_name, "page": page_number},
                    )
                )
        else:
            text = raw_bytes.decode("utf-8", errors="ignore") if isinstance(raw_bytes, bytes) else str(raw_bytes)
            docs.append(
                Document(page_content=text, metadata={"source": file_name})
            )

    return docs


def split_documents(documents: list[Document]) -> list[Document]:
    """Simple fallback chunking: fixed-size character windows with overlap.

    This avoids relying on `langchain.text_splitter` which may not be
    available in the installed langchain distribution.
    """
    chunk_size = 900
    chunk_overlap = 150
    step = max(1, chunk_size - chunk_overlap)
    new_docs: list[Document] = []
    for doc in documents:
        text = doc.page_content or ""
        if not text:
            continue
        start = 0
        chunk_id = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + chunk_size, text_len)
            chunk_text = text[start:end]
            metadata = dict(doc.metadata or {})
            metadata.update({"chunk": chunk_id})
            new_docs.append(Document(page_content=chunk_text, metadata=metadata))
            if end == text_len:
                break
            start += step
            chunk_id += 1
    return new_docs


def create_vectorstore(documents: list[Document]):
    # Build a simple FAISS index backed by the Google embeddings.
    embeddings = get_embedding_model()
    texts = [d.page_content or "" for d in documents]
    embs = embeddings.embed_documents(texts)
    if not embs:
        raise ValueError("No embeddings produced for documents")
    dim = len(embs[0])
    index = faiss.IndexFlatL2(dim)
    xb = np.array(embs, dtype=np.float32)
    index.add(xb)

    class SimpleRetriever:
        def __init__(self, idx, docs, embedder):
            self.idx = idx
            self.docs = docs
            self.embedder = embedder

        def as_retriever(self, search_kwargs=None):
            k = (search_kwargs or {}).get("k", 4)

            class _R:
                def __init__(self, idx, docs, embedder, k):
                    self.idx = idx
                    self.docs = docs
                    self.embedder = embedder
                    self.k = k

                def get_relevant_documents(self, query: str):
                    q = self.embedder.embed_query(query)
                    qv = np.array([q], dtype=np.float32)
                    D, I = self.idx.search(qv, self.k)
                    res = []
                    for ii in I[0]:
                        if 0 <= ii < len(self.docs):
                            res.append(self.docs[ii])
                    return res

            return _R(self.idx, documents, self.embedder, k)

    return SimpleRetriever(index, documents, embeddings)


def run_rag(query: str, vectorstore) -> tuple[str, list[Document]]:
    # Retrieve top documents and generate an answer using ChatGoogleGenerativeAI.
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    source_docs = retriever.get_relevant_documents(query)
    
    # Build context from retrieved documents
    context = "\n\n".join([d.page_content for d in source_docs])
    
    # Create prompt with context and query
    prompt = f"""Based on the following context from the uploaded documents, please answer the user's question.

Context:
{context}

Question: {query}

Please provide a clear and concise answer based on the context provided."""
    
    # Generate answer using ChatGoogleGenerativeAI
    chat_model = get_chat_model()
    message = HumanMessage(content=prompt)
    response = chat_model.invoke([message])
    
    # Extract text properly from response
    if isinstance(response.content, str):
        answer = response.content
    elif isinstance(response.content, list):
        # If content is a list of content blocks, extract the text
        text_parts = []
        for block in response.content:
            if isinstance(block, dict):
                text_parts.append(block.get('text', ''))
            else:
                text_parts.append(str(block))
        answer = "\n".join(text_parts)
    else:
        answer = str(response.content)
    
    return answer, source_docs


def main() -> None:
    st.set_page_config(page_title="PDF/Text RAG Chat", layout="wide")

    st.title("PDF/Text RAG Chat with Gemini")
    st.markdown(
        "Upload PDF or text files, then ask questions about their contents in a chat interface."
    )

    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    uploaded_files = st.file_uploader(
        "Upload PDF or text files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        with st.spinner("Loading documents and building vector store..."):
            docs = load_documents(uploaded_files)
            split_docs = split_documents(docs)
            st.session_state.vectorstore = create_vectorstore(split_docs)
            st.success("Vector store built from uploaded documents.")

    query = st.text_input("Ask a question about the uploaded files:")
    if st.button("Submit") and query:
        if st.session_state.vectorstore is None:
            st.error("Upload documents first before asking a question.")
        else:
            with st.spinner("Generating answer..."):
                answer, source_docs = run_rag(query, st.session_state.vectorstore)
                st.session_state.chat_history.append((query, answer, source_docs))

    if st.session_state.chat_history:
        for i, (question, answer, source_docs) in enumerate(
            st.session_state.chat_history
        ):
            st.markdown(f"**User:** {question}")
            st.markdown(f"**Assistant:** {answer}")
            if source_docs:
                with st.expander("Source documents and chunks", expanded=False):
                    for j, src in enumerate(source_docs):
                        metadata = src.metadata or {}
                        source_name = metadata.get("source", "unknown source")
                        page = metadata.get("page")
                        page_info = f" (page {page})" if page is not None else ""
                        st.markdown(f"- Source: {source_name}{page_info}")
                        st.text_area(
                            "Chunk text",
                            value=src.page_content,
                            height=180,
                            key=f"source_{i}_{j}_{source_name}_{page}",
                        )
            if i < len(st.session_state.chat_history) - 1:
                st.markdown("---")


if __name__ == "__main__":
    main()
