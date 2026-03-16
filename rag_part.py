import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from config import OPENAI_API_KEY, OPENAI_EMBEDDINGS

def load_and_chunk_pdfs(pdf_paths: List[str], chunk_size=1200, chunk_overlap=150) -> List[Document]:
    docs: List[Document] = []
    for p in pdf_paths:
        loader = PyPDFLoader(p)
        pages = loader.load()  
        for d in pages:
            d.metadata["source"] = os.path.basename(d.metadata.get("source", os.path.basename(p)))
        docs.extend(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)

def build_vectorstore(chunks: List[Document]) -> FAISS:
    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDINGS", "text-embedding-3-small"),
        api_key=OPENAI_API_KEY
    )
    return FAISS.from_documents(chunks, embeddings)

def retrieve_docs(vs: FAISS, query: str, k: int = 4) -> List[Document]:
    try:
        return vs.max_marginal_relevance_search(query, k=k, fetch_k=max(10, k * 3))
    except Exception:
        return vs.similarity_search(query, k=k)

def format_sources(docs: List[Document], max_chars: int = 320) -> str:
    
    if not docs:
        return "_No sources retrieved._"

    lines = []
    for d in docs:
        meta = d.metadata or {}
        pdf = meta.get("source", "Unknown.pdf")
        page = meta.get("page", "?")
        page_show = int(page) + 1 if str(page).isdigit() else page

        snippet = " ".join((d.page_content or "").split())
        if len(snippet) > max_chars:
            snippet = snippet[:max_chars].rstrip() + "…"

        lines.append(f"- **{pdf}** — page **{page_show}**\n  - Snippet: “{snippet}”")
    return "\n".join(lines)