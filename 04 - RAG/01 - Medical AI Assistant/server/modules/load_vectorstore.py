import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
from tqdm.auto import tqdm

load_dotenv()

PINECONE_ENV = os.getenv("PINECONE_ENV", "us-east-1")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "medicalindex")
UPLOAD_DIR = Path("./uploaded_docs").resolve()
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per PDF
MAX_FILES = 10
UPSERT_BATCH_SIZE = 100

_index_cache = None


def _get_index():
    """Initialize Pinecone lazily so importing this module has no network/env side effects."""
    global _index_cache
    if _index_cache is not None:
        return _index_cache
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is required")
    pc = Pinecone(api_key=api_key)
    existing_indexes = [i["name"] for i in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing_indexes:
        spec = ServerlessSpec(cloud="aws", region=PINECONE_ENV)
        pc.create_index(
            name=PINECONE_INDEX_NAME, dimension=768, metric="dotproduct", spec=spec
        )
        while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
            time.sleep(1)
    _index_cache = pc.Index(PINECONE_INDEX_NAME)
    return _index_cache


def _safe_pdf_path(filename: str) -> Path:
    """Strip directories, enforce .pdf suffix, and confirm target stays inside UPLOAD_DIR."""
    base = Path(filename or "").name
    if not base or not base.lower().endswith(".pdf"):
        raise ValueError("Only .pdf uploads are allowed")
    target = (UPLOAD_DIR / f"{uuid.uuid4().hex}-{base}").resolve()
    if UPLOAD_DIR not in target.parents:
        raise ValueError("Invalid upload filename")
    return target


def load_vectorStore(uploaded_files):
    if len(uploaded_files) > MAX_FILES:
        raise ValueError(f"At most {MAX_FILES} PDF files may be uploaded at once")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    index = _get_index()
    embed_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    file_paths = []

    for file in uploaded_files:
        save_path = _safe_pdf_path(file.filename)
        total = 0
        try:
            with open(save_path, "wb") as f:
                while chunk := file.file.read(64 * 1024):
                    total += len(chunk)
                    if total > MAX_FILE_BYTES:
                        raise ValueError("PDF exceeds 10 MB upload limit")
                    f.write(chunk)
        except Exception:
            save_path.unlink(missing_ok=True)
            raise
        file_paths.append(str(save_path))

    for file_path in file_paths:
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(documents)

        texts = [chunk.page_content for chunk in chunks]
        # Store chunk text in metadata so /ask/ can retrieve it for RAG context.
        metadatas = [
            {**chunk.metadata, "text": chunk.page_content}
            for chunk in chunks
        ]
        ids = [f"{Path(file_path).stem}-{i}" for i in range(len(chunks))]

        embeddings = embed_model.embed_documents(texts)
        vectors = list(zip(ids, embeddings, metadatas))

        with tqdm(total=len(vectors), desc="Upserting to Pinecone") as progress:
            for start in range(0, len(vectors), UPSERT_BATCH_SIZE):
                batch = vectors[start : start + UPSERT_BATCH_SIZE]
                index.upsert(vectors=batch)
                progress.update(len(batch))
