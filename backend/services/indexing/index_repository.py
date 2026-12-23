from services.indexing.file_loader import load_repository_files
from services.indexing.chunker import chunk_documents
from services.indexing.embeddings import create_embeddings
from services.indexing.faiss_store import create_faiss_index, save_index
from services.indexing.chunker import embedding_text

import pickle
import os

MAX_CHUNKS = int(os.getenv("MAX_INDEX_CHUNKS", "20000"))


def index_repository(repo_path, repo_id):

    os.makedirs("vector_store", exist_ok=True)

    docs = load_repository_files(repo_path)

    chunks = chunk_documents(docs)

    if not chunks:
        raise ValueError("No indexable files found in repository")

    chunks = chunks[:MAX_CHUNKS]

    with open(
        f"vector_store/{repo_id}_chunks.pkl",
        "wb"
    ) as f:
        pickle.dump(chunks, f)

    texts = [embedding_text(chunk) for chunk in chunks]

    vectors = create_embeddings(texts)

    index = create_faiss_index(vectors)

    save_index(
        index,
        f"vector_store/{repo_id}.index"
    )

    return len(texts)