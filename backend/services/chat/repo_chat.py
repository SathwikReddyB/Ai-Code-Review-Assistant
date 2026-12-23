import pickle

from services.indexing.embeddings import (
    create_query_embedding
)

from services.indexing.faiss_store import (
    load_index,
    search_index
)

from services.chat.openai_service import generate_answer
from services.indexing.chunker import embedding_text
from services.retrieval import BM25Index, rrf_fuse, rerank 

POOL = 50
TOP_K = 3
RERANK_POOL = 20

def overview_ids(chunks, max_chars=600):
    """Indexes of the first root-level README chunks (project overview)."""
    ids = [
        i for i, c in enumerate(chunks)
        if "/" not in c.metadata["path"]
        and c.metadata["path"].lower().startswith("readme")
    ]
    ids.sort(key=lambda i: chunks[i].metadata.get("start_index", 0))
    picked, size = [], 0
    for i in ids:
        if size >= max_chars:
            break
        picked.append(i)
        size += len(chunks[i].page_content)
    return picked

def retrieve_context(repo_id, question):

    index = load_index(
        f"vector_store/{repo_id}.index"
    )

    with open(
        f"vector_store/{repo_id}_chunks.pkl",
        "rb"
    ) as f:
        chunks = pickle.load(f)

    query_vector = create_query_embedding(question)

    dense_ids = [
        int(i) for i in search_index(index, query_vector, top_k=POOL)
        if 0 <= i < len(chunks)
    ]

    bm25 = BM25Index([embedding_text(c) for c in chunks])
    bm25_ids = bm25.search(question, POOL)

    candidates = rrf_fuse([dense_ids, bm25_ids], RERANK_POOL)
    results = rerank(
        question,
        [embedding_text(chunks[i]) for i in candidates],
        candidates,
        TOP_K,
    )
    overview = overview_ids(chunks)
    results = overview + [i for i in results if i not in overview]

    context_parts = []

    for idx in results:
        chunk = chunks[idx]
        path = chunk.metadata.get("path", "unknown")
        context_parts.append(f"File: {path}\n{chunk.page_content}")

    context = "\n\n".join(context_parts)

    # Keep context small enough for TinyLlama
    return context[:2500]


def ask_repository(repo_id, question):

    context = retrieve_context(
        repo_id,
        question
    )

    print("\n===== QUESTION =====")
    print(question)

    print("\n===== CONTEXT =====")
    print(context[:1000])

    print("\n===== CONTEXT LENGTH =====")
    print(len(context))

    prompt = f"""
You are an expert software engineer.

Use ONLY the repository context below to answer the question.

If the answer is not present in the repository context, respond exactly with:

I could not find that information in the repository.

Repository Context:
{context}

Question:
{question}

Answer:
"""

    answer = generate_answer(prompt)

    return answer.strip()