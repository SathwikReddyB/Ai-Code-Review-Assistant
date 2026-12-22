import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from services.indexing.file_loader import load_repository_files
from services.indexing.chunker import chunk_documents
from services.indexing.embeddings import create_embeddings, create_query_embedding
from services.indexing.faiss_store import create_faiss_index
from services.indexing.chunker import chunk_documents, embedding_text

FLASK_URL = "https://github.com/pallets/flask"
FLASK_SHA = "49943b5a94413a530761350f04e896f76e8d620e"
SRC_DIR = BACKEND / "eval" / "flask_src"
QUESTIONS = BACKEND / "eval" / "questions.jsonl"
RESULTS_DIR = BACKEND / "eval" / "results"

MAX_CHUNKS = 1000   # same cap as index_repository (baseline)
TOP_K = 5


def run(*cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def fetch_flask():
    if (SRC_DIR / ".git").exists():
        if run("git", "rev-parse", "HEAD", cwd=SRC_DIR) == FLASK_SHA:
            return
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    run("git", "init", "-q", cwd=SRC_DIR)
    run("git", "remote", "add", "origin", FLASK_URL, cwd=SRC_DIR)
    run("git", "fetch", "--depth", "1", "origin", FLASK_SHA, cwd=SRC_DIR)
    run("git", "checkout", "-q", "FETCH_HEAD", cwd=SRC_DIR)


def chunk_span(chunk, contents):
    path = chunk.metadata["path"]
    start = chunk.metadata["start_index"]
    start_line = contents[path].count("\n", 0, start) + 1
    end_line = start_line + chunk.page_content.count("\n")
    return path, start_line, end_line


def overlaps(span, gt):
    path, s, e = span
    return path == gt["file"] and s <= gt["end"] and e >= gt["start"]


def main(label):
    fetch_flask()

    docs = load_repository_files(str(SRC_DIR))
    contents = {d["path"]: d["content"] for d in docs}
    all_chunks = chunk_documents(docs)
    chunks = all_chunks[:MAX_CHUNKS]
    spans = [chunk_span(c, contents) for c in chunks]

    vectors = create_embeddings([embedding_text(c) for c in chunks])
    index = create_faiss_index(vectors)

    questions = [json.loads(l) for l in open(QUESTIONS) if l.strip()]
    per_q, hits, rr_sum, covered, latency = [], {1: 0, 3: 0, 5: 0}, 0.0, 0, 0.0

    for q in questions:
        gts = q["ground_truth"]
        if any(overlaps(sp, g) for sp in spans for g in gts):
            covered += 1

        t0 = time.perf_counter()
        qv = create_query_embedding(q["question"]).astype("float32")
        _, idxs = index.search(qv, TOP_K)
        latency += time.perf_counter() - t0

        retrieved = [spans[i] for i in idxs[0] if i >= 0]
        rank = next((r for r, sp in enumerate(retrieved, 1)
                     if any(overlaps(sp, g) for g in gts)), None)

        for k in hits:
            if rank is not None and rank <= k:
                hits[k] += 1
        rr_sum += 1.0 / rank if rank else 0.0
        per_q.append({"id": q["id"], "rank": rank,
                      "top": [f"{p}:{s}-{e}" for p, s, e in retrieved]})

    n = len(questions)
    result = {
        "label": label,
        "config": {
            "commit": FLASK_SHA, "chunk_size": 500, "chunk_overlap": 50,
            "embedding": "all-MiniLM-L6-v2", "index": "IndexFlatL2",
            "top_k": TOP_K, "max_chunks": MAX_CHUNKS,
            "chunks_total": len(all_chunks), "chunks_indexed": len(chunks),
        },
        "metrics": {
            "n_questions": n,
            "ceiling_covered": round(covered / n, 3),
            "hit@1": round(hits[1] / n, 3),
            "hit@3": round(hits[3] / n, 3),
            "hit@5": round(hits[5] / n, 3),
            "mrr": round(rr_sum / n, 3),
            "avg_query_ms": round(latency / n * 1000, 1),
        },
        "per_question": per_q,
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{label}.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["config"], indent=2))
    print(json.dumps(result["metrics"], indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    main(ap.parse_args().label)