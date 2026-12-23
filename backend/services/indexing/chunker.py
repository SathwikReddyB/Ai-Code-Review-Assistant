from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MIN_CHUNK_CHARS = 120  # chunks shorter than this are merged with what follows


def _merge_tiny(chunks, content):
    merged = []
    i = 0
    while i < len(chunks):
        first = chunks[i]
        start = first.metadata["start_index"]
        if start < 0:
            merged.append(first)
            i += 1
            continue
        end = start + len(first.page_content)
        while end - start < MIN_CHUNK_CHARS and i + 1 < len(chunks):
            nxt = chunks[i + 1]
            nxt_start = nxt.metadata["start_index"]
            if nxt_start < 0:
                break
            i += 1
            end = max(end, nxt_start + len(nxt.page_content))
        merged.append(
            Document(
                page_content=content[start:end],
                metadata={**first.metadata, "start_index": start},
            )
        )
        i += 1
    return merged


def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = []
    for doc in documents:
        split_docs = splitter.create_documents(
            [doc["content"]], metadatas=[{"path": doc["path"]}]
        )
        chunks.extend(_merge_tiny(split_docs, doc["content"]))
    return chunks


def embedding_text(chunk):
    return f"File: {chunk.metadata['path']}\n{chunk.page_content}"