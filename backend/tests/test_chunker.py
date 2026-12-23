from services.indexing.chunker import (
    CHUNK_SIZE,
    MIN_CHUNK_CHARS,
    chunk_documents,
    embedding_text,
)


def doc(path, content):
    return {"path": path, "content": content}


def test_empty_input_gives_no_chunks():
    assert chunk_documents([]) == []


def test_empty_file_gives_no_chunks():
    assert chunk_documents([doc("a.py", "")]) == []


def test_small_file_is_one_chunk_with_path():
    chunks = chunk_documents([doc("a.py", "x = 1\n")])
    assert len(chunks) == 1
    assert chunks[0].metadata["path"] == "a.py"
    assert chunks[0].metadata["start_index"] == 0


def test_start_index_points_at_the_real_text():
    content = "\n\n".join(f"def func_{i}():\n    return {i}" * 6 for i in range(40))
    for c in chunk_documents([doc("big.py", content)]):
        start = c.metadata["start_index"]
        assert content[start:start + len(c.page_content)] == c.page_content


def test_chunks_respect_size_limit():
    content = ("word " * 40 + "\n") * 100
    for c in chunk_documents([doc("t.txt", content)]):
        # merged tiny chunks may exceed the size slightly, never wildly
        assert len(c.page_content) <= CHUNK_SIZE + MIN_CHUNK_CHARS


def test_tiny_heading_chunks_are_merged():
    content = "# Title\n\n## A\n\n## B\n\n" + ("body text here. " * 40)
    chunks = chunk_documents([doc("README.md", content)])
    assert all(len(c.page_content) >= MIN_CHUNK_CHARS for c in chunks[:-1])


def test_no_content_is_lost():
    content = "\n\n".join(f"line number {i} " * 8 for i in range(60))
    chunks = chunk_documents([doc("t.txt", content)])
    covered = set()
    for c in chunks:
        s = c.metadata["start_index"]
        covered.update(range(s, s + len(c.page_content)))
    missing = [i for i, ch in enumerate(content) if i not in covered and not ch.isspace()]
    assert not missing


def test_each_file_keeps_its_own_path():
    chunks = chunk_documents([doc("a.py", "a = 1\n" * 100), doc("b.py", "b = 2\n" * 100)])
    assert {c.metadata["path"] for c in chunks} == {"a.py", "b.py"}


def test_embedding_text_has_path_prefix():
    c = chunk_documents([doc("src/app.py", "x = 1\n")])[0]
    assert embedding_text(c).startswith("File: src/app.py\n")