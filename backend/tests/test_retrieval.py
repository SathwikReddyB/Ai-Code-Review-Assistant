from services.retrieval import BM25Index, rrf_fuse, tokenize

FILLER = [f"filler{i} unrelated words" for i in range(8)]


def test_tokenize_splits_snake_and_camel_case():
    toks = tokenize("get_user_name getUserName")
    for part in ("user", "name"):
        assert part in toks
    assert "get_user_name" in toks
    assert "getusername" in toks


def test_tokenize_drops_stopwords():
    assert "the" not in tokenize("the cat")
    assert "cat" in tokenize("the cat")


def test_tokenize_empty():
    assert tokenize("") == []


def test_bm25_finds_matching_text():
    idx = BM25Index(["alpha beta", "gamma delta"] + FILLER)
    assert idx.search("gamma", 3)[0] == 1


def test_bm25_returns_nothing_for_unknown_terms():
    idx = BM25Index(["alpha beta", "gamma delta"] + FILLER)
    assert idx.search("nonexistentword", 3) == []


def test_bm25_respects_top_k():
    idx = BM25Index([f"cat dog extra{i}" for i in range(5)] + FILLER)
    assert len(idx.search("cat", 3)) == 3


def test_bm25_matches_identifier_parts():
    idx = BM25Index(["def parse_config_file(): pass"] + FILLER)
    assert idx.search("config file", 2)[0] == 0


def test_rrf_prefers_ids_ranked_high_by_both():
    assert rrf_fuse([[1, 2, 3], [2, 1, 4]], 4)[:2] in ([1, 2], [2, 1])


def test_rrf_item_in_both_lists_beats_item_in_one():
    assert rrf_fuse([[1, 9], [2, 9]], 3)[0] == 9


def test_rrf_respects_top_k_and_handles_empty():
    assert len(rrf_fuse([[1, 2, 3], [4, 5, 6]], 2)) == 2
    assert rrf_fuse([[], []], 3) == []