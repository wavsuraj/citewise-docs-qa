from app.chunking import chunk_text
from app.providers import FakeEmbedder, cost_usd
from app.retrieval import rrf


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_text(text, max_words=100, overlap=20)
    assert all(len(c.content.split()) <= 100 for c in chunks)
    assert chunks[0].content.split()[-20:] == chunks[1].content.split()[:20]
    every_word = {w for c in chunks for w in c.content.split()}
    assert len(every_word) == 500


def test_chunks_do_not_mix_sections():
    text = "# A\n\nalpha beta gamma\n\n# B\n\ndelta epsilon"
    chunks = chunk_text(text, max_words=50, overlap=10)
    assert [c.heading for c in chunks] == ["A", "B"]
    assert "delta" not in chunks[0].content and "alpha" not in chunks[1].content


def test_overlap_must_be_smaller_than_size():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("x", max_words=10, overlap=10)


def test_rrf_rewards_agreement():
    scores = rrf([[1, 2, 3], [3, 1, 4]])
    assert max(scores, key=scores.get) in (1, 3)
    assert scores[1] > scores[2] and scores[3] > scores[4]


def test_fake_embeddings_are_normalised_and_similar_for_shared_words():
    e = FakeEmbedder(256)
    a, b, c = e.embed(["refund policy for monthly plans", "monthly plans refund", "kubernetes pod autoscaler"])
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))
    assert abs(dot(a, a) - 1) < 1e-6
    assert dot(a, b) > dot(a, c)


def test_cost():
    assert cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == 0.75
    assert cost_usd("unknown-model", 100, 100) == 0.0
