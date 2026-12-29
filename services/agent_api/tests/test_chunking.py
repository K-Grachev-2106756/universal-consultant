import itertools

from agent_api.chunking import CharTokenCounter, chunk_text


def _chunks(text: str, max_tokens: int, overlap: int) -> list[str]:
    return chunk_text(
        text,
        max_tokens=max_tokens,
        overlap=overlap,
        counter=CharTokenCounter(),
    )


def test_short_text_is_one_chunk() -> None:
    assert _chunks("короткий", max_tokens=20, overlap=4) == ["короткий"]


def test_overlap_is_the_previous_suffix() -> None:
    chunks = _chunks("abcdefghij", max_tokens=4, overlap=2)

    assert all(len(chunk) <= 4 for chunk in chunks)
    assert len(chunks) > 1
    for previous, current in itertools.pairwise(chunks):
        assert current[:2] == previous[-2:]


def test_zero_overlap_does_not_repeat_tokens() -> None:
    text = "abcdefghij"
    chunks = _chunks(text, max_tokens=4, overlap=0)

    assert "".join(chunks) == text
    assert chunks == ["abcd", "efgh", "ij"]


def test_paragraph_break_is_preferred_inside_the_window() -> None:
    chunks = _chunks("aaaa\n\nbbbbbb", max_tokens=8, overlap=0)

    assert chunks[0] == "aaaa\n\n"
    assert "".join(chunks) == "aaaa\n\nbbbbbb"
