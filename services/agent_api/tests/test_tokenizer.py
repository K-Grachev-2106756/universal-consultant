import hashlib
from pathlib import Path

from tokenizers import Tokenizer

from agent_api.chunking import TOKENIZER_REVISION, TOKENIZER_SHA256, GigaChatTokenCounter

PHRASE = "Номер для двоих гостей"
# Число токенов фразы при add_special_tokens=False и выключенном post-processor.
RECORDED_TOKENS = 5


def test_revision_is_pinned_in_the_image() -> None:
    dockerfile = Path(__file__).resolve().parents[1] / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")

    assert TOKENIZER_REVISION in text
    assert TOKENIZER_SHA256 in text
    assert "tokenizer" in text
    assert "AutoModel" not in text
    assert "from_pretrained" not in text or "GigaChatTokenCounter" in text


def test_phrase_matches_recorded_count_without_chat_specials() -> None:
    counter = GigaChatTokenCounter()
    digest = hashlib.sha256(Path(counter.source_path).read_bytes()).hexdigest()
    raw = Tokenizer.from_file(counter.source_path)
    with_specials = len(raw.encode(PHRASE, add_special_tokens=True).ids)

    assert digest == TOKENIZER_SHA256
    assert counter.revision == TOKENIZER_REVISION
    assert counter.count(PHRASE) == RECORDED_TOKENS
    assert counter.count(PHRASE) < with_specials
