import pytest
from data.tokenizer import CharacterTokenizer


def test_encode_decode_round_trip():
    text = "hello world"
    tokenizer = CharacterTokenizer(text)

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_vocab_size():
    tokenizer = CharacterTokenizer("hello")

    assert tokenizer.vocab_size == len(set("hello"))


def test_unknown_character_raises():
    tokenizer = CharacterTokenizer("hello")

    with pytest.raises(KeyError):
        tokenizer.encode("z")