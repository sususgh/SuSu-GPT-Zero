import pytest

from susu_gpt_zero.tokenizer import CharTokenizer, ChineseTokenizer, tokenizer_from_dict


def test_char_round_trip_and_unknown_character():
    tokenizer = CharTokenizer.from_text("你好，SuSu")
    assert tokenizer.decode(tokenizer.encode("你好")) == "你好"
    with pytest.raises(ValueError, match="outside vocabulary"):
        tokenizer.encode("未知字符")


def test_chinese_tokenizer_round_trip_and_serialization():
    text = "人工智能推动科学研究。人工智能推动技术发展。"
    tokenizer = ChineseTokenizer.from_text(text, min_pair_frequency=2)
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    restored = tokenizer_from_dict(tokenizer.to_dict())
    assert restored.decode(restored.encode(text)) == text
    assert len(ids) < len(text)


def test_chinese_tokenizer_handles_unseen_character():
    tokenizer = ChineseTokenizer.from_text("你好世界")
    assert "�" in tokenizer.decode(tokenizer.encode("你好🌍"))
