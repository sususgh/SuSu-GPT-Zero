import pytest

from susu_gpt_zero.tokenizer import CharTokenizer

def test_round_trip_and_unknown_character():
    tokenizer = CharTokenizer.from_text("你好，SuSu")
    assert tokenizer.decode(tokenizer.encode("你好")) == "你好"
    with pytest.raises(ValueError, match="outside vocabulary"):
        tokenizer.encode("未知字符")
