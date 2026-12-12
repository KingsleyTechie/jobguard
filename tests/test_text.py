import math

from jobguard.text import SHORT_TEXT_PADDING, build_text, clean_text, prepare


def test_clean_text_strips_html_and_symbols():
    out = clean_text("<p>Hello&nbsp;<b>world</b></p> $$$ 100%!")
    assert "<" not in out and "$" not in out and "%" not in out and "&" not in out
    assert out.split() == ["Hello", "nbsp", "world", "100", "!"]


def test_clean_text_keeps_allowed_punctuation():
    assert clean_text("Pay: 5,000. Now? Yes - really!") == "Pay: 5,000. Now? Yes - really!"


def test_clean_text_collapses_whitespace():
    assert clean_text("a\n\n\tb    c") == "a b c"


def test_clean_text_handles_missing_values():
    assert clean_text(None) == ""
    assert clean_text(math.nan) == ""
    assert clean_text(42) == "42"


def test_build_text_order_and_missing_fields():
    posting = {"benefits": "401k", "title": "Engineer", "description": "Build things", "company": None}
    assert build_text(posting) == "Engineer Build things 401k"


def test_prepare_pads_short_text_only():
    assert prepare("Hiring now!!").endswith(SHORT_TEXT_PADDING)
    long = "a" * 60
    assert prepare(long) == long
    assert prepare("Hiring now!!", pad_short=False) == "Hiring now!!"
