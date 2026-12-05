"""Unit tests — run with:  python -m pytest -q   (or  python tests/test_pipeline.py)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.model import explain, load_hinglish, make_pipeline, unknown_tokens
from src.preprocess import normalize


def test_url_phone_money_tokens():
    out = normalize("Call +91 98765 43210 or visit www.fake-bank.xyz to claim Rs 25,000 now")
    assert "PHONETOKEN" in out and "URLTOKEN" in out and "MONEYTOKEN" in out
    assert "98765" not in out and "25" not in out


def test_rupee_symbol_and_inr():
    assert normalize("₹999 bhejo") == "MONEYTOKEN bhejo"
    assert "MONEYTOKEN" in normalize("pay INR 500 today")


def test_ten_digit_phone():
    assert normalize("9876543210 par call karein") == "PHONETOKEN par call karein"


def test_other_numbers():
    assert normalize("OTP 482913 hai") == "otp NUMTOKEN hai"


def test_repeated_chars_and_case():
    assert normalize("FREEEE!!! Winnnner") == "free winner"


def test_devanagari_kept():
    assert normalize("आपका खाता बंद") == "आपका खाता बंद"


def test_empty_and_none():
    assert normalize("") == "" and normalize(None) == ""


def test_pipeline_learns_and_explains():
    df = pd.DataFrame({
        "text": ["turant kyc update karein link"] * 5 + ["bhai kal milte hai cafe pe"] * 5
                + ["aapka khata band hoga kyc karein"] * 5 + ["mummy main ghar pahunch gaya"] * 5,
        "label": [1] * 5 + [0] * 5 + [1] * 5 + [0] * 5})
    for k in ("mnb", "lr"):
        m = make_pipeline(k).fit(df.text, df.label)
        assert m.predict(["kyc update karein turant"])[0] == 1
        assert m.predict(["kal milte hai bhai"])[0] == 0
        f, _ = explain(m, "kyc update karein")
        assert any("kyc" in t for t, _ in f)
        assert "inaam" in unknown_tokens(m, "inaam jeeta")


def test_hinglish_file_loads():
    df = load_hinglish()
    if df is not None:
        assert set(df.label.unique()) <= {0, 1}
        assert df.text.str.len().min() > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
