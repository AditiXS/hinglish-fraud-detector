"""
Text normalisation for English + Hinglish fraud detection.

Implements Section III-B of the paper:
  * lower-case everything
  * URLs                      -> URLTOKEN
  * currency (Rs, INR, ₹)     -> MONEYTOKEN
  * 10-digit / +91 phone nos. -> PHONETOKEN
  * any remaining digits      -> NUMTOKEN
  * runs of 3+ identical chars cut to 2   ("freeee" -> "free")
  * punctuation removed, Latin + Devanagari characters kept
  * NO stop-word removal, NO stemming (deliberate, see paper)
"""
import re

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|in|net|org|co|ly|xyz|info|online|site|top|link|me)\b\S*)"
)
# Currency must run before phone/number replacement so "Rs 5,000" is one token.
MONEY_RE = re.compile(r"(?:₹|\brs\.?|\binr)\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:rs|rupees|rupaye|inr)\b")
PHONE_RE = re.compile(r"\+91[\s-]?\d{5}[\s-]?\d{5}\b|\b\d{10}\b")
NUM_RE = re.compile(r"\d[\d,.]*\d|\d")
REPEAT_RE = re.compile(r"(.)\1{2,}")
# Keep a-z, the uppercase placeholder tokens, Devanagari block and whitespace.
NON_TEXT_RE = re.compile(r"[^a-zA-Zऀ-ॿ\s]")
SPACE_RE = re.compile(r"\s+")

PLACEHOLDERS = ("URLTOKEN", "MONEYTOKEN", "PHONETOKEN", "NUMTOKEN")


def normalize(text: str) -> str:
    """Return the normalised version of a single SMS / e-mail body."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    t = text.lower()
    t = URL_RE.sub(" URLTOKEN ", t)
    t = MONEY_RE.sub(" MONEYTOKEN ", t)
    t = PHONE_RE.sub(" PHONETOKEN ", t)
    t = NUM_RE.sub(" NUMTOKEN ", t)
    t = REPEAT_RE.sub(r"\1\1", t)
    t = NON_TEXT_RE.sub(" ", t)
    return SPACE_RE.sub(" ", t).strip()


def normalize_many(texts):
    """Vectorised helper so it can sit inside a sklearn FunctionTransformer."""
    return [normalize(t) for t in texts]
