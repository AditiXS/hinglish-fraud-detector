"""
Model definitions and data loading (Sections III-A, III-C, III-D of the paper).
"""
import io
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from .preprocess import normalize_many

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
EN_PATH = os.path.join(DATA_DIR, "SMSSpamCollection")
HI_PATH = os.path.join(DATA_DIR, "hinglish_messages.csv")
UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

# Token pattern: 2+ "word" characters, where Devanagari vowel signs count as
# word characters (Python's \w alone would split Hindi words at every matra).
TOKEN_PATTERN = r"(?u)[\wऀ-ॿ]{2,}"


def make_vectorizer():
    """TF-IDF exactly as in Eq. (1)-(2): sublinear tf, smoothed idf, L2 norm."""
    return TfidfVectorizer(
        lowercase=False,          # text is already lower-cased; keeps URLTOKEN etc.
        token_pattern=TOKEN_PATTERN,
        ngram_range=(1, 2),       # unigrams + bigrams ("update kyc", "khata band")
        min_df=2,                 # term must occur in at least two messages
        sublinear_tf=True,
        smooth_idf=True,
        norm="l2",
    )


def make_pipeline(kind: str) -> Pipeline:
    """kind = 'mnb' or 'lr'. Normalisation is part of the pipeline, so the
    saved model accepts raw text."""
    if kind == "mnb":
        clf = MultinomialNB(alpha=0.1)
    elif kind == "lr":
        clf = LogisticRegression(C=10, class_weight="balanced", max_iter=2000, solver="liblinear")
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([
        ("normalize", FunctionTransformer(normalize_many, validate=False)),
        ("tfidf", make_vectorizer()),
        ("clf", clf),
    ])


MODEL_NAMES = {"mnb": "Multinomial NB", "lr": "Logistic Regression"}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def _download_english():
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"Downloading SMS Spam Collection from {UCI_URL} ...")
    with urllib.request.urlopen(UCI_URL, timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    with z.open("SMSSpamCollection") as src, open(EN_PATH, "wb") as dst:
        dst.write(src.read())


def load_english(path: str = EN_PATH) -> pd.DataFrame:
    """SMS Spam Collection (Almeida et al., 2011): 5,572 msgs, 747 spam.
    Returns columns text, label (1 = fraud/spam, 0 = legitimate)."""
    if not os.path.exists(path):
        _download_english()
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            tag, _, text = line.partition("\t")
            rows.append((text, 1 if tag.strip() == "spam" else 0))
    df = pd.DataFrame(rows, columns=["text", "label"])
    df["lang"] = "en"
    return df


def load_hinglish(path: str = HI_PATH):
    """Hinglish file: CSV with columns text,label[,category,campaign,source].
    label may be 1/0 or fraud/legit. Returns None if the file is missing."""
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if df["label"].dtype == object:
        df["label"] = df["label"].str.strip().str.lower().map(
            {"fraud": 1, "spam": 1, "1": 1, "legit": 0, "ham": 0, "legitimate": 0, "0": 0})
    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(int)
    # drop exact duplicates after normalisation (paper: de-duplication)
    from .preprocess import normalize
    df["_norm"] = df["text"].map(normalize)
    df = df.drop_duplicates("_norm").drop(columns="_norm")
    if "campaign" not in df.columns:
        df["campaign"] = np.arange(len(df))
    df["lang"] = "hinglish"
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Explanation helpers (used by the app)
# ----------------------------------------------------------------------------
def explain(pipe: Pipeline, text: str, top_k: int = 8):
    """Return the terms in `text` that pushed the score towards fraud / legit.
    Works for LR (coefficients) and MNB (log-probability ratio)."""
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    x = vec.transform(pipe.named_steps["normalize"].transform([text]))
    idx = x.nonzero()[1]
    if len(idx) == 0:
        return [], []
    names = vec.get_feature_names_out()
    if hasattr(clf, "coef_") and not isinstance(clf, MultinomialNB):
        w = clf.coef_[0]
    else:
        w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    contrib = [(names[i], float(w[i] * x[0, i])) for i in idx]
    contrib.sort(key=lambda t: t[1], reverse=True)
    fraud = [c for c in contrib if c[1] > 0][:top_k]
    legit = sorted([c for c in contrib if c[1] < 0], key=lambda t: t[1])[:top_k]
    return fraud, legit


def unknown_tokens(pipe: Pipeline, text: str):
    """Words in the message that the model has never seen (vocabulary gap)."""
    vocab = pipe.named_steps["tfidf"].vocabulary_
    toks = pipe.named_steps["normalize"].transform([text])[0].split()
    return [t for t in toks if len(t) > 1 and t not in vocab and not t.isupper()]
