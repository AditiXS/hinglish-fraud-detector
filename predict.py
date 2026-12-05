"""
Command-line classifier (backup for the demo if the browser misbehaves).

    python predict.py "Aapka khata band ho jayega, turant KYC update karein"
    python predict.py --model lr_en_only "..."        # show the English-only failure
"""
import argparse
import os

import joblib

from src.model import explain, unknown_tokens
from src.preprocess import normalize

ap = argparse.ArgumentParser()
ap.add_argument("text", nargs="+")
ap.add_argument("--model", default="lr_en_hinglish",
                help="lr_en_hinglish | mnb_en_hinglish | lr_en_only | mnb_en_only")
ap.add_argument("--threshold", type=float, default=0.5)
a = ap.parse_args()

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", a.model + ".joblib")
pipe = joblib.load(path)
msg = " ".join(a.text)
p = pipe.predict_proba([msg])[0][1]
print(f"\nMessage   : {msg}\nNormalised: {normalize(msg)}")
print(f"Model     : {a.model}\nVerdict   : {'FRAUD' if p >= a.threshold else 'LEGITIMATE'}  (fraud probability {p:.3f})")
f, l = explain(pipe, msg, 5)
print("Fraud cues:", ", ".join(f"{t} ({w:+.2f})" for t, w in f) or "-")
print("Legit cues:", ", ".join(f"{t} ({w:+.2f})" for t, w in l) or "-")
u = unknown_tokens(pipe, msg)
if u:
    print("Unseen words:", ", ".join(u))
