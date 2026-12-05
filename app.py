"""
Streamlit interface for real-time fraud detection (paper Section III-F).

    streamlit run app.py          (or:  py -m streamlit run app.py  on Windows)

Everything runs locally; the message never leaves the machine.
"""
import html
import os
import time

import joblib
import pandas as pd
import streamlit as st

from src.model import explain, unknown_tokens
from src.preprocess import normalize

ROOT = os.path.dirname(os.path.abspath(__file__))
MOD = os.path.join(ROOT, "models")
DEFAULT_THRESHOLD = 0.50
RED, GREEN, GREY = "#D7262D", "#1E8E3E", "#5F6368"

EXAMPLES = {
    "Hinglish KYC scam (with link)": "Aapka SBI khata aaj raat band ho jayega. Turant KYC update karein: http://sbi-kyc-update.xyz",
    "Hinglish KYC scam (no link)": "Aapka SBI khata aaj raat band ho jayega. Turant KYC update karein.",
    "Hinglish lottery scam": "Badhai ho! Aapne KBC lottery me Rs 25,00,000 jeeta hai. Inaam lene ke liye 9123456780 par WhatsApp karein",
    "Electricity bill scam": "Priya upbhokta aapka bijli connection aaj raat 9:30 baje kaat diya jayega. Turant 9876012345 par call karein",
    "Digital arrest scam": "Aapke naam ke parcel me drugs mile hain. Police aapko digital arrest kar rahi hai, video call par rahein aur kisi ko na batayein",
    "Genuine bank OTP": "482913 aapka OTP hai netbanking login ke liye. Ise kisi ke saath share na karein. Bank kabhi OTP nahi maangta",
    "Genuine debit alert": "Aapke khate XX1234 se Rs 500 UPI dwara debit hue. Agar aapne nahi kiya to bank se sampark karein",
    "English prize spam": "WINNER!! You have been selected to receive a £900 prize reward! To claim call 09061701461. Valid 12 hours only.",
    "Personal message": "Bhai kal shaam ko milte hai cafe pe, 6 baje tak aa jana",
}

st.set_page_config(page_title="Hinglish Fraud Detector", page_icon="🛡️", layout="wide")

st.markdown(f"""
<style>
.fd-table {{ width:100%; border-collapse:collapse; font-size:15px; margin:4px 0 12px 0; }}
.fd-table th {{ background:{RED}; color:#fff; text-align:left; padding:8px 10px; font-weight:600; }}
.fd-table td {{ padding:8px 10px; border-bottom:1px solid #E6E6E6; vertical-align:middle; }}
.fd-table tr:nth-child(even) td {{ background:#FAFAFA; }}
.fd-pill {{ display:inline-block; padding:2px 12px; border-radius:12px; color:#fff; font-weight:700; font-size:13px; }}
.fd-bar {{ background:#EEEEEE; border-radius:4px; height:14px; width:100%; min-width:120px; position:relative; }}
.fd-bar > div {{ height:14px; border-radius:4px; }}
.fd-num {{ font-variant-numeric: tabular-nums; font-weight:600; }}
.fd-verdict {{ border-radius:10px; padding:14px 18px; color:#fff; font-size:26px; font-weight:800; text-align:center; }}
.fd-note {{ color:{GREY}; font-size:13px; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    models = {}
    for key, label in (("lr_en_hinglish", "LR · English + Hinglish"),
                       ("mnb_en_hinglish", "MNB · English + Hinglish"),
                       ("lr_en_only", "LR · English only"),
                       ("mnb_en_only", "MNB · English only")):
        p = os.path.join(MOD, f"{key}.joblib")
        if os.path.exists(p):
            models[label] = (joblib.load(p), os.path.getsize(p) / 1e6)
    return models


def pill(is_fraud):
    color, text = (RED, "FRAUD") if is_fraud else (GREEN, "LEGIT")
    return f'<span class="fd-pill" style="background:{color}">{text}</span>'


def bar(p, threshold):
    color = RED if p >= threshold else GREEN
    return (f'<div style="display:flex;align-items:center;gap:10px">'
            f'<div class="fd-bar"><div style="width:{p * 100:.1f}%;background:{color}"></div></div>'
            f'<span class="fd-num">{p:.3f}</span></div>')


def html_table(headers, rows):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="fd-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def terms_table(terms, positive):
    if not terms:
        return '<p class="fd-note">No strong cues.</p>'
    mx = max(abs(w) for _, w in terms) or 1
    color = RED if positive else GREEN
    rows = [[f"<code>{html.escape(t)}</code>",
             f'<div style="display:flex;align-items:center;gap:8px"><div class="fd-bar">'
             f'<div style="width:{abs(w) / mx * 100:.0f}%;background:{color}"></div></div>'
             f'<span class="fd-num">{w:+.3f}</span></div>'] for t, w in terms]
    return html_table(["Term", "Weight"], rows)


def reset_threshold():
    st.session_state["threshold"] = DEFAULT_THRESHOLD


models = load_models()
if not models:
    st.error("No trained models found. Run `python train_baseline.py` first.")
    st.stop()

# ---------------------------------------------------------------- sidebar
if "threshold" not in st.session_state:
    st.session_state["threshold"] = DEFAULT_THRESHOLD
st.sidebar.title("Settings")
choice = st.sidebar.selectbox("Model", list(models))
threshold = st.sidebar.slider(
    "Fraud threshold", 0.05, 0.95, step=0.05, key="threshold",
    help="If fraud probability ≥ threshold → FRAUD. Lower = catch more scams but more false alarms.")
st.sidebar.button("Reset threshold to 0.50", on_click=reset_threshold)
if abs(threshold - DEFAULT_THRESHOLD) > 1e-9:
    st.sidebar.warning(f"Threshold is {threshold:.2f}, not the default 0.50. Verdicts below use this value.")
compare = st.sidebar.checkbox("Compare English-only vs English+Hinglish", value=True)
st.sidebar.markdown("---")
st.sidebar.caption(f"Model size: {models[choice][1]:.2f} MB · runs fully offline")
st.sidebar.caption("Fraud helpline (India): **1930** · cybercrime.gov.in")

# ---------------------------------------------------------------- main
st.title("🛡️ Fraud Message Detector — English & Hinglish")
st.write("Paste an SMS or e-mail body. The model labels it **Fraud** or **Legitimate** "
         "and shows which words drove the decision.")

tab1, tab2 = st.tabs(["Single message", "Batch (CSV)"])

with tab1:
    ex = st.selectbox("…or load an example", ["(none)"] + list(EXAMPLES))
    default = EXAMPLES.get(ex, "")
    text = st.text_area("Message", value=default, height=120,
                        placeholder="e.g. Aapka khata band ho jayega, turant KYC update karein…")

    if st.button("Check message", type="primary") and text.strip():
        pipe = models[choice][0]
        t0 = time.perf_counter()
        prob = float(pipe.predict_proba([text])[0][1])
        ms = (time.perf_counter() - t0) * 1000
        is_fraud = prob >= threshold

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="fd-verdict" style="background:{RED if is_fraud else GREEN}">'
                        f'{"🚨 FRAUD" if is_fraud else "✅ LEGITIMATE"}</div>', unsafe_allow_html=True)
        c2.metric("Fraud probability", f"{prob:.1%}")
        c3.metric("Latency", f"{ms:.1f} ms")
        st.markdown(bar(prob, threshold), unsafe_allow_html=True)
        st.caption(f"Threshold {threshold:.2f} · model: {choice}")
        if is_fraud:
            st.error("Do not click links, share OTP/PIN, or send money. Report at 1930 / cybercrime.gov.in.")
        else:
            st.success("No strong fraud signals found. Still verify before acting on any request for money or OTP.")

        st.subheader("Why?")
        st.code(normalize(text), language=None)
        st.caption("Normalised text — links, phone numbers and amounts become URLTOKEN / PHONETOKEN / MONEYTOKEN.")
        fraud_terms, legit_terms = explain(pipe, text)
        a, b = st.columns(2)
        with a:
            st.markdown("**Pushes towards fraud**")
            st.markdown(terms_table(fraud_terms, True), unsafe_allow_html=True)
        with b:
            st.markdown("**Pushes towards legitimate**")
            st.markdown(terms_table(legit_terms, False), unsafe_allow_html=True)
        unk = unknown_tokens(pipe, text)
        if unk:
            st.warning(f"Words this model has never seen ({len(set(unk))}): " + ", ".join(sorted(set(unk))))

        if compare:
            st.subheader("Vocabulary gap — same message, four models")
            rows = []
            for label, (m, _) in models.items():
                p = float(m.predict_proba([text])[0][1])
                rows.append([f"<b>{html.escape(label)}</b>", bar(p, threshold), pill(p >= threshold),
                             f'<span class="fd-num">{len(set(unknown_tokens(m, text)))}</span>'])
            st.markdown(html_table(["Model", "Fraud probability", "Verdict", "Unseen words"], rows),
                        unsafe_allow_html=True)
            st.markdown(f'<p class="fd-note">Verdict = FRAUD when probability ≥ {threshold:.2f}. '
                        'English-only models have never seen Hinglish words, so they give them zero weight.</p>',
                        unsafe_allow_html=True)

with tab2:
    st.write("Upload a CSV with a `text` column (optional `label` column, 1 = fraud, 0 = legit).")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        if "text" not in df.columns:
            st.error("CSV needs a 'text' column.")
        else:
            pipe = models[choice][0]
            df["fraud_prob"] = pipe.predict_proba(df["text"].astype(str))[:, 1].round(3)
            df["prediction"] = (df["fraud_prob"] >= threshold).astype(int)
            if "label" in df.columns:
                from sklearn.metrics import classification_report
                st.text(classification_report(df["label"], df["prediction"], target_names=["legit", "fraud"], zero_division=0))
            st.dataframe(df)
            st.download_button("Download predictions", df.to_csv(index=False), "predictions.csv", "text/csv")
