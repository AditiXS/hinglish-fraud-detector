# Fraud Message Detection in Code-Mixed Hindi-English (Hinglish) Text

Companion code for the paper *"Detecting Fraudulent SMS and Email Messages in Code-Mixed Hindi-English Text Using Machine Learning"*
(Aditi Saini, Akash Verma, Anubhav Bhatt, Apurva Sharma — Chitkara University).

TF-IDF (1–2 grams) + Multinomial Naive Bayes / Logistic Regression, trained on the SMS Spam Collection plus Hinglish scam messages, served through a Streamlit app that runs fully offline.

## 1. Setup (one time)

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

The English dataset is downloaded automatically from the UCI repository on first run.
If the college network blocks it, download `sms+spam+collection.zip` from
https://archive.ics.uci.edu/dataset/228/sms+spam+collection and put the file `SMSSpamCollection` inside `data/`.

## 2. Reproduce all results

```bash
python train_baseline.py
```

Writes `results/tables.md` (Tables I–IV, ready to paste), `results/results.json`, figures in `results/`, and four models in `models/`:

| file | trained on | used for |
|---|---|---|
| `lr_en_hinglish.joblib` | all English + all Hinglish | the deployed detector (default in app) |
| `mnb_en_hinglish.joblib` | all English + all Hinglish | comparison |
| `lr_en_only.joblib`, `mnb_en_only.joblib` | English only | showing the vocabulary gap live |

Run tests: `python tests/test_pipeline.py` (or `python -m pytest -q`).

## 3. Demo

```bash
streamlit run app.py
```

Pick **Hinglish KYC scam (no link)** from the drop-down and click **Check message**. Keep *Compare English-only vs English+Hinglish* ticked: the table at the bottom shows the English-only models missing the scam while the Hinglish-aware models catch it. Then try **(with link)**: the English-only LR rises to 0.66 only because of the URL. Keep the threshold at 0.50 (use **Reset threshold** in the sidebar). The light theme comes from `.streamlit/config.toml`.

Backup if the browser fails: `python predict.py "Aapka khata band ho jayega, turant KYC update karein"`
and `python predict.py --model lr_en_only "..."`.

## 4. Hinglish data

`data/hinglish_messages.csv` — columns `text, label (1 fraud / 0 legit), category, campaign, source`.

`campaign` groups spelling variants of the same scam; train/test are split **by campaign** so no scam appears on both sides.

> **Important:** the included file is a *seed set* (`source = seed_v1`) written to mirror the patterns described in public advisories.
> Before the final submission, replace or extend it with messages you collected yourselves from cyber-fraud advisories
> (I4C / Cyber Dost, RBI, bank and police pages), fill the `source` column with the advisory reference, and run the annotation step below.
> Then re-run `train_baseline.py`; every table updates automatically.

### Inter-annotator agreement (Cohen's κ)
See `annotation/GUIDELINES.md`, then:
```bash
python annotation/kappa.py annotation/annotation_sheet.csv
```

## 5. Project structure

```
src/preprocess.py     normalisation: URLTOKEN, PHONETOKEN, MONEYTOKEN, NUMTOKEN, repeat-char squash
src/model.py          TF-IDF + MNB (alpha=0.1) / LR (C=10, balanced), data loaders, explanations
train_baseline.py     all experiments (Tables I-IV, figures, efficiency, vocabulary gap)
app.py                Streamlit interface
predict.py            command-line classifier
annotation/           labelling guidelines + Cohen's kappa script
tests/                unit tests
```
