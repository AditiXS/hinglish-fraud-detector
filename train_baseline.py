"""
Reproduces every experiment in the paper and fills the placeholder tables.

    python train_baseline.py                 # English + Hinglish (if data/hinglish_messages.csv exists)
    python train_baseline.py --no-hinglish   # English benchmark only

Outputs
    results/results.json        all numbers
    results/tables.md           Tables I-IV ready to paste into the paper/report
    results/*.png               figures (confusion matrices, top features, Hinglish comparison)
    models/*.joblib             trained pipelines used by app.py and predict.py
"""
import argparse
import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.model import (MODEL_NAMES, load_english, load_hinglish, make_pipeline,
                       make_vectorizer)
from src.preprocess import normalize_many

SEED = 42
ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
MOD = os.path.join(ROOT, "models")

# 19 terms that recur in Indian scam messages (Table III)
SCAM_TERMS = ["link", "click", "update", "account", "bank", "aapka", "khata", "band",
              "turant", "inaam", "jeeta", "paise", "bhejo", "kyc", "otp", "karein",
              "lottery", "shukriya", "rupaye"]

plt.rcParams.update({"font.family": "serif", "font.size": 11, "figure.dpi": 150})


def scores(y, p):
    return {"accuracy": accuracy_score(y, p),
            "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0),
            "f1": f1_score(y, p, zero_division=0)}


def fmt(s):
    return " | ".join(f"{s[k]:.3f}" for k in ("accuracy", "precision", "recall", "f1"))


def plot_confusion(cms, path, title_suffix=""):
    fig, axes = plt.subplots(1, len(cms), figsize=(3.6 * len(cms), 3.4))
    for ax, (name, cm) in zip(np.atleast_1d(axes), cms.items()):
        ax.imshow([[1, 0], [0, 1]], cmap="Greys", vmin=0, vmax=5.5)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i][j]), ha="center", va="center", fontsize=15,
                        fontweight="bold" if i == j else "normal")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Legit", "Fraud"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Legit", "Fraud"])
        ax.set_xlabel("Predicted"); ax.set_title(name + title_suffix, fontsize=11)
    np.atleast_1d(axes)[0].set_ylabel("Actual")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def group_split(df, test_size, seed):
    """Stratified split by *campaign*, so variants of one scam never appear in
    both train and test (paper III-A)."""
    rng = np.random.RandomState(seed)
    test_c = []
    for lab in (0, 1):
        camps = np.array(sorted(map(str, df.loc[df.label == lab, "campaign"].unique())))
        rng.shuffle(camps)
        test_c += list(camps[: max(1, int(round(len(camps) * test_size)))])
    mask = df["campaign"].astype(str).isin(test_c)
    return df[~mask], df[mask]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-hinglish", action="store_true")
    ap.add_argument("--hinglish-path", default=None)
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True); os.makedirs(MOD, exist_ok=True)
    out = {}
    md = []

    # ------------------------------------------------------------------ data
    en = load_english()
    hi = None if args.no_hinglish else (load_hinglish(args.hinglish_path) if args.hinglish_path else load_hinglish())
    n_f, n_l = int(en.label.sum()), int((en.label == 0).sum())
    out["dataset"] = {"english": {"fraud": n_f, "legit": n_l, "total": len(en)}}
    md += ["## Table I - Dataset composition", "",
           "| Source | Fraud | Legitimate | Total |", "|---|---|---|---|",
           f"| SMS Spam Collection (EN) | {n_f:,} | {n_l:,} | {len(en):,} |"]
    if hi is not None:
        hf, hl = int(hi.label.sum()), int((hi.label == 0).sum())
        out["dataset"]["hinglish"] = {"fraud": hf, "legit": hl, "total": len(hi),
                                     "campaigns": int(hi.campaign.nunique()),
                                     "by_category": hi.groupby("category").size().to_dict() if "category" in hi else {}}
        md += [f"| Hinglish (collected) | {hf:,} | {hl:,} | {len(hi):,} |",
               f"| Combined | {n_f + hf:,} | {n_l + hl:,} | {len(en) + len(hi):,} |"]
    md.append("")
    print(f"English: {len(en)} msgs ({n_f} fraud)" + (f" | Hinglish: {len(hi)} msgs" if hi is not None else ""))

    # --------------------------------------------- Table II: English benchmark
    Xtr, Xte, ytr, yte = train_test_split(en.text, en.label, test_size=0.2,
                                          stratify=en.label, random_state=SEED)
    out["english"] = {"n_train": len(Xtr), "n_test": len(Xte)}
    md += ["## Table II - Classification results on the SMS Spam Collection", "",
           "| Model | Acc. | Prec. | Rec. | F1 |", "|---|---|---|---|---|",
           f"| *Hold-out (n = {len(Xte):,})* | | | | |"]
    cms, en_models = {}, {}
    for k in ("mnb", "lr"):
        pipe = make_pipeline(k).fit(Xtr, ytr)
        en_models[k] = pipe
        p = pipe.predict(Xte)
        s = scores(yte, p)
        cm = confusion_matrix(yte, p).tolist()
        cms[MODEL_NAMES[k]] = cm
        out["english"][k] = {"holdout": s, "confusion": cm}
        md.append(f"| {k.upper()} | {fmt(s)} |")
    md.append("| *5-fold CV, mean ± sd* | | | | |")
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for k in ("mnb", "lr"):
        cv = cross_validate(make_pipeline(k), en.text, en.label, cv=skf,
                            scoring=["accuracy", "precision", "recall", "f1"])
        cvs = {m: (float(cv[f"test_{m}"].mean()), float(cv[f"test_{m}"].std()))
               for m in ("accuracy", "precision", "recall", "f1")}
        out["english"][k]["cv5"] = cvs
        md.append(f"| {k.upper()} | " + " | ".join(f"{cvs[m][0]:.3f}±{cvs[m][1]:.3f}".replace("0.", ".", 1).replace("±0.", "±.")
                                                     for m in ("accuracy", "precision", "recall", "f1")) + " |")
    md.append("")
    plot_confusion(cms, os.path.join(RES, "fig_confusion_en.png"))
    for k in ("mnb", "lr"):
        cm = out["english"][k]["confusion"]
        print(f"[EN hold-out] {k.upper()}: F1={out['english'][k]['holdout']['f1']:.3f}  "
              f"FP={cm[0][1]}  FN={cm[1][0]}  | CV F1={out['english'][k]['cv5']['f1'][0]:.3f}")

    # ---------------------------------------- what the English model learned
    lr = en_models["lr"]
    names = lr.named_steps["tfidf"].get_feature_names_out()
    coef = lr.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    top_f = [(names[i], float(coef[i])) for i in order[::-1][:15]]
    top_l = [(names[i], float(coef[i])) for i in order[:15]]
    out["english"]["top_fraud_features"] = top_f
    out["english"]["top_legit_features"] = top_l
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    terms = [t for t, _ in top_f][::-1] + [t for t, _ in top_l[:10]][::-1]
    vals = [v for _, v in top_f][::-1] + [v for _, v in top_l[:10]][::-1]
    ax.barh(range(len(terms)), vals, color=["#444" if v > 0 else "#aaa" for v in vals])
    ax.set_yticks(range(len(terms))); ax.set_yticklabels(terms, fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("LR coefficient  (← legitimate | fraud →)")
    ax.set_title("Most indicative terms, English-only model", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_top_features_en.png")); plt.close(fig)

    # -------------------------------------------- Table III: vocabulary gap
    vec_full = make_vectorizer().fit(normalize_many(en.text))
    vocab = vec_full.vocabulary_
    present = [t for t in SCAM_TERMS if t in vocab]
    absent = [t for t in SCAM_TERMS if t not in vocab]
    out["vocab_gap"] = {"vocab_size_en": len(vocab), "present": present, "absent": absent}
    md += ["## Table III - Coverage of Indian scam terms in the English model vocabulary", "",
           "| Status | Terms |", "|---|---|",
           f"| Present ({len(present)}) | {', '.join(present)} |",
           f"| Absent ({len(absent)}) | {', '.join(absent)} |", "",
           f"_Vocabulary size of the English TF-IDF model: {len(vocab):,} features (min_df = 2)._", ""]
    print(f"[Vocab gap] EN vocab={len(vocab)}  absent {len(absent)}/{len(SCAM_TERMS)}: {absent}")

    # ---------------------------------------- efficiency / deployability
    eff = {}
    for k in ("mnb", "lr"):
        t0 = time.perf_counter(); m = make_pipeline(k).fit(en.text, en.label); tt = time.perf_counter() - t0
        batch = pd.concat([en.text] * 2)
        t0 = time.perf_counter(); m.predict(batch); ti = (time.perf_counter() - t0) / len(batch) * 1000
        path = os.path.join(MOD, f"{k}_en_only.joblib"); joblib.dump(m, path)
        eff[k] = {"train_s": tt, "infer_ms_per_msg": ti, "size_mb": os.path.getsize(path) / 1e6}
        print(f"[Efficiency] {k.upper()}: train {tt:.2f}s, {ti:.4f} ms/msg, {eff[k]['size_mb']:.2f} MB")
    out["efficiency"] = eff

    # ------------------------------------- Table IV: code-mixed experiment
    if hi is not None and len(hi) >= 20:
        hi_tr, hi_te = group_split(hi, 0.30, SEED)
        out["hinglish"] = {"n_train": len(hi_tr), "n_test": len(hi_te),
                           "test_fraud": int(hi_te.label.sum()), "test_legit": int((hi_te.label == 0).sum())}
        md += [f"## Table IV - Results on held-out Hinglish messages (n = {len(hi_te)}; "
               f"{int(hi_te.label.sum())} fraud, {int((hi_te.label == 0).sum())} legit)", "",
               "| Training data / model | Acc. | Prec. | Rec. | F1 |", "|---|---|---|---|---|"]
        en_tr = pd.DataFrame({"text": Xtr, "label": ytr})
        mix_tr = pd.concat([en_tr, hi_tr[["text", "label"]]])
        compare = {}
        for tag, train_df in (("EN only", en_tr), ("EN + Hinglish", mix_tr)):
            for k in ("mnb", "lr"):
                m = make_pipeline(k).fit(train_df.text, train_df.label)
                p = m.predict(hi_te.text)
                s = scores(hi_te.label, p)
                s_en = scores(yte, m.predict(Xte))
                key = f"{tag}|{k}"
                rec = {"hinglish_test": s, "english_test": s_en,
                       "confusion": confusion_matrix(hi_te.label, p).tolist()}
                if "category" in hi_te:
                    missed = hi_te[(hi_te.label == 1) & (p == 0)]
                    rec["missed_by_category"] = missed.groupby("category").size().sort_values(ascending=False).to_dict()
                out["hinglish"][key] = rec
                compare[key] = s
                md.append(f"| {tag}, {k.upper()} | {fmt(s)} |")
                print(f"[Hinglish] {tag:14s} {k.upper()}: F1={s['f1']:.3f} Rec={s['recall']:.3f} | EN F1={s_en['f1']:.3f}")
        d_en = max(abs(out["hinglish"][f"EN + Hinglish|{k}"]["english_test"]["f1"] -
                       out["hinglish"][f"EN only|{k}"]["english_test"]["f1"]) for k in ("mnb", "lr"))
        out["hinglish"]["max_english_f1_change_points"] = d_en * 100
        md += ["", f"_Largest change in English hold-out F1 after adding Hinglish data: {d_en * 100:.1f} points._", ""]

        # robustness: repeat the campaign-level split with 5 different seeds
        rep = {key: [] for key in compare}
        for sd in range(5):
            a, b = group_split(hi, 0.30, 100 + sd)
            for tag, tr in (("EN only", en_tr), ("EN + Hinglish", pd.concat([en_tr, a[["text", "label"]]]))):
                for k in ("mnb", "lr"):
                    m = make_pipeline(k).fit(tr.text, tr.label)
                    rep[f"{tag}|{k}"].append(f1_score(b.label, m.predict(b.text), zero_division=0))
        out["hinglish"]["repeated_splits_f1"] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in rep.items()}
        md += ["Repeated campaign-level splits (5 seeds), Hinglish F1 mean ± sd:", ""]
        md += [f"- {k.replace('|', ', ').replace('mnb', 'MNB').replace('lr', 'LR')}: {np.mean(v):.3f} ± {np.std(v):.3f}" for k, v in rep.items()]
        md.append("")

        # comparison figure
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        metrics = ["precision", "recall", "f1"]
        keys = list(compare)
        w = 0.2
        shades = ["#d0d0d0", "#a0a0a0", "#606060", "#202020"]
        for i, key in enumerate(keys):
            ax.bar(np.arange(3) + (i - 1.5) * w, [compare[key][m] for m in metrics], w,
                   label=key.replace("|", ", ").replace("mnb", "MNB").replace("lr", "LR"), color=shades[i])
        ax.set_xticks(range(3)); ax.set_xticklabels(["Precision", "Recall", "F1"])
        ax.set_ylim(0, 1.05); ax.set_ylabel("Score on held-out Hinglish")
        ax.legend(fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_hinglish_compare.png"), bbox_inches="tight"); plt.close(fig)
        plot_confusion({f"EN only, LR": out["hinglish"]["EN only|lr"]["confusion"],
                        f"EN + Hinglish, LR": out["hinglish"]["EN + Hinglish|lr"]["confusion"]},
                       os.path.join(RES, "fig_confusion_hinglish.png"))

        # vocabulary coverage after adding Hinglish
        vec_mix = make_vectorizer().fit(normalize_many(pd.concat([en.text, hi.text])))
        out["vocab_gap"]["absent_after_hinglish"] = [t for t in SCAM_TERMS if t not in vec_mix.vocabulary_]

        # final deployment models: all English + all Hinglish
        for k in ("mnb", "lr"):
            m = make_pipeline(k).fit(pd.concat([en.text, hi.text]), pd.concat([en.label, hi.label]))
            joblib.dump(m, os.path.join(MOD, f"{k}_en_hinglish.joblib"))
    else:
        print("[Hinglish] skipped (no data/hinglish_messages.csv)")

    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    with open(os.path.join(RES, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nSaved results/results.json, results/tables.md, figures and models/*.joblib")


if __name__ == "__main__":
    main()
