"""
Inter-annotator agreement (Cohen's kappa) for the Hinglish labels — paper Section III-A.

Workflow
 1. Copy data/hinglish_messages.csv to annotation/annotation_sheet.csv and
    add two columns: annotator_1, annotator_2 (values: fraud / legit).
 2. Each team member labels independently, WITHOUT looking at the other
    column, following annotation/GUIDELINES.md.
 3. Run:  python annotation/kappa.py annotation/annotation_sheet.csv
 4. Discuss every disagreement, write the agreed label into `label`.
"""
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

path = sys.argv[1] if len(sys.argv) > 1 else "annotation/annotation_sheet.csv"
df = pd.read_csv(path).dropna(subset=["annotator_1", "annotator_2"])
a = df["annotator_1"].astype(str).str.strip().str.lower()
b = df["annotator_2"].astype(str).str.strip().str.lower()
k = cohen_kappa_score(a, b)
print(f"Messages labelled by both: {len(df)}")
print(f"Raw agreement: {(a == b).mean():.3f}")
print(f"Cohen's kappa: {k:.3f}")
print("Confusion (rows = annotator 1):")
labs = sorted(set(a) | set(b))
print(pd.DataFrame(confusion_matrix(a, b, labels=labs), index=labs, columns=labs))
dis = df[a != b]
if len(dis):
    dis.to_csv("annotation/disagreements.csv", index=False)
    print(f"\n{len(dis)} disagreements written to annotation/disagreements.csv")
