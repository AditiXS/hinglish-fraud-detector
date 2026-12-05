## Table I - Dataset composition

| Source | Fraud | Legitimate | Total |
|---|---|---|---|
| SMS Spam Collection (EN) | 747 | 4,827 | 5,574 |
| Hinglish (collected) | 120 | 91 | 211 |
| Combined | 867 | 4,918 | 5,785 |

## Table II - Classification results on the SMS Spam Collection

| Model | Acc. | Prec. | Rec. | F1 |
|---|---|---|---|---|
| *Hold-out (n = 1,115)* | | | | |
| MNB | 0.990 | 0.993 | 0.933 | 0.962 |
| LR | 0.991 | 0.973 | 0.960 | 0.966 |
| *5-fold CV, mean ± sd* | | | | |
| MNB | .989±.004 | .990±.008 | .928±.032 | .958±.017 |
| LR | .989±.003 | .957±.013 | .958±.020 | .958±.011 |

## Table III - Coverage of Indian scam terms in the English model vocabulary

| Status | Terms |
|---|---|
| Present (5) | link, click, update, account, bank |
| Absent (14) | aapka, khata, band, turant, inaam, jeeta, paise, bhejo, kyc, otp, karein, lottery, shukriya, rupaye |

_Vocabulary size of the English TF-IDF model: 14,334 features (min_df = 2)._

## Table IV - Results on held-out Hinglish messages (n = 61; 34 fraud, 27 legit)

| Training data / model | Acc. | Prec. | Rec. | F1 |
|---|---|---|---|---|
| EN only, MNB | 0.443 | 0.500 | 0.059 | 0.105 |
| EN only, LR | 0.475 | 0.583 | 0.206 | 0.304 |
| EN + Hinglish, MNB | 0.721 | 0.667 | 1.000 | 0.800 |
| EN + Hinglish, LR | 0.803 | 0.750 | 0.971 | 0.846 |

_Largest change in English hold-out F1 after adding Hinglish data: 0.7 points._

Repeated campaign-level splits (5 seeds), Hinglish F1 mean ± sd:

- EN only, MNB: 0.357 ± 0.090
- EN only, LR: 0.307 ± 0.073
- EN + Hinglish, MNB: 0.856 ± 0.049
- EN + Hinglish, LR: 0.868 ± 0.056
