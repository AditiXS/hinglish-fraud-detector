# Viva & demo preparation

## Day-before checklist
- [ ] `pip install -r requirements.txt` on the demo laptop; `python train_baseline.py` runs cleanly
- [ ] `streamlit run app.py` opens; all examples work **offline** (unplug Wi-Fi once to check)
- [ ] Results are already filled in the paper, report and PPT; only screenshots, submission status/proof remain
- [ ] Screenshots of the app pasted into report §4.6 and PPT slide 15
- [ ] Paper submission proof, annotation sheet and κ output printed / in Appendix E
- [ ] Each member can explain every slide (examiners often ask the quietest person)

## Likely questions, short answers

**Why not BERT / MuRIL / an LLM?**
Linear models on word features are known to be very strong on short messages (Almeida et al.). Ours is < 1 MB, trains in < 1 s, runs offline on a phone and is explainable word-by-word. Transformers are listed as future work for comparison, not dismissed.

**Why Logistic Regression over Naive Bayes if F1 is almost the same?**
Recall. On the 1,115-message test set MNB missed 10 of 149 scams (1 false alarm); LR missed only 6, at the cost of 4 false alarms in 966. Both have CV F1 = 0.958. A missed scam costs money, a false alarm costs a second look. LR's threshold is also tunable, and its coefficients give clear explanations.

**Why is accuracy not enough?**
Only 13.4% of messages are fraud. Labelling everything "legit" already gives 86.6% accuracy while catching nothing.

**What exactly is TF-IDF?**
A word's weight goes up with how often it appears in the message (sublinear: 1 + log tf) and down with how many messages contain it (idf). So "kyc" scores high, while "the" scores low. We use single words and two-word phrases.

**Why didn't you remove stop-words or stem?**
Words like "your", "to", "aapka" turned out to be strong signals. English stemmers mangle Hindi words written in Roman script (karein, jayega).

**What do the placeholder tokens do?**
Links, phone numbers and amounts change in every campaign. Replacing them with URLTOKEN / PHONETOKEN / MONEYTOKEN lets the model learn "contains a link and money" rather than memorising one URL.

**What is the vocabulary gap result?**
14 of 19 common Indian scam words (KYC, OTP, khata, turant, inaam…) never appear in the English training data, so the English model gives them zero weight. That explains the failure; it is not just a lower score.

**How did you prevent data leakage?**
Variants of the same scam share a campaign ID; train/test are split by campaign, so the test set has only unseen campaigns. Exact duplicates are removed after normalisation.

**How reliable are your labels?**
The 211 Hinglish messages were curated by us from scam patterns in public advisories (I4C/Cyber Dost, RBI, banks, police) and labelled with written criteria (annotation/GUIDELINES.md). Be upfront: they are curated, not captured from live traffic; that is listed as a limitation. The kappa script is ready for when real messages are double-labelled.

**How would someone evade your model?**
Obfuscation such as "K.Y.C", look-alike letters, or images instead of text. Character n-grams and a larger dataset are the planned fixes, which we list honestly as a limitation.

**What about genuine bank messages that mention OTP?**
We added them as hard negatives. Try the "Genuine bank OTP" example in the demo: it comes back legitimate, because it says "share na karein" and asks for nothing.

**Real-world use?**
As a second layer after the telecom DLT filtering: in an SMS app or browser extension, offline, so private messages never leave the phone.

**Key numbers to remember**
English: 5,574 msgs, 13.4% spam, CV F1 0.958 (both). Vocabulary gap: 14 of 19 scam terms missing from 14,334 features. Hinglish test (61 msgs, unseen campaigns): LR F1 0.304 → 0.846, recall 0.206 → 0.971 (7 → 33 of 34 scams caught). Weakness: precision 0.75, i.e. 11 of 27 genuine Hinglish messages flagged; fix = more legitimate Hinglish data. Model 0.44 MB, 0.02 ms/msg.

**Why is precision on Hinglish only 0.75?**
Only 91 legitimate Hinglish examples, so Hindi words like "aapka", "band" lean towards fraud. The fix is more genuine Hinglish messages; the threshold slider also trades recall for fewer false alarms.

**What is Cohen's kappa?**
Agreement between two annotators corrected for chance: 1 = perfect, 0 = chance level. Above 0.8 is usually called strong agreement.

**What was your individual contribution?** (each member, one line, consistent with the declaration)
- Aditi: …
- Akash: …
- Anubhav: …
- Apurva: …

## Demo order (≈ 3 min)
1. "Hinglish KYC scam (no link)" → FRAUD (0.92); read out the top cues (band, turant, aapka, karein)
2. Comparison table: both English-only models LEGIT (0.02 / 0.11), both Hinglish models FRAUD (the paper's thesis, live)
2b. Switch to "(with link)": English-only LR rises to 0.66 only because of URLTOKEN; it reacts to the link, not the words
3. Genuine bank OTP → LEGITIMATE
4. Move the threshold slider and explain the recall vs false-alarm trade-off
5. Ask the examiner to type any message
6. Backup if the browser fails: `python predict.py "..."` and `python predict.py --model lr_en_only "..."`
