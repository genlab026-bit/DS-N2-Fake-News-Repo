# PRE-ANALYSIS PLAN (PAP)

**Project:** How much of the 99% is real? A leakage-controlled, per-topic evaluation of TF-IDF + Linear SVM and DistilBERT on the ISOT fake news dataset
**Version:** v0.2 (10 Dec 2026). Platform: Kaggle notebooks. Time budget: one week.
**Lock:** the SHA-256 fingerprint of this file and the UTC time are saved by Notebook 1 in `results/pap_lock.json` before any model is trained. The file will also be committed to the GitHub repository [REPO URL] later; the hash goes into the paper's Section 3.7.

> **Rule of this file.** Everything below is fixed BEFORE any test set is evaluated.
> Each test set is used ONCE for final numbers. Any change after a test result is seen
> goes into the **Deviation log** (Section 14) and is labelled "post-hoc / exploratory" in the paper.

---

## 1. Research questions

- **RQ1 (Leakage).** How much does test accuracy change when we move from the standard random split on raw ISOT to a clean protocol (duplicates and near-duplicates removed, group-based split, source markers stripped)?
- **RQ2 (Per-topic).** Under the clean protocol, does performance differ across topics found from the article text, and does the SVM-vs-DistilBERT gap differ by topic?
- **RQ3 (Robustness).** How do both models perform under (a) a temporal split and (b) leave-one-topic-out (SVM only)?
- **RQ4 (Signals).** Which words drive each model's decisions per (topic, label) group, and how much do the two models' top words overlap?
- **RQ5 (Cost).** What does each model cost to train and run (time, memory, size)?

## 2. Data

- **Source:** ISOT Fake News dataset (Ahmed, Traore and Saad), files `True.csv` and `Fake.csv`, downloaded by `scripts/download_isot.sh`. We do not redistribute the data. We release code and split ID files only.
- **Labels:** `fake = 1` (positive class everywhere), `real = 0`.
- **Row ID:** `uid = "R_<row>"` for True.csv and `"F_<row>"` for Fake.csv (0-based row index in the original file). Every later file refers to rows by `uid` only.
- **The original CSV files are never modified.** All cleaning writes new files.

## 3. Columns used and not used

| Column | Used as model input? | Used for anything else? |
|---|---|---|
| title | Yes (title + " " + text) | Duplicate detection |
| text | Yes | Duplicate detection, topics |
| subject | **Never** | Description only (Table 1/2) and the subject-only baseline |
| date | **Never** | Temporal split only |

**Reason:** the subject values for real articles (politicsNews, worldnews) and fake articles (six other values) are expected to be completely separate. A subject-only classifier is therefore expected to be perfect. We confirm this with a cross-tabulation and a subject-only logistic regression (Protocol S) and do not use subject anywhere else.

## 4. Cleaning (fixed order; every removed row is logged)

All removed rows go to `results/removed_rows.csv` with columns `uid, label, reason, group_id`. After each step we save the real/fake counts to `results/data_audit.json`.

1. **Normalise (for matching only).** Lowercase, remove URLs, remove punctuation, collapse whitespace. Models train on the original text, not this copy.
2. **Short/empty texts.** Remove rows whose `text` has fewer than **20 words** after normalisation. Reason code: `short_text`.
3. **Exact duplicates.** Hash (SHA-1) of normalised title + text.
   - Same label: keep the row with the smallest `uid` order (True rows first, then Fake, by row index). Reason code: `exact_dup`.
   - Different labels: remove ALL copies. Reason code: `label_conflict`.
4. **Near-duplicates.** MinHash LSH on word 5-gram shingles of the normalised text, 128 permutations, Jaccard threshold **0.80**, seed 42 (library `datasketch`). Near-duplicate pairs are joined into groups (connected components).
   - Groups with only one label: **all members are kept**. They share a `group_id` and always go to the same split.
   - Groups with both labels: all members removed. Reason code: `nd_label_conflict`.
   - **Threshold check (done on train data only, before any model runs):** we read 50 random pairs with estimated Jaccard between 0.80 and 0.90 and record how many are true copies in `results/nd_manual_check.csv`. The threshold stays at 0.80 whatever this check shows; the result is reported as a precision estimate.
5. **Source markers (Clean protocol only).** Applied the same way to real AND fake rows:
   - a leading dateline of the form `CITY (Reuters) -` (and variants with several cities or a slash);
   - every remaining occurrence of the word `Reuters` (any case);
   - fake-side credit lines: `Featured image via/by/credit ...`, `image/photo via/by/credit ...`, `21st Century Wire`, `Getty Images`.
   (Bylines are rare in ISOT and are not stripped.)
   The exact regular expressions are in `src/strip_sources.py`, saved in the commit with this file. We report how many real and fake rows were changed.

**Class balance policy (no undersampling).** We keep the natural real/fake ratio after cleaning. We **do not** delete data to balance classes. We report balance at every step. Imbalance is handled in the models (Section 7) and the metrics (Section 8) instead.

## 5. Protocols (datasets + splits)

All splits: 80 / 10 / 10 (train / validation / test), seed 42, saved as `splits/<protocol>/{train,val,test}_ids.csv`. **Both models use the same split files.**

| Code | Name | Data | Split method | Role |
|---|---|---|---|---|
| **S** | Subject-only baseline | Raw 44,898 rows | Same as R | Shows the subject column alone gives the label |
| **R** | Random (literature-style) | Raw rows, no cleaning | Stratified random by label | Comparison with prior work |
| **D** | De-duplicated | After steps 1–4 | Stratified **group** split (`StratifiedGroupKFold`, 10 folds, shuffle, seed 42: fold 0 = test, fold 1 = val, folds 2–9 = train) | Effect of duplicates alone |
| **C** | **Clean (main)** | D + step 5 (source markers stripped) | Same split IDs as D | **Main result** |
| **T** | Temporal | C rows with a valid date inside the date range covered by BOTH classes | Sort by group's earliest date: first 80% train, next 10% val, last 10% test (whole groups stay together) | Robustness to time |
| **L** | Leave-one-topic-out | C | Train = C-train minus topic k; test = C-test articles of topic k | Robustness to topic shift (SVM only) |

**Leakage measurement for R.** For each R test article we record whether it has an exact or near duplicate (Section 4 rules) in R train. We report the share overall and by class.

**Split checks (automatic, must all pass before training):** sizes add up; no `uid` in two splits; no `group_id` in two splits (D, C, T); class share per split within ±1 percentage point of the full set (D, C); test IDs never used in tuning.

## 6. Topics (from the text, not from the subject column)

- **Method:** LDA (scikit-learn `LatentDirichletAllocation`, seed 42, `learning_method="batch"`) on **Clean-protocol training texts only**. Labels are not used.
- **Features:** `CountVectorizer(stop_words="english", min_df=10, max_df=0.5, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")`.
- **Number of topics K:** chosen from {4, 5, 6, 7, 8} by the highest mean UMass coherence of the top-10 words per topic, computed on the training texts.
- **Assignment:** each article (train, val, test) gets the topic with the highest probability.
- **Minimum size:** a topic is analysed on its own only if the C test set has **at least 30 real AND 30 fake** articles in it. Smaller topics are merged into one group called "Other".
- **Names:** each topic is named from its top-10 words plus reading 20 random training articles of that topic. Names are labels for the reader only and do not change any analysis.
- **Proxy check:** we report the fake share of every topic. A topic with more than 95% of one class is flagged as "near single-class", and its per-topic accuracy is reported but not interpreted as a topic effect.
- **Secondary view (description only):** the per-topic results are also shown grouped by the original subject column, with a clear caveat that subject is label-confounded.

## 7. Models and tuning

### 7.1 Protocol S: subject-only logistic regression
One-hot `subject` → `LogisticRegression(C=1.0, solver="liblinear", class_weight="balanced")`. No tuning.

### 7.2 TF-IDF + Linear SVM
- Pipeline: `TfidfVectorizer(stop_words="english", lowercase=True)` → `LinearSVC(class_weight="balanced", max_iter=10000)`.
- **Optuna, 30 trials, TPE sampler seed 42**, objective = **validation macro-F1**. Search space:
  - `ngram_range` ∈ {(1,1), (1,2), (1,3)}
  - `sublinear_tf` ∈ {True, False}
  - `min_df` ∈ {1, 5, 10}
  - `max_features` ∈ {None, 50000, 100000}
  - `C` log-uniform in [0.01, 100]
- Tuned separately on the D and C train/val splits. R and T reuse the C settings. L reuses the C settings.
- Final model: refit on train only (validation is not added to training).

### 7.3 DistilBERT
- `distilbert-base-uncased`, linear head on [CLS], input = title + " " + text, **max length 256 tokens** (head truncation), fp16 on GPU.
- **Tuning (reduced for the one-week budget):** 3 runs, learning rate ∈ {2e-5, 3e-5, 5e-5}; fixed batch size 16, warm-up ratio 0.1, weight decay 0.01. Each run trains **1 epoch on a 30% stratified random sample of C-train** (seed 42) and is scored on the full C validation set (macro-F1). The best learning rate is used.
- **Final training:** best settings, up to **4 epochs**, **early stopping patience 1** on validation loss, best checkpoint by validation loss.
- **Seeds:** protocol C is trained with seed **42**; seeds 43 and 44 are added only if GPU time allows, and this is decided before any test set is evaluated. Protocol R is trained once (seed 42) with the C settings. Protocols D and T are run for the SVM only (compute budget).
- **Class weights:** plain cross-entropy if the minority class is at least 40% of C-train; otherwise weighted cross-entropy with inverse-frequency weights. (Decided from C-train counts before any training.)
- Checkpoints are saved to the Kaggle working folder after every epoch.
- Protocol L is **not** run for DistilBERT (compute budget). This is stated as a limitation.

## 8. Metrics and statistics

- **Positive class = fake** in every metric.
- Per model and protocol: accuracy, precision, recall, F1 (fake), macro-F1, balanced accuracy, MCC, ROC-AUC, PR-AUC, the confusion matrix, and **raw error counts**.
- **Uncertainty:** percentile bootstrap 95% CI on the test set, **1,000 resamples**, seed 42. Differences between models or protocols use the paired bootstrap (same resampled indices).
- DistilBERT on C: we also report mean ± SD across the 3 seeds. Tests and CIs use seed 42; the other two seeds show stability.
- **Model comparison (same test articles):** exact McNemar test (binomial on discordant pairs). Per-topic McNemar tests are corrected with **Holm** across topics (α = 0.05).
- **Per-topic results:** the same metrics plus n (real, fake) and error counts. With fewer than 10 errors in a topic, we report counts and do not interpret percentages.

## 9. Primary outcome and decision rule (Branch A / Branch B)

- **Primary outcome:** DistilBERT accuracy drop Δ = Acc(R) − Acc(C), seed 42, with a **percentile bootstrap 95% CI**. R and C have different test sets, so each test set is resampled independently (1,000 times, seed 42) and Δ is computed for each resample.
- **Branch A ("standard ISOT accuracy is materially inflated")** if Δ ≥ **5.0 percentage points** AND the lower CI bound of Δ is > 0.
- **Branch B ("standard ISOT accuracy is largely robust to these controls")** otherwise.
- The same Δ is reported for the SVM, but the branch is decided by DistilBERT only (as in the draft).
- **Openly stated expectation:** a recent preprint (Verma 2026, arXiv:2609.25006) reports a drop of about 1.2 F1 points for its controls on a random split. Branch B is therefore the more likely outcome. We fix the 5.0-point threshold now and will not change it.
- Secondary outcomes (reported, no branch decision): Acc(R) − Acc(D), Acc(D) − Acc(C), Acc(C) − Acc(T), SVM Acc(C) − Acc(L) per topic.
- Naming: "Branch A / Branch B" is used everywhere (Sections 3, 5 and appendices).

## 10. Token attribution

- **SVM:** for each (topic, label) group of C-test articles: mean over the group's articles of (SVM weight × TF-IDF value) for each feature. Top 10 per direction. These are **margin contributions, not log-odds**.
- **DistilBERT:** Captum Integrated Gradients on the seed-42 C model, baseline = [PAD] embeddings, **32 steps**, on **100 articles per (topic, label) group** (random, seed 42; all articles if fewer). Word-pieces merged into whole words by summing; [CLS], [SEP] and padding excluded. A word's score = mean attribution over the articles where it appears, counting only words that appear in at least 5 articles of the group.
- **Overlap:** size of the intersection of the two models' top-10 lists per group, and Jaccard.

## 11. Error analysis (Protocol C, seed 42)

- **Sample:** all errors if a model has fewer than 50; otherwise 50 random errors (seed 42).
- **Automatic tags:** `short` (under 50 words), `residual_source` (any remaining agency name or dateline pattern), `truncated` (longer than 256 tokens), `near_dup_group` (member of a near-duplicate group).
- **Manual categories (fixed now):** (1) fake article copying wire-style reporting, (2) real article with opinion or emotional tone, (3) satire or obvious joke, (4) very little content (list, caption, tweet embed), (5) other. Labelled by the first author; 20% re-labelled by a second person if available, and agreement (Cohen's kappa) is reported.

## 12. Cost measurement

- Hardware, OS, Python and library versions recorded automatically to `results/env.json`.
- Training wall time (whole run) for each final model.
- Inference latency on 1,000 C-test articles at batch size 1 and 32: **3 warm-up runs + 10 timed runs**, mean ± SD (ms per article).
- Peak GPU memory (`torch.cuda.max_memory_allocated`) and peak CPU memory.
- Model size on disk (MB).

## 13. Reproducibility

- Seeds: Python, NumPy, PyTorch, Transformers, Optuna = 42 (plus 43 and 44 for DistilBERT seeds). Results are seeded, but **minor GPU nondeterminism is possible**.
- Every run writes a log line to `results/run_log.csv` (time, notebook, protocol, model, seed, plan SHA-256, output files).
- One command (`run_all.sh`) reproduces every table and figure from the split ID files.

## 14. Deviation log

| Date | What changed | Why | Seen test results before the change? | Labelled in paper as |
|---|---|---|---|---|
| — | — | — | — | — |

## 15. Changes from the earlier draft protocol (made before any results; not deviations)

1. The "subject-balanced" protocol (mapping subjects to Politics / World News and undersampling) is **replaced**. Subject is excluded from inputs in every text model, so balancing by subject does not remove any input leakage. It would also delete the "News" articles and reduce sample size. Per-topic analysis now uses text-derived topics present in both classes.
2. Hyperparameter values in the draft's tables are replaced by tuning results (Optuna for the SVM, a 3-value learning-rate check for DistilBERT). Early-stopping patience changed from 3 to 1 (it must be shorter than the epoch budget). DistilBERT max length 512 → 256 (compute).
3. Fisher's exact test → exact McNemar with Holm correction. "±" values come from bootstrap CIs and seeds, not from cross-validation.
4. "First to document the subject confound" is removed: prior work already reports it (to be cited after reference verification).
