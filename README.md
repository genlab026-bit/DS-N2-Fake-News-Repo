**How Much of ISOT's 99 Percent Is Real?**  
Code, split files and results for the paper:  
***How Much of ISOT's 99 Percent Is Real? A Leakage-Controlled, Per-Topic Comparison of TF-IDF + Linear SVM and DistilBERT for Fake News Detection***  
   
   
**What this project does**  
Models trained on the ISOT Fake News dataset usually score about 99 percent accuracy. This project checks how much of that score is still there once the dataset's known shortcuts are removed:  
1. **Subject column.** The `subject` column alone gives the label away. A logistic regression on `subject` only gets **100.0 percent** accuracy without reading the text, so `subject` is never used as a model input.  
2. **Duplicates.** We remove 1,133 near-empty texts, 5,745 exact duplicates and 2 articles from one near-duplicate group that had both labels (**44,898 → 38,018 articles**). Near-duplicates (MinHash, Jaccard ≥ 0.80) always stay in the same split. In the usual random split, **21.8 percent** of test articles have an exact or near copy in the training set.  
3. **Source markers.** We strip markers such as the `CITY (Reuters) –` dateline and image-credit lines from both classes.  
We compare a tuned **TF-IDF + Linear SVM** and a fine-tuned **DistilBERT** on the same split files. Every result has a bootstrap 95% confidence interval and raw error counts. Model pairs are compared with exact McNemar tests. All analysis choices were fixed in advance in [`PRE_ANALYSIS_PLAN.md`.](PRE_ANALYSIS_PLAN.md "PRE_ANALYSIS_PLAN.md")  
**Main results (test sets)**  
  
|  |  |  |  
| - | - | - |  
| **Protocol** |  **TF-IDF + Linear SVM** |  **DistilBERT (seed 42)** |  
| R: standard random split, raw data |  99.71% (13 errors / 4,490) |  99.96% (2 errors / 4,490) |  
| C: clean (de-duplicated, grouped, markers stripped) |  99.26% (95% CI 99.00–99.53; 28 errors / 3,797) |  99.60% (95% CI 99.39–99.76; 15 errors / 3,797) |  
  
   
- **Primary outcome** (fixed in advance): DistilBERT drops by only **0.35 percentage points** (95% CI 0.14 to 0.56) from R to C. That is far below the 5-point threshold, so decision rule **Branch B** applies: the reported accuracy is largely robust to these controls.  
- **DistilBERT vs SVM on C:** not significant for the pre-specified seed 42 (exact McNemar p = 0.060). In a post hoc check, seeds 43 and 44 were significantly better than the SVM. Mean over three seeds: 99.74 ± 0.11%.  
- **Per topic** (four topics found by LDA in the article text): no significant difference between the models after Holm correction.  
- **Leave one topic out** (SVM): training without a topic costs at most about one percentage point on that topic (significant after Holm correction only for T0).  
- **Temporal split** (SVM): balanced accuracy 0.990, close to 0.992 on C.  
- **Cost:** the SVM is about **117× smaller** and, on our hardware, **about 4.3× faster** per article at batch size 1 (2.7× at batch size 32) (CPU for the SVM, T4 GPU for DistilBERT).  
- **Errors:** 18 of the SVM's 19 missed fake articles imitate wire-style reporting; 10 of DistilBERT's 15 errors are real articles in the "other" category, and for 7 of them no clear cause was found. Labels were confirmed by one author (no second rater).  
- **What the models use:** the word attributions suggest that both models rely mainly on the writing style of the two sources (Reuters vs. the fake-news sites), for example *said* and weekday names for real news. High ISOT accuracy therefore shows that the sources are **easy to tell apart**. It does not show that the models detect false content.  
See the paper for full tables, per-topic results, token attributions and the error analysis.  
**Repository layout**  
```  
notebooks/  
   nb01_data_audit_clean_split.ipynb   # audit, cleaning, near-duplicates, splits  
   nb02_topics_lda.ipynb               # text-derived topics (LDA, K = 4)  
   nb03_svm.ipynb                      # subject-only baseline; TF-IDF + Linear SVM: Optuna tuning, all protocols, cost  
   nb04_distilbert.ipynb               # DistilBERT: LR selection, protocols C (seeds 42/43/44) and R, cost  
   nb05_attribution_errors.ipynb       # SVM and DistilBERT (integrated gradients) attributions, error tags  
   nb06_evaluation.ipynb               # all test metrics, bootstrap CIs, McNemar tests, Branch decision  
 src/  
   make_figures.py      # draws paper Figures 1-8 from the result files  
   loto_compare.py      # recomputes Table 14 (leave-one-topic-out: CIs, exact McNemar, Holm)  
 figure_inputs/         # copies of the result files the two scripts read (predictions, training logs,  
                        # attribution tables, topic x subject counts, random-split leakage); no article text  
 Results/  
   nb01/   # data audit, split checks, leakage of the random split, removed rows, split ID files (uid only)  
   nb02/   # LDA topic selection, topic summary and top words, topic x subject table, topic per article  
   nb03/   # SVM tuning (Optuna trials), validation scores, cost, environment, predictions of all SVM models  
   nb04/   # DistilBERT learning-rate check, run summary, cost, environment, predictions, training curves  
   nb05/   # word attribution of both models (top words per topic and label), overlap, IG settings  
   nb06/   # main and per-topic test metrics, McNemar, decision (Branch A/B), seeds, leave-one-topic-out, cost, post-hoc error tags, self-check  
   extra/  # loto_compare.csv/.json (Table 14), figure_values.json (every number drawn in the figures),  
           # errors_labelled.csv and error_categories.json (author-confirmed error categories, Table 16; no article text)  
   run_log.csv   # one line per Kaggle run, incl. repeated runs and which run each later notebook used  
 figures/   # fig01-fig08 as used in the paper (PNG 300 dpi + PDF) and captions.json, made by src/make_figures.py  
 scripts/  
   download_isot.sh   # downloads the ISOT data from Kaggle (not redistributed here)  
 PRE_ANALYSIS_PLAN.md   # analysis plan, locked 2026-12-10 before any model was trained (SHA-256 7de85c78...)  
 LICENSE  
   
```  
No result file in this repository contains article text: predictions and splits refer to articles only by `uid`. (A few printed outputs inside the notebooks show example article titles.)  
**Data**  
The ISOT data are **not** included in this repository. Download them with `bash scripts/download_isot.sh` (needs a Kaggle API token), or by hand from Kaggle:  
   
 **Fake and Real News Dataset** — `clmentbisaillon/fake-and-real-news-dataset`, version 1  
   
 ([https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset, licence CC BY-NC-SA 4.0).](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset "https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")  
The dataset was introduced by Ahmed, Traore and Saad (2017, 2018). Note: the Kaggle page lists 23,502 fake articles, but `Fake.csv` loads as 23,481 rows; all counts here use the loaded rows.  
**How to reproduce**  
Everything was run in **Kaggle notebooks**. Run the notebooks in this order (times are from our run). Each notebook takes the saved output of the earlier notebooks as input (**+ Add Input → Your Work → Notebooks**).  
  
|  |  |  |  |  |  
| - | - | - | - | - |  
| **Step** |  **Notebook** |  **Hardware** |  **Inputs** |  **Approx. time** |  
| 1 |  nb01: audit, cleaning, splits |  CPU |  Kaggle dataset + analysis plan |  \~1.5 min |  
| 2 |  nb02: LDA topics |  CPU |  Notebook 1 |  \~17 min |  
| 3 |  nb03: TF-IDF + Linear SVM |  CPU (4 cores) |  Notebook 1 (nb03 rebuilds the Notebook 2 topics itself) |  \~63 min |  
| 4 |  nb04: DistilBERT |  GPU T4, Internet on |  Notebook 1 |  \~51 min |  
| 5 |  nb05: word attribution |  GPU T4 |  Notebooks 1, 3, 4 |  \~7 min |  
| 6 |  nb06: evaluation |  CPU |  Notebooks 1-4 and Notebook 5's attribution files |  \~2 min |  
  
   
For each notebook use **Save Version → Save & Run All**. Seeds are fixed (42; 43 and 44 for the extra DistilBERT seeds). Results are seeded, but small GPU differences between runs are possible: training times change from run to run, and DistilBERT outputs may differ slightly.  
**Paper figures and Table 14** (a few seconds, any computer with Python, NumPy, pandas, SciPy and matplotlib), from the repository root:  
```  
python src/loto_compare.py    # Table 14 -> Results/extra/loto_compare.csv  
 python src/make_figures.py    # Figures 1-8 -> figures/, numbers -> Results/extra/figure_values.json  
   
```  
nb06 also draws figures of its own; these were exploratory and are not the ones in the paper.  
**Environment** (from the notebook logs):  
- CPU notebooks: Python 3.13.18, scikit-learn 1.6.1, Optuna 5.1.0, NumPy 2.1.3, pandas 2.3.3  
- GPU notebooks: Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, Transformers 5.20.2, one NVIDIA Tesla T4    

**Licence**  
Code: MIT (see `LICENSE`). The ISOT data keep their own licence (CC BY-NC-SA 4.0) and are not redistributed here.  
