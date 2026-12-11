# Txt_lab — Classifying arXiv AI papers by technique

Project for the TM&S course 2026-27 (prof. Marco Viviani). We study about 642,000 arXiv papers on artificial
intelligence (2015-2026) and classify each paper, from its **title and abstract**, into the technique it
belongs to. Topic modeling over time and a benchmark on a public dataset complete the project.

> **Status: work in progress.** Classification, final test, explainability (bonus) and the analysis of the
> performance drop are done. Topic modeling over time, the benchmark on a public dataset and the report are still to do.

## The task

Seven technique classes, built from the arXiv category codes with a deterministic rule (`src/label_mapping.py`):

| Class | arXiv categories (examples) |
|---|---|
| General ML/AI | only generic categories: `cs.AI`, `cs.LG`, `stat.ML`, `cs.NE` |
| Computer Vision | `cs.CV`, `eess.IV` |
| Natural Language Processing | `cs.CL` |
| Robotics | `cs.RO` |
| Speech & Audio | `cs.SD`, `eess.AS` |
| Information Retrieval & RecSys | `cs.IR` |
| Multi-Agent Systems | `cs.MA` |

Rule: if the primary category is a specific technique, that is the label; otherwise the first specific technique
among the other categories; otherwise General ML/AI. About 7% of the papers have more than one technique
(kept in `technique_labels`, used for the strict/lenient evaluation). General ML/AI is therefore a *residual*
class: "no specific tag". This explains many of the errors (see Findings).

## Data

The data are **not in the repository** (size). They are downloaded with the official arXiv API by notebook 01
(papers with at least one of `cs.AI`, `cs.LG`, `stat.ML`, `cs.CL`, `cs.CV`, `cs.RO`, `cs.NE`, primary or cross-listed)
and stored in Google Drive (`Txt_lab_data`). `data/sample/` has a small sample of two weeks of papers.

After cleaning (exact and near-duplicate abstracts, withdrawn papers, very short abstracts) the data are split
**by year**:

| Split | Years | Papers |
|---|---|---|
| Train | 2015-2024 | 408,449 |
| Validation | 2025 | 113,145 |
| Test | 2026 (until the download date, October) | 120,762 |

A variant of the training set caps every class at 40,000 papers (169,424) and is used for the first comparisons.

## Method and rules we follow

- **Main metric:** macro-F1 (the classes are very unbalanced). Accuracy is reported as a second figure.
- **Model selection only on the validation year.** The **test year is used once**, at the end, with the final models.
- **Significance:** paired bootstrap on the differences between models (95% intervals).
- **Ambiguous papers:** the 7,245 validation papers with more than one technique are evaluated with a *strict* reading
  (only the assigned label is correct) and a *lenient* one (any of their techniques is correct).
- **Resources:** every notebook measures time and memory of fit and prediction, and the hardware.
- **Class imbalance:** class weights (square root of the balanced ones) and a correction of the class priors, chosen on validation.

## Repository

### Notebooks (in order; all run on Google Colab, data in Drive)

| Notebook | Content |
|---|---|
| `01_download_and_build_dataset` | download of the abstracts, cleaning, dataset table |
| `02_cleaning_and_splitting` | duplicates, labels, temporal split, capped training set |
| `03_preprocessing_and_lengths` | cleaning, token lengths for the transformers, stop words, normalization |
| `04_sparse_models_and_word2vec` | TF-IDF (LinearSVC, logistic regression, Complement Naive Bayes), Word2Vec trained on our corpus with several classifiers |
| `05_frozen_embeddings` | frozen encoders (bge, SPECTER2) with logistic regression, LinearSVC, MLP, k-NN, Random Forest |
| `06_finetuning_transformers` | fine-tuning of SciBERT and ModernBERT (checkpoints and resume for Colab) |
| `07_priors_final_models_test` | prior correction, retraining of the finalists on train+validation, test |
| `08_xai` | explainability (bonus): word-level explanations of TF-IDF+LinearSVC and SciBERT on the validation year |
| `09_drift` | why the score drops from validation to test: class shares, tags, monthly score, new words, rolling origin |

### Code (`src/`)

| Module | Content |
|---|---|
| `arxiv_ai_dataset.py`, `arxiv_taxonomy.py` | download and arXiv category taxonomy |
| `duplicates.py`, `splitting.py` | duplicates and temporal split |
| `label_mapping.py` | technique and domain labels |
| `preprocessing.py` | text cleaning, stop words, stemming/lemmatization |
| `models.py`, `embeddings.py` | sparse and dense models, frozen encoders |
| `finetune.py` | fine-tuning loop (mixed precision, checkpoints, resume) |
| `evaluation.py`, `runs.py` | metrics, bootstrap, strict/lenient evaluation, run store |
| `priors.py` | class priors and their correction |
| `xai.py` | occlusion importances, deletion test, agreement |
| `resources.py` | time and memory measurements |

### Running

1. Open the notebooks in Colab with the badge at the top of each one; they mount Drive and clone this repository.
2. Run them in order. Notebooks 01-02 build the data in `Txt_lab_data/`; the others read from it and write
   their results in `Txt_lab_data/results/<notebook>/`. Fine-tuning needs a GPU (a free T4 is enough); the others do not.
3. Python >= 3.9 (tested with 3.13). Packages in `requirements.txt`. The last cell of every Colab notebook runs
   `drive.flush_and_unmount()`.
4. Test scores are only computed in notebook 07, behind the switch `TEST_UNLOCK`.

## Results

Macro-F1 on the **validation year (2025)**, models trained on the whole training set (2015-2024):

| Model | Macro-F1 |
|---|---|
| SciBERT (fine-tuned) | 75.29 |
| TF-IDF + LinearSVC | 75.09 |
| TF-IDF + logistic regression | 74.74 |
| bge embeddings + logistic regression | 73.51 |
| SPECTER2 embeddings + logistic regression | 71.63 |

With the capped training set the best models are: TF-IDF + LinearSVC 73.79, bge + LinearSVC 72.57, Word2Vec + MLP 71.47;
SciBERT 73.10 and ModernBERT 72.96 (capped); Random Forests and Complement Naive Bayes are the weakest families.

- SciBERT and TF-IDF + LinearSVC are **not significantly different** (difference 0.20, interval -0.64 / +0.24); the simple model is much cheaper (minutes on a CPU against a GPU for the transformer).
- Using the whole training set matters more than the model: the capped versions lose about 2 points.
- The correction of the class priors gives no gain, not even with the true priors of the validation year (all λ = 0).

**Test year (2026)**, finalists retrained on train+validation, test used once:

| Model | Macro-F1 | Accuracy |
|---|---|---|
| TF-IDF + LinearSVC | 70.84 | 80.67 |
| bge + logistic regression | 69.28 | 79.65 |

The difference between the two is significant (1.56 points). SciBERT is not evaluated on the test (see notebook 07).

## Findings

- **The simple model is as good as the transformer.** The task is driven by vocabulary (explanations in notebook 08 show that few words decide), and the
  main limit comes from the labels, not from the models: the two models make the same mistakes.
- **General ML/AI is a residual class.** The most frequent errors are General ↔ NLP and General → Computer Vision: many papers on language models have only
  `cs.LG`/`cs.AI` (no `cs.CL`). Papers whose primary category is `cs.CL` are classified well (8% error), those where `cs.CL` is only a secondary
  category are ambiguous (about 30% error).
- **The explanations are faithful.** Removing the 10 words judged most important changes the predicted class for 53% (TF-IDF) and 39% (SciBERT) of the papers, against 2-4% with random words.
- **The score drops with time** (rolling origin, TF-IDF + LinearSVC trained on all earlier years): macro-F1 is stable around 79 for the test years 2021-2023, then 78.1 (2024), 75.1 (2025), 70.8 (2026). The drop is concentrated in the classes tied to language models and agents
  (NLP, General, Multi-Agent, IR); Computer Vision and Robotics are stable. New words explain very little: what changes is the frequency and the use of known words (for example `agentic`, `grpo`, `rollout`).

## Limitations

- The test year is not complete (until October 2026).
- Embedding models were trained with logistic regression on the whole training set; LinearSVC on the whole training set did not fit in the memory of the free Colab.
- ModernBERT was only fine-tuned with the capped training set.
- Explanations and drift analyses are descriptive: they use the validation year (08) and the test year (09) to understand results, and change no choice.
- Resource measurements come from machines of different types (free Colab), so times are indicative.

## Authors

Ilaria Cesa and a teammate, TM&S 2026-27.
