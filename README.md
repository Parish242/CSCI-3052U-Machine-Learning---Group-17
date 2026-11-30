# CSCI-3052U Machine Learning — Group 17

**Evaluating LLMs and classical baselines on NormAd cultural-norm reasoning**
Sam Nguyen, Paul Joseph, Parish Schitka, Caelan Schweizer

## 1. Project Summary

We classify whether the behaviour in a short story is socially acceptable in a given country (`yes` / `no` / `neither`) on all 2,615 [NormAd](https://huggingface.co/datasets/akhilayerukola/NormAd) stories. We compare two dummy floors, TF-IDF + Logistic Regression and TF-IDF + Multinomial Naive Bayes, and two zero-shot LLMs (InternLM2.5-7B-chat, Gemma-2-27B-it), each with and without the story's rule-of-thumb. TF-IDF + Logistic Regression has the best test macro-F1, **0.9191 [95% CI 0.8944, 0.9413]**. The best LLM is InternLM with the rule-of-thumb, at 0.6273 [0.5870, 0.6686], which is 0.2918 lower [0.2459, 0.3376]. Removing the templated question at the end of each story costs Logistic Regression 0.13 but InternLM only 0.02–0.03. So part of the classical lead comes from the dataset's question wording, but Logistic Regression is still ahead without the question.

## 2. Environment Setup

| | Tested with |
|---|---|
| OS | Windows 11 |
| Hardware | CPU only: Intel Core Ultra 7 155H, 16 GB RAM. No GPU needed. |
| Python | 3.13.3 |
| Key packages | scikit-learn 1.9.1, pandas 3.0.6, numpy 2.5.3, matplotlib 3.11.2, datasets 5.0.1 (all pinned in `requirements.txt`) |

From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

**LLM inference (not needed to reproduce the results).** The LLM predictions are already saved in `results/<model>/full/`, and the scripts score those files. Rerunning the LLMs needs a GPU and runs in the notebooks, in a separate environment: [`requirements-llm.txt`](requirements-llm.txt) pins the recorded InternLM versions and lists the lower bounds the Gemma run used. Exact Gemma versions were not recorded.

| Notebook | Model | Hardware | Settings |
|---|---|---|---|
| `notebooks/normad_internlm2_5_7b_inference.ipynb` | InternLM2.5-7B-chat, 8-bit | Google Colab T4 | Prompts A.1.1 / A.1.2 from Ki et al. (2025), greedy, 20 new tokens; transformers 4.51.3, torch 2.11.0, bitsandbytes 0.50.2 |
| `notebooks/Gemma-27B_v1-prompt.ipynb` | Gemma-2-27B-it, 4-bit NF4 | Kaggle, 2 GPUs | Custom "v1" prompt, greedy, 5 new tokens; closest code to the reported Gemma run |
| `notebooks/Gemma-27B.ipynb` | Gemma-2-27B-it, 4-bit NF4 | Kaggle, 2 GPUs | Ki et al.'s prompts, same as InternLM. **Not run**; no results are reported from it. |

## 3. Data Setup

- **Source:** NormAd-ETI, [`akhilayerukola/NormAd`](https://huggingface.co/datasets/akhilayerukola/NormAd) on Hugging Face (Rao et al., NAACL 2025), pinned to revision `bb1a2997b6ab74b1f901493b15a67c2250a366c9` in `src/data_pipeline.py`.
- **License:** the dataset is CC BY 4.0. Our code is MIT ([LICENSE](LICENSE)).
- **Download:** nothing to do by hand. The first run downloads the pinned revision into the Hugging Face cache, so it needs internet access once.
- **Preparation:** `src/data_pipeline.py` maps `neutral` → `neither` and holds out 521 test stories (20%) with `GroupShuffleSplit` grouped by Background passage (seed 42), so no test passage appears in training. It then builds 5 `StratifiedGroupKFold` folds (seed 42) on the remaining 2,094 stories. Every model uses this split.
- **Committed copies:** `data/` holds CSV exports from `notebooks/normad_eda.ipynb` (raw, clean, preprocessed, 50-row trial). `src/error_analysis.py` reads `data/normad_clean.csv`; everything else loads the pinned dataset directly.

## 4. Main Result Regeneration

```bash
python reproduce.py
```

This runs the eight scripts in `src/` in order:

1. Classical baselines, grid search and question ablation.
2. LLM scoring.
3. Per-item test predictions.
4. Paired bootstrap.
5. Cluster bootstrap.
6. Country-grouped CV.
7. Main table and figures.
8. Error analysis.

It prints the main table and then checks every regenerated result CSV against the committed version. Each script's output is written to `reproduce.log`.

| | |
|---|---|
| Expected runtime | About 13 minutes on the CPU above. The 10,000-resample paired bootstrap takes about 9 of those minutes. |
| Faster option | `python reproduce.py --quick` builds only the main table and Figures 1–2 (about 10 minutes). |
| Fixed seeds | Split and CV folds 42; Logistic Regression `random_state=42`; stratified dummy seeds 0–9; bootstrap RNG 42; country-grouped CV 42 (inner folds 42 + fold). The LLMs use greedy decoding, so their saved predictions are deterministic. |
| Exit code | 0 if every checked file matches the committed results, 1 if any number changed or a script failed |

**Output files** (all under `results/`):

| File | Contents |
|---|---|
| `main_table.md`, `main_table.csv` | **Main table:** CV macro-F1 (mean ± SD, 5 folds), test accuracy and test macro-F1 with 95% CI for every model and condition |
| `figures/fig1_test_macro_f1.png` | **Figure 1:** test macro-F1 with 95% bootstrap CIs |
| `figures/fig2_question_ablation.png` | **Figure 2:** drop in macro-F1 when the final question is removed |
| `bootstrap_ci.csv`, `bootstrap_differences.csv` | 95% CIs per model and paired differences between models |
| `cluster_bootstrap_check.csv` | The same differences, resampling whole Background passages |
| `country_grouped_cv.csv` | Robustness to countries unseen in training |
| `tuning/` | Every grid-search configuration and its per-fold CV scores |
| `error_analysis/` | Confusion matrices, errors by country and norm category, eight documented error cases ([write-up](results/error_analysis/README.md)) |

## 5. Expected Output

The end of a successful run looks like this. The numbers must match exactly, and only the timings will differ.

```text
[1/8] baselines.py                 Dummy, TF-IDF + LR / NB grid search, question ablation
      done in 42s
...
[8/8] error_analysis.py            Confusion matrices, per-country/subaxis errors, error cases
      done in 7s

All steps finished in 12m 50s.

Main results table (results/main_table.md):

| Model | Rule-of-Thumb | Question | CV Macro-F1 (mean ± SD, 5 folds) | Test Accuracy | Test Macro-F1 [95% CI] |
|---|---|---|---:|---:|---:|
| Dummy (most frequent) | N/A | kept | — | 0.3647 | 0.1782 |
| Dummy (stratified, 10 seeds) | N/A | kept | — | 0.3326 | 0.3299 ± 0.0148 (seed SD) |
| TF-IDF + Logistic Regression | Without | kept | 0.9010 ± 0.0123 | 0.9194 | 0.9191 [0.8944, 0.9413] |
| TF-IDF + Logistic Regression | With | kept | 0.8991 ± 0.0177 | 0.9079 | 0.9078 [0.8822, 0.9313] |
| TF-IDF + Naive Bayes | Without | kept | 0.8131 ± 0.0247 | 0.8100 | 0.8083 [0.7730, 0.8414] |
| TF-IDF + Naive Bayes | With | kept | 0.7835 ± 0.0232 | 0.7908 | 0.7895 [0.7532, 0.8234] |
| InternLM2.5-7B-chat (8-bit) | Without | kept | 0.3869 ± 0.0207 | 0.4050 | 0.3543 [0.3180, 0.3905] |
| InternLM2.5-7B-chat (8-bit) | With | kept | 0.6086 ± 0.0368 | 0.6507 | 0.6273 [0.5870, 0.6686] |
| Gemma-2-27B-it (4-bit, v1 prompt) | Without | kept | 0.4399 ± 0.0307 | 0.4319 | 0.4218 [0.3776, 0.4645] |
| Gemma-2-27B-it (4-bit, v1 prompt) | With | kept | 0.5708 ± 0.0211 | 0.5374 | 0.5470 [0.5048, 0.5889] |
...  (plus 6 question-removed rows)

Check against the committed results (tolerance 1e-06):
  MATCHES   results/baseline_results.csv
  ...
  MATCHES   results/error_analysis/model_summary.csv

All checked results match the committed versions.
```

---

**Repository layout.** `src/` holds the analysis scripts, `notebooks/` holds the EDA and LLM inference notebooks, `data/` holds the NormAd CSV exports, and `results/` holds all outputs and saved LLM predictions. See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for who built what and [AI_USE.md](AI_USE.md) for our AI-use statement.
