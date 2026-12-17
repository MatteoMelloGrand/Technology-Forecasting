# Technology Forecasting of Research Trends in Computer Science

EPFL CS-433 Machine Learning, Project 2 (ML4Science).
**Authors:** Matteo Mello Grand, Matej Mitev, Simona Ristovska.
**Hosting lab:** Cyber-Defence Campus (armasuisse S+T) and HES-SO; supervisor Alexander Sternfeld.

We forecast the yearly **share** of each of 292 OpenAlex Computer-Science topics among all CS
publications, 1–3 years ahead, and compare a Naive forecast, three local statistical models
(AutoETS, Holt damped, ARIMA) and four global ML models (Huber-Ridge, Random Forest, TiDE,
TabPFN v2) in three periods (Emerging 2008–10, Established 2017–19, Full 2023–25). We then test
whether publication-derived features (Level 2) and Swiss technology-company features (Level 3,
two-stage residual model) improve the forecasts. Data come from the TMM (Technology and Market
Monitoring) warehouse of the Cyber-Defence Campus, cleaned against the OpenAlex API.

---

## 1. Quick start (reproduce the results from the committed data)

```bash
git clone https://github.com/MatteoMelloGrand/Technology-Forecasting.git
cd Technology-Forecasting
python3.12 -m venv .venv && source .venv/bin/activate     # Python >= 3.12 (numpy 2.5 needs it)
pip install -r requirements.txt
# GPU (optional): pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128

python run.py           # quick check: report figures from the committed results/ + Table I (~1 min)
python run.py --full    # full rerun of steps 1-7 from data/, compared with the committed results
```

Everything in `data/` is committed, so the forecasting experiments need **no database access**.
`run.py --full` moves the committed `results/` to `results_reference/`, executes the notebooks
headless (executed copies go to `runs/`, the committed notebooks are not modified), runs the
scripts, prints the mean/median MASE differences to the reference tables and saves step runtimes to
`runs/timings.csv`. To run the steps by hand instead, open the notebooks from the repository
root (`jupyter lab`) and run them top to bottom, in this order:

| Step | Notebook / script | Reads | Writes | Report |
|---|---|---|---|---|
| 1 | `notebooks/baselines_share.ipynb` | `data/target/` | `results/share/` | Table I (Naive, AutoETS, Holt, ARIMA) |
| 2 | `notebooks/ml_models_share.ipynb` (Level 1) | `data/target/`, `results/share/` | `results/ml_share/ts_only/` | Table I, IX, X |
| 3 | `notebooks/ml_models_share_tier2.ipynb` (Level 2) | `data/publication/features_from_publications_m30.parquet` | `results/ml_share/pub_*/` | Fig. 1 (left), Fig. 7 |
| 4 | `notebooks/ml_models_share_tier3.ipynb` (Level 3) | `data/companies/company_features_2020_2025.parquet` | `results/ml_share/tier3/` | Fig. 1 (right), Fig. 8, 9 |
| 5 | `python scripts/generate_report_figures.py` | `results/ml_share/` | report figures (PNG, 300 dpi) | Fig. 1, 6, 8, 9 |
| 6 | `python scripts/lag_cv_sensitivity.py` | `data/target/` | stdout / CSV | Table VII (lag length L) |
| 7 | `python scripts/m_sensitivity.py` | `data/publication/` | stdout / CSV | Appendix G (shrinkage m) |

Each of steps 2–4 needs the outputs of the steps before it (step 4 uses the `pub_mix` and
`pub_growth3` Level-2 models trained in step 3), and step 5 needs steps 2–4. Use `--skip-tide` in step 5 to skip
retraining the TiDE convergence curves.

**Saved outputs.** All outputs of steps 1–7 are committed in `results/` (11 MB): predictions and
per-topic metrics of every model (`*_predictions.parquet`, `*_per_topic_metrics.parquet`),
summary tables (`*_summary*.csv`), the sensitivity sweeps (`results/ml_share/diagnostics/`) and
the figures. To check the report numbers without retraining, read these files or run step 5
directly. The Level-2 and Level-3 notebooks reuse saved outputs when they exist (delete the
folder in `results/` to recompute); the baseline and Level-1 notebooks always recompute.

**Hardware / runtime.** We ran the experiments on a GPU: TiDE and TabPFN v2 use a CUDA GPU
automatically when one is available. Measured runtimes of `python run.py --full` on one NVIDIA
A100 (40 GB), 8 CPU cores, 32 GB RAM:

| Step | Runtime |
|---|---|
| 1 Baselines | 1 min |
| 2 Level 1 | 9 min |
| 3 Level 2 | 60 min |
| 4 Level 3 | 9 min |
| 5 Report figures (with TiDE convergence retraining) | ~5 min |
| 6 Lag sensitivity | 34 min |
| 7 m sensitivity | 58 min |
| **Total** | **about 3 h** |

The quick check (`python run.py`) takes under a minute on a laptop CPU.

**Randomness.** Random Forest and TiDE use fixed seeds (TiDE: median of 3 seeds); TabPFN v2 is
used zero-shot. GPU kernels are not fully deterministic, so TiDE and TabPFN v2 vary slightly
between machines. In a full rerun on the machine above, the baselines, Huber-Ridge and Random
Forest matched the committed results within 0.01 mean MASE, and Table I and Table VII were
reproduced to within 0.01. Single TiDE / TabPFN v2 configurations differed by up to 0.08 mean MASE
(largest: TiDE with `pub_growth3` features, Full regime).

---

## 2. Rebuilding the data from scratch (optional, needs lab access)

The files in `data/` were produced by the notebooks below. Rerunning them is **not** needed to
reproduce the results, and needs access that graders do not have:

- **TMM warehouse** (PostgreSQL, read-only, via the Cyber-Defence Campus VPN; credentials from the
  hosting lab). Copy `.env.example` to `.env`, set `TMM_DB_URL`, put the password in `~/.pgpass`.
- **OpenAlex API** and **SHAB API** (public; several days of requests for 8.95M records).
- **A GPU with ~40 GB** for Qwen3-32B / Qwen3-14B via vLLM (keyword and company classification).
- `.cache/` (git-ignored) holds downloaded model weights (TabPFN v2, Hugging Face).

Every query/API answer is cached on first run, so "Restart & Run All" reuses the same snapshot
(TMM queried Nov–Dec 2026, OpenAlex lookups Dec 2026).

### What is not in the repository, and why

The folder `big_data/` is git-ignored. Nothing in it is needed for the forecasting experiments
(Section 1): their inputs are all in `data/`.

- **OpenAlex answers** (`big_data/OpenAlex_fetching/`, `big_data/openalex_responses.parquet`)
  and the **cleaned publication list** built from them
  (`big_data/publications_final_2000_2025.parquet`, 166 MB, above GitHub's 100 MB limit).
  They hold the OpenAlex API answers for all 8,954,060 TMM CS publications (expansion flag,
  merges/deletions, type, dates). They can be rebuilt with
  `notebooks/building target feature/build_publications_final.ipynb`:
  set `FETCH = True` and `OPENALEX_API_KEY` in `.env` (free key from https://openalex.org).
  The fetch is resumable in chunks of 10,000 IDs (`big_data/openalex_cache/`) and takes several
  days under the free daily limit. OpenAlex changes over time, so a new fetch can differ
  slightly from ours (December 2026). The files derived from them are committed:
  `data/target/` (A4) and `data/publication/` (A5).
- **Company extracts** (`big_data/companies/`, or the folder in `TMM_PRIVATE_DATA`): raw TMM
  and SHAB records with company names and purpose texts, and the raw language-model answers.
  They are kept private on purpose, because TMM is not a public database. `data/companies/`
  contains everything Levels 1–3 need: per-company topic ratings and the 150 validation labels
  (without names or purposes), yearly counts per topic, and the company features.

| Order | Notebook | Output (committed) | Report |
|---|---|---|---|
| A1 | `notebooks/building target feature/build_cs_raw.ipynb` | `data/topics/topic_taxonomy.parquet`, `data/cs_raw/{2000..2025}.parquet` | §II |
| A2 | `keyword_filtering.ipynb` (run from the repo root; inputs and outputs in `data/keywords/`: the database query result in `cs_keywords_raw.parquet` (3,020 topic–keyword pairs with company counts), Qwen labels for all pairs in `cs_keywords_labeled.parquet`, human labels in `eval_binary_blind.csv`; with these files the notebook runs from cell 12 without database access, and the evaluation and final export also without a GPU) | `data/keywords/cs_keywords_filtered.parquet` (1,600 topic–keyword pairs, 292 topics) | §II, App. E |
| A3 | `notebooks/building target feature/build_publications_final.ipynb` | `big_data/publications_final_2000_2025.parquet` (OpenAlex cleaning; `FETCH=False` rebuilds from cached responses) | §II-A, App. A |
| A4 | `notebooks/building target feature/target_topic_shares_field.ipynb` | `data/target/topic_share_field_2000_2025.parquet` (**forecasting target**) | Eq. (1) |
| A5 | `notebooks/publications/publication_features.ipynb` | `data/publication/features_from_publications_m{0,30,100}.parquet` | §II-B, App. D |
| B1 | `notebooks/companies/01_company_analysis.ipynb` (+ `shab_details.py`) | SHAB registration dates, TMM–SHAB match (private) | App. F |
| B2 | `notebooks/companies/02_company_topic_matching.ipynb` (prompts in `prompts/`) | `data/companies/company_topic_ratings_292.parquet`, `company_counts_2019_2025.parquet`, `validation_labels_150.csv` | §II-B, App. F |
| B3 | `notebooks/companies/03_company_features.ipynb` | `data/companies/company_features_2020_2025.parquet` | Eq. (4) |
| V | `notebooks/visualisations/*.ipynb` | figures for App. A–C; `data/institutions/*` OpenAlex samples | Fig. 2–5 |

---

## 3. Repository structure

```
data/
  cs_raw/            TMM CS publications per year, 2000–2025 (A1)
  topics/            OpenAlex topic taxonomy (A1)
  keywords/          topic–keyword pairs: raw query, LLM-labeled, human labels, filtered (A2)
  target/            topic shares 2000–2025, 292 topics — the forecasting target (A4)
  publication/       Level-2 publication features for m = 0, 30 (used), 100 (A5)
  companies/         Level-3 company ratings, counts, features, 150 human validation labels (B2–B3)
  institutions/      OpenAlex samples for the institution-coverage check (App. C)
src/
  ml_pipeline.py     regimes, panel/lag construction, causal MASE, temporal CV folds,
                     simplex renormalisation, metrics, plots (shared by all levels)
  ml_models.py       Huber-Ridge, Random Forest, TiDE, TabPFN v2, tuning, Stage-2 residual models
  company_utils.py   paths, cached DB queries and helpers for the company notebooks
notebooks/           pipeline notebooks (see tables above)
scripts/             report figures and sensitivity analyses (steps 5–7)
keyword_filtering.ipynb   step A2
```

---

## 4. Method summary (details in the report)

- **Target:** `y_{i,t} = c_{i,t} / Σ_j c_{j,t}` over 292 topics; predictions are clipped at 0 and
  renormalised to sum to 1.
- **Regimes:** train ≤2007/≤2016/≤2022, test the next 3 years; direct multi-horizon h ∈ {1,2,3}.
- **Tuning:** lag length L and hyper-parameters chosen on validation Mean MASE with 2 causal
  temporal folds inside each training window (folds in report Table VI, grids Table VIII,
  selected values Table IX). Selected: L = 2 (Emerging), L = 5 (Established, Full); m = 30.
- **Metric:** MASE with a strictly causal in-sample Naive scale; RMSE and MAPE as secondary.
- **Level 3:** Stage 1 = Level-1 model; Stage 2 = Huber-Ridge on the annualised MASE-scaled
  residual, trained on 2020–2021 out-of-fold residuals.

---

## 5. External libraries, models and data (please cite)

- **Libraries:** NumPy, pandas, PyArrow, SciPy, scikit-learn [Pedregosa et al. 2011],
  statsforecast [Garza et al. 2022], statsmodels, PyTorch [Paszke et al. 2019], matplotlib,
  seaborn, SQLAlchemy, sentence-transformers, vLLM [Kwon et al. 2023].
- **Models:** TabPFN v2 [Hollmann et al., Nature 2025]; TiDE architecture [Das et al., TMLR 2023],
  re-implemented in `src/ml_models.py`; Qwen3-32B / Qwen3-14B [Qwen Team 2025];
  bge-base-en-v1.5 [Xiao et al. 2024].
- **Data:** TMM warehouse (Cyber-Defence Campus, armasuisse S+T; not public);
  OpenAlex (CC0, https://openalex.org); Zefix (https://www.zefix.ch) and SHAB/SOGC
  (https://www.shab.ch) Swiss commercial register notices (public).

## 6. Use of AI tools

See Appendix J of the report. Qwen3 models are part of the pipeline (classification);
Claude and Gemini were used as coding/writing assistants, with all output reviewed by the authors.
