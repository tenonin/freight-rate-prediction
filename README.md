# Freight rate prediction

Predicts the price (`posted_rate`) of 12,000 truck loads from November and December 2025, using 48,000 labeled loads from January to October 2025.

**Final model:** Ridge Regression, trained for 1,000 epochs on the GPU with PyTorch.
**Expected error:** about $39 per load (1.6%), measured on future months and without corrupted prices.

| Deliverable | File |
|---|---|
| Predictions | [`validation_predictions.csv`](validation_predictions.csv) |
| Report | [`reports/report.pdf`](reports/report.pdf) |
| December chart | [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png) |

## Setup

Requires Python 3.12. Spotter's data is not included in this public repository. Put the four provided files in `data/` with these names:

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

Then install the dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
python -m pip install -r requirements.txt
```

**GPU (optional):** on Windows, the command above installs PyTorch for CPU. For an NVIDIA GPU, also run:

```bash
python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
```

Without a GPU, the same training runs on the CPU. It is slower, and results may differ in the last decimals.

## Reproduce the predictions

Run from the project root:

```bash
python src/train.py      # trains and saves models/ridge.joblib (about 4 minutes on an RTX 3050)
python src/predict.py    # writes validation_predictions.csv and fills the December file
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Reproduce the analysis

| Command | What it does |
|---|---|
| `python src/eda.py` | Data quality checks and charts |
| `python src/eda_correlations.py` | Correlation matrix for every month |
| `python src/baselines.py` | Simple baselines; random split against time split |
| `python src/compare_models.py` | Ridge, LightGBM, ARIMA and exponential smoothing on future months |
| `python src/model_uncertainty.py` | Checks whether the gap between models is real |
| `python src/build_report.py` | Builds the PDF report (needs Chrome or Edge) |
| `python src/check_ridge_epochs.py` | Checks that the epochs reach the same error as the direct solution |

## Website and price simulator

An optional site tells the story of the project, shows the training logs and prices any load with four models. It requires Node.js 20.19 or newer, and `src/train.py` must have run once.

```bash
python app/prepare.py                        # trains the comparison models
npm --prefix app/frontend install
npm --prefix app/frontend run build
python app/server.py                         # open http://127.0.0.1:8050
```

Use the left and right arrow keys to move between the steps.

## Project structure

```
src/data.py          cleaning, shared by training and prediction
src/validation.py    time-based folds, hidden-city test and metrics
src/models.py        features and candidate models
src/ridge_gpu.py     final model: Ridge Regression trained in epochs
src/train.py         final training and logs
src/predict.py       final predictions
app/                 website: FastAPI backend and React frontend
reports/             results, training logs, figures and report
```
