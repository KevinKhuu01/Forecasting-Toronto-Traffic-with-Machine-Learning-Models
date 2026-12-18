# Forecasting Toronto Traffic with Machine Learning

Given one day of 15-minute traffic counts at a road location, this project predicts the next day's counts from 9:00 AM to 5:00 PM. It compares five machine learning models against a baseline that repeats the previous day's counts, and tests them only on locations they never saw during training.

**[Read the report (PDF)](report/report.pdf)**  ·  Python, pandas, scikit-learn  ·  Ana West, Awrron Kavian and Kevin Khuu

![Test MAE for the baseline and five models](figures/readme_test_mae.png)

*Mean absolute error on the 424 held-out test locations. The neural network's bar is its mean over 10 training seeds, with the 95% confidence interval (6.08–6.17) shown as the error bar.*

## How it works

| Stage | What it does | Where |
|---|---|---|
| 1. Load | Combines the City of Toronto volume and speed counts from 2020 to 2024 (2,054,496 observations). Speed counts are turned into volumes by summing their speed bins. | `src/data_pipeline.py` |
| 2. Clean | Drops count sequences with time gaps and checks for missing values, duplicates, invalid interval lengths and negative volumes. | `src/data_pipeline.py` |
| 3. Build samples | Pairs consecutive days at the same location and direction. Each sample has 39 inputs (32 previous-day counts, day of week, latitude, longitude, 4 direction flags) and 32 outputs (the next day's counts). | `src/data_pipeline.py` |
| 4. Split | Splits by location, about 70/15/15 with seed 42, so validation and test locations never appear in training. | `src/data_pipeline.py` |
| 5. Tune and train | Tunes each model on the training and validation sets only (see the table below). | `src/models/` |
| 6. Evaluate | Scores every model once on the held-out test set with MAE (primary) and RMSE, then retrains the neural network with 10 seeds for a 95% confidence interval. | `main.py` |

| Split | Samples | Locations |
|---|---|---|
| Training | 10,353 | 1,975 |
| Validation | 1,988 | 423 |
| Test | 2,148 | 424 |

| Model | Tuning |
|---|---|
| Naive baseline | None: repeats the previous day's counts |
| Linear regression | None |
| Ridge regression | α from 7 values by validation MAE (chose 100) |
| k-nearest neighbours | k from 10 values by validation MAE (chose 20) |
| Decision tree | Grid search over 864 settings, 5-fold cross-validation |
| Neural network | Randomized search over 40 settings, 5-fold cross-validation (chose two hidden layers, 128 and 64, ReLU) |

## Results

Test set, in vehicles per 15-minute interval:

| Model | MAE | RMSE |
|---|---|---|
| Naive baseline | 7.17 | 12.63 |
| Linear regression | 6.23 | 10.67 |
| Decision tree | 7.67 | 14.10 |
| k-nearest neighbours | 6.36 | 11.38 |
| Ridge regression | 6.23 | 10.64 |
| **Neural network** | **6.10** | **10.62** |

- **Best model:** across 10 seeds, the neural network's test MAE was 6.12 (95% CI 6.08–6.17), a 15% reduction from the baseline's 7.17.
- **Simple models come close:** ridge and linear regression are within 2% of the neural network on MAE. On RMSE, ridge (10.64) falls inside the network's seed interval (10.61–10.73), so the network is not clearly better on that metric.
- **Busy roads are hardest:** every model underpredicts high-volume intervals. The neural network's MAE is 2.5 for intervals with 0–25 vehicles and 15.2 for intervals with more than 100.

  ![Test MAE by traffic volume for the baseline, ridge regression and the neural network](figures/readme_error_by_volume.png)

- **Previous-day counts carry most of the signal:** removing them raises validation MAE to about 38–44, while removing location or direction barely changes it.
- **Limits:** the models have no information about weather, holidays, events or incidents, and the data covers one city, one time window and a single location split. The [report](report/report.pdf) covers these in detail.

![Actual counts compared with baseline, decision tree and neural network forecasts](figures/time_series.png)

*Forecasts for the first 500 validation intervals. The neural network (green) follows the actual counts (black) more smoothly than the baseline, which copies the previous day's spikes.*

## Running it

Tested with Python 3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

`main.py` tunes and evaluates all six models, runs the 10 neural network seeds, saves the results to `results/` and then shows the validation and test plots. The tuning searches take a while to run.

Other scripts, run from the project root:

| Script | Output |
|---|---|
| `python error_analysis.py` | Validation error analysis in `results/error_analysis/` |
| `python test_error_analysis.py` | Test error analysis in `results/error_analysis/test/` |
| `python export_tuning.py` | Tuning results in `results/tuning/` |

[`results/README.md`](results/README.md) describes every results file, including the sensitivity, robustness and ablation experiments.

## Data

- **Traffic counts** ([City of Toronto Open Data](https://open.toronto.ca/dataset/traffic-volumes-midblock-vehicle-speed-volume-and-classification-counts/)): Traffic Volumes – Midblock Vehicle Speed, Volume and Classification Counts, published by Transportation Services under the Open Government Licence – Toronto. The 2020–2024 volume and speed files are included in `data/raw/`; the speed file is compressed and read directly by the pipeline.
- **Exploratory analysis:** `notebooks/` contains the exploratory analysis of the midblock count summary and the intersection turning movement count summary.

## Project structure

```text
├── data/raw/            # Raw City of Toronto count data
├── notebooks/           # Exploratory data analysis
├── report/report.pdf    # Final report
├── results/             # Metrics, seed runs, tuning, error analysis and experiments
├── figures/             # Validation-set figures and the README result charts
├── src/
│   ├── data_pipeline.py # Loading, cleaning, day-ahead samples and location split
│   ├── evaluate.py      # MAE and RMSE
│   ├── visualize.py     # Plots
│   └── models/          # The baseline and five models
├── main.py              # Runs the full experiment
├── error_analysis.py
├── test_error_analysis.py
└── export_tuning.py
```

## About

Final project for CSCI 3052U Machine Learning 1 at Ontario Tech University, Fall 2026, by Ana West, Awrron Kavian and Kevin Khuu.
