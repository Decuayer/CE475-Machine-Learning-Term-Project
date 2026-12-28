# CE 475 Machine Learning Term Project

Regression on a small course data set: predict the value `Y` for 20 new samples from six numeric features, with only 100 labelled samples for training. Individual project for CE 475 Machine Learning, Izmir University of Economics, by Demir Cücü.

## Approach

`main.py` compares eight regression models with repeated five-fold cross-validation (50 evaluations per model). It then trains the best one on all 100 samples and writes the predictions.

- **Skewed target:** `Y` ranges from −152 to 13,578, and 17% of the values are negative. The models are trained on a symmetric logarithm of `Y`.
- **Outliers:** features are scaled with the median and the interquartile range.
- **Redundant feature:** `X6 = 3 · X3 + 2`, so the data hold five independent features. Both columns are kept.
- **Linear models** also get second-degree polynomial features.

## Results

Cross-validated scores from a run on 28 December 2026, sorted by mean absolute error (MAE):

| Model | MAE | R² |
| --- | ---: | ---: |
| **Gradient boosting** | **581.5** | **0.14** |
| XGBoost | 598.9 | 0.10 |
| Random forest | 630.6 | 0.22 |
| K-nearest neighbours | 788.1 | −0.26 |
| Ridge | 829.7 | −2.47 |
| Elastic net | 846.8 | −0.16 |
| Lasso | 852.2 | −0.16 |
| Huber | 965.2 | −10.76 |

![Bar chart of the cross-validated error of each model](plots/model_comparison.png)

Gradient boosting has the lowest MAE, but the result is weak: it explains little of the variance, and the error differs strongly between folds (standard deviation 361). The run reproduced the predictions in `predictions.csv` exactly.

## Files

| File | Purpose |
| --- | --- |
| `main.py` | Final pipeline: exploration, comparison, plots and predictions |
| `main_original.py` | First version, kept for comparison |
| `predictions.csv` | Predictions for samples 101 to 120, with a decimal comma |
| `plots/` | Figures written by `main.py` |
| `CE475_Project_Report.pdf`, `CE475_Term_Paper.docx` | Project report |
| `generate_report.py` | Script that builds a PDF report from the plots |
| `data.xlsx` | Course data (see [Data](#data)) |

## Getting started

```bash
git clone https://github.com/Decuayer/CE475-Machine-Learning-Term-Project.git
cd CE475-Machine-Learning-Term-Project
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The script replaces `predictions.csv` and the files in `plots/`. On macOS, XGBoost also needs the OpenMP library (`brew install libomp`).

## Known limitations

- The model settings were tuned on the same 100 samples that are used for the comparison, so the scores are probably too optimistic.
- The true values of the 20 test samples are not known, so the predictions could not be checked.
- The numbers in the report and in code comments come from earlier runs and can differ from the table above.

## Data

`data.xlsx` was handed out in the course. This copy contains only the data sheet; the values are unchanged. The data were not made by the author of this repository. Its source and the right to share it are not documented. The file is included only so that the project can be followed; please do not reuse or redistribute it.

## License

The author's own code and report are under the [MIT License](LICENSE). The license does **not** cover `data.xlsx`.
