# House Price Predictor – Linear Regression (Maincrafts AI & ML Task 1)

## Goal
Predict the median house value of California districts with a Linear Regression model, covering the full ML workflow: data loading, exploratory data analysis (EDA), preprocessing checks, training, evaluation, and reporting.

## Dataset
California Housing dataset, loaded with `sklearn.datasets.fetch_california_housing` (based on the 1990 U.S. census). 20,640 districts, 8 numeric features. The target `MedHouseVal` is in units of $100,000. No download is needed because the notebook fetches the data itself.

## Files
| File | What it is |
|---|---|
| `task1_ml_linear_regression.ipynb` | Notebook with code, plots, comments and observations |
| `task1_house_price_report.pdf` | 3-page summary report (EDA, model, metrics, improvement ideas) |

## How to run
1. Open the notebook in Google Colab (**File → Upload notebook**) or Jupyter.
2. Choose **Runtime → Run all**.

Libraries: numpy, pandas, matplotlib, scikit-learn (all preinstalled in Colab).

## Results (test set, 80/20 split, random_state = 42)
| Metric | Value | In dollars |
|---|---|---|
| MAE | 0.533 | ≈ $53,320 |
| RMSE | 0.746 | ≈ $74,558 |
| R² | 0.576 | explains ≈ 58% of the variation |

**Key findings:** median income is the feature most strongly linked to house value (correlation 0.69). The model works best for mid-range districts and under-predicts expensive ones, partly because values in the dataset are capped at about $500,000 (992 districts).

## Next steps
- Compare with a non-linear model (e.g. `RandomForestRegressor`) on the same split.
- Handle the capped districts separately and add features such as rooms per person and location groups.
