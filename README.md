# Medical Insurance Charges Prediction

Exploratory data analysis and regression modelling to understand what drives individual medical insurance charges and to predict them from basic customer attributes.

## Problem Statement

Insurers need to estimate how much a customer is likely to cost. This project analyses 1,338 insurance records to find which factors (age, BMI, smoking status, number of children, sex, region) influence charges the most, and builds a model that predicts them.

## Dataset

- **File:** `insurance.csv` (1,338 rows, 7 columns, no missing values, 1 duplicate row)
- **Source:** Medical Cost Personal Datasets, available on Kaggle

| Column | Description |
|---|---|
| `age` | Age of the primary beneficiary |
| `sex` | Female / male |
| `bmi` | Body mass index |
| `children` | Number of dependents covered |
| `smoker` | Smoker (yes / no) |
| `region` | Residential area in the US (northeast, northwest, southeast, southwest) |
| `charges` | Individual medical costs billed by insurance (**target**) |

## Approach

1. **EDA:** distributions, outliers, categorical counts, correlation heatmap, charges by smoking status, age and BMI.
2. **Cleaning:** removed the duplicate row, encoded `sex` and `smoker` as binary flags, kept `bmi` and `charges` as floats.
3. **Feature engineering:** WHO BMI categories, one-hot encoding of `region` and BMI category, and a `smoker × obese` interaction feature.
4. **Feature selection:** Pearson correlation and chi-square tests (α = 0.05) from SciPy.
5. **Modelling:** 80/20 train-test split first, then `StandardScaler` fitted on the training data only (inside a scikit-learn `Pipeline`, so there is no data leakage). Models compared: Linear Regression, Ridge, Random Forest and Gradient Boosting.
6. **Evaluation:** R², adjusted R², RMSE, MAE on the hold-out set, plus 5-fold cross-validated R².

## Results

| Model | R² (test) | Adj. R² | RMSE | MAE | CV R² (5-fold) |
|---|---|---|---|---|---|
| Linear Regression (baseline) | 0.804 | 0.799 | 5,998 | 4,295 | 0.744 |
| **Linear Regression + smoker×obese** | **0.905** | **0.902** | **4,175** | **2,351** | **0.858** |
| Ridge + smoker×obese | 0.905 | 0.902 | 4,184 | 2,361 | 0.858 |
| Random Forest | 0.897 | 0.894 | 4,361 | 2,492 | 0.851 |
| Gradient Boosting | 0.900 | 0.897 | 4,291 | 2,494 | 0.851 |

RMSE and MAE are in the same units as `charges` (US dollars).

![Actual vs predicted](images/actual_vs_predicted.png)

## Key Findings

- **Smoking status is the strongest driver of charges** (Pearson r = 0.79). Smokers pay about 3.8 times more on average than non-smokers (mean 32,050 vs 8,434).
- **Age and BMI also increase charges**, while sex, number of children and region have a much smaller effect.
- **Smokers with a BMI of 30 or more are a distinct, very high-cost group** (mean charges 41,558). Adding a `smoker × obese` interaction lifted the linear model's test R² from 0.80 to 0.90, matching Random Forest and Gradient Boosting while staying simple and interpretable.
- The model tends to under-predict the very highest charges, which is expected for a right-skewed target.

![Charges by smoking status, age and BMI](images/charges_by_smoker_age_bmi.png)

## Tech Stack

Python, Pandas, NumPy, SciPy, Scikit-learn, Matplotlib, Seaborn, Jupyter Notebook

## Project Structure

```
insurance-charges-prediction/
├── insurance.ipynb        # full analysis and modelling
├── insurance.csv          # dataset
├── requirements.txt       # dependencies
├── images/                # charts used in this README
└── README.md
```

## How to Run

```bash
git clone https://github.com/SachinVanzare/insurance-charges-prediction.git
cd insurance-charges-prediction
pip install -r requirements.txt
jupyter notebook insurance.ipynb
```

## Future Improvements

- Model `log(charges)` to handle the skewed target
- Hyperparameter tuning (e.g. Optuna)
- Test more interactions, such as age × smoker
- Deploy as a small Streamlit app that predicts charges from user input

## Author

**Sachin Vanzare** | [LinkedIn](https://linkedin.com/in/sachin-vanzare) | [GitHub](https://github.com/SachinVanzare) | sachinvanzare597@gmail.com
