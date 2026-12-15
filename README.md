# Real Estate Investment Advisor

A decision tool for property investors. It labels a property as a **Good Investment** (classification) and estimates its **price after 5 years** (regression), using 250,000 Indian property listings. Models are tracked in **MLflow** and served through a four-page **Streamlit** app.

**Live app:** https://2mdyyhufs47srqwdfahzft.streamlit.app/
**Documentation, EDA report and project video:** https://drive.google.com/drive/folders/1OJwrhUwcifiCXKioEe3DWUE8NFL6IDgM

> Free Streamlit apps go to sleep after a period of inactivity. If you see a "wake up" button, click it and wait a few seconds.

![Predict page](images/predict_page.png)

---

## Business problem

Investors need to know whether a property is likely to be a good buy and what it may be worth in five years. This project turns listing data into:

- a clear **Good Investment / Not a Good Investment** verdict with model confidence,
- an estimated **5-year price**, expected gain and yearly growth rate,
- market views to compare cities, localities and property types.

## Dataset

| Item | Value |
|---|---|
| File | `india_housing_prices.csv` |
| Properties | 250,000 |
| Columns | 23 |
| Coverage | 20 states, 42 cities, 500 localities |
| Missing values / duplicates | 0 / 0 |
| Price range | 10 to 500 lakhs |
| Size range | 500 to 5,000 sq ft |
| Year built | 1990 to 2023 |

The data came as two halves of 125,000 rows each. Merge them first (adjust the file names to yours):

```python
import pandas as pd
pd.concat([pd.read_csv("data/india_housing_prices_part1.csv"),
           pd.read_csv("data/india_housing_prices_part2.csv")]).to_csv("data/india_housing_prices.csv", index=False)
```

## Approach

**1. Preprocessing** (`01_preprocessing.py`)
- Trimmed text, standardised categories, checked for duplicates and missing values (none found).
- Fixed **116,304 rows (46.5%)** where the floor number was above the total floors.
- Recomputed price per sq ft in rupees (`Price x 100,000 / Size`) because the original column differed by more than 5% from price divided by size in 65,469 rows.
- Flagged and capped **19,723 price-per-sq-ft outliers (7.9%)** with the IQR rule instead of deleting them.
- Encoding: one-hot, frequency and ordinal encoding; `StandardScaler` on 22 numeric columns.
- Output: a readable table (250,000 x 54) and a model-ready table (250,000 x 100).

**2. Feature engineering**
- `Infrastructure_Score` (0 to 100): 40% nearby schools, 30% nearby hospitals, 30% public transport.
- `PPSF_vs_City_Median`, `School_Density_Score`, `Transport_Score`, `Amenity_Count`, amenity flags, `Floor_Ratio`, `Rooms_per_1000SqFt` and more.

**3. Creating the targets**

The dataset has no future price and no investment label, so both are built from stated rules (editable at the top of `01_preprocessing.py`):

- **Future price** = Price x (1 + g)^5, where g = 0.05 + 0.04 x (infrastructure score / 100) - 0.01 x age index. Yearly growth ranges from 4% to 9% (average 6.5%).
- **Good Investment** = a property passes at least 3 of 4 rules: price per sq ft at or below its city median, infrastructure score at or above the median, growth at or above the median, age of 20 years or less. This labels **39.2%** of properties as Good Investments.

**4. Avoiding data leakage**

Six columns used to build the label are withheld from the classifier (`PPSF_vs_City_Median`, `Infrastructure_Score`, `Annual_Growth_Rate`, `Age_of_Property`, `City_Median_PPSF`, capped price per sq ft). The classifier trains on 91 features, the regressor on 96.

**5. Modelling** (`03_train_models.py`)

All models use the same split: 200,000 train / 50,000 test (seed 42, stratified on the label). Every run is logged in MLflow in two experiments, `RealEstate_Classification` and `RealEstate_Regression`.

## Results

**Classification: Good Investment** (test set of 50,000 properties)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8116 | 0.7741 | 0.7342 | 0.7536 | 0.9019 |
| Random Forest | 0.8126 | 0.7691 | 0.7464 | 0.7576 | 0.9138 |
| **XGBoost (selected)** | **0.8229** | 0.7482 | 0.8267 | **0.7855** | **0.9249** |

3-fold cross-validated F1 for XGBoost is 0.774 (+/- 0.004), close to the test F1.

**Regression: price after 5 years**

| Model | RMSE (lakhs) | MAE (lakhs) | R2 | MAPE |
|---|---|---|---|---|
| Naive baseline (5% a year) | 32.00 | 24.43 | 0.9729 | n/a |
| Ridge | 7.87 | 5.53 | 0.9984 | 4.41% |
| **Random Forest (selected)** | **1.28** | **0.84** | 1.0000 | 0.30% |
| XGBoost | 1.88 | 1.45 | 0.9999 | 0.64% |

R2 is close to 1 even for the naive baseline, so **RMSE is the fairer yardstick**: Random Forest cuts the baseline error from 32.0 to 1.28 lakhs.

![Feature importance](images/feature_importance.png)

## Key findings

- **Price, size and location barely move each other.** The strongest correlation between any raw feature and price is 0.004. City differences in average price are about 3%, state differences in price per sq ft about 2.5%.
- **The strongest patterns come from how the targets were built.** Infrastructure score vs 5-year appreciation is 0.94, by construction.
- **Transport access is the top driver of the classifier (36% of importance).** With schools, school density and hospitals, the four infrastructure ingredients carry about 64%; price and size carry under 4%.
- **Good Investment share by transport access:** 62.5% for high, 38.9% for medium, 16.2% for low. This comes from the label rule, not the market.
- **Today's price accounts for 99.3% of the regressor's importance.**
- Full answers to all 20 EDA questions are in the EDA report.

## Streamlit app

| Page | What it does |
|---|---|
| **Predict** | A 19-input form returns the verdict, model confidence, estimated 5-year price with gain and yearly rate, price per sq ft vs city median, and infrastructure score, plus feature importance charts |
| **Explore Listings** | 25,000-property sample scored by both models; filters for state, city, type, price, area, BHK, availability, minimum probability; table of top 500 matches and CSV download |
| **Market Insights** | City ranking, location heatmaps, price trend by year built, infrastructure bands (computed on all 250,000 properties) |
| **Model Performance** | Test metrics, result tables, confusion matrix, feature importance |

![Market insights](images/market_insights.png)

**Testing:** a headless test (`test_app.py`) loads every page and submits a prediction without errors. `test_features.py` rebuilds model inputs the way the app does and compares them with the training features on 300 properties (largest difference 0.000005).

## Limitations (read before trusting the scores)

- **The targets are rule-made.** Neither the label nor the future price exists in the data, so both come from formulas. A near-perfect regression score is expected when a model learns a formula.
- **The classifier partly relearns its own label.** Schools, hospitals and transport (the infrastructure ingredients) remain as features, so the 82.3% accuracy shows how well it recovers the rule, not independent evidence that a property will profit.
- **The data looks synthetic.** Values are evenly spread and nearly uncorrelated, so market findings (for example "the dearest city") carry no real-world meaning.
- **Brief and data differ.** Crime rate and listing dates are missing, so infrastructure and security stand in, and year built is used as the time axis.
- Outputs in the app are modelled estimates, not financial advice.

## Future work

- Replace the rule-made targets with real historical prices, listing dates and sale outcomes, and validate on later periods rather than a random split.
- Add crime rate and other neighbourhood data.
- Tune hyperparameters and add per-prediction explanations (SHAP).
- Register the best models in the MLflow model registry.

## Tech stack

Python, Pandas, NumPy, scikit-learn, XGBoost, MLflow, Streamlit, Matplotlib, Seaborn

## Project structure

```
01_preprocessing.py     cleaning, feature engineering, target creation
02_eda.py               20 EDA questions with charts (saved to outputs/eda/)
03_train_models.py      model training, comparison, MLflow logging
04_build_app_data.py    pre-computes data for the app
app.py, app_utils.py    Streamlit application
test_app.py, test_features.py   tests
requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python 01_preprocessing.py --input data/india_housing_prices.csv --outdir outputs
python 02_eda.py --input outputs/cleaned_real_estate.csv --outdir outputs/eda
python 03_train_models.py --data outputs --outdir outputs/models
python 04_build_app_data.py
streamlit run app.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Merge the two dataset halves into `data/india_housing_prices.csv` first (see Dataset).

## Author

**Nandini Singh** | Data Analyst Intern at Labmentix | M.Sc. Data Science & Analytics (IGNOU)
[LinkedIn](https://www.linkedin.com/in/nandini-singh-5b79543a6) likely to be a good buy and what it may be worth in five years. This project turns listing data into:

- a clear **Good Investment / Not a Good Investment** verdict with model confidence,
- an estimated **5-year price**, expected gain and yearly growth rate,
- market views to compare cities, localities and property types.

## Dataset

| Item | Value |
|---|---|
| File | `india_housing_prices.csv` |
| Properties | 250,000 |
| Columns | 23 |
| Coverage | 20 states, 42 cities, 500 localities |
| Missing values / duplicates | 0 / 0 |
| Price range | 10 to 500 lakhs |
| Size range | 500 to 5,000 sq ft |
| Year built | 1990 to 2023 |

The data came as two halves of 125,000 rows each. Merge them first (adjust the file names to yours):

```python
import pandas as pd
pd.concat([pd.read_csv("data/india_housing_prices_part1.csv"),
           pd.read_csv("data/india_housing_prices_part2.csv")]).to_csv("data/india_housing_prices.csv", index=False)
```

## Approach

**1. Preprocessing** (`01_preprocessing.py`)
- Trimmed text, standardised categories, checked for duplicates and missing values (none found).
- Fixed **116,304 rows (46.5%)** where the floor number was above the total floors.
- Recomputed price per sq ft in rupees (`Price x 100,000 / Size`) because the original column differed by more than 5% from price divided by size in 65,469 rows.
- Flagged and capped **19,723 price-per-sq-ft outliers (7.9%)** with the IQR rule instead of deleting them.
- Encoding: one-hot, frequency and ordinal encoding; `StandardScaler` on 22 numeric columns.
- Output: a readable table (250,000 x 54) and a model-ready table (250,000 x 100).

**2. Feature engineering**
- `Infrastructure_Score` (0 to 100): 40% nearby schools, 30% nearby hospitals, 30% public transport.
- `PPSF_vs_City_Median`, `School_Density_Score`, `Transport_Score`, `Amenity_Count`, amenity flags, `Floor_Ratio`, `Rooms_per_1000SqFt` and more.

**3. Creating the targets**

The dataset has no future price and no investment label, so both are built from stated rules (editable at the top of `01_preprocessing.py`):

- **Future price** = Price x (1 + g)^5, where g = 0.05 + 0.04 x (infrastructure score / 100) - 0.01 x age index. Yearly growth ranges from 4% to 9% (average 6.5%).
- **Good Investment** = a property passes at least 3 of 4 rules: price per sq ft at or below its city median, infrastructure score at or above the median, growth at or above the median, age of 20 years or less. This labels **39.2%** of properties as Good Investments.

**4. Avoiding data leakage**

Six columns used to build the label are withheld from the classifier (`PPSF_vs_City_Median`, `Infrastructure_Score`, `Annual_Growth_Rate`, `Age_of_Property`, `City_Median_PPSF`, capped price per sq ft). The classifier trains on 91 features, the regressor on 96.

**5. Modelling** (`03_train_models.py`)

All models use the same split: 200,000 train / 50,000 test (seed 42, stratified on the label). Every run is logged in MLflow in two experiments, `RealEstate_Classification` and `RealEstate_Regression`.

## Results

**Classification: Good Investment** (test set of 50,000 properties)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8116 | 0.7741 | 0.7342 | 0.7536 | 0.9019 |
| Random Forest | 0.8126 | 0.7691 | 0.7464 | 0.7576 | 0.9138 |
| **XGBoost (selected)** | **0.8229** | 0.7482 | 0.8267 | **0.7855** | **0.9249** |

3-fold cross-validated F1 for XGBoost is 0.774 (+/- 0.004), close to the test F1.

**Regression: price after 5 years**

| Model | RMSE (lakhs) | MAE (lakhs) | R2 | MAPE |
|---|---|---|---|---|
| Naive baseline (5% a year) | 32.00 | 24.43 | 0.9729 | n/a |
| Ridge | 7.87 | 5.53 | 0.9984 | 4.41% |
| **Random Forest (selected)** | **1.28** | **0.84** | 1.0000 | 0.30% |
| XGBoost | 1.88 | 1.45 | 0.9999 | 0.64% |

R2 is close to 1 even for the naive baseline, so **RMSE is the fairer yardstick**: Random Forest cuts the baseline error from 32.0 to 1.28 lakhs.

![Feature importance](images/feature_importance.png)

## Key findings

- **Price, size and location barely move each other.** The strongest correlation between any raw feature and price is 0.004. City differences in average price are about 3%, state differences in price per sq ft about 2.5%.
- **The strongest patterns come from how the targets were built.** Infrastructure score vs 5-year appreciation is 0.94, by construction.
- **Transport access is the top driver of the classifier (36% of importance).** With schools, school density and hospitals, the four infrastructure ingredients carry about 64%; price and size carry under 4%.
- **Good Investment share by transport access:** 62.5% for high, 38.9% for medium, 16.2% for low. This comes from the label rule, not the market.
- **Today's price accounts for 99.3% of the regressor's importance.**
- Full answers to all 20 EDA questions are in the EDA report.

## Streamlit app

| Page | What it does |
|---|---|
| **Predict** | A 19-input form returns the verdict, model confidence, estimated 5-year price with gain and yearly rate, price per sq ft vs city median, and infrastructure score, plus feature importance charts |
| **Explore Listings** | 25,000-property sample scored by both models; filters for state, city, type, price, area, BHK, availability, minimum probability; table of top 500 matches and CSV download |
| **Market Insights** | City ranking, location heatmaps, price trend by year built, infrastructure bands (computed on all 250,000 properties) |
| **Model Performance** | Test metrics, result tables, confusion matrix, feature importance |

![Market insights](images/market_insights.png)

**Testing:** a headless test (`test_app.py`) loads every page and submits a prediction without errors. `test_features.py` rebuilds model inputs the way the app does and compares them with the training features on 300 properties (largest difference 0.000005).

## Limitations (read before trusting the scores)

- **The targets are rule-made.** Neither the label nor the future price exists in the data, so both come from formulas. A near-perfect regression score is expected when a model learns a formula.
- **The classifier partly relearns its own label.** Schools, hospitals and transport (the infrastructure ingredients) remain as features, so the 82.3% accuracy shows how well it recovers the rule, not independent evidence that a property will profit.
- **The data looks synthetic.** Values are evenly spread and nearly uncorrelated, so market findings (for example "the dearest city") carry no real-world meaning.
- **Brief and data differ.** Crime rate and listing dates are missing, so infrastructure and security stand in, and year built is used as the time axis.
- Outputs in the app are modelled estimates, not financial advice.

## Future work

- Replace the rule-made targets with real historical prices, listing dates and sale outcomes, and validate on later periods rather than a random split.
- Add crime rate and other neighbourhood data.
- Tune hyperparameters and add per-prediction explanations (SHAP).
- Register the best models in the MLflow model registry.

## Tech stack

Python, Pandas, NumPy, scikit-learn, XGBoost, MLflow, Streamlit, Matplotlib, Seaborn

## Project structure

```
01_preprocessing.py     cleaning, feature engineering, target creation
02_eda.py               20 EDA questions with charts (saved to outputs/eda/)
03_train_models.py      model training, comparison, MLflow logging
04_build_app_data.py    pre-computes data for the app
app.py, app_utils.py    Streamlit application
test_app.py, test_features.py   tests
requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python 01_preprocessing.py --input data/india_housing_prices.csv --outdir outputs
python 02_eda.py --input outputs/cleaned_real_estate.csv --outdir outputs/eda
python 03_train_models.py --data outputs --outdir outputs/models
python 04_build_app_data.py
streamlit run app.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Merge the two dataset halves into `data/india_housing_prices.csv` first (see Dataset).

## Author

**Nandini Singh** | Data Analyst Intern at Labmentix | M.Sc. Data Science & Analytics (IGNOU)
[LinkedIn](https://www.linkedin.com/in/nandini-singh-5b79543a6)
pip install -r requirements.txt
# put the merged dataset at data/india_housing_prices.csv (part1 + part2)
python 01_preprocessing.py --input data/india_housing_prices.csv --outdir outputs
python 02_eda.py --input outputs/cleaned_real_estate.csv --outdir outputs/eda
python 03_train_models.py --data outputs --outdir outputs/models
python 04_build_app_data.py
streamlit run app.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Merge the two dataset parts with:
```python
import pandas as pd
pd.concat([pd.read_csv("india_housing_prices_part1.csv"),
           pd.read_csv("india_housing_prices_part2.csv")]).to_csv("data/india_housing_prices.csv", index=False)
```

## Files
- `01_preprocessing.py` cleaning, features, targets, encoding, scaling
- `02_eda.py` the 20 EDA questions plus extras
- `03_train_models.py` training, evaluation, MLflow
- `04_build_app_data.py` small data files for the app
- `app.py`, `app_utils.py` Streamlit app
- `test_features.py`, `test_app.py` tests

## Deploy on Streamlit Community Cloud
Push to GitHub: all `.py` files, `requirements.txt`, `outputs/preprocessor.joblib`, `outputs/models/`, `outputs/app_data/`. Set the main file to `app.py`.
