# Used Car Price Prediction

Predicts the resale price of a used car in India from its age, kilometres driven,
fuel type, brand and engine specifications. Three regression models are compared,
and the best one runs in a small Streamlit app.

![App screenshot](reports/figures/app_screenshot.png)

## Results

Measured on 1,339 test cars that were not used for training.

| Model | R² | Mean absolute error | Average % error |
|---|---|---|---|
| Baseline (always predicts the median price) | -0.07 | ₹2,90,587 | 79% |
| Linear Regression | 0.85 | ₹1,00,263 | 20% |
| Random Forest | 0.89 | ₹78,358 | 17% |
| **Gradient Boosting (used in the app)** | **0.90** | **₹78,599** | **16%** |

Gradient Boosting was chosen because it had the lowest error in 5-fold
cross-validation on the training data (₹76,117 against ₹79,182 for Random Forest).
On the test cars the two are practically equal.

![Model comparison](reports/figures/06_model_comparison.png)

## Data

[Vehicle dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
(Kaggle, file `Car details v3.csv`): 8,128 listings with model years up to 2020.
After removing repeated listings and impossible odometer readings, 6,695 cars remain.

## Method

1. **Cleaning** (`data_prep.py`): turns text such as `23.4 kmpl` into numbers,
   creates `age` and `brand`, removes repeated listings.
2. **Exploratory analysis** (`charts.py`): price against age, kilometres, power,
   fuel and transmission.
3. **Feature selection** (`train.py`): permutation importance on a validation part
   of the training data. 8 of 11 columns are kept; seats, transmission and seller
   type are dropped because they barely change the error.
4. **Training** (`train.py`): all models learn log(price), because prices are very
   skewed. Settings are chosen with 5-fold cross-validation.
5. **App** (`app.py`): shows a price and a range that covered 81% of the test cars.

![Feature importance](reports/figures/08_feature_importance.png)

## Run it

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

To repeat the analysis:

```bash
python data_prep.py   # cleaning summary
python charts.py      # exploratory charts
python train.py       # compare models and save the best one (about a minute)
```

## Limitations

- Prices are at a 2020 level, so the app is likely to underestimate today's prices.
- These are listing prices, not final sale prices.
- Expensive cars are rare in the data, so errors on them are larger. With other
  random train/test splits, R² ranged from 0.84 to 0.92.
- City, service history and accident history are not in the data.
