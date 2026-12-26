# House Price Prediction using XGBoost Regressor

## Problem statement
Manual property valuation is slow and open to bias. This project predicts the sale price of a house from its size, quality, age and location.

## Dataset
`data/kc_house_data.csv`: 21,613 house sales in King County, USA (May 2014 to May 2015), 21 columns, no missing values.

## Workflow
```mermaid
flowchart TD
    A[Load data] --> B[EDA]
    B --> C[Feature engineering]
    C --> D[80/20 split]
    D --> E[Zipcode encoding from training rows]
    E --> F[Compare 7 models]
    F --> G[Tune XGBoost]
    G --> H[Feature importance and SHAP]
    H --> I[Price prediction function]
```

## Results
| Model | Test R² | Test MAE ($) | Test RMSE ($) | Test MAPE |
|---|---|---|---|---|
| **XGBoost (tuned)** | **0.888** | **64,523** | **130,322** | **11.7%** |
| XGBoost (default) | 0.886 | 68,618 | 131,352 | 12.4% |
| Random Forest | 0.872 | 71,496 | 139,252 | 13.0% |
| K-Neighbors | 0.812 | 89,170 | 168,799 | 15.8% |
| Linear, Lasso, Ridge | 0.789 | about 103,600 | about 178,500 | 20.0% |
| Decision Tree | 0.715 | 101,514 | 207,747 | 18.2% |

The most important features are `grade`, `waterfront`, zipcode price level and `sqft_living`.

![Feature importance](images/feature_importance.png)
![SHAP values](images/shap_beeswarm.png)

## Project files
| File | Purpose |
|---|---|
| `house_price_prediction_xgboost.ipynb` | Full analysis |
| `preprocessing.py` | Features and zipcode encoder |
| `tune.py` | Hyperparameter search |
| `hyperparameter_search_results.csv` | Scores of the 50 candidates |
| `models/house_price_model.pkl` | Trained pipeline |

## How to run
```bash
pip install -r requirements.txt
jupyter notebook house_price_prediction_xgboost.ipynb
```

## Limitations
The data covers one county and one year. Some houses were sold twice and can appear in both train and test. Errors are larger for luxury homes.

## Tech stack
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, SHAP, joblib, Jupyter
