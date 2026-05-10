# Apartment Price Prediction

This project focuses on predicting apartment prices using machine learning regression techniques. The goal is to estimate the price of an apartment based on various features such as location, size, number of rooms, and more.

## Summary of Findings

### Data Overview
- **Dataset Size**: 2096 rows, 11 attributes.
- **Attributes**: Images count, Price (target), Title, City, Area (m²), Rooms, Floor, Seller type, Registered status, Garage, Parking.

### Exploratory Data Analysis (EDA)
- **Data Issues**: Identified 83 listings with a price of 1, and others with prices as low as 20,000 or as high as 5,000,000 for small apartments. Over 200 duplicate rows were found.
- **Correlations**: Apartment area (`Kvadratura`), number of rooms (`Sobe`), and city (`Grad`) showed the strongest correlation with the price. Lasso regression confirmed these as the most significant features.
- **Distribution**: The price distribution was highly skewed. Applying a log transformation helped normalize the distribution.
- **Attributes**: Features like `Sprat` (floor) were found to be inconsistent, containing both numerical and categorical values (e.g., "prizemlje", "potkrovlje").
- **Seller Type**: 90% of the listings were from agencies, which showed slightly different price distributions compared to owners or investors.

### Preprocessing
- **Handling Outliers**: Removed listings with prices below 20,000 or price/m² ratios outside the (800, 6000) range.
- **Transformations**: Log transformation for the target variable (`Cena`).
- **Scaling**: Used `RobustScaler` for numerical features to handle remaining outliers.
- **Encoding**: One-hot encoding for `Grad` and `Prodavac`. Binary encoding for `Uknjizen`, `Garaza`, and `Parking`.
- **Feature Selection**: Dropped `Naziv`, `Sprat`, and `Uknjizen` as they did not improve model performance.

### Models and Results
Several algorithms were tested using cross-validation (MAPE metric):
- Linear Regression, Lasso, Ridge, ElasticNet: ~0.205
- KNN: 0.191
- **SVR (Best)**: 0.186
- HistGradientBoostingRegressor: 0.193

The final model uses **Support Vector Regression (SVR)** with the following hyperparameters: `C=66`, `gamma=0.0105`, `epsilon=0.101`.

## How to Run

To run the prediction script, use the following command:

```bash
python final_submission.py <path_to_train_json> <path_to_test_json>
```

Example:
```bash
python final_submission.py train.json test.json
```
