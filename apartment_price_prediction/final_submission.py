import sys

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_percentage_error
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor, ColumnTransformer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.svm import SVR


CATEGORICAL_COLS = ["Grad", "Prodavac"]

def solution(train_path, test_path):
    train_dataset = load_dataset(train_path, True)
    test_dataset = load_dataset(test_path, False)

    X = train_dataset.drop("Cena", axis=1)
    y = train_dataset["Cena"]

    X_test = test_dataset.drop("Cena", axis=1)
    y_test = test_dataset["Cena"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("onehot",
             OneHotEncoder(handle_unknown="ignore", drop="first"),
             CATEGORICAL_COLS),
        ],
        remainder="passthrough",
    )

    model = TransformedTargetRegressor(
        regressor=Pipeline([
            ("preprocessor", preprocessor),
            ("scaler", RobustScaler()),
            ("regressor",
             SVR(kernel="rbf", C=66, gamma=0.0105,
                 epsilon=0.101)),
        ]),
        func=np.log1p,
        inverse_func=np.expm1
    )

    model.fit(X, y)
    y_pred = model.predict(X_test)

    return mape(y_test, y_pred)


def load_dataset(path, is_train):
    return preprocess_dataset(pd.read_json(path), is_train)


def preprocess_dataset(dataset, is_train):
    if is_train:
        dataset = dataset.drop_duplicates()

        dataset = dataset[dataset["Cena"] >= 20000]
        dataset = dataset[dataset["Sobe"] < 10]

        dataset = dataset[dataset["Cena"] / dataset["Kvadratura"] < 6000]
        dataset = dataset[dataset["Cena"] / dataset["Kvadratura"] > 800]

    dataset["Slike"] = pd.to_numeric(dataset["Slike"], errors="coerce").fillna(0).astype(int)

    for col in ["Uknjizen", "Garaza", "Parking"]:
        dataset[col] = dataset[col].apply(lambda x: 1 if str(x).lower() == 'da' else 0)

    dataset = dataset.drop(['Naziv', 'Sprat', 'Uknjizen'], axis=1)
    return dataset


def mape(y_true, y_pred):
    return mean_absolute_percentage_error(y_true, y_pred)


if __name__ == "__main__":
    print(solution(sys.argv[1], sys.argv[2]))
