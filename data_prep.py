"""Load the raw CarDekho file and turn it into a clean table for modelling."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "car_details_v3.csv"

# The newest cars in the file are from 2020, so age is measured from 2020.
REFERENCE_YEAR = 2020
MAX_KM = 500_000  # a few listings show 15-23 lakh km, which are typing errors

TARGET = "selling_price"
NUMERIC = ["age", "km_driven", "mileage", "engine", "max_power", "seats"]
CATEGORICAL = ["brand", "fuel", "seller_type", "transmission", "owner"]


def first_number(column):
    """'23.4 kmpl' -> 23.4, '1248 CC' -> 1248.0, ' bhp' -> missing."""
    return pd.to_numeric(column.str.extract(r"(\d+\.?\d*)")[0])


def load_raw():
    return pd.read_csv(DATA_FILE)


def clean(raw):
    df = raw.copy()

    # 1. Text columns with units become numbers.
    for col in ["mileage", "engine", "max_power"]:
        df[col] = first_number(df[col])
        df[col] = df[col].mask(df[col] == 0)  # 0 kmpl / 0 bhp means "not known"

    # 2. New features.
    df["brand"] = df["name"].str.split().str[0].replace({"Land": "Land Rover"})
    df["age"] = REFERENCE_YEAR - df["year"]

    # 3. Remove repeated listings. Price is ignored in the comparison so that the
    #    same car can never be in both the training and the test data.
    details = [c for c in raw.columns if c != TARGET]
    df = df.loc[~raw.duplicated(subset=details)]

    # 4. Remove impossible odometer readings.
    df = df[df["km_driven"].between(100, MAX_KM)]

    # torque is dropped: it is written in many different formats and units.
    # Missing values are NOT filled here. The model pipeline does it using the
    # training data only, so nothing leaks from the test data.
    return df[["name", *NUMERIC, *CATEGORICAL, TARGET]].reset_index(drop=True)


if __name__ == "__main__":
    raw = load_raw()
    df = clean(raw)
    print(f"Raw listings:   {len(raw):,}")
    print(f"Clean listings: {len(df):,}")
    print("\nMissing values after cleaning:")
    print(df.isna().sum())
