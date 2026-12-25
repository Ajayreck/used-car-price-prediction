"""Streamlit app. Run:  streamlit run app.py"""
import joblib
import pandas as pd
import sklearn
import streamlit as st

from data_prep import REFERENCE_YEAR, clean, load_raw
from train import MODEL_FILE, train

st.set_page_config(page_title="Used Car Price Predictor", page_icon="🚗")


@st.cache_data
def get_cars():
    return clean(load_raw())


@st.cache_resource(show_spinner="Training the model for the first time (about a minute)...")
def get_bundle():
    """Load the saved model; train again if it is missing or was saved by
    a different scikit-learn version."""
    try:
        bundle = joblib.load(MODEL_FILE)
        if bundle["sklearn_version"] == sklearn.__version__:
            return bundle
    except Exception:
        pass
    return train()[0]


def rupees(value):
    """1234567 -> ₹12,34,567 (Indian digit grouping)"""
    digits = str(int(round(value, -3)))
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return "₹" + ",".join([*groups, tail])


cars = get_cars()
bundle = get_bundle()
model, metrics = bundle["model"], bundle["metrics"]
best = metrics["results"][metrics["best_model"]]

st.title("Used Car Price Predictor")
st.write("Choose a car and its condition to get an estimated resale price.")

left, right = st.columns(2)
brands = cars["brand"].value_counts().index.tolist()
brand = left.selectbox("Brand", brands)
names = sorted(cars.loc[cars["brand"] == brand, "name"].unique())
name = right.selectbox("Model", names)

# Specifications are filled in from the chosen model; the user can change them.
same_car = cars[cars["name"] == name]


def typical(column):
    value = same_car[column].median()
    return float(value if pd.notna(value) else cars[column].median())


fuels = sorted(cars["fuel"].unique())
owners = ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"]

age = left.slider("Car age (years)", 0, 20, 5)
km = right.number_input("Kilometres driven", 100, 500_000, 50_000, step=5_000)
fuel = left.selectbox("Fuel", fuels, index=fuels.index(same_car["fuel"].mode()[0]))
owner = right.selectbox("Owner", owners)

with st.expander("Specifications (filled in from the chosen model)"):
    a, b, c = st.columns(3)
    engine = a.number_input("Engine (cc)", 500.0, 6000.0, typical("engine"), key=f"cc-{name}")
    power = b.number_input("Max power (bhp)", 20.0, 600.0, typical("max_power"), key=f"bhp-{name}")
    mileage = c.number_input("Mileage (kmpl, or km/kg for CNG/LPG)", 5.0, 50.0,
                             typical("mileage"), key=f"kmpl-{name}")

if st.button("Predict price", type="primary"):
    car = pd.DataFrame([{
        "age": age, "km_driven": km, "mileage": mileage, "engine": engine,
        "max_power": power, "brand": brand, "fuel": fuel, "owner": owner,
        # not asked in the form; only used if training selects these columns
        "seats": typical("seats"), "transmission": same_car["transmission"].mode()[0],
        "seller_type": "Individual",
    }])
    price = float(model.predict(car[metrics["features"]])[0])
    st.metric("Estimated price", rupees(price))
    st.write(f"Likely range: **{rupees(price * metrics['range_low'])}** to "
             f"**{rupees(price * metrics['range_high'])}**. "
             f"{metrics['range_coverage_on_test']:.0%} of test cars fell inside this range.")
    st.caption(f"The data ends in {REFERENCE_YEAR}, so this is a {REFERENCE_YEAR} "
               "price level. Today's prices can be higher.")

with st.expander("How accurate is the model?"):
    st.write(f"{metrics['best_model']} was trained on {metrics['train_rows']:,} cars "
             f"and tested on {metrics['test_rows']:,} cars it had not seen.")
    one, two, three = st.columns(3)
    one.metric("R² score", f"{best['r2']:.2f}")
    two.metric("Average error", rupees(best["mae"]))
    three.metric("Average % error", f"{best['mape']:.0%}")
