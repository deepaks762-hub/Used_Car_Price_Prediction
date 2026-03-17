
# app.py — Streamlit app for AutoValue (Final version without Notes section)
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

st.set_page_config(page_title="AutoValue — Used Car Price Predictor", layout="centered")

st.title("AutoValue — Predict Resale Value of a Used Car")
st.write("Simple demo app for your project. Enter car details and click **Predict**.")

# file paths
MODEL_FILE = Path("used_car_price_model.joblib")
DATA_FILE = Path("used_car_dataset_10rows.csv")

# helper: generate small dataset if not present
def generate_sample_dataset(path, n=10, seed=42):
    import random
    random.seed(seed)
    car_names = ["Maruti Swift", "Hyundai i20", "Honda City", "Tata Nexon", "Toyota Innova",
                 "Mahindra XUV500", "Renault Kwid", "Ford EcoSport", "Kia Seltos", "Skoda Rapid"]
    fuel_types = ["Petrol", "Diesel", "CNG", "Electric"]
    transmissions = ["Manual", "Automatic"]
    seller_types = ["Dealer", "Individual"]
    years = list(range(2005, 2023))
    data = []
    for _ in range(n):
        car = random.choice(car_names)
        year = random.choice(years)
        fuel = random.choice(fuel_types)
        trans = random.choice(transmissions)
        kms = random.randint(10000, 150000)
        seller = random.choice(seller_types)
        owners = random.randint(0, 3)
        age = 2025 - year
        if age < 5 and kms < 40000:
            condition = "Excellent"
        elif age <= 10 and kms < 80000:
            condition = "Good"
        elif age <= 15 and kms < 120000:
            condition = "Average"
        else:
            condition = "Poor"
        base_price = 10 - (age * 0.4) - (owners * 0.5)
        if fuel == "Diesel":
            base_price += 1.5
        elif fuel == "Electric":
            base_price += 3
        if trans == "Automatic":
            base_price += 1
        price = round(max(1, base_price - (kms / 100000) * 2 + random.uniform(-1, 1)), 2)
        data.append([car, year, fuel, trans, kms, seller, owners, condition, price])
    df = pd.DataFrame(data, columns=[
        "Car_Name", "Year_of_Manufacture", "Fuel_Type", "Transmission",
        "Kilometers_Driven", "Seller_Type", "Owner_Count", "Condition", "Selling_Price"
    ])
    df.to_csv(path, index=False)
    return df

# ensure dataset exists
if not DATA_FILE.exists():
    st.info("Dataset not found — generating a small sample dataset automatically.")
    df = generate_sample_dataset(DATA_FILE)
else:
    df = pd.read_csv(DATA_FILE)

# try to load model; if missing, train a quick model
def load_or_train_model(model_path, data_df):
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split

    CURRENT_YEAR = 2025
    if "Age" not in data_df.columns:
        data_df["Age"] = CURRENT_YEAR - data_df["Year_of_Manufacture"]

    X = data_df.drop(columns=["Selling_Price", "Year_of_Manufacture"], errors="ignore")
    y = data_df["Selling_Price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    numeric_features = [c for c in ["Age", "Kilometers_Driven", "Owner_Count"] if c in X.columns]
    categorical_features = [c for c in ["Car_Name", "Fuel_Type", "Transmission", "Seller_Type", "Condition"] if c in X.columns]

    sentinel = "__UNKNOWN__"
    for col in categorical_features:
        train_vals = set(X_train[col].astype(str).unique())
        X_test[col] = X_test[col].astype(str).apply(lambda v: v if v in train_vals else sentinel)

    dummy = {}
    for c in X_train.columns:
        if c in numeric_features:
            dummy[c] = X_train[c].median() if len(X_train) > 0 else 0
        else:
            dummy[c] = sentinel
    X_train_with_dummy = pd.concat([X_train, pd.DataFrame([dummy])], ignore_index=True)
    y_train_with_dummy = pd.concat([y_train.reset_index(drop=True), pd.Series([y_train.median() if len(y_train)>0 else 0])], ignore_index=True)

    try:
        ohe = OneHotEncoder(handle_unknown="error", drop="first", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="error", drop="first", sparse=False)

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", ohe, categorical_features),
    ])

    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    pipe.fit(X_train_with_dummy, y_train_with_dummy)
    joblib.dump(pipe, model_path)
    return pipe

if MODEL_FILE.exists():
    try:
        model = joblib.load(MODEL_FILE)
        st.success("Loaded trained model.")
    except Exception as e:
        st.warning("Failed to load model file — retraining. " + str(e))
        model = load_or_train_model(MODEL_FILE, df)
        st.success("Trained and saved model.")
else:
    st.info("Model file not found — training a quick model (this may take a few seconds).")
    model = load_or_train_model(MODEL_FILE, df)
    st.success("Trained and saved model.")

# ------------------------
# UI: Select an example car
# ------------------------
st.markdown("---")
st.header("Select a sample car from dataset")

def row_label(row):
    return f"{row['Car_Name']} ({int(row['Year_of_Manufacture'])}) — {row['Fuel_Type']} — {int(row['Kilometers_Driven']):,} km — {int(row['Owner_Count'])} owner(s)"

df = df.reset_index(drop=True)
labels = [row_label(df.loc[i]) for i in range(len(df))]
selected_idx = st.selectbox("Pick a car (example row)", options=list(range(len(df))), format_func=lambda i: labels[i])

selected_row = df.loc[selected_idx]

st.subheader("Selected car details")
st.table(pd.DataFrame([selected_row]).T.rename(columns={0: "Value"}))

col1, col2 = st.columns(2)

with col1:
    if st.button("Predict Price for Selected Car"):
        sample = pd.DataFrame([{
            "Car_Name": selected_row["Car_Name"],
            "Age": 2025 - int(selected_row["Year_of_Manufacture"]),
            "Kilometers_Driven": int(selected_row["Kilometers_Driven"]),
            "Owner_Count": int(selected_row["Owner_Count"]),
            "Fuel_Type": selected_row["Fuel_Type"],
            "Transmission": selected_row["Transmission"],
            "Seller_Type": selected_row["Seller_Type"],
            "Condition": selected_row["Condition"]
        }])
        try:
            pred = model.predict(sample)[0]
            st.metric("Predicted Selling Price (lakhs)", f"{pred:.2f}")
            st.success("Price prediction complete.")
        except Exception as e:
            st.error("Price prediction failed: " + str(e))

with col2:
    if st.button("Predict Sale Likelihood for Selected Car"):
        year = int(selected_row["Year_of_Manufacture"])
        owners = int(selected_row["Owner_Count"])

        if year < 2015:
            year_phrase = "manufactured before 2015, which makes it older and generally less attractive to buyers."
            year_flag = "low"
        else:
            year_phrase = "manufactured in 2015 or later, which makes it more recent and generally more attractive to buyers."
            year_flag = "high"

        if owners >= 2:
            owner_phrase = "It has already had multiple previous owners (selling around to a 3rd+ owner), which lowers buyer confidence."
            owner_flag = "low"
        elif owners == 1:
            owner_phrase = "It has one previous owner — resale chance is moderate, depending on condition and price."
            owner_flag = "medium"
        else:
            owner_phrase = "This is being resold by the first owner (selling to 2nd owner), which is a positive signal and increases chances of sale."
            owner_flag = "high"

        flags = [year_flag, owner_flag]
        if flags.count("low") >= 1 and flags.count("high") == 0:
            overall = "Lower chance to sell"
            tone = "red"
            advice = "Expect it to take longer to find a buyer; consider pricing competitively or improving condition."
        elif flags.count("high") >= 2:
            overall = "Higher chance to sell"
            tone = "green"
            advice = "This car looks attractive to buyers — highlight recent manufacture year and single-owner history in the listing."
        else:
            overall = "Moderate chance to sell"
            tone = "orange"
            advice = "Sale likelihood is mixed — make sure to present good service history and set a fair price."

        sentence = f"Summary: The selected car is {year_phrase} {owner_phrase} Overall: **{overall}**. {advice}"
        if tone == "green":
            st.success(sentence)
        elif tone == "orange":
            st.warning(sentence)
        else:
            st.error(sentence)

# keep only dataset preview (removed Notes)
st.markdown("---")
with st.expander("Preview dataset (10 rows)"):
    st.dataframe(df.head(10))
