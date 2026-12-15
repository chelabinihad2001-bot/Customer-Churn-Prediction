
import streamlit as st
import pandas as pd
import joblib

# Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Charger le modèle et les encodeurs
@st.cache_resource
def load_bundle():
    return joblib.load("models/churn_bundle.pkl")

bundle = load_bundle()

model = bundle["model"]
encoders = bundle["encoders"]
feature_columns = bundle["feature_columns"]
numeric_defaults = bundle["numeric_defaults"]

# Titre
st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer will leave the company.")

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a page",
    ["Dashboard", "Prediction"]
)

if page == "Dashboard":
    st.title("Customer Dashboard")
    st.metric("Number of model features", len(feature_columns))
    st.write("Welcome to the Customer Churn Prediction dashboard.")

elif page == "Prediction":
    st.header("Customer Information")

    values = {}

    # Formulaire dynamique
    with st.form("customer_form"):

        st.subheader("Customer details")

        for col in feature_columns:

            if col in encoders:
                choices = list(encoders[col].classes_)

                selected = st.selectbox(
                    col,
                    choices,
                    key=col
                )

                values[col] = encoders[col].transform(
                    [selected]
                )[0]

            else:
                default = float(numeric_defaults[col])

                values[col] = st.number_input(
                    col,
                    value=default,
                    key=col
                )

        submitted = st.form_submit_button("Predict Churn")

    if submitted:

        input_df = pd.DataFrame(
            [values],
            columns=feature_columns
        )

        prediction = model.predict(input_df)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ This customer is likely to leave.")
        else:
            st.success("✅ This customer is likely to stay.")

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_df)[0][1]
            st.metric(
                "Churn probability",
                f"{probability * 100:.2f}%"
            )
            st.progress(float(probability))
