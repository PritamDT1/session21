# =========================
# Life Expectancy Predictor
# =========================

from pathlib import Path as p
import joblib as jb
import pandas as pd
import streamlit as st
from streamlit_extras.add_vertical_space import add_vertical_space

# -------------------------
# Setup
# -------------------------
base_dir = p(__file__).resolve().parent
session21_dir = base_dir.parent / "session21"

model = jb.load(session21_dir / "lr_lifeexpency.pki")
columns = jb.load(session21_dir / "lr_lifeexp-columns.pki")
scaler = jb.load(session21_dir / "lr_liefeexp-scaler.pki")
countries = jb.load(session21_dir / "cntry.pki")

st.set_page_config(page_title="Life Expectancy Predictor", layout="centered")

# -------------------------
# Header with Image Banner
# -------------------------
st.image("https://s7d1.scene7.com/is/image/wbcollab/India_PM_Narendra_Modi-2?qlt=90&fmt=webp&resMode=sharp2", width=300)
st.title("🌍 Life Expectancy Predictor")
st.caption("Predict life expectancy based on health, economic, and demographic parameters.")
st.markdown("---")

# -------------------------
# Sidebar Inputs
# -------------------------
st.sidebar.header("📊 Input Parameters")
add_vertical_space(1)

Year = st.sidebar.number_input("📅 Year", min_value=2000, max_value=2015, value=2015)

Adult_Mortality = st.sidebar.number_input("⚰️ Adult Mortality", min_value=1, max_value=723, value=228)

Alcohol = st.sidebar.number_input("🍷 Alcohol Consumption", min_value=0, max_value=17, value=2)

Hepatitis_B = st.sidebar.number_input("🧪 Hepatitis B (%)", min_value=1, max_value=99, value=97)

Measles = st.sidebar.number_input("🤒 Measles Cases", min_value=0, max_value=21218, value=360)

BMI = st.sidebar.number_input("⚖️ BMI", min_value=1, max_value=87, value=56)

Diphtheria = st.sidebar.number_input("💉 Diphtheria (%)", min_value=2, max_value=99, value=97)

GDP = st.sidebar.number_input("💰 GDP", min_value=1, max_value=119172, value=5910)

Population = st.sidebar.number_input("👥 Population (log scale)", min_value=3, max_value=10, value=5)

thinness__1_19_years = st.sidebar.number_input("👶 Thinness (1-19 yrs)", min_value=0, max_value=27, value=7)

thinness_5_9_years = st.sidebar.number_input("🧒 Thinness (5-9 yrs)", min_value=0, max_value=28, value=7)

Income_composition_of_resources = st.sidebar.number_input("📊 Income Composition", min_value=0, max_value=10, value=0)

Schooling = st.sidebar.number_input("🏫 Schooling (years)", min_value=0, max_value=20, value=14)

status = st.sidebar.selectbox("🌍 Status", ['Developing', 'Developed'])

country = st.sidebar.selectbox("🏳️ Country", countries)

# -------------------------
# Data Preparation
# -------------------------
input_dt = {
    'Year': Year,
    'Adult Mortality': Adult_Mortality,
    'Alcohol': Alcohol,
    'Hepatitis B': Hepatitis_B,
    'Measles ': Measles,
    ' BMI ': BMI,
    'Diphtheria ': Diphtheria,
    'GDP': GDP,
    'Population': Population,
    ' thinness  1-19 years': thinness__1_19_years,
    ' thinness 5-9 years': thinness_5_9_years,
    'Income composition of resources': Income_composition_of_resources,
    'Schooling': Schooling
}

input_df = pd.DataFrame([input_dt])
num_col = [
    'Year', 'Adult Mortality', 'Alcohol', 'Hepatitis B', 'Measles ', ' BMI ',
    'Diphtheria ', 'GDP', 'Population', ' thinness  1-19 years',
    ' thinness 5-9 years', 'Income composition of resources', 'Schooling'
]

input_df[num_col] = scaler.transform(input_df[num_col])

for fn in columns:
    if fn not in input_df.columns:
        input_df[fn] = 0

input_df[f"Country_{country}"] = 1
input_df[f"Status_{status}"] = 1

# -------------------------
# Prediction Button
# -------------------------
btn = st.button("🚀 Predict", key=f"predict_button_{Year}_{country}")

if btn:
    predection = model.predict(input_df)
    predection = predection.flatten()

    st.subheader("📈 Prediction Results")
    st.image("https://i.pinimg.com/736x/08/17/da/0817da430c6e0b89ab1d21ebb1947a93.jpg", width=200)

    labels = [
        'Life expectancy ', 'Adult Mortality', 'percentage expenditure',
        'Hepatitis B', 'Total expenditure', 'Diphtheria ',
        'HIV/AIDS', 'thinness 1-19 years', 'thinness 5-9 years',
        'Income composition of resources', 'Schooling'
    ]

    # Display results as label-value cards
    if len(predection) == len(labels):
        st.markdown("<h4 style='color:#4CAF50;'>Predicted Values</h4>", unsafe_allow_html=True)
        for label, value in zip(labels, predection):
            st.markdown(
                f"<div style='background-color:#f9f9f9; border-left:6px solid #4CAF50; "
                f"padding:10px; margin-bottom:8px; border-radius:6px;'>"
                f"<b style='color:#333;'>{label}</b>: "
                f"<span style='color:#000; font-weight:600;'>{float(value):.2f}</span>"
                f"</div>",
                unsafe_allow_html=True
            )

    elif len(predection) == 1:
        result = float(predection[0])
        st.markdown(
            f"<div style='background-color:#f9f9f9; border-left:6px solid #4CAF50; "
            f"padding:10px; margin-bottom:8px; border-radius:6px;'>"
            f"<b style='color:#333;'>Predicted Life Expectancy</b>: "
            f"<span style='color:#000; font-weight:600;'>{result:.2f} years</span>"
            f"</div>",
            unsafe_allow_html=True
        )

    else:
        st.error("Unexpected model output shape. Please verify model training or output dimensions.")
