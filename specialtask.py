from pathlib import Path as p
import joblib as jb
import pandas as pd
import streamlit as st

base_dir = p(__file__).resolve().parent

session21_dir = base_dir.parent/"session21"

model = jb.load(session21_dir/"lr_lifeexpency.pki")

columns = jb.load(session21_dir/"lr_lifeexp-columns.pki")

scaler = jb.load(session21_dir/"lr_liefeexp-scaler.pki")

countries = jb.load(session21_dir/'cntry.pki')

st.set_page_config(page_title="Cholate Amount Predection",layout="centered")
st.title("Life Expentency Pridector")

# Numerical columns
st.write("This moder is to predict life Expentency based on different Parameters.")

Year = st.number_input("Year",min_value=2000,max_value=	2015,value=2015)

Adult_Mortality = st.number_input("Adult Mortality",min_value=1,max_value=723,value=228)

Alcohol = st.number_input("Alcohol",min_value=0,max_value=17,value=2)

Hepatitis_B = st.number_input("Hepatitis",min_value=1,max_value=99,value=97)

Measles = st.number_input("Measles",min_value=0,max_value=21218,value=360)

BMI = st.number_input("BMI",min_value=1,max_value=87,value=56)

Diphtheria  = st.number_input("Diphtheria ",min_value=2,max_value=99,value=97)

GDP = st.number_input("GDP",min_value=1,max_value=119172,value=5910)

Population = st.number_input("Population",min_value=3,max_value=10,value=5)

thinness__1_19_years = st.number_input("thinness  1-19 years",min_value=0,max_value=27,value=7)

thinness_5_9_years = st.number_input(" thinness 5-9 years",min_value=0,max_value=28,value=7)

Income_composition_of_resources = st.number_input("Income composition of resources",min_value=0,max_value=10,value=0)

Schooling = st.number_input("Schooling",min_value=0,max_value=20,value=14)



    
# categorical columns

#cat_columns = ['Product', 'Country', 'Channel', 'Salesperson']

status = st.selectbox("Status",['Developing', 'Developed'])

country = st.selectbox("Countries",countries)


input_dt = {
    'Year':Year,
    'Adult Mortality':Adult_Mortality,
    'Alcohol':Alcohol,
    'Hepatitis B':Hepatitis_B,
    'Measles ':Measles,
    ' BMI ':BMI,
    'Diphtheria ':Diphtheria,
    'GDP':GDP,
    'Population':Population,
    ' thinness  1-19 years':thinness__1_19_years,
    ' thinness 5-9 years':thinness_5_9_years,
    'Income composition of resources':Income_composition_of_resources,
    'Schooling':Schooling
}

input_df = pd.DataFrame([input_dt])
num_col =  ['Year','Adult Mortality',
       'Alcohol', 'Hepatitis B', 'Measles ', ' BMI ',
        'Diphtheria ', 'GDP', 'Population', ' thinness  1-19 years',
       ' thinness 5-9 years', 'Income composition of resources', 'Schooling']

input_df[num_col] = scaler.transform(input_df[num_col])

for fn in columns:
    if fn not in input_df.columns:
        input_df[fn] = 0
        
input_df[f"Country_{country}"] = 1
input_df[f"Status_{status}"] = 1


btn = st.button("Predict")

if btn:
    predection = model.predict(input_df)
    z = ['Life expectancy ', 'Adult Mortality', 
        'percentage expenditure', 'Hepatitis B',
        'Total expenditure', 'Diphtheria ',
       ' HIV/AIDS', ' thinness  1-19 years',
       ' thinness 5-9 years', 'Income composition of resources', 'Schooling']
    
    for i, j in zip(predection[0], z):
        st.success(f"{j}: {i:.2f}")
        
        

