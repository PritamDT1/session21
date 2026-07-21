"""Q10. (Mini Project - Complete Streamlit App)
Build the complete Ford Car Price Prediction web app by combining all the above
steps.
Requirements:
Clean and well-commented code.
Proper error handling (if possible).
Nice layout using Streamlit elements.
Run the app locally using streamlit run app.py and take screenshots of the
working app."""


from pathlib import Path
import pandas as pd
import joblib as jb
import streamlit as st
print("Import sucessfull")



base_dir = Path(__file__).resolve().parent
session20_dir = base_dir.parent / "session20"

model = jb.load(session20_dir / "LR_ford_car.pkl")
scaler = jb.load(session20_dir / "scaler.pkl")
columns = jb.load(session20_dir / "columns.pkl")

print("Loading sucessful")

st.set_page_config("Ford Car Price Predictor",layout='wide')

print("Configuration sucessful.")


st.title("Ford Car Price Predictor")
st.write("This mode is used to predict the price of our ford car based on our requirments,Enter the car details below")

print("Adding title and discription")


print("Creating numerical input fields")

year = st.number_input("Year of Manufacturing",min_value=1950,max_value=2026,value=2021)

mileage =  st.number_input("Mileage of the car",min_value=1,max_value=500,value=50)

tax = st.number_input("Tax on the car",min_value=0,max_value=200,value=38)

mpg = st.number_input("Miles per gallon",min_value=1,max_value=5,value=2)

engine_size = st.number_input("Engine Size of the car",min_value=1,max_value=5,value=3)


transmission = st.selectbox("Transmission:",['Automatic','Manual','Semi-Auto'])

fuel_type = st.selectbox("Fuel Type",['Petrol','Diesel','Hybrid','electric','etc.'])

# selct box is useful for chossing one option from list of multiple options .
print("Entering the transmission and fuel type")


modl = st.text_input("Model",value="Edge")

btn = st.button("Predict")

print("Creating the predict button")

input_data = {'year':year,
        'mileage':mileage,
        'tax':tax,
        'mpg':mpg,
        'engineSize':engine_size}

numeric_cols = ['year','mileage','tax','mpg','engineSize']
input_df = pd.DataFrame([input_data])
input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

for i in columns:
    if i not in input_df.columns:
        input_df[i]=0

input_df[f"model_{modl}"] = 1
input_df[f"transmission_{transmission}"] = 1
input_df[f"fuelType_{fuel_type}"] = 1


if btn:
    predicted_price = model.predict(input_df)
    predicted_price = pd.to_numeric(predicted_price).round(2)
    s = "$"
    s = s+str(predicted_price[0])
    st.success(s)

    print(f"Predicted price is:{s}")




