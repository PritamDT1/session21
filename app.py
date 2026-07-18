"""Q1. (Setup and Libraries) 
Create a new Python file named app.py. 
Import the required libraries: streamlit, pandas, and joblib. 
Write comments explaining the purpose of each library. 
"""

from pathlib import Path

# pandas is used for data manipulation and DataFrame operations
import pandas as pd

# joblib is used for saving/loading machine learning models or other Python objects
import joblib as jb

# streamlit is used for building the web app UI
import streamlit as st
print("Import sucessfull")

"""Q2. (Loading Model and Preprocessing Objects) 
Write code to load the saved files: 
LR_model.pkl (trained model) 
scaler.pkl (StandardScaler) 
columns.pkl (encoded column names) 
Use joblib.load() and store them in variables model, scaler, and encoded_columns. 
"""

base_dir = Path(__file__).resolve().parent
session20_dir = base_dir.parent / "session20"

model = jb.load(session20_dir / "LR_ford_car.pkl")
scaler = jb.load(session20_dir / "scaler.pkl")
columns = jb.load(session20_dir / "columns.pkl")

print("Loading sucessful")

"""Q3. (Page Configuration)
Configure the Streamlit page using st.set_page_config().
Set page_title as "Ford Car Price Predictor".
Set layout as "centered".
Add a comment explaining why these settings are used."""

st.set_page_config(page_title="Ford Car Price Predictor",layout="centered")
# these setting is used to set the configuration of out streamlit page

print("Configuration sucessful.")

"""Q4. (Title and Description)
Display:
A main title using st.title().
A short description using st.write().
Example: "Enter the car details below to predict its selling price."""

st.title("Ford Car Price Predictor")
st.write("This mode is used to predict the price of our ford car based on our requirments,Enter the car details below")

print("Adding title and discription")

"""Q5. (Numerical Input Fields)
Create input fields using st.number_input() for the following:
Manufacturing Year (year)
Mileage
Road Tax (tax)
MPG
Engine Size
Set appropriate min_value, max_value, and default value."""

print("Creating numerical input fields")

year = st.number_input("Year of Manufacturing",min_value=1950,max_value=2026,value=2021)

mileage =  st.number_input("Mileage of the car",min_value=1,max_value=500,value=50)

tax = st.number_input("Tax on the car",min_value=0,max_value=200,value=38)

mpg = st.number_input("Miles per gallon",min_value=1,max_value=5,value=2)

engine_size = st.number_input("Engine Size of the car",min_value=1,max_value=5,value=3)

"""Q6. (Categorical Input using Dropdowns)
Create dropdowns using st.selectbox() for:
Transmission (Automatic, Manual, Semi-Auto)
Fuel Type (Petrol, Diesel, Hybrid, etc.)
Add comments explaining the advantage of using selectbox."""

transmission = st.selectbox("Transmission:",['Automatic','Manual','Semi-Auto'])

fuel_type = st.selectbox("Fuel Type",['Petrol','Diesel','Hybrid','electric','etc.'])

# selct box is useful for chossing one option from list of multiple options .
print("Entering the transmission and fuel type")


"""Q7. (Text Input and Predict Button)
Take car model name using st.text_input().
Create a Predict Price button using st.button()."""

modl = st.text_input("Model",value="Edge")

btn = st.button("Predict")

print("Creating the predict button")

"""Q8. (Creating Input DataFrame & Encoding)
When the Predict button is clicked:
Create a pandas DataFrame from user inputs.
Perform One-Hot Encoding using pd.get_dummies().
Align the columns with the training columns (encoded_columns)."""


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

#

    
    
"""Q9. (Feature Scaling and Prediction)
Identify numerical columns and apply the loaded scaler.
Make prediction using the loaded model.
Display the predicted price using st.success() with proper formatting (£ and 2
decimal places)."""


if btn:
    predicted_price = model.predict(input_df)
    predicted_price = pd.to_numeric(predicted_price).round(2)
    s = "$"
    s = s+str(predicted_price[0])
    st.success(s)

    print(f"Predicted price is:{s}")




