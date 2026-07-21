"""Optional Task:
Create a Frontend for Model you created in Optional Assignment 20"""

import pandas as pd
import numpy as np
import streamlit as st
import joblib as jb
from pathlib import Path as path

base_dir = path(__file__).resolve().parent

session20_dir = base_dir.parent/"session20"

model = jb.load(session20_dir/"LR_Choclate.pki")

columns = jb.load(session20_dir/"LR_cholate-columns.pki")



scaler = jb.load(session20_dir/"LR_Cholate-scaler.pki")
st.set_page_config(page_title="Cholate Amount Predection",layout="centered")
st.title("Cholate Amount Predection")

# Numerical columns
st.write("This moder is to predict the price of cholate based on region and differnt parmeters")

Discount_Pct = st.number_input("Discount Per cholate",min_value=0,max_value=30,value=20)

Price_per_Box = st.number_input("Enter the price per Box",min_value=2,max_value=21,value=10)

Marketing_Spend = st.number_input("Enter the Markating Spend",min_value=4,max_value=798,value=200)

Boxes_Shipped = st.number_input("Enter the Markating Spend",min_value=1,max_value=3811,value=240)\
    
# categorical columns

#cat_columns = ['Product', 'Country', 'Channel', 'Salesperson']

product = st.selectbox("Product",[    'Truffle Gift Box',         '85% Dark Bar',         '70% Dark Bar',
    'Hazelnut Milk Bar',    'Almond Crunch Bar', 'Mixed Assortment Box',
     'Milk Classic Bar',    'Pralines Gift Box',   'Salted Caramel Bar',
      'White Choco Bar',        'Mint Dark Bar',      'Choco Coins Bag'])


country = st.selectbox("Country",['Australia', 'Japan', 'Germany', 'Brazil', 'India'])

channel = st.selectbox("Channel",['Retail', 'Online', 'Wholesale'])

selesperson = st.selectbox("Salesperson",[    'Arjun Mehta',   'Hannah Müller',       'Yuki Sato',    'Lucas Walker',
    'Ananya Gupta',     'Rohan Patel',    'Priya Sharma',   'Carlos Mendez',
   'Camila Santos',    'Emily Clarke',   'Beatriz Souza',    'James Carter',
    'Felix Becker', 'Rafael Oliveira', 'Michael Johnson',   'Sora Watanabe',
  'Isabella Rossi',  'Olivia Bennett',   'Gabriel Silva',   'Haruto Tanaka',
   'Lukas Schmidt',   'Sophie Dubois',    'Daniel Weber',    'Henry Foster',
  'Laura Hoffmann'])


input_dt = {'Discount_Pct':Discount_Pct,
            'Price_per_Box':Price_per_Box,
            'Marketing_Spend':Marketing_Spend,
            'Boxes_Shipped':Boxes_Shipped}

input_df = pd.DataFrame([input_dt])
num_col =  ['Discount_Pct', 'Price_per_Box', 'Marketing_Spend', 'Boxes_Shipped']
input_df[num_col] = scaler.transform(input_df[num_col])

for fn in columns:
    if fn not in input_df.columns:
        input_df[fn] = 0
        
input_df[f"Product_{product}"] = 1
input_df[f"Country_{country}"] = 1
input_df[f"Channel_{channel}"] = 1
input_df[f"Salesperson_{selesperson}"] = 1

btn = st.button("Predict")

if btn:
    price = model.predict(input_df)
    print(f"Predicted price:${price[0]}")
    st.success(f"${price[0]}")


