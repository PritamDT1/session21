# Session 21 - Machine Learning Model Deployment with Streamlit

## 📋 Overview

This session covers building interactive web applications using **Streamlit** to deploy machine learning models. The project demonstrates how to create user-friendly frontends for predictive models with real-time predictions.

## 🎯 Project Structure

### Main Files

- **`Specialtask.ipynb`** - Jupyter notebook containing the main data analysis and model training for life expectancy prediction
- **`specialtask.py`** - Streamlit application for Life Expectancy Predictor
- **`optionaltask.py`** - Streamlit application for Chocolate Amount Predictor (bonus task)
- **`app.py`** - Step-by-step Ford Car Price Predictor with detailed Q&A format and comments
- **`app2.py`** - Complete Ford Car Price Prediction web app (production version)

### Model Files (Pickle Files)

- **`lr_lifeexpency.pki`** - Trained Linear Regression model for life expectancy prediction
- **`lr_lifeexp-columns.pki`** - Encoded feature column names for life expectancy model
- **`lr_liefeexp-scaler.pki`** - StandardScaler for normalizing numerical features (life expectancy)
- **`cntry.pki`** - List of countries for dropdown selection
- **`LR_Choclate.pki`** - Trained model for chocolate amount prediction (from session 20)

## 🚀 Quick Start

### Prerequisites

```bash
pip install streamlit pandas numpy matplotlib seaborn joblib scikit-learn
```

### Running the Applications

#### Life Expectancy Predictor
```bash
streamlit run specialtask.py
```

#### Chocolate Amount Predictor
```bash
streamlit run optionaltask.py
```

#### Ford Car Price Predictor (Learning Version)
```bash
streamlit run app.py
```

#### Ford Car Price Predictor (Production Version)
```bash
streamlit run app2.py
```

## 📊 Key Features

### Life Expectancy Predictor (`specialtask.py`)
- **Input Parameters:**
  - Year (2000-2015)
  - Adult Mortality
  - Alcohol Consumption
  - Hepatitis B Vaccination Rate
  - Measles Cases
  - BMI (Body Mass Index)
  - Diphtheria Vaccination Rate
  - GDP
  - Population
  - Thinness (1-19 years and 5-9 years)
  - Income Composition of Resources
  - Schooling Years
  - Country Selection
  - Development Status (Developing/Developed)

- **Output:** Predicted life expectancy and related health metrics

### Chocolate Amount Predictor (`optionaltask.py`)
- Predicts chocolate sales based on:
  - Discount Percentage
  - Price per Box
  - Marketing Spend
  - Boxes Shipped
  - Product Type
  - Country
  - Channel (Retail/Online/Wholesale)
  - Salesperson

### Ford Car Price Predictor (`app.py` & `app2.py`)
- Predicts car price based on:
  - Manufacturing Year
  - Mileage
  - Tax
  - MPG (Miles Per Gallon)
  - Engine Size
  - Transmission Type
  - Fuel Type
  - Model Name

## 🔧 Technical Stack

- **Streamlit** - Web app framework
- **Pandas** - Data manipulation
- **NumPy** - Numerical computations
- **Scikit-learn** - Machine Learning models
- **Joblib** - Model serialization/deserialization
- **Matplotlib & Seaborn** - Data visualization

## 📝 Learning Outcomes

By completing this session, you will understand:

1. **Streamlit Basics**
   - Setting page configuration
   - Creating titles and descriptions
   - Building input forms (number inputs, selectboxes, text inputs)
   - Displaying predictions and results

2. **Model Deployment**
   - Loading pre-trained models
   - Preprocessing user inputs
   - Feature scaling
   - Making predictions

3. **Data Preprocessing**
   - One-hot encoding for categorical variables
   - Feature scaling with StandardScaler
   - Aligning input columns with training columns

4. **Web App Development**
   - Interactive UI design
   - Real-time prediction
   - User input validation
   - Result display and formatting

## 💡 Key Concepts

### Feature Scaling
The applications use StandardScaler to normalize numerical features before prediction to ensure consistency with the model's training data.

### One-Hot Encoding
Categorical variables (Country, Status, Product, etc.) are converted to numerical format using one-hot encoding to match the model's expected input format.

### Streamlit Components Used
- `st.number_input()` - Numerical input fields
- `st.selectbox()` - Dropdown selection
- `st.text_input()` - Text input
- `st.button()` - Prediction trigger
- `st.success()` - Display successful predictions
- `st.write()` - Display text and descriptions
- `st.title()` - Page title

## 📂 Related Sessions

- **Session 20** - Model Training (Ford Car Price, Chocolate Amount)
- This session builds upon the models created in Session 20

## 🔍 Notes

- Model files are in `.pki` format (joblib pickle files)
- The notebook requires access to the "Life Expectancy Data.csv" dataset
- All Streamlit apps follow a centered layout for better UX
- Input validation is handled through min/max value constraints

## 🎓 Assignment Tasks

1. **Q1-Q9** - Create the Ford Car Price Predictor with detailed step-by-step implementation (See `app.py`)
2. **Q10** - Build the complete production-ready application (See `app2.py`)
3. **Special Task** - Create the Life Expectancy Predictor (See `specialtask.py`)
4. **Optional Task** - Create a Streamlit frontend for Session 20 models (See `optionaltask.py`)

## ✅ Verification

To verify the applications work correctly:

1. All model files are loaded successfully
2. Input fields accept the specified ranges
3. Predictions are displayed with proper formatting
4. The UI is responsive and user-friendly

---

**Created:** Session 21 - Industrial Training  
**Topic:** Streamlit Model Deployment  
**Status:** Complete
