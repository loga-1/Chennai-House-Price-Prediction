# Chennai House Price Prediction 🏠

A Machine Learning project that predicts house prices in Chennai using Python, Linear Regression, and Streamlit.

## Project Overview

This project uses machine learning to estimate house prices based on property details such as:

- Area (sq. ft.)
- Number of bedrooms
- Number of bathrooms
- Location
- Property type
- Age of the property

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
Chennai-House-Price-Prediction/
├── app/
│   └── app.py
├── dataset/
│   └── chennai_house_price_sample.csv
├── models/
│   ├── house_price_model.pkl
│   └── scaler.pkl
├── notebooks/
│   ├── 01_data_understanding.py
│   └── 02_data_preprocessing.py
└── README.md
```

## Machine Learning Model

- Algorithm: Linear Regression
- Training Data: 80%
- Testing Data: 20%
- R² Score: 96.63%

**Note:** The dataset is a synthetic sample dataset created for learning and demonstration purposes. The results do not represent actual Chennai property market prices.

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/loga-1/Chennai-House-Price-Prediction.git
```

### 2. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn streamlit joblib
```

### 3. Run the Streamlit App

```bash
streamlit run app/app.py
```

## Project Goal

To understand the complete machine learning workflow, including data preprocessing, model training, evaluation, and deployment using Streamlit.
