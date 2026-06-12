# RetailPulse

## AI-Powered Customer Analytics & Demand Forecasting Platform

RetailPulse is a retail analytics platform that helps businesses understand customer behavior, predict future demand, and identify customers at risk of churn.

## Features

### Customer Segmentation
- RFM Analysis
- KMeans Clustering
- Customer Group Identification

### Demand Forecasting
- Prophet Time Series Forecasting
- Future Sales Prediction

### Churn Prediction
- Logistic Regression
- Customer Risk Analysis

### Dashboard
- Built with Streamlit
- Interactive Visualizations
- Business Insights

## Dataset

Online Retail Dataset (UCI Machine Learning Repository)

## Technologies Used

- Python
- Pandas
- Scikit-Learn
- Prophet
- Streamlit
- Plotly

## Project Structure

RetailPulse/
├── data/
├── src/
├── models/
├── dashboard/
└── README.md

## How to Run

1. Install dependencies

pip install -r requirements.txt

2. Run preprocessing

python src/preprocessing.py

3. Run segmentation

python src/rfm_model.py

4. Run forecasting

python src/forecasting.py

5. Run churn prediction

python src/churn_model.py

6. Run dashboard

streamlit run dashboard/app.py