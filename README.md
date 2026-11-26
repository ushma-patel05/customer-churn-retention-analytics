
# Customer Churn Prediction & Retention Analytics

## Project Overview

Customer Churn Prediction & Retention Analytics is a
machine learning project that predicts customers who are
likely to discontinue a company's services.

The project uses Python, Scikit-learn, Random Forest,
Logistic Regression, K-Means Clustering, SHAP and Streamlit
to provide predictive insights and retention strategies.

## Objectives

- Predict customer churn using machine learning.
- Perform exploratory data analysis.
- Identify important churn-related factors.
- Segment customers using K-Means clustering.
- Explain predictions using SHAP.
- Provide actionable customer retention recommendations.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- SHAP
- Plotly
- Joblib

## Machine Learning Workflow

1. Dataset collection
2. Data cleaning and preprocessing
3. Exploratory data analysis
4. Feature engineering
5. Model training
6. Model evaluation
7. Customer segmentation
8. SHAP explainability
9. Interactive dashboard development

## Models Implemented

- Logistic Regression
- Random Forest Classifier
- K-Means Clustering

## Dashboard Features

- Customer churn overview
- Churn rate visualization
- Customer behaviour analysis
- Individual churn prediction
- Customer segmentation
- Model performance comparison
- SHAP-based feature importance
- Retention recommendations

## Dataset

IBM Telco Customer Churn Dataset.

The dataset contains customer demographics,
account information, subscribed services and churn labels.

## Installation

Clone the repository:

```bash
git clone https://github.com/ushma-patel05/customer-churn-retention-analytics
cd customer-churn-retention-analytics
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train.py
```

Run the dashboard:

```bash
streamlit run app.py
```

## Project Structure

```text
customer-churn-retention-analytics/
├── data/
├── models/
├── notebooks/
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Expected Outcome

The application provides customer churn predictions,
identifies high-risk customers, explains important
prediction factors and supports data-driven retention
decisions.

## Author

Developed as a Machine Learning and Data Science project.
