
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import shap
import plotly.express as px
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# Load files
@st.cache_resource
def load_assets():
    model = joblib.load("models/churn_model.pkl")
    scaler = joblib.load("models/segment_scaler.pkl")
    kmeans = joblib.load("models/kmeans.pkl")

    with open("models/metrics.json") as f:
        metrics = json.load(f)

    return model, scaler, kmeans, metrics

@st.cache_data
def load_data():
    return pd.read_csv("data/segmented_customers.csv")

model, scaler, kmeans, metrics = load_assets()
df = load_data()

# Sidebar
st.sidebar.title("Churn Analytics")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Customer Prediction",
        "Customer Segmentation",
        "Model Explainability"
    ]
)

st.title("Customer Churn Prediction & Retention Analytics")
st.caption(
    "Machine Learning | Customer Intelligence | Retention Strategy"
)

# Dashboard overview
if page == "Dashboard Overview":

    total = len(df)
    churned = int(df["Churn"].sum())
    retained = total - churned
    churn_rate = churned / total * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Retained Customers", f"{retained:,}")
    c4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Customer Churn Distribution")

        fig = px.pie(
            df,
            names="Churn",
            hole=0.5,
            title="Churn vs Retained"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Churn by Contract")

        contract_data = df.groupby(
            "Contract"
        )["Churn"].mean().reset_index()

        contract_data["Churn"] *= 100

        fig = px.bar(
            contract_data,
            x="Contract",
            y="Churn",
            color="Churn",
            title="Churn Rate by Contract Type",
            labels={"Churn": "Churn Rate (%)"}
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly Charges vs Tenure")

    fig = px.scatter(
        df,
        x="tenure",
        y="MonthlyCharges",
        color="Churn",
        hover_data=["Contract", "PaymentMethod"],
        title="Customer Behaviour Analysis"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model Performance")

    best = metrics["best_model"]
    st.write(f"Selected Model: **{best}**")

    model_results = pd.DataFrame(
        metrics["models"]
    ).T

    st.dataframe(
        model_results.style.format("{:.3f}"),
        use_container_width=True
    )

# Customer prediction
elif page == "Customer Prediction":

    st.subheader("Predict Individual Customer Churn")

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender", ["Male", "Female"]
            )
            senior = st.selectbox(
                "Senior Citizen", [0, 1]
            )
            partner = st.selectbox(
                "Partner", ["Yes", "No"]
            )
            dependents = st.selectbox(
                "Dependents", ["Yes", "No"]
            )
            tenure = st.slider(
                "Tenure (Months)", 0, 72, 12
            )

        with col2:
            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )
            multiple = st.selectbox(
                "Multiple Lines", ["Yes", "No", "No phone service"]
            )
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )
            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with col3:
            device = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )
            tech = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )
            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )
            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        col4, col5 = st.columns(2)

        with col4:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

        with col5:
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )
            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0
            )

        submitted = st.form_submit_button(
            "Predict Churn"
        )

    if submitted:

        total_charges = monthly * tenure

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total_charges
        }])

        probability = model.predict_proba(
            customer
        )[0][1]

        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

        if probability >= 0.60:
            st.error("HIGH RISK: Customer likely to churn")
            st.info(
                "Retention action: Offer a personalized discount, "
                "contract upgrade or dedicated customer support."
            )

        elif probability >= 0.30:
            st.warning("MEDIUM RISK: Customer needs attention")
            st.info(
                "Retention action: Provide loyalty benefits "
                "and monitor customer satisfaction."
            )

        else:
            st.success("LOW RISK: Customer likely to stay")
            st.info(
                "Retention action: Continue engagement and "
                "reward customer loyalty."
            )

        st.caption(
            "Risk thresholds are illustrative business rules, "
            "not calibrated probability guarantees."
        )

# Segmentation
elif page == "Customer Segmentation":

    st.subheader("Customer Segmentation using K-Means")

    segment_counts = df["CustomerSegment"].value_counts().sort_index()

    fig = px.bar(
        x=segment_counts.index.astype(str),
        y=segment_counts.values,
        labels={
            "x": "Customer Segment",
            "y": "Number of Customers"
        },
        title="Customer Distribution by Segment"
    )

    st.plotly_chart(fig, use_container_width=True)

    segment_summary = df.groupby(
        "CustomerSegment"
    ).agg(
        Customers=("customerID", "count"),
        AverageTenure=("tenure", "mean"),
        AverageMonthlyCharges=("MonthlyCharges", "mean"),
        ChurnRate=("Churn", "mean")
    ).reset_index()

    segment_summary["ChurnRate"] *= 100

    st.subheader("Segment Analysis")
    st.dataframe(
        segment_summary.round(2),
        use_container_width=True
    )

    st.subheader("Customer Segment Visualization")

    fig = px.scatter(
        df.sample(min(1000, len(df)), random_state=42),
        x="tenure",
        y="MonthlyCharges",
        color="CustomerSegment",
        title="Customer Segments by Tenure and Charges"
    )

    st.plotly_chart(fig, use_container_width=True)

# SHAP Explainability
elif page == "Model Explainability":

    st.subheader("SHAP-Based Model Explainability")

    st.write(
        "SHAP identifies which customer attributes "
        "influence the model's churn predictions."
    )

    X = df.drop(
        columns=[
            "customerID",
            "Churn",
            "CustomerSegment"
        ]
    )

    sample = X.sample(
        min(100, len(X)),
        random_state=42
    )

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    transformed = preprocessor.transform(sample)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()


    # SHAP Explainability

    st.markdown("### Global Feature Importance")

    # Background dataset
    background = transformed[:20]

    # Explain churn probability (class 1)
    explainer = shap.Explainer(
        lambda data: classifier.predict_proba(data)[:, 1],
        background,
        algorithm="permutation"
    )

    # Generate SHAP explanations
    explanation = explainer(
        transformed[:5],
        max_evals=2 * transformed.shape[1] + 1
    )

    # Feature importance
    importance = np.abs(
        explanation.values
    ).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    }).sort_values(
        "Importance", ascending=False
    ).head(15)

    fig = px.bar(
        importance_df.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 15 Churn Influencing Features"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Individual explanation
    st.markdown("### Individual Customer Explanation")

    customer_index = st.slider(
        "Select customer from sample",
        0,
        len(explanation) - 1,
        0
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    shap.plots.waterfall(
        explanation[customer_index],
        max_display=12,
        show=False
    )

    st.pyplot(fig)
    plt.close(fig)

st.sidebar.divider()
st.sidebar.caption(
    "Customer Churn Prediction & Retention Analytics"
)
st.sidebar.caption("Built with Python, Scikit-learn & SHAP")
