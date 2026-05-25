import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    layout="wide"
)

st.title("💳 Fraud Detection Dashboard")

@st.cache_data
def load_data():

    transaction = pd.read_csv("train_transaction.csv")
    identity = pd.read_csv("train_identity.csv")

    df = pd.merge(
        transaction,
        identity,
        on="TransactionID",
        how="left"
    )

    missing_percent = (df.isnull().sum() / len(df)) * 100

    cols_to_drop = missing_percent[missing_percent > 50].index

    df = df.drop(columns=cols_to_drop)

    num_cols = df.select_dtypes(include=['int64', 'float64']).columns

    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    cat_cols = df.select_dtypes(include='object').columns

    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    le = LabelEncoder()

    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    return df

df = load_data()

sample_size = st.sidebar.slider(
    "Select Dataset Size",
    1000,
    20000,
    5000
)

df = df.sample(sample_size, random_state=42)

X = df.drop("isFraud", axis=1)
y = df["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

model = LGBMClassifier(
    n_estimators=120,
    learning_rate=0.05,
    max_depth=7,
    random_state=42
)

model.fit(X_train_smote, y_train_smote)

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(y_test, predictions)

recall = recall_score(y_test, predictions)

f1 = f1_score(y_test, predictions)

roc_auc = roc_auc_score(y_test, probabilities)

st.header("📊 Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", f"{accuracy:.2f}")

c2.metric("Precision", f"{precision:.2f}")

c3.metric("Recall", f"{recall:.2f}")

c4.metric("F1 Score", f"{f1:.2f}")

st.metric("ROC AUC", f"{roc_auc:.2f}")

fraud_count = df["isFraud"].sum()

normal_count = len(df) - fraud_count

pie_df = pd.DataFrame({
    "Type": ["Normal", "Fraud"],
    "Count": [normal_count, fraud_count]
})

fig = px.pie(
    pie_df,
    values="Count",
    names="Type",
    title="Fraud Distribution"
)

st.plotly_chart(fig, use_container_width=True)

st.header("🔍 Transaction Explorer")

search_id = st.number_input(
    "Enter Transaction ID",
    min_value=int(df["TransactionID"].min()),
    max_value=int(df["TransactionID"].max()),
    value=int(df["TransactionID"].iloc[0])
)

transaction_data = df[df["TransactionID"] == search_id]

st.dataframe(transaction_data)

if len(transaction_data) > 0:

    prediction_features = transaction_data.drop(
        "isFraud",
        axis=1
    )

    risk_probability = model.predict_proba(
        prediction_features
    )[:,1][0]

    st.subheader("⚠ Fraud Risk Score")

    st.progress(float(risk_probability))

    st.write(
        f"Fraud Probability: {risk_probability:.2%}"
    )

    if risk_probability > 0.5:
        st.error("High Fraud Risk")
    else:
        st.success("Low Fraud Risk")

st.header("🧠 SHAP Explainability")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test)

st.subheader("SHAP Summary Plot")

fig1, ax1 = plt.subplots(figsize=(10,6))

shap.summary_plot(
    shap_values,
    X_test,
    show=False
)

st.pyplot(fig1)

st.subheader("SHAP Waterfall Plot")

selected_index = st.slider(
    "Select Transaction Row",
    0,
    len(X_test)-1,
    0
)

fig2, ax2 = plt.subplots(figsize=(10,6))

shap.plots.waterfall(
    shap.Explanation(
        values=shap_values[selected_index],
        base_values=explainer.expected_value,
        data=X_test.iloc[selected_index],
        feature_names=X.columns
    ),
    show=False
)

st.pyplot(fig2)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

st.header("🔥 Top Feature Importances")

fig3 = px.bar(
    importance.head(10),
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top 10 Important Features"
)

st.plotly_chart(fig3, use_container_width=True)

joblib.dump(model, "fraud_detection_model.pkl")

st.header("📂 Upload CSV For Fraud Prediction")

uploaded_file = st.file_uploader(
    "Upload Transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    upload_df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")

    st.dataframe(upload_df.head())

    try:

        prediction_df = upload_df.copy()

        for col in prediction_df.columns:

            if prediction_df[col].dtype == "object":

                prediction_df[col] = LabelEncoder().fit_transform(
                    prediction_df[col].astype(str)
                )

        prediction_df = prediction_df.fillna(0)

        predictions = model.predict(prediction_df)

        probabilities = model.predict_proba(prediction_df)[:,1]

        upload_df["Fraud Prediction"] = predictions

        upload_df["Fraud Probability"] = probabilities

        st.subheader("Prediction Results")

        st.dataframe(upload_df)

        csv = upload_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Results CSV",
            csv,
            "fraud_predictions.csv",
            "text/csv"
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")