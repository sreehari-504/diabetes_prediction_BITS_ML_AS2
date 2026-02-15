import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             precision_score, recall_score,
                             f1_score, matthews_corrcoef,
                             confusion_matrix,
                             classification_report)

# Models
# from sklearn.linear_model import LogisticRegression
from model.logistic_regression_model import logistic_regression_model
from model.decision_tree_model import decision_tree_model
from model.k_neighbors_classifier_model import k_neighbors_classifier_model
from model.gaussian_nb import gaussian_nb_model
from model.random_forest_classifier_model import random_forest_classifier_model
from model.xgb_classifier_model import xgb_classifier_model



# Configure homescreen page
st.set_page_config(page_title="Diabetes Prediction App",
                   layout="wide")

st.title("🩺 Diabetes Prediction using Machine Learning")


# Upload CSV File
uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

   
    target_column = st.selectbox(
        "Select Target Column",
        df.columns
    )

   
    cols_with_zero_missing = [
        "Glucose", "BloodPressure",
        "SkinThickness", "Insulin", "BMI"
    ]

    for col in cols_with_zero_missing:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)
            df[col].fillna(df[col].median(), inplace=True)

   
   # Features and Target
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    
    model_name = st.selectbox(
        "Select Model",
        [
            "Logistic Regression",
            "Decision Tree",
            "KNN",
            "Gaussian Naive Bayes",
            "Random Forest",
            "XGBoost"
        ]
    )

    
    if model_name == "Logistic Regression":
        model = logistic_regression_model
        use_scaled = True

    elif model_name == "Decision Tree":
        model = decision_tree_model
        use_scaled = False

    elif model_name == "KNN":
        model = k_neighbors_classifier_model
        use_scaled = True

    elif model_name == "Gaussian Naive Bayes":
        model = gaussian_nb_model
        use_scaled = True

    elif model_name == "Random Forest":
        model = random_forest_classifier_model
        use_scaled = False

    elif model_name == "XGBoost":
        model = xgb_classifier_model
        use_scaled = False

    
    if st.button("Train Model"):

        if use_scaled:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test_scaled)[:, 1]
            else:
                y_prob = model.decision_function(X_test_scaled)

        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                y_prob = model.decision_function(X_test)

        # Evaluation Metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        mcc = matthews_corrcoef(y_test, y_pred)

        st.subheader("📊 Evaluation Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric("Accuracy", f"{accuracy:.3f}")
        col1.metric("AUC Score", f"{auc:.3f}")

        col2.metric("Precision", f"{precision:.3f}")
        col2.metric("Recall", f"{recall:.3f}")

        col3.metric("F1 Score", f"{f1:.3f}")
        col3.metric("MCC Score", f"{mcc:.3f}")

        
        # Confustion Matrix
        st.subheader("😕 Confusion Matrix")

        cm = confusion_matrix(y_test, y_pred)

        figure, ax = plt.subplots()
        sns.heatmap(cm, annot=True,
                    fmt='d',
                    cmap='Blues',
                    xticklabels=["No", "Yes"],
                    yticklabels=["No", "Yes"])
        plt.ylabel("Actual")
        plt.xlabel("Predicted")

        st.pyplot(figure)

        
        # Classification Report
        st.subheader("🗒️ Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True)
        # st.text(report)

        dataframe_report = pd.DataFrame(report).transpose()
        st.table(dataframe_report)
