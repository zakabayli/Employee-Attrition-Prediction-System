"""
app.py
──────
Streamlit web application for the Employee Attrition Prediction System.

Run with:
    streamlit run app.py

Pages:
  🏠 Home                – project overview & quick stats
  📊 Dataset Explorer    – EDA charts and raw data
  🤖 Model Performance   – metrics, confusion matrices, ROC curves
  🔮 Predict Employee    – fill in details to get a real prediction
  📈 Feature Importance  – which factors drive attrition most
"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config  (must be the FIRST streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Light custom styling
st.markdown("""
<style>
section[data-testid="stSidebar"] { background: #1a1a2e; color: white; }
section[data-testid="stSidebar"] * { color: white !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Helper – cached loaders
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_models():
    """Load saved models and preprocessing objects (runs only once)."""
    lr      = joblib.load("models/logistic_regression.pkl")
    rf      = joblib.load("models/random_forest.pkl")
    scaler  = joblib.load("models/scaler.pkl")
    le_dict = joblib.load("models/label_encoders.pkl")
    feat    = joblib.load("models/feature_names.pkl")
    return lr, rf, scaler, le_dict, feat


@st.cache_data
def load_test_data():
    X_test = pd.read_csv("models/X_test.csv")
    y_test = pd.read_csv("models/y_test.csv").squeeze()
    return X_test, y_test


@st.cache_data
def load_raw_data():
    return pd.read_csv("data/WA_Fn-UseC_-HR-Employee-Attrition.csv")


models_ready = os.path.exists("models/logistic_regression.pkl")
data_ready   = os.path.exists("data/WA_Fn-UseC_-HR-Employee-Attrition.csv")

if models_ready:
    lr, rf, scaler, le_dict, feature_names = load_models()
    X_test, y_test = load_test_data()

if data_ready:
    df = load_raw_data()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 👥 Attrition Predictor")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        [
            "🏠 Home",
            "📊 Dataset Explorer",
            "🤖 Model Performance",
            "🔮 Predict Employee",
            "📈 Feature Importance",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Team**")
    st.markdown("👤 Kamran — Dev")
    st.markdown("👤 Zaka — PM / GitHub")
    st.markdown("👤 Kahraman — Docs")
    st.markdown("---")
    st.caption("WSB University · 2026")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE ▸ Home
# ─────────────────────────────────────────────────────────────────────────────
if page == "🏠 Home":
    st.title("👥 Employee Attrition Prediction System")
    st.markdown("### *Will this employee leave the company?*")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    c1.info("**📂 Dataset**\nIBM HR Analytics\n1,470 employees · 35 features")
    c2.info("**🤖 Models**\nLogistic Regression\nRandom Forest Classifier")
    c3.info("**🎯 Task**\nBinary Classification\nStay (0) vs Leave (1)")

    st.markdown("---")
    st.subheader("About this project")
    st.markdown("""
This AI system analyses employee records to predict **attrition risk** — the likelihood that
a specific employee will resign in the near future.

**Why it matters:**
- Replacing one employee costs **50–200 % of their annual salary**
- HR teams with early warnings can take targeted retention actions
- This system covers the full AI lifecycle: data → models → evaluation → deployment

**What's inside:**
| Section | What you'll find |
|---------|-----------------|
| Dataset Explorer | Charts & statistics about the 1,470 employees |
| Model Performance | Side-by-side comparison of both ML models |
| Predict Employee | Enter an employee's details → get an instant prediction |
| Feature Importance | Which factors most influence attrition |
    """)

    if data_ready:
        st.markdown("---")
        st.subheader("Raw data preview")
        st.dataframe(df.head(8), use_container_width=True)

    if not models_ready:
        st.warning("⚠️  Models not trained yet.  Run `python train.py` in your terminal first.")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE ▸ Dataset Explorer
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 Dataset Explorer":
    st.title("📊 Dataset Explorer")

    if not data_ready:
        st.error("Dataset CSV not found. Place it at `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`.")
        st.stop()

    # KPIs
    total  = len(df)
    left   = (df["Attrition"] == "Yes").sum()
    stayed = total - left
    rate   = left / total * 100

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Employees",  total)
    k2.metric("Left Company",     left)
    k3.metric("Stayed",           stayed)
    k4.metric("Attrition Rate",   f"{rate:.1f}%")

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["📊 Charts", "🔥 Correlations", "📄 Raw Data"])

    with tab1:
        r1c1, r1c2 = st.columns(2)

        with r1c1:
            fig = px.pie(
                df, names="Attrition",
                title="Attrition Split",
                color="Attrition",
                color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"},
            )
            st.plotly_chart(fig, use_container_width=True)

        with r1c2:
            fig = px.histogram(
                df, x="Age", color="Attrition",
                title="Age Distribution by Attrition",
                color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"},
                barmode="overlay", opacity=0.7,
            )
            st.plotly_chart(fig, use_container_width=True)

        r2c1, r2c2 = st.columns(2)

        with r2c1:
            fig = px.box(
                df, x="Attrition", y="MonthlyIncome",
                title="Monthly Income vs Attrition",
                color="Attrition",
                color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"},
            )
            st.plotly_chart(fig, use_container_width=True)

        with r2c2:
            dept = df.groupby(["Department", "Attrition"]).size().reset_index(name="Count")
            fig  = px.bar(
                dept, x="Department", y="Count", color="Attrition",
                title="Attrition by Department",
                color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"},
            )
            st.plotly_chart(fig, use_container_width=True)

        r3c1, r3c2 = st.columns(2)

        with r3c1:
            fig = px.box(
                df, x="Attrition", y="YearsAtCompany",
                title="Years at Company vs Attrition",
                color="Attrition",
                color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"},
            )
            st.plotly_chart(fig, use_container_width=True)

        with r3c2:
            ot = df.groupby(["OverTime", "Attrition"]).size().reset_index(name="Count")
            fig = px.bar(
                ot, x="OverTime", y="Count", color="Attrition",
                title="OverTime vs Attrition",
                color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"},
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        fig, ax = plt.subplots(figsize=(14, 10))
        sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax,
                    linewidths=0.4, annot=False)
        ax.set_title("Feature Correlation Matrix", fontsize=14)
        st.pyplot(fig, use_container_width=True)

    with tab3:
        st.dataframe(df, use_container_width=True, height=420)
        st.download_button(
            "⬇ Download CSV",
            data=df.to_csv(index=False),
            file_name="employee_attrition.csv",
            mime="text/csv",
        )

# ─────────────────────────────────────────────────────────────────────────────
# PAGE ▸ Model Performance
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance")

    if not models_ready:
        st.error("Models not found. Run `python train.py` first.")
        st.stop()

    # Predictions
    lr_pred  = lr.predict(X_test)
    rf_pred  = rf.predict(X_test)
    lr_proba = lr.predict_proba(X_test)[:, 1]
    rf_proba = rf.predict_proba(X_test)[:, 1]

    # ── Metrics table
    st.subheader("📊 Metrics Comparison")
    metrics_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"],
        "Logistic Regression": [
            accuracy_score(y_test, lr_pred),
            precision_score(y_test, lr_pred, zero_division=0),
            recall_score(y_test, lr_pred, zero_division=0),
            f1_score(y_test, lr_pred, zero_division=0),
            roc_auc_score(y_test, lr_proba),
        ],
        "Random Forest": [
            accuracy_score(y_test, rf_pred),
            precision_score(y_test, rf_pred, zero_division=0),
            recall_score(y_test, rf_pred, zero_division=0),
            f1_score(y_test, rf_pred, zero_division=0),
            roc_auc_score(y_test, rf_proba),
        ],
    })

    # Format as percentages
    for col in ["Logistic Regression", "Random Forest"]:
        metrics_df[col] = metrics_df[col].apply(lambda x: f"{x:.4f}")

    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Confusion matrices
    cm1, cm2 = st.columns(2)

    with cm1:
        st.subheader("Logistic Regression")
        cm = confusion_matrix(y_test, lr_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Stay", "Leave"],
                    yticklabels=["Stay", "Leave"])
        ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
        ax.set_title("Confusion Matrix")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

    with cm2:
        st.subheader("Random Forest")
        cm = confusion_matrix(y_test, rf_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax,
                    xticklabels=["Stay", "Leave"],
                    yticklabels=["Stay", "Leave"])
        ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
        ax.set_title("Confusion Matrix")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

    st.markdown("---")

    # ── ROC curves
    st.subheader("ROC Curve Comparison")
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_proba)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr_lr, y=tpr_lr, mode="lines",
        name=f"Logistic Regression  (AUC = {roc_auc_score(y_test, lr_proba):.3f})",
        line=dict(color="#3498db", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=fpr_rf, y=tpr_rf, mode="lines",
        name=f"Random Forest        (AUC = {roc_auc_score(y_test, rf_proba):.3f})",
        line=dict(color="#2ecc71", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        name="Random  (AUC = 0.500)",
        line=dict(color="gray", dash="dash"),
    ))
    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend=dict(x=0.5, y=0.1),
        height=480,
    )
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE ▸ Predict Employee
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔮 Predict Employee":
    st.title("🔮 Predict Employee Attrition")
    st.markdown("Fill in the employee details and click **Predict**.")

    if not models_ready:
        st.error("Models not found. Run `python train.py` first.")
        st.stop()

    with st.form("predict_form"):
        st.subheader("Employee Details")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Demographics & Tenure**")
            age              = st.slider("Age",                  18, 65, 35)
            years_company    = st.slider("Years at Company",      0, 40,  5)
            years_role       = st.slider("Years in Current Role", 0, 20,  3)
            years_promo      = st.slider("Years Since Promotion", 0, 15,  2)
            num_companies    = st.slider("No. of Companies Worked", 0, 9, 2)

        with c2:
            st.markdown("**Job & Compensation**")
            dept            = st.selectbox("Department",
                                ["Sales", "Research & Development", "Human Resources"])
            job_role        = st.selectbox("Job Role", [
                "Sales Executive", "Research Scientist", "Laboratory Technician",
                "Manufacturing Director", "Healthcare Representative",
                "Manager", "Sales Representative", "Research Director", "Human Resources",
            ])
            monthly_income  = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=500)
            overtime        = st.selectbox("OverTime",          ["Yes", "No"])
            business_travel = st.selectbox("Business Travel",
                                ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])

        with c3:
            st.markdown("**Satisfaction Scores**")
            job_sat   = st.slider("Job Satisfaction      (1–4)", 1, 4, 3)
            env_sat   = st.slider("Environment Satisfaction (1–4)", 1, 4, 3)
            wlb       = st.slider("Work-Life Balance     (1–4)", 1, 4, 3)
            job_inv   = st.slider("Job Involvement       (1–4)", 1, 4, 3)
            rel_sat   = st.slider("Relationship Satisfaction (1–4)", 1, 4, 3)

        model_choice = st.radio(
            "Model", ["Random Forest", "Logistic Regression"], horizontal=True
        )
        submitted = st.form_submit_button("🔮  Predict", use_container_width=True)

    if submitted:
        # Build a full feature row with default values for non-shown fields
        row = {
            "Age": age,
            "BusinessTravel": business_travel,
            "DailyRate": 800,
            "Department": dept,
            "DistanceFromHome": 10,
            "Education": 3,
            "EducationField": "Life Sciences",
            "EnvironmentSatisfaction": env_sat,
            "Gender": "Male",
            "HourlyRate": 65,
            "JobInvolvement": job_inv,
            "JobLevel": 2,
            "JobRole": job_role,
            "JobSatisfaction": job_sat,
            "MaritalStatus": "Single",
            "MonthlyIncome": monthly_income,
            "MonthlyRate": 14000,
            "NumCompaniesWorked": num_companies,
            "OverTime": overtime,
            "PercentSalaryHike": 14,
            "PerformanceRating": 3,
            "RelationshipSatisfaction": rel_sat,
            "StockOptionLevel": 1,
            "TotalWorkingYears": years_company + 4,
            "TrainingTimesLastYear": 3,
            "WorkLifeBalance": wlb,
            "YearsAtCompany": years_company,
            "YearsInCurrentRole": years_role,
            "YearsSinceLastPromotion": years_promo,
            "YearsWithCurrManager": max(1, years_company - 1),
        }

        input_df = pd.DataFrame([row])

        # Apply label encoders
        for col, le in le_dict.items():
            if col in input_df.columns:
                val = input_df[col].values[0]
                if val in le.classes_:
                    input_df[col] = le.transform([val])
                else:
                    input_df[col] = 0  # safe fallback for unknown values

        # Match feature order from training
        input_df = input_df[feature_names]

        # Scale
        input_scaled = scaler.transform(input_df)

        # Predict
        model   = rf if model_choice == "Random Forest" else lr
        pred    = model.predict(input_scaled)[0]
        proba   = model.predict_proba(input_scaled)[0]  # [prob_stay, prob_leave]

        st.markdown("---")
        if pred == 1:
            st.error("⚠️  **HIGH RISK — This employee is likely to LEAVE the company.**")
        else:
            st.success("✅  **LOW RISK — This employee is likely to STAY at the company.**")

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Risk Level",            "HIGH 🔴" if pred == 1 else "LOW 🟢")
        mc2.metric("Probability of Leaving", f"{proba[1]:.1%}")
        mc3.metric("Probability of Staying", f"{proba[0]:.1%}")

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode  = "gauge+number+delta",
            value = proba[1] * 100,
            title = {"text": "Attrition Risk (%)"},
            delta = {"reference": 16, "suffix": "% (avg)"},
            gauge = {
                "axis": {"range": [0, 100]},
                "bar":  {"color": "#e74c3c" if pred == 1 else "#2ecc71"},
                "steps": [
                    {"range": [0, 30],  "color": "#d5f5e3"},
                    {"range": [30, 60], "color": "#fef9e7"},
                    {"range": [60, 100], "color": "#fadbd8"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        ))
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE ▸ Feature Importance
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 Feature Importance":
    st.title("📈 Feature Importance")
    st.markdown("Which factors most influence whether an employee leaves?")

    if not models_ready:
        st.error("Models not found. Run `python train.py` first.")
        st.stop()

    st.markdown("---")

    # ── Random Forest importances
    st.subheader("Random Forest — Feature Importances")
    importances = rf.feature_importances_
    idx         = np.argsort(importances)[::-1][:15]

    top_feat = [feature_names[i] for i in idx][::-1]
    top_vals = importances[idx][::-1]

    fig = px.bar(
        x=top_vals, y=top_feat, orientation="h",
        title="Top 15 Features (Random Forest)",
        labels={"x": "Importance Score", "y": "Feature"},
        color=top_vals,
        color_continuous_scale="Viridis",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Logistic Regression coefficients
    st.subheader("Logistic Regression — Coefficients")
    coefs    = lr.coef_[0]
    coef_df  = (
        pd.DataFrame({"Feature": feature_names, "Coefficient": coefs})
        .reindex(pd.Series(coefs).abs().sort_values(ascending=False).index)
        .head(15)
        .iloc[::-1]
    )

    fig = px.bar(
        coef_df, x="Coefficient", y="Feature", orientation="h",
        title="Top 15 Feature Coefficients (Logistic Regression)",
        color="Coefficient",
        color_continuous_scale="RdBu_r",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("""
**Reading the charts:**
- **Positive coefficient / high importance** → that feature *increases* attrition risk
- **Negative coefficient** → that feature *decreases* attrition risk  
- Common top drivers: *OverTime, JobRole, MonthlyIncome, Age, YearsAtCompany*
    """)
