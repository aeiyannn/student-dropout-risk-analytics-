"""Student Academic Performance & Early Dropout Risk Analytics System.

Multi-tab Streamlit dashboard. Expects the artifacts produced by
student_analysis.ipynb in the same directory:
    regressor_pipeline.pkl, classifier_pipeline.pkl, eda_stats.json,
    student_performance.csv
Run:  streamlit run app.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from features import (
    ENGINEERED,
    FEATURES,
    ID_COL,
    PARENTAL_EDU_ORDER,
    RAW_CATEGORICAL,
    RAW_NUMERIC,
    TARGET_CLF,
    TARGET_REG,
    add_engineered_features,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "student_performance.csv")
REG_PATH = os.path.join(BASE_DIR, "regressor_pipeline.pkl")
CLF_PATH = os.path.join(BASE_DIR, "classifier_pipeline.pkl")
STATS_PATH = os.path.join(BASE_DIR, "eda_stats.json")

PASS_THRESHOLD = 60


@st.cache_resource
def load_models():
    return joblib.load(REG_PATH), joblib.load(CLF_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_stats():
    with open(STATS_PATH) as f:
        return json.load(f)


def predict(df):
    """df: raw student rows (no engineered cols). Returns (score, fail_prob)."""
    reg, clf = load_models()
    X = add_engineered_features(df)
    scores = reg.predict(X[FEATURES])
    # classifier predicts P(Pass); failure risk = 1 - P(Pass)
    classes = list(clf.classes_)
    proba = clf.predict_proba(X[FEATURES])
    pass_idx = classes.index("Pass") if "Pass" in classes else classes.index(1)
    fail_prob = 1.0 - proba[:, pass_idx]
    return scores, fail_prob


def risk_badge(fail_prob):
    if fail_prob < 0.35:
        return "🟢 Low Risk", "#1f9d55"
    if fail_prob < 0.65:
        return "🟡 Moderate Risk", "#d9a404"
    return "🔴 High Risk", "#cf222e"


def gauge(fail_prob):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=fail_prob * 100,
        number={"suffix": "%", "font": {"size": 40}},
        title={"text": "Dropout / Fail Probability", "font": {"size": 20}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#8250df"},
            "steps": [
                {"range": [0, 35], "color": "#dafbe1"},
                {"range": [35, 65], "color": "#fff8c5"},
                {"range": [65, 100], "color": "#ffebe9"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.75,
                "value": 50,
            },
        },
    ))
    fig.update_layout(height=300, margin=dict(t=60, b=10, l=40, r=40))
    return fig


def kpi_card(label, value, sub="", color="#0969da"):
    st.markdown(
        f"""
        <div style="background:white;border:1px solid #d0d7de;border-radius:10px;
                    padding:14px 18px;margin:6px 0;">
          <div style="font-size:12px;color:#57606a;text-transform:uppercase;">{label}</div>
          <div style="font-size:26px;font-weight:700;color:{color};">{value}</div>
          <div style="font-size:12px;color:#57606a;">{sub}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def sidebar_inputs():
    st.sidebar.header("Student Profile")
    gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
    study = st.sidebar.slider("Study Hours / Week", 1, 50, 15)
    attendance = st.sidebar.slider("Attendance Rate (%)", 40, 100, 80)
    past = st.sidebar.slider("Past Exam Scores (avg)", 40, 100, 70)
    parent_edu = st.sidebar.selectbox(
        "Parental Education Level",
        ["High School", "Bachelors", "Masters", "PhD"],
    )
    internet = st.sidebar.selectbox("Internet Access at Home", ["Yes", "No"])
    extracurricular = st.sidebar.selectbox("Extracurricular Activities", ["Yes", "No"])
    return pd.DataFrame([{
        "Gender": gender,
        "Study_Hours_per_Week": study,
        "Attendance_Rate": float(attendance),
        "Past_Exam_Scores": int(past),
        "Parental_Education_Level": parent_edu,
        "Internet_Access_at_Home": internet,
        "Extracurricular_Activities": extracurricular,
    }])


def tab_predictor():
    st.header("Single Student Predictor & Action Simulator")
    st.caption("Adjust the student profile in the sidebar, then run what-if "
               "simulations to see which interventions move the needle most.")

    df = sidebar_inputs()
    score, fail_prob = predict(df)
    score, fail_prob = float(score[0]), float(fail_prob[0])
    badge, color = risk_badge(fail_prob)
    outcome = "PASS" if score >= PASS_THRESHOLD else "FAIL"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Predicted Final Score", f"{score:.1f}", f"Pass mark = {PASS_THRESHOLD}")
    with c2:
        kpi_card("Predicted Outcome", outcome, "", "#1f9d55" if outcome == "PASS" else "#cf222e")
    with c3:
        kpi_card("Dropout Risk", badge.split()[-1], "", color)
    with c4:
        eng = add_engineered_features(df)
        kpi_card("Engagement Score", f"{eng['Engagement_Score'].iloc[0]:.1f}",
                 f"Support Index {eng['Support_Index'].iloc[0]:.1f}")

    st.plotly_chart(gauge(fail_prob), use_container_width=True)

    st.subheader("What-If Action Simulator")
    st.write("Change one lever at a time to see its isolated impact on the "
             "predicted final exam score.")
    base = df.iloc[0].to_dict()

    scenarios = []
    for extra_hours in [2, 5, 10]:
        row = dict(base)
        row["Study_Hours_per_Week"] = min(50, base["Study_Hours_per_Week"] + extra_hours)
        scenarios.append((f"+{extra_hours} study hrs/week", pd.DataFrame([row])))
    for extra_att in [5, 10, 15]:
        row = dict(base)
        row["Attendance_Rate"] = min(100.0, base["Attendance_Rate"] + extra_att)
        scenarios.append((f"+{extra_att} pts attendance", pd.DataFrame([row])))
    row = dict(base)
    row["Parent_Education_Level"] = "PhD"
    scenarios.append(("Parental education -> PhD", pd.DataFrame([row])))
    row = dict(base)
    row["Internet_Access_at_Home"] = "Yes"
    scenarios.append(("Internet access -> Yes", pd.DataFrame([row])))
    row = dict(base)
    row["Extracurricular_Activities"] = "Yes"
    scenarios.append(("Join extracurriculars", pd.DataFrame([row])))

    rows = []
    for label, sdf in scenarios:
        s, fp = predict(sdf)
        rows.append({
            "Scenario": label,
            "Predicted Score": round(float(s[0]), 2),
            "Score Delta": round(float(s[0]) - score, 2),
            "Fail Prob": round(float(fp[0]) * 100, 1),
        })
    sim_df = pd.DataFrame(rows).sort_values("Score Delta", ascending=False)
    st.dataframe(sim_df, use_container_width=True, hide_index=True)

    best = sim_df.iloc[0]
    st.success(
        f"Highest-impact lever: **{best['Scenario']}** → projected score "
        f"**{best['Predicted Score']}** ({best['Score Delta']:+.1f} pts, "
        f"fail risk {best['Fail Prob']:.1f}%)."
    )


def tab_batch():
    st.header("Batch Class Predictor")
    st.caption("Upload a CSV with the same columns as the training data "
               "(Student_ID optional). At-risk students are highlighted in red.")

    uploaded = st.file_uploader("Upload student CSV", type=["csv"])
    if uploaded is None:
        st.info("No file uploaded yet — try the sample dataset button below.")
        if st.button("Use sample dataset (first 50 students)"):
            st.session_state["sample"] = load_data().head(50)
            st.rerun()
        if "sample" in st.session_state:
            batch_df = st.session_state["sample"]
        else:
            return
    else:
        batch_df = pd.read_csv(uploaded)

    required = RAW_NUMERIC + RAW_CATEGORICAL
    missing = [c for c in required if c not in batch_df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
        return

    scores, fail_probs = predict(batch_df)
    batch_df = batch_df.copy()
    batch_df["Predicted_Final_Score"] = np.round(scores, 1)
    batch_df["Fail_Risk_%"] = np.round(fail_probs * 100, 1)
    batch_df["Risk_Level"] = pd.cut(
        fail_probs * 100,
        bins=[-1, 35, 65, 101],
        labels=["Low", "Moderate", "High"],
    )
    batch_df["Predicted_Outcome"] = np.where(
        batch_df["Predicted_Final_Score"] >= PASS_THRESHOLD, "Pass", "Fail")

    n_high = int((batch_df["Risk_Level"] == "High").sum())
    k1, k2, k3 = st.columns(3)
    k1.metric("Students scored", len(batch_df))
    k2.metric("At-risk (High)", n_high)
    k3.metric("Predicted fails", int((batch_df["Predicted_Outcome"] == "Fail").sum()))

    def highlight_risk(row):
        styles = [""] * len(row)
        if row.get("Risk_Level") == "High":
            styles = ["background-color:#ffebe9;color:#82071e"] * len(row)
        return styles

    st.dataframe(
        batch_df.style.apply(highlight_risk, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    csv_out = batch_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download predictions CSV",
        data=csv_out,
        file_name="student_predictions.csv",
        mime="text/csv",
    )


def tab_insights():
    st.header("Dataset & Model Insights")
    df = load_data()
    stats = load_stats()

    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", stats.get("n_rows", len(df)))
    c2.metric("Pass rate", f"{stats.get('pass_rate', 0):.1%}")
    c3.metric("Mean final score", f"{stats.get('mean_final_score', 0):.1f}")
    c4.metric("Mean study hrs/wk", f"{stats.get('mean_study_hours', 0):.1f}")

    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.histogram(df, x="Final_Exam_Score", color="Pass_Fail",
                           nbins=25, barmode="overlay", opacity=0.75,
                           title="Final Exam Score Distribution by Outcome")
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        fig = px.box(df, x="Parental_Education_Level", y="Final_Exam_Score",
                     category_orders={"Parental_Education_Level":
                                      ["High School", "Bachelors", "Masters", "PhD"]},
                     title="Score by Parental Education")
        st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(df, x="Study_Hours_per_Week", y="Final_Exam_Score",
                     color="Attendance_Rate", trendline="ols",
                     title="Study Hours vs Final Score (colored by attendance)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model Evaluation")
    reg_table = stats.get("regression_metrics", {})
    if reg_table:
        st.markdown("**Regression — Final_Exam_Score (5-fold CV)**")
        st.dataframe(pd.DataFrame(reg_table).T, use_container_width=True)
    clf_table = stats.get("classification_metrics", {})
    if clf_table:
        st.markdown("**Classification — Pass_Fail**")
        st.dataframe(pd.DataFrame(clf_table).T, use_container_width=True)

    fi = stats.get("feature_importance", {})
    if fi:
        st.subheader("Top Drivers of Student Success")
        fi_df = pd.DataFrame({
            "Feature": list(fi.keys()),
            "Importance": list(fi.values()),
        }).sort_values("Importance", ascending=False).head(12)
        fig = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                     title="Model Feature Importance")
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)


def main():
    st.set_page_config(page_title="Student Dropout Risk Analytics",
                       page_icon="🎓", layout="wide")
    st.title("🎓 Student Academic Performance & Early Dropout Risk Analytics")
    st.caption("Dual-task ML system: regression on final exam score and "
               "classification of pass/fail risk.")

    missing = [p for p in (DATA_PATH, REG_PATH, CLF_PATH, STATS_PATH)
               if not os.path.exists(p)]
    if missing:
        st.warning(
            "Missing artifacts: " + ", ".join(os.path.basename(p) for p in missing)
            + ". Run student_analysis.ipynb first to train and save the models."
        )

    tab1, tab2, tab3 = st.tabs([
        "Single Student Predictor",
        "Batch Class Predictor",
        "Dataset & Model Insights",
    ])
    with tab1:
        tab_predictor()
    with tab2:
        tab_batch()
    with tab3:
        tab_insights()


if __name__ == "__main__":
    main()
