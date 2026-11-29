"""Shared feature engineering for the Student Academic Performance project.

Used by both student_analysis.ipynb and app.py so the Streamlit app feeds the
saved pipelines exactly the same columns the notebook trained on.
"""
import numpy as np
import pandas as pd

RAW_NUMERIC = ["Study_Hours_per_Week", "Attendance_Rate", "Past_Exam_Scores"]
RAW_CATEGORICAL = [
    "Gender",
    "Parental_Education_Level",
    "Internet_Access_at_Home",
    "Extracurricular_Activities",
]
TARGET_REG = "Final_Exam_Score"
TARGET_CLF = "Pass_Fail"
ID_COL = "Student_ID"

PARENTAL_EDU_ORDER = {
    "High School": 1,
    "Bachelors": 2,
    "Masters": 3,
    "PhD": 4,
}

ENGINEERED = ["Academic_Effort_Index", "Engagement_Score", "Support_Index"]
FEATURES = RAW_NUMERIC + ENGINEERED + RAW_CATEGORICAL


def _yes_no(s):
    return s.astype(str).str.strip().str.lower().isin(["yes", "y", "1", "true"])


def add_engineered_features(df):
    """Add the three domain features. All formulas are row-wise, so there is
    no train/test leakage."""
    out = df.copy()

    study = out["Study_Hours_per_Week"].astype(float)
    past = out["Past_Exam_Scores"].astype(float)
    attend = out["Attendance_Rate"].astype(float)

    # Effort weighted by demonstrated prior ability (0-40 scale)
    out["Academic_Effort_Index"] = study * (past / 100.0)

    # Blend of class attendance, study volume and co-curricular involvement (0-100)
    study_norm = np.clip(study / 40.0 * 100.0, 0, 100)
    activity = (_yes_no(out["Extracurricular_Activities"]).astype(float)
                + _yes_no(out["Internet_Access_at_Home"]).astype(float)) / 2.0 * 100.0
    out["Engagement_Score"] = 0.5 * attend + 0.3 * study_norm + 0.2 * activity

    # Home support: parental education level plus home internet access (0-100)
    edu = out["Parental_Education_Level"].map(PARENTAL_EDU_ORDER).fillna(0) / 4.0 * 100.0
    internet = _yes_no(out["Internet_Access_at_Home"]).astype(float) * 100.0
    out["Support_Index"] = 0.6 * edu + 0.4 * internet

    return out
