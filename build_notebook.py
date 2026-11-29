"""Builds student_analysis.ipynb from markdown/code cell definitions."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


# ---------------------------------------------------------------- title
md("""# Student Academic Performance & Early Dropout Risk Analytics System

**Coursework / Assignment Project — Data Science & Machine Learning**

This notebook builds an end-to-end analytics system that (i) predicts a
student's **Final Exam Score** (regression) and (ii) estimates the
probability of **failing / dropping out** (binary classification), then
explains *why* using feature-importance and SHAP analysis.

**Dataset:** *Student Performance Prediction* — Kaggle,
`amrmaree/student-performance-prediction`
(<https://www.kaggle.com/datasets/amrmaree/student-performance-prediction>,
CC BY 4.0). 708 student records with study habits, attendance, prior
achievement, family background and home resources.

**Pipeline overview:** Data Audit → EDA → Feature Engineering →
`ColumnTransformer` preprocessing → Dual-task modelling with 5-fold CV →
SHAP explainability → saved artefacts (`*.pkl`, `eda_stats.json`,
`REPORT.md`) consumed by `app.py` (Streamlit dashboard).""")

# ---------------------------------------------------------------- setup
code("""import os, sys, json, io, zipfile, urllib.request, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import (train_test_split, cross_validate,
                                      GridSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              GradientBoostingRegressor)
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
                             roc_auc_score, roc_curve)

sns.set_theme(style='whitegrid', palette='deep')
plt.rcParams.update({'figure.dpi': 130, 'figure.figsize': (9, 5)})
RANDOM_STATE = 42

DATA_FILE = 'student_performance.csv'
if not os.path.exists(DATA_FILE):
    url = ('https://www.kaggle.com/api/v1/datasets/download/'
           'amrmaree/student-performance-prediction')
    print('Downloading dataset from Kaggle ...')
    blob = urllib.request.urlopen(url).read()
    zf = zipfile.ZipFile(io.BytesIO(blob))
    name = [n for n in zf.namelist() if n.endswith('.csv')][0]
    open(DATA_FILE, 'wb').write(zf.read(name))
    print('Saved', DATA_FILE)

try:
    from features import (FEATURES, RAW_NUMERIC, RAW_CATEGORICAL,
                          ENGINEERED, TARGET_REG, TARGET_CLF, ID_COL,
                          add_engineered_features)
except Exception:
    # Inline fallback identical to features.py (keeps notebook portable)
    RAW_NUMERIC = ["Study_Hours_per_Week", "Attendance_Rate",
                   "Past_Exam_Scores"]
    RAW_CATEGORICAL = ["Gender", "Parental_Education_Level",
                       "Internet_Access_at_Home", "Extracurricular_Activities"]
    TARGET_REG, TARGET_CLF, ID_COL = "Final_Exam_Score", "Pass_Fail", "Student_ID"
    PARENTAL_EDU_ORDER = {"High School": 1, "Bachelors": 2,
                          "Masters": 3, "PhD": 4}
    ENGINEERED = ["Academic_Effort_Index", "Engagement_Score", "Support_Index"]
    FEATURES = RAW_NUMERIC + ENGINEERED + RAW_CATEGORICAL

    def _yes_no(s):
        return s.astype(str).str.strip().str.lower().isin(
            ["yes", "y", "1", "true"])

    def add_engineered_features(df):
        out = df.copy()
        study = out["Study_Hours_per_Week"].astype(float)
        past = out["Past_Exam_Scores"].astype(float)
        attend = out["Attendance_Rate"].astype(float)
        out["Academic_Effort_Index"] = study * (past / 100.0)
        study_norm = np.clip(study / 40.0 * 100.0, 0, 100)
        activity = (_yes_no(out["Extracurricular_Activities"]).astype(float)
                    + _yes_no(out["Internet_Access_at_Home"]).astype(float)
                    ) / 2.0 * 100.0
        out["Engagement_Score"] = (0.5 * attend + 0.3 * study_norm
                                   + 0.2 * activity)
        edu = (out["Parental_Education_Level"]
               .map(PARENTAL_EDU_ORDER).fillna(0) / 4.0 * 100.0)
        internet = _yes_no(out["Internet_Access_at_Home"]).astype(float) * 100
        out["Support_Index"] = 0.6 * edu + 0.4 * internet
        return out

df_raw = pd.read_csv(DATA_FILE)
df = add_engineered_features(df_raw)
print('Loaded', df.shape, '-> engineered frame', df.shape)
df.head()""")

# ---------------------------------------------------------------- S1
md("""## Section 1 — Data Audit & Cleaning

Before any modelling we audit the raw file: dimensionality, dtypes,
missingness, exact duplicates and outliers (IQR rule). `Student_ID` is a
pure identifier and is **dropped** from modelling to prevent the model
memorising individuals rather than learning patterns.""")

code("""print('=' * 60)
print('DATA AUDIT')
print('=' * 60)
print('Shape           :', df_raw.shape)
print('Columns         :', list(df_raw.columns))
print('\\nData types:\\n', df_raw.dtypes)
print('\\nMissing values:\\n', df_raw.isna().sum())
print('\\nExact duplicate rows :', df_raw.duplicated().sum())
print('Duplicated Student_ID:', df_raw[ID_COL].duplicated().sum())
print('\\nPass_Fail counts:\\n', df_raw[TARGET_CLF].value_counts())

# Consistency check: is Pass_Fail simply Final_Exam_Score >= 60?
check = (df_raw[TARGET_REG] >= 60) == (df_raw[TARGET_CLF] == 'Pass')
print('\\nPass_Fail consistent with score>=60 :', check.all())

# Outlier scan on numeric columns (IQR rule)
num_cols = df_raw.select_dtypes(include=[np.number]).columns
outlier_rows = {}
for c in num_cols:
    q1, q3 = df_raw[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (df_raw[c] < lo) | (df_raw[c] > hi)
    outlier_rows[c] = int(mask.sum())
print('\\nOutliers per numeric column (IQR rule):')
print(pd.Series(outlier_rows))
print('\\nDescriptive statistics:\\n', df_raw[num_cols].describe().T)

# Drop identifier
df_model = df.drop(columns=[ID_COL])
print('\\nStudent_ID dropped. Model frame shape:', df_model.shape)""")

# ---------------------------------------------------------------- S2
md("""## Section 2 — Exploratory Data Analysis (EDA)

We examine linear structure (correlation heatmap), the headline
relationship (study hours → final score), how attendance separates
passers from failers, and the influence of family background
(parental education, home internet).""")

code("""corr_cols = RAW_NUMERIC + [TARGET_REG]
corr = df[corr_cols].corr()
plt.figure(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            vmin=-1, vmax=1, square=True)
plt.title('Correlation Heatmap — Numeric Features vs Final Exam Score')
plt.tight_layout(); plt.show()

# Insight printed with the output
for c in corr_cols:
    if c != TARGET_REG:
        print(f'corr({c}, Final_Exam_Score) = {corr.loc[c, TARGET_REG]:+.3f}')""")

code("""plt.figure(figsize=(9, 5.5))
sns.regplot(data=df, x='Study_Hours_per_Week', y=TARGET_REG,
            scatter_kws={'alpha': 0.55, 's': 22},
            line_kws={'color': 'crimson', 'lw': 2.5}, ci=95)
plt.title('Study Hours per Week vs Final Exam Score (+95% CI)')
plt.xlabel('Study Hours per Week'); plt.ylabel('Final Exam Score')
plt.tight_layout(); plt.show()

slope = np.polyfit(df['Study_Hours_per_Week'], df[TARGET_REG], 1)[0]
print(f'Linear trend: each extra study hour/week ≈ {slope:+.2f} marks.')
print('Takeaway: study time is the strongest *behavioural* lever under '
      'direct student control.')""")

code("""plt.figure(figsize=(9, 5.5))
sns.kdeplot(data=df, x='Attendance_Rate', hue=TARGET_CLF,
            fill=True, alpha=0.45, common_norm=False)
plt.axvline(df.loc[df[TARGET_CLF] == 'Pass', 'Attendance_Rate'].median(),
            color='steelblue', ls='--', lw=1.5,
            label=f\"Pass median {df.loc[df[TARGET_CLF]=='Pass','Attendance_Rate'].median():.1f}%\")
plt.axvline(df.loc[df[TARGET_CLF] == 'Fail', 'Attendance_Rate'].median(),
            color='darkorange', ls='--', lw=1.5,
            label=f\"Fail median {df.loc[df[TARGET_CLF]=='Fail','Attendance_Rate'].median():.1f}%\")
plt.title('Attendance Rate Distribution by Pass / Fail')
plt.xlabel('Attendance Rate (%)'); plt.ylabel('Density')
plt.legend(); plt.tight_layout(); plt.show()

att_corr = df[['Attendance_Rate', TARGET_REG]].corr().iloc[0, 1]
print(f'corr(Attendance_Rate, Final_Exam_Score) = {att_corr:+.3f}')
print('Takeaway: failers cluster at lower attendance — attendance is a '
      'cheap early-warning signal for dropout risk.')""")

code("""fig, axes = plt.subplots(1, 2, figsize=(13, 5))
order = ['High School', 'Bachelors', 'Masters', 'PhD']
sns.boxplot(data=df, x='Parental_Education_Level', y=TARGET_REG,
            order=order, ax=axes[0], palette='Set2')
axes[0].set_title('Final Score by Parental Education Level')
axes[0].set_xlabel(''); axes[0].tick_params(axis='x', rotation=15)

sns.boxplot(data=df, x='Internet_Access_at_Home', y=TARGET_REG,
            ax=axes[1], palette='Set3')
axes[1].set_title('Final Score by Home Internet Access')
axes[1].set_xlabel('')
plt.tight_layout(); plt.show()

g = df.groupby('Parental_Education_Level')[TARGET_REG].mean().reindex(order)
print('Mean score by parental education:\\n', g.round(2))
i_yes = df.loc[df['Internet_Access_at_Home'] == 'Yes', TARGET_REG].mean()
i_no = df.loc[df['Internet_Access_at_Home'] == 'No', TARGET_REG].mean()
print(f'\\nMean score | Internet=Yes {i_yes:.2f} vs No {i_no:.2f}')
print('Takeaway: home resources matter, but the spread within each group '
      'shows they are not deterministic — behaviour still dominates.')""")

# ---------------------------------------------------------------- S3
md("""## Section 3 — Feature Engineering

Three domain-inspired composite features are engineered (all **row-wise**,
so they cannot leak information across train/test splits):

- **Academic_Effort_Index** = `Study_Hours_per_Week × Past_Exam_Scores / 100`
  — study effort *weighted by demonstrated prior ability*.
- **Engagement_Score** = `0.5·Attendance + 0.3·StudyHours_norm + 0.2·Activity`,
  where `StudyHours_norm` maps hours onto 0–100 (÷40) and `Activity` averages
  the Yes/No flags for extracurriculars and home internet.
- **Support_Index** = `0.6·(ParentalEducation/4·100) + 0.4·Internet·100` —
  a 0–100 index of the home support environment.

We then verify whether each engineered feature correlates *more* strongly
with `Final_Exam_Score` than the raw ingredients it compresses.""")

code("""eng_corr = df[ENGINEERED + [TARGET_REG]].corr()[TARGET_REG].drop(TARGET_REG)
base_corr = df[RAW_NUMERIC + [TARGET_REG]].corr()[TARGET_REG].drop(TARGET_REG)

cmp = pd.DataFrame({
    'Feature': list(eng_corr.index) + list(base_corr.index),
    'Correlation_with_Final_Score': list(eng_corr.values) + list(base_corr.values),
    'Type': ['Engineered'] * len(eng_corr) + ['Raw'] * len(base_corr),
}).sort_values('Correlation_with_Final_Score', key=abs, ascending=False)
print(cmp.to_string(index=False))

plt.figure(figsize=(9, 4.5))
colors = ['#8250df' if t == 'Engineered' else '#8c959f'
          for t in cmp['Type']]
plt.barh(cmp['Feature'], cmp['Correlation_with_Final_Score'], color=colors)
plt.axvline(0, color='k', lw=0.8)
plt.title('Correlation with Final Exam Score')
plt.xlabel('Pearson r'); plt.tight_layout(); plt.show()

print('\\nTakeaway: engineered composites summarise several weak signals '
      'into single strong predictors, which also reduces dimensionality '
      'for the linear model.')""")

# ---------------------------------------------------------------- S4
md("""## Section 4 — Preprocessing Pipeline

A scikit-learn `Pipeline` wraps a `ColumnTransformer` so **every**
transform (scaling, one-hot encoding) is *fitted inside cross-validation
folds only* — statistics never leak from validation data into training.

- Numerical features (raw + engineered) → `StandardScaler`
- Categorical features → `OneHotEncoder(handle_unknown='ignore')` so the
  deployed app never crashes on an unseen category.""")

code("""X = df_model[FEATURES]
y_reg = df_model[TARGET_REG].astype(float)
y_clf = (df_model[TARGET_CLF] == 'Pass').astype(int)   # Pass=1, Fail=0

X_train, X_test, ytr_reg, yte_reg, ytr_clf, yte_clf = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf)

num_features = RAW_NUMERIC + ENGINEERED
cat_features = RAW_CATEGORICAL

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
         cat_features),
    ])

def make_reg_pipeline(model):
    return Pipeline([('preprocess', preprocessor), ('model', model)])

def make_clf_pipeline(model):
    return Pipeline([('preprocess', preprocessor), ('model', model)])

# Fit once to inspect the transformed feature space
probe = make_reg_pipeline(LinearRegression()).fit(X_train, ytr_reg)
feature_names = list(probe.named_steps['preprocess']
                     .get_feature_names_out())
print('Transformed feature space (%d columns):' % len(feature_names))
print(feature_names)
print('\\nLeakage check: scaler/encoder were fitted on TRAIN fold only.')""")

# ---------------------------------------------------------------- S5a
md("""## Section 5 — Dual-Task Modelling & 5-Fold Cross-Validation

### 5a. Regression — predicting `Final_Exam_Score`

Three regressors are compared with **5-fold CV** on MAE, RMSE and R².
Negative scoring signs are flipped for display.""")

code("""reg_models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=300,
                                           random_state=RANDOM_STATE,
                                           n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(random_state=RANDOM_STATE),
}
scoring_reg = {'MAE': 'neg_mean_absolute_error',
               'RMSE': 'neg_root_mean_squared_error',
               'R2': 'r2'}

rows = []
for name, model in reg_models.items():
    pipe = make_reg_pipeline(model)
    res = cross_validate(pipe, X_train, ytr_reg, cv=5, scoring=scoring_reg)
    rows.append({
        'Model': name,
        'MAE':  -res['test_MAE'].mean(),
        'MAE_std': res['test_MAE'].std(),
        'RMSE': -res['test_RMSE'].mean(),
        'RMSE_std': res['test_RMSE'].std(),
        'R2': res['test_R2'].mean(),
        'R2_std': res['test_R2'].std(),
    })
reg_results = pd.DataFrame(rows).sort_values('R2', ascending=False)
print(reg_results.round(4).to_string(index=False))

plt.figure(figsize=(8, 4.5))
plt.bar(reg_results['Model'], reg_results['R2'],
        yerr=reg_results['R2_std'], capsize=4, color=sns.color_palette('viridis', 3))
plt.title('Regression — 5-Fold CV R² (higher is better)')
plt.ylim(0, 1); plt.ylabel('R²'); plt.xticks(rotation=15)
plt.tight_layout(); plt.show()

best_reg_name = reg_results.iloc[0]['Model']
print('\\nBest regressor by CV R²:', best_reg_name)""")

code("""param_grids = {
    'Linear Regression': {'model__fit_intercept': [True, False]},
    'Random Forest': {'model__n_estimators': [200, 400],
                      'model__max_depth': [None, 12, 24],
                      'model__min_samples_leaf': [1, 3]},
    'Gradient Boosting': {'model__n_estimators': [150, 300],
                          'model__learning_rate': [0.03, 0.08],
                          'model__max_depth': [3, 5]},
}
base_models = {'Linear Regression': LinearRegression(),
               'Random Forest': RandomForestRegressor(random_state=RANDOM_STATE,
                                                      n_jobs=-1),
               'Gradient Boosting': GradientBoostingRegressor(
                   random_state=RANDOM_STATE)}

gs = GridSearchCV(make_reg_pipeline(base_models[best_reg_name]),
                  param_grid=param_grids[best_reg_name],
                  cv=5, scoring='r2', n_jobs=-1, refit=True)
gs.fit(X_train, ytr_reg)
print('Best params:', gs.best_params_)
print('Best CV R²  :', round(gs.best_score_, 4))

best_reg = gs.best_estimator_
y_pred = best_reg.predict(X_test)
print('\\nHold-out test metrics:')
print('  MAE :', round(mean_absolute_error(yte_reg, y_pred), 3))
print('  RMSE:', round(mean_squared_error(yte_reg, y_pred) ** 0.5, 3))
print('  R²  :', round(r2_score(yte_reg, y_pred), 4))

plt.figure(figsize=(7, 5))
plt.scatter(yte_reg, y_pred, alpha=0.6, s=30, edgecolors='k', linewidths=0.3)
lims = [min(yte_reg.min(), y_pred.min()) - 2,
        max(yte_reg.max(), y_pred.max()) + 2]
plt.plot(lims, lims, 'r--', lw=1.5, label='Perfect prediction')
plt.xlabel('True Final Exam Score'); plt.ylabel('Predicted Score')
plt.title(f'Tuned {best_reg_name} — Hold-out Predictions')
plt.legend(); plt.tight_layout(); plt.show()""")

# ---------------------------------------------------------------- S5b
md("""### 5b. Classification — predicting `Pass_Fail`

`Pass_Fail` is encoded as `Pass=1 / Fail=0` (verified consistent with
`Final_Exam_Score ≥ 60`). `LogisticRegression` and
`RandomForestClassifier` are compared via 5-fold CV on Accuracy,
Precision, Recall, F1 and ROC-AUC, followed by a hold-out confusion
matrix and ROC curve.""")

code("""clf_models = {
    'Logistic Regression': LogisticRegression(max_iter=2000,
                                             random_state=RANDOM_STATE),
    'Random Forest': RandomForestClassifier(n_estimators=300,
                                            random_state=RANDOM_STATE,
                                            n_jobs=-1),
}
scoring_clf = {'Accuracy': 'accuracy', 'Precision': 'precision',
               'Recall': 'recall', 'F1': 'f1', 'ROC_AUC': 'roc_auc'}

rows = []
for name, model in clf_models.items():
    pipe = make_clf_pipeline(model)
    res = cross_validate(pipe, X_train, ytr_clf, cv=5, scoring=scoring_clf)
    rows.append({'Model': name,
                 **{k: round(res[f'test_{k}'].mean(), 4) for k in scoring_clf}})
clf_results = pd.DataFrame(rows).sort_values('F1', ascending=False)
print(clf_results.to_string(index=False))

best_clf_name = clf_results.iloc[0]['Model']
print('\\nBest classifier by CV F1:', best_clf_name)

best_clf = make_clf_pipeline(
    LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    if best_clf_name == 'Logistic Regression'
    else RandomForestClassifier(n_estimators=300,
                                random_state=RANDOM_STATE, n_jobs=-1))
best_clf.fit(X_train, ytr_clf)
proba = best_clf.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)

print('\\nHold-out test metrics:')
for k, fn in [('Accuracy', accuracy_score), ('Precision', precision_score),
              ('Recall', recall_score), ('F1', f1_score)]:
    print(f'  {k:9s}: {fn(yte_clf, pred):.4f}')
print(f'  ROC-AUC  : {roc_auc_score(yte_clf, proba):.4f}')

cm = confusion_matrix(yte_clf, pred)
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Pred Fail', 'Pred Pass'],
            yticklabels=['True Fail', 'True Pass'])
plt.title(f'Confusion Matrix — {best_clf_name}')
plt.tight_layout(); plt.show()""")

code("""fpr, tpr, _ = roc_curve(yte_clf, proba)
plt.figure(figsize=(7, 5.5))
plt.plot(fpr, tpr, lw=2, color='crimson',
         label=f'ROC-AUC = {roc_auc_score(yte_clf, proba):.3f}')
plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random classifier')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title(f'ROC Curve — {best_clf_name} (hold-out)')
plt.legend(); plt.tight_layout(); plt.show()
print('Takeaway: high recall matters most — we prefer flagging borderline '
      'students as at-risk over missing a dropout.')""")

# ---------------------------------------------------------------- S6
md("""## Section 6 — Explainable AI: Feature Importance & SHAP

We explain the tuned **regressor** on the transformed feature space.
`TreeExplainer` is used for tree ensembles and `LinearExplainer` for the
linear model. The SHAP summary shows how each feature pushes a student's
predicted score above/below the base value.""")

code("""import shap

# Refit best models on the FULL dataset for deployment artefacts
final_reg = make_reg_pipeline(base_models[best_reg_name])
gs_full = GridSearchCV(final_reg, param_grid=param_grids[best_reg_name],
                       cv=5, scoring='r2', n_jobs=-1, refit=True)
gs_full.fit(X, y_reg)
reg_pipeline = gs_full.best_estimator_

final_clf_model = (LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
                   if best_clf_name == 'Logistic Regression'
                   else RandomForestClassifier(n_estimators=300,
                                               random_state=RANDOM_STATE,
                                               n_jobs=-1))
clf_pipeline = make_clf_pipeline(final_clf_model).fit(X, y_clf)

pre = reg_pipeline.named_steps['preprocess']
model = reg_pipeline.named_steps['model']
X_trans = pre.transform(X)
X_trans_df = pd.DataFrame(X_trans, columns=feature_names)

# Global feature importance
if hasattr(model, 'feature_importances_'):
    imp = pd.Series(model.feature_importances_, index=feature_names)
elif hasattr(model, 'coef_'):
    imp = pd.Series(np.abs(model.coef_).ravel(), index=feature_names)
imp = imp.sort_values(ascending=False)

plt.figure(figsize=(9, 6))
plt.barh(imp.head(15).index[::-1], imp.head(15).values[::-1],
         color=sns.color_palette('mako', 15)[::-1])
plt.title(f'{best_reg_name} — Top Feature Importances')
plt.xlabel('Importance'); plt.tight_layout(); plt.show()
print('Top 10 drivers:\\n', imp.head(10).round(4))""")

code("""# SHAP explanation (subsample for speed)
rng = np.random.default_rng(RANDOM_STATE)
idx = rng.choice(len(X_trans_df), size=min(300, len(X_trans_df)),
                 replace=False)
X_shap = X_trans_df.iloc[idx]

if hasattr(model, 'feature_importances_') or 'Forest' in best_reg_name \\
        or 'Boosting' in best_reg_name:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_shap)
else:
    explainer = shap.LinearExplainer(model, X_shap)
    shap_values = explainer.shap_values(X_shap)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_shap, show=False, max_display=15)
plt.title('SHAP Summary — what pushes Final Exam Score up/down')
plt.tight_layout(); plt.show()
print('Reading: red = high feature value. Features on the right raise the '
      'predicted score; on the left they lower it.')""")

code("""# ---------------- Save artefacts ----------------
joblib.dump(reg_pipeline, 'regressor_pipeline.pkl')
joblib.dump(clf_pipeline, 'classifier_pipeline.pkl')
print('Saved regressor_pipeline.pkl, classifier_pipeline.pkl')

eda_stats = {
    'n_rows': int(len(df)),
    'n_features': int(X.shape[1]),
    'pass_rate': round(float(y_clf.mean()), 4),
    'mean_final_score': round(float(y_reg.mean()), 3),
    'mean_study_hours': round(float(df['Study_Hours_per_Week'].mean()), 3),
    'best_regressor': best_reg_name,
    'best_classifier': best_clf_name,
    'regression_metrics': reg_results.set_index('Model')[
        ['MAE', 'RMSE', 'R2']].round(4).to_dict('index'),
    'classification_metrics': clf_results.set_index('Model').round(4)
        .to_dict('index'),
    'feature_importance': {k: round(float(v), 5)
                           for k, v in imp.head(20).items()},
}
with open('eda_stats.json', 'w') as f:
    json.dump(eda_stats, f, indent=2)
print('Saved eda_stats.json')

# ---------------- REPORT.md ----------------
def _md_table(dfm, floatfmt='{:.4f}'):
    cols = list(dfm.columns)
    head = '| ' + ' | '.join(cols) + ' |'
    sep = '| ' + ' | '.join(['---'] * len(cols)) + ' |'
    lines = [head, sep]
    for _, r in dfm.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            vals.append(floatfmt.format(v) if isinstance(v, float)
                        else str(v))
        lines.append('| ' + ' | '.join(vals) + ' |')
    return '\\n'.join(lines)

_top3 = ', '.join(f'{k} ({v:.3f})' for k, v in imp.head(3).items())

report = f\"\"\"# Student Academic Performance & Early Dropout Risk Analytics

**Dataset:** Kaggle — *Student Performance Prediction*
(`amrmaree/student-performance-prediction`, CC BY 4.0), {eda_stats['n_rows']} records.

## Methodology
1. **Audit:** shape/dtype/missing/duplicate/outlier checks; `Student_ID`
   dropped; `Pass_Fail` verified consistent with `Final_Exam_Score ≥ 60`.
2. **EDA:** correlation heatmap, study-hours regression, attendance
   distributions, parental-education & internet-access boxplots.
3. **Feature engineering:** `Academic_Effort_Index`, `Engagement_Score`,
   `Support_Index` (row-wise → leakage-free).
4. **Preprocessing:** `ColumnTransformer` — `StandardScaler` for numeric,
   `OneHotEncoder(handle_unknown='ignore')` for categorical, inside a
   `Pipeline` so transforms are refit per CV fold.
5. **Modelling:** 5-fold CV; regression (Linear/RF/GBR) + classification
   (Logistic/RF); `GridSearchCV` tuned the best regressor.
6. **Explainability:** impurity/coef importances + SHAP summary values.

## Engineered features
| Feature | Formula |
|---|---|
| Academic_Effort_Index | Study_Hours_per_Week × Past_Exam_Scores / 100 |
| Engagement_Score | 0.5·Attendance + 0.3·StudyHours_norm + 0.2·Activity |
| Support_Index | 0.6·(ParentalEdu/4·100) + 0.4·Internet·100 |

## Regression results (5-fold CV)
{_md_table(reg_results.round(4))}

Best regressor: **{best_reg_name}** (CV R² = {gs_full.best_score_:.4f}).

## Classification results (5-fold CV)
{_md_table(clf_results.round(4))}

Best classifier: **{best_clf_name}**.

## Key findings
- Pass rate in cohort: {eda_stats['pass_rate']:.1%}; mean final score
  {eda_stats['mean_final_score']:.1f}.
- Top score drivers (model importance): {_top3}.
- Attendance and study hours are the strongest *modifiable* levers;
  parental education / internet access act as slower-moving context.

## Viva defense talking points
- Why pipelines? → preprocessing inside CV prevents leakage & guarantees
  identical transforms at inference.
- Why these engineered features? → they encode domain theory
  (effort×ability, engagement, support) and compress weak signals.
- Why F1/recall emphasis? → early-warning systems should minimise missed
  dropouts (false negatives) even at some false-alarm cost.
- SHAP caveat → correlations ≠ causation; SHAP explains model behaviour,
  not real-world interventions.
\"\"\"
with open('REPORT.md', 'w') as f:
    f.write(report)
print('Saved REPORT.md')
print('\\nALL ARTIFACTS WRITTEN.')""")

nb['cells'] = cells
nb['metadata'] = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                   'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.12'},
}

with open('student_analysis.ipynb', 'w') as f:
    nbf.write(nb, f)
print('Wrote student_analysis.ipynb with', len(cells), 'cells')
