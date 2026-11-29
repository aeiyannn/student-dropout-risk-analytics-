# Student Academic Performance & Early Dropout Risk Analytics

**Dataset:** Kaggle — *Student Performance Prediction*
(`amrmaree/student-performance-prediction`, CC BY 4.0), 708 records.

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
| Model | MAE | MAE_std | RMSE | RMSE_std | R2 | R2_std |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 2.3075 | 0.2992 | 3.3636 | 0.3450 | 0.7468 | 0.0634 |
| Gradient Boosting | 2.6150 | 0.1942 | 3.5843 | 0.2143 | 0.7153 | 0.0481 |
| Linear Regression | 3.4022 | 0.2551 | 4.2101 | 0.2378 | 0.6083 | 0.0591 |

Best regressor: **Random Forest** (CV R² = 0.7665).

## Classification results (5-fold CV)
| Model | Accuracy | Precision | Recall | F1 | ROC_AUC |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 0.8905 | 0.8605 | 0.9328 | 0.8946 | 0.9575 |
| Logistic Regression | 0.8251 | 0.8150 | 0.8407 | 0.8259 | 0.9069 |

Best classifier: **Random Forest**.

## Key findings
- Pass rate in cohort: 50.0%; mean final score
  58.8.
- Top score drivers (model importance): num__Academic_Effort_Index (0.354), num__Attendance_Rate (0.280), num__Past_Exam_Scores (0.172).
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
