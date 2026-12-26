"""Train and test the readmission models on data they have not seen.

The notebook balanced the classes with SMOTE before splitting the data, so synthetic
copies of the same patients ended up in both sets and the scores came out too high.
Here the test set is split off first and keeps its real share of readmissions.

Usage: python evaluate_model.py
"""
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
CATEGORICAL = ["race", "gender", "age", "admission_type_id", "discharge_disposition_id",
               "admission_source_id", "max_glu_serum", "A1Cresult", "insulin", "metformin",
               "change", "diabetesMed", "diagnosis"]
DIED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]  # these patients cannot be readmitted


def diagnosis_group(code):
    """Group the ICD-9 code of the main diagnosis into broad categories."""
    if code == "?" or code[0] in "EV":
        return "Other"
    number = float(code)
    if 390 <= number < 460 or int(number) == 785:
        return "Circulatory"
    if 460 <= number < 520 or int(number) == 786:
        return "Respiratory"
    if 520 <= number < 580 or int(number) == 787:
        return "Digestive"
    if int(number) == 250:
        return "Diabetes"
    if 800 <= number < 1000:
        return "Injury"
    if 710 <= number < 740:
        return "Musculoskeletal"
    if 580 <= number < 630 or int(number) == 788:
        return "Genitourinary"
    if 140 <= number < 240:
        return "Neoplasms"
    return "Other"


df = pd.read_csv("diabetic_data2.csv", keep_default_na=False)
df = df[~df["discharge_disposition_id"].isin(DIED_OR_HOSPICE)]
# One stay per patient, so the same person is never in both sets.
df = df.sort_values("encounter_id").drop_duplicates("patient_nbr")
df["diagnosis"] = df["diag_1"].map(diagnosis_group)
target = (df["readmitted"] == "<30").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    df[NUMERIC + CATEGORICAL], target, test_size=0.2, stratify=target, random_state=0)
print(f"{len(df):,} patients, {len(X_test):,} in the test set, {y_test.mean():.1%} of them readmitted within 30 days\n")

models = {
    "Logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                            class_weight="balanced_subsample", n_jobs=-1, random_state=0),
}
print(f"{'':<20}  ROC AUC  Avg. precision  Precision  Recall")
for name, model in models.items():
    prepare = make_column_transformer(
        (StandardScaler(), NUMERIC), (OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL))
    pipeline = make_pipeline(prepare, model).fit(X_train, y_train)
    score = pipeline.predict_proba(X_test)[:, 1]
    flagged = score >= 0.5
    print(f"{name:<20}  {roc_auc_score(y_test, score):7.2f}  {average_precision_score(y_test, score):14.2f}"
          f"  {precision_score(y_test, flagged):9.2f}  {recall_score(y_test, flagged):6.2f}")
