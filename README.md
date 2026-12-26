# Hospital Readmission Prediction

Which diabetic patients are likely to be back in hospital within 30 days? This was my graduation project for the Digital Egypt Pioneers Initiative (DEPI). It has a notebook with the analysis, a model, and a small web form that asks for the patient's details and returns a prediction.

<img src="assets/app.png" width="700">

## Results

Tested on 13,998 patients the models had not seen. 9% of them came back within 30 days.

| Model | ROC AUC | Precision | Recall |
|---|---|---|---|
| Logistic regression | 0.65 | 0.14 | 0.53 |
| Random forest | 0.65 | 0.17 | 0.35 |

So the model is better than guessing, but far from good enough to make decisions about patients. Logistic regression finds about half of the patients who return, and most of the people it flags do not.

### A mistake I corrected

The notebook reports about 0.90 for precision and recall. Those numbers are wrong. I balanced the classes with SMOTE before splitting the data, so the test set was full of synthetic patients built from the training ones. `evaluate_model.py` splits first, keeps one stay per patient and leaves the test set as it is. The table above comes from that script.

## Data

101,766 hospital stays of diabetic patients in the US, with 50 columns: age group, diagnoses, lab tests, medication and earlier visits. Patients who died or went to a hospice are left out, because they cannot be readmitted.

## Files

```
prediction-on-hospital-readmission.ipynb   exploration, cleaning, first models
evaluate_model.py                          the corrected evaluation
app1.py, index.html                        Flask API and web form
diabetic_data2.csv, IDS_mapping.csv        data and the meaning of the codes
patients.db                                SQLite file where the app saves predictions
```

## Running it

```bash
git clone https://github.com/Ziad-Henedy2/Healthcare-Predictive-Analytics.git
cd Healthcare-Predictive-Analytics
pip install -r requirements.txt
python evaluate_model.py
```

The web form (`python app1.py`) also needs `random_forest_model.pkl`, the model saved from the notebook, which is not in the repository.
