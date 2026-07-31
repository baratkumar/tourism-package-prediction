# Visit with Us — Wellness Tourism Package Prediction

An end-to-end MLOps pipeline that predicts whether a customer will purchase the
Wellness Tourism Package, so the sales team can prioritise who to call.

## Links

- **Streamlit app:** _add your Community Cloud URL after deploying_
- **GitHub repository:** https://github.com/baratkumar/tourism-package-prediction

## Repository structure

```
.
├── data/
│   ├── tourism.csv           raw dataset (4,128 customers, 21 columns)
│   └── register_data.py      schema validation and dataset summary
├── src/
│   ├── prep.py               cleaning and stratified train/test split
│   └── train.py              model comparison, tuning, MLflow tracking
├── model/
│   ├── best_model.joblib     winning pipeline, committed by the workflow
│   ├── metrics.json          test metrics and best hyperparameters
│   └── model_comparison.csv  all three candidates side by side
├── deployment/
│   ├── app.py                Streamlit frontend
│   └── requirements.txt      deployment dependencies
├── .github/workflows/
│   └── pipeline.yml          CI/CD pipeline
└── requirements.txt          training dependencies
```

## Pipeline

Four chained jobs, triggered on every push to `main`:

1. **Register dataset** — checks the 21 expected columns are present and prints
   shape, dtypes, missing values and the target distribution. Fails the build
   early if the schema drifts.
2. **Prepare data** — drops unused columns, fixes known data-entry errors,
   removes duplicate records, and produces a stratified 80/20 split. The four
   split files are passed to the next job as a workflow artifact.
3. **Train and register model** — tunes three tree ensembles, logs every
   parameter set and metric to MLflow, selects a winner, and commits the fitted
   pipeline back to `main`.
4. **Deployment status** — Streamlit Community Cloud redeploys automatically on
   push, so this job reports rather than deploys.

## Data decisions

| Decision | Reason |
| --- | --- |
| Drop `CustomerID` and `Unnamed: 0` | Identifiers, no predictive signal |
| Drop `ProductPitched` | Perfectly collinear with `Designation` (Executive↔Basic, Manager↔Deluxe, …); keeping both splits the feature importance across two copies of the same variable |
| Recode `"Fe Male"` → `"Female"` | Data-entry error affecting 155 rows |
| Drop exact duplicate rows | 117 records are identical across all features *and* the target; leaving them risks the same record appearing in both train and test |
| Stratify the split | Only 19.3% of customers buy, so an unstratified split gives train and test different class balance |

## Model selection

Only 19.3% of customers purchase, so accuracy is a misleading headline — a model
predicting "nobody buys" scores 80.7% and is worthless. Candidates are therefore
selected on **cross-validated F1**, with the test set held back as an honest
estimate rather than something the selection was fitted to.

| Model | CV F1 | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Gradient Boosting | **0.773** | 0.923 | 0.904 | 0.671 | 0.770 | 0.947 |
| XGBoost | 0.770 | 0.924 | 0.831 | 0.761 | 0.795 | 0.950 |
| Random Forest | 0.682 | 0.895 | 0.767 | 0.658 | 0.708 | 0.930 |

Gradient Boosting wins on the selection metric, though the margin over XGBoost is
within noise — XGBoost trades precision for materially better recall, which is
arguably the better business trade when a missed buyer costs more than a wasted
call.

## Running locally

```bash
pip install -r requirements.txt
python data/register_data.py
python src/prep.py
python src/train.py

pip install -r deployment/requirements.txt
streamlit run deployment/app.py
```

To browse the tuning runs:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Deployment

The Streamlit app loads `model/best_model.joblib` — a complete scikit-learn
Pipeline containing both preprocessing and the classifier, so the frontend does
not need to know which algorithm won. It offers single-customer scoring through
a form and batch scoring through a CSV upload, plus an adjustable decision
threshold, since the default 0.5 cutoff under-flags buyers on an imbalanced
target.

Deploy on Streamlit Community Cloud with `deployment/app.py` as the entry point.

> **Note:** the scikit-learn version must match between `requirements.txt` and
> `deployment/requirements.txt`, or unpickling the model will warn and may fail.
