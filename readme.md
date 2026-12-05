# Movie Rating Data-to-Model Pipeline

An end-to-end Python data and machine learning pipeline that ingests raw movie datasets, cleans and transforms tabular data, trains a classification model to predict high-rated movies (`rating >= 7.0`), and serves predictions on new inputs.

## Pipeline Architecture

```text
raw/*.csv
   │
   ▼
src/ingest.py      ──► Inspects schema, row/column counts, missing values, and sample rows
   │
   ▼
src/transform.py   ──► Standardizes columns, coerces numeric types, drops nulls/duplicates,
   │                  creates `high_rated` target, and writes `processed/movies_clean.csv`
   │
   ▼
src/train.py       ──► Splits train/test data, preprocesses features via `ColumnTransformer`
   │                  (`StandardScaler` + `OneHotEncoder`), trains `LogisticRegression`,
   │                  evaluates accuracy, and saves `models/high_rated_model.joblib`
   │
   ▼
src/predict.py     ──► Loads the saved pipeline and predicts `high_rated` + confidence