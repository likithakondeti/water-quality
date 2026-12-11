# Water Quality Prediction System

A Flask and Scikit-learn web application that classifies water samples into dataset potability categories (`Potable (Class 1)` / `Not Potable (Class 0)`) based on physicochemical parameters, comparing Decision Tree and Random Forest classifiers.

## Features

- **Interactive Prediction Form (`/predict`)**: Accepts `pH`, `Turbidity`, `Hardness`, `Conductivity`, `Total Dissolved Solids (Solids)`, `Chloramines`, `Sulfate`, `Organic Carbon`, and `Trihalomethanes` with client-side and server-side validation.
- **ML Pipeline (`train_model.py`)**: Uses `water_potability.csv` (`3,276` samples), stratified 80/20 train-test split, leak-free median imputation (`SimpleImputer`), and compares `DecisionTreeClassifier` vs `RandomForestClassifier`.
- **Model Performance & Visualizations (`/results`)**: Displays test-set Accuracy, Precision, Recall, F1-Score, confusion matrices, class distribution, and feature importance charts generated with Matplotlib.
- **JSON API (`/api/predict`)**: Validates JSON payloads and returns predicted class, probabilities, and parameter observations.

## Project Structure

```text
water_quality_prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── dataset/
│   └── water_potability.csv
├── models/
│   ├── best_model.pkl
│   ├── decision_tree_model.pkl
│   ├── imputer.pkl
│   ├── model_metadata.json
│   └── random_forest_model.pkl
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── about.html
│   ├── prediction.html
│   └── results.html
└── static/
    ├── css/style.css
    ├── js/main.js
    └── images/
```

## Setup & Run

```bash
pip install -r requirements.txt
python train_model.py
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

> **Disclaimer:** Predictions reflect statistical patterns learned from `water_potability.csv` and do not prove water is safe for drinking without certified laboratory testing.
