# Insurance Eligibility and Cost Prediction Project

This project develops a machine learning pipeline to predict insurance eligibility and estimate insurance costs based on various demographic, health, financial, and insurance-related features.

## Project Overview

The goal of this project is to build and compare different machine learning models for two distinct tasks:
1.  **Classification:** Predict whether an individual is `eligible` for insurance based on a defined set of criteria.
2.  **Regression:** Predict the `charges` (insurance cost) for an individual.

The pipeline includes extensive feature engineering, exploratory data analysis (EDA), data preprocessing, model training and evaluation, and a basic Streamlit application for deployment.

## Features

The dataset is augmented with several engineered features to provide richer information for the models:

*   **Original Features:** `age`, `sex`, `bmi`, `children` (renamed to `no_of_dependents`), `smoker`, `region`.
*   **Engineered Features:**
    *   `marital_status`: Derived based on `age` and `sex` (e.g., male >= 30, female >= 26 are married).
    *   `no_of_dependents`: Renamed from `children`; set to 0 if `marital_status` is 'single'.
    *   `pre-existing_conditions`: Synthetic, based on `bmi` and `smoker` (e.g., hypertension, respiratory, none).
    *   `annual_income`: Synthetic, proportional to `charges`.
    *   `employment_type`: Probabilistically assigned (Salaried, Self-employed, Unemployed).
    *   `credit_score`: Synthetic, based on `annual_income` and `smoker`.
    *   `existing_loans`: Random 0/1 assignment, biased by `annual_income` (higher probability if low income).
    *   `type_of_insurance`: Synthetic, mapped from `charges` (Basic, Comprehensive, Critical Illness).
    *   `insured_years`: Synthetic, random integer 1-10, biased towards low for young people.
    *   `coverage_requested`: Synthetic, based on `charges` (Low/High).
    *   `past_claims`: Synthetic, 0-6 range, influenced by `smoker`, `age`, and `bmi`.

## Target Variables

*   **`eligible` (Classification Target):** A binary (0/1) column derived from a rule: `(credit_score > 600) or (past_claims <= 2 and existing_loans == 0)`. This rule has been refined to balance eligibility.
*   **`charges` (Regression Target):** The continuous insurance cost.

## Models Used

For both classification and regression tasks, the following models are trained and compared. Hyperparameter tuning using `GridSearchCV` is applied to Random Forest and XGBoost models to find optimal parameters.

*   **Classification (for `eligible`):**
    *   Logistic Regression
    *   Random Forest Classifier
    *   XGBoost Classifier

*   **Regression (for `charges`):**
    *   Linear Regression
    *   Random Forest Regressor
    *   XGBoost Regressor

## Evaluation Metrics

*   **Classification:** Accuracy, Precision, Recall, F1-score, ROC-AUC. Confusion matrices and ROC curves are also visualized.
*   **Regression:** Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), R². Prediction vs. Actual plots are visualized.

## Project Structure

```
.
├── app.py
├── preprocess_data.py
├── requirements.txt
├── README.md
├── streamlit_app.py
├── insurance.csv
└── plots/
    └── (saved plot images)
└── all_models_and_scalers.pkl
```

## How to Run the Project

### 1. Setup

Clone this repository (if applicable) and navigate to the project directory.

Install the required Python packages:

```bash
pip install -r requirements.txt
```

### 2. Data Preprocessing

Run the `preprocess_data.py` script to generate and augment the `insurance.csv` dataset with all the engineered features. This script will modify `insurance.csv` in place.

```bash
python preprocess_data.py
```

### 3. Train Models and Perform EDA

Run the `app.py` script. This script will perform the following:

*   Load the preprocessed data.
*   Conduct Exploratory Data Analysis (EDA) and save plots to the `plots/` directory.
*   Perform data preprocessing (encoding and scaling).
*   Train and evaluate all specified classification and regression models, including hyperparameter tuning with `GridSearchCV`.
*   Print comparison tables for model performance (also visualized as heatmaps).
*   Display feature importances for tree-based models (also visualized as bar plots).
*   Save all trained models and scalers into a single file (`all_models_and_scalers.pkl`) for consistent deployment.

```bash
python app.py
```

### 4. Run the Streamlit Application

After running `app.py` to save the models, you can launch the interactive Streamlit application:

```bash
streamlit run streamlit_app.py
```

This will open the application in your web browser, allowing you to input custom data and get predictions for eligibility and insurance cost.

## Notes

*   The `insurance.csv` file is expected to be in the same directory as the Python scripts. If you don't have it, you can download it from [Kaggle](https://www.kaggle.com/datasets/mahesh09/insurance-csv).
*   The `GridSearchCV` parameters are kept small for quick execution. For production-grade models, consider expanding the parameter grids and using `RandomizedSearchCV` for efficiency.
*   The `use_label_encoder=False` and `eval_metric` parameters for XGBoost are used to suppress warnings in newer XGBoost versions.
*   **Feature Leakage Addressed:** The project adheres to best practices by ensuring that `charges` and features indirectly derived from `charges` (like `annual_income` for classification) are not used as input features for the classification model (`eligible`). This ensures a more realistic and interpretable eligibility prediction.