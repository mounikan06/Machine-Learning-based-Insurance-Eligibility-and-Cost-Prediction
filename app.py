import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score,
    mean_absolute_error, mean_squared_error, confusion_matrix,
    RocCurveDisplay, r2_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
import joblib

import os

# --- Load Data ---
insurance_dataset = pd.read_csv('insurance.csv')

# Create plots directory if it doesn't exist
os.makedirs('plots', exist_ok=True)

# --- Encoding categorical features ---
insurance_dataset.replace({'sex':{'male':0,'female':1}}, inplace=True)
insurance_dataset.replace({'smoker':{'yes':0,'no':1}}, inplace=True)
insurance_dataset.replace({'region':{'southeast':0,'southwest':1,'northeast':2,'northwest':3}}, inplace=True)
insurance_dataset.replace({'marital_status':{'married':0,'single':1}}, inplace=True)
insurance_dataset.replace({'pre-existing_conditions':{'hypertension':0,'respiratory':1,'none':2}}, inplace=True)
insurance_dataset.replace({'employment_type':{'Salaried':0, 'Self-employed':1, 'Unemployed':2}}, inplace=True)
insurance_dataset.replace({'type_of_insurance':{'Basic':0, 'Comprehensive':1, 'Critical Illness':2}}, inplace=True)
insurance_dataset.replace({'coverage_requested':{'Low':0, 'High':1}}, inplace=True)

# --- EDA ---
print("\n--- Exploratory Data Analysis (EDA) ---")
print("\nSummary Statistics:")
print(insurance_dataset.describe())

# --- Classification Data Prep ---
features_for_clf = [col for col in insurance_dataset.columns if col not in ['eligible', 'charges', 'annual_income']]
X_clf = insurance_dataset[features_for_clf]
y_clf = insurance_dataset['eligible']

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=2, stratify=y_clf
)

numerical_features_clf = ['age', 'bmi', 'credit_score', 'past_claims', 'insured_years']
scaler_clf = StandardScaler()
X_train_clf.loc[:, numerical_features_clf] = scaler_clf.fit_transform(X_train_clf[numerical_features_clf])
X_test_clf.loc[:, numerical_features_clf] = scaler_clf.transform(X_test_clf[numerical_features_clf])

# --- Classification Models ---
param_grid_rf_clf = {'n_estimators': [50, 100], 'max_depth': [None, 10]}
param_grid_xgb_clf = {'n_estimators': [50, 100], 'learning_rate': [0.1, 0.01]}

classification_models = {
    "Logistic Regression": LogisticRegression(random_state=2, solver='liblinear'),
    "Random Forest Classifier": GridSearchCV(RandomForestClassifier(random_state=2), param_grid_rf_clf, cv=3, scoring='roc_auc', n_jobs=-1),
    "XGBoost Classifier": GridSearchCV(XGBClassifier(random_state=2, use_label_encoder=False, eval_metric='logloss'), param_grid_xgb_clf, cv=3, scoring='roc_auc', n_jobs=-1)
}

classification_results = []
trained_classifiers = {}

for name, model in classification_models.items():
    print(f"\nTraining {name}...")
    if isinstance(model, GridSearchCV):
        model.fit(X_train_clf, y_train_clf)
        best_model = model.best_estimator_
    else:
        best_model = model
        best_model.fit(X_train_clf, y_train_clf)
    
    trained_classifiers[name] = best_model
    y_pred_clf = best_model.predict(X_test_clf)
    y_proba_clf = best_model.predict_proba(X_test_clf)[:, 1] if hasattr(best_model, "predict_proba") else [0] * len(y_test_clf)

    accuracy = accuracy_score(y_test_clf, y_pred_clf)
    report = classification_report(y_test_clf, y_pred_clf, output_dict=True)
    precision = report['1']['precision']
    recall = report['1']['recall']
    f1_score = report['1']['f1-score']
    roc_auc = roc_auc_score(y_test_clf, y_proba_clf)

    classification_results.append({"Model": name, "Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1-Score": f1_score, "ROC-AUC": roc_auc})

    # Confusion Matrix
    cm = confusion_matrix(y_test_clf, y_pred_clf)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {name}')
    plt.show()

    # ROC Curve
    RocCurveDisplay.from_estimator(best_model, X_test_clf, y_test_clf)
    plt.title(f'ROC Curve - {name}')
    plt.show()

# Logistic Regression Coefficients
log_reg = trained_classifiers["Logistic Regression"]
coef_df = pd.DataFrame({
    "feature": X_clf.columns,
    "coefficient": log_reg.coef_[0]
}).sort_values(by="coefficient", key=abs, ascending=False).head(10)

print("\nTop Logistic Regression Coefficients:")
print(coef_df)

classification_df = pd.DataFrame(classification_results)
print("\nClassification Model Comparison:")
print(classification_df.round(3))

plt.figure(figsize=(10, 6))
sns.heatmap(classification_df.set_index('Model').T, annot=True, cmap='Blues', fmt=".3f")
plt.title('Classification Model Comparison')
plt.show()

# --- Regression Data Prep ---
features_for_reg = [col for col in insurance_dataset.columns if col not in ['charges', 'eligible']]
X_reg = insurance_dataset[features_for_reg]
y_reg = insurance_dataset['charges']

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=2)

numerical_features_reg = ['age', 'bmi', 'annual_income', 'credit_score', 'past_claims', 'insured_years']
scaler_reg = StandardScaler()
X_train_reg.loc[:, numerical_features_reg] = scaler_reg.fit_transform(X_train_reg[numerical_features_reg])
X_test_reg.loc[:, numerical_features_reg] = scaler_reg.transform(X_test_reg[numerical_features_reg])

# --- Regression Models ---
param_grid_rf_reg = {'n_estimators': [50, 100], 'max_depth': [None, 10]}
param_grid_xgb_reg = {'n_estimators': [50, 100], 'learning_rate': [0.1, 0.01]}

regression_models = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": GridSearchCV(RandomForestRegressor(random_state=2), param_grid_rf_reg, cv=3, scoring='neg_mean_squared_error', n_jobs=-1),
    "XGBoost Regressor": GridSearchCV(XGBRegressor(random_state=2, use_label_encoder=False, eval_metric='rmse'), param_grid_xgb_reg, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
}

regression_results = []
trained_regressors = {}

for name, model in regression_models.items():
    print(f"\nTraining {name}...")
    if isinstance(model, GridSearchCV):
        model.fit(X_train_reg, y_train_reg)
        best_model = model.best_estimator_
    else:
        best_model = model
        best_model.fit(X_train_reg, y_train_reg)

    trained_regressors[name] = best_model
    y_pred_reg = best_model.predict(X_test_reg)

    rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
    mae = mean_absolute_error(y_test_reg, y_pred_reg)
    r2 = r2_score(y_test_reg, y_pred_reg)

    regression_results.append({"Model": name, "RMSE": rmse, "MAE": mae, "R2": r2})

regression_df = pd.DataFrame(regression_results)
print("\nRegression Model Comparison:")
print(regression_df.round(3))

plt.figure(figsize=(10, 6))
sns.heatmap(regression_df.set_index('Model').T, annot=True, cmap='Blues', fmt=".3f")
plt.title('Regression Model Comparison')
plt.show()

# --- Prediction for input data ---
raw_input_data = {
    'age': 31,
    'sex': 1,
    'bmi': 25.74,
    'no_of_dependents': 0,
    'smoker': 1,
    'region': 0,
    'marital_status': 0,
    'pre-existing_conditions': 2,
    'annual_income': 40000,
    'employment_type': 0,
    'credit_score': 680,
    'existing_loans': 0,
    'type_of_insurance': 0,
    'insured_years': 3,
    'coverage_requested': 0,
    'past_claims': 0
}

raw_input_df = pd.DataFrame([raw_input_data])

# Classification Prediction
input_df_clf = raw_input_df[features_for_clf]
input_df_clf.loc[:, numerical_features_clf] = scaler_clf.transform(input_df_clf[numerical_features_clf])
eligible_prediction = trained_classifiers["Logistic Regression"].predict(input_df_clf)
print(f'\nPredicted Eligibility: {eligible_prediction[0]}')

# Regression Prediction
input_df_reg = raw_input_df[features_for_reg]
input_df_reg.loc[:, numerical_features_reg] = scaler_reg.transform(input_df_reg[numerical_features_reg])
insurance_cost_prediction = trained_regressors["Linear Regression"].predict(input_df_reg)
print(f'Predicted Insurance Cost: USD {insurance_cost_prediction[0]:.2f}')

# --- Save Models ---
print("\n--- Saving Trained Models ---")
best_clf_name = classification_df.sort_values(by="ROC-AUC", ascending=False).iloc[0]["Model"]
best_classifier = trained_classifiers[best_clf_name]

best_reg_name = regression_df.sort_values(by="RMSE", ascending=True).iloc[0]["Model"]
best_regressor = trained_regressors[best_reg_name]

joblib.dump({
    "scaler_clf": scaler_clf,
    "scaler_reg": scaler_reg,
    "best_classifier": best_classifier,
    "best_regressor": best_regressor,
    "trained_classifiers": trained_classifiers,
    "trained_regressors": trained_regressors
}, "all_models_and_scalers.pkl")

print("All models and scalers saved to all_models_and_scalers.pkl")
