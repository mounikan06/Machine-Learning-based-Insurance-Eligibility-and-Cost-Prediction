import pandas as pd
import numpy as np

def get_marital_status(row):
    if row['sex'] == 'male' and row['age'] >= 30:
        return 'married'
    elif row['sex'] == 'female' and row['age'] >= 26:
        return 'married'
    else:
        return 'single'

def get_pre_existing_condition(row):
    if row['bmi'] >= 35:
        return 'hypertension'
    elif row['smoker'] == 'yes':
        return 'respiratory'
    else:
        return 'none'

def get_insurance_type(charges):
    if charges < 10000:
        return 'Basic'
    elif 10000 <= charges <= 20000:
        return 'Comprehensive'
    else:
        return 'Critical Illness'

def get_coverage_requested(charges):
    if charges > 15000:
        return 'High'
    else:
        return 'Low'

def get_past_claims(row):
    claims_min, claims_max = 0, 1

    if row['smoker'] == 'yes':
        claims_min = max(claims_min, 3)
        claims_max = max(claims_max, 6)

    if row['age'] >= 45: # Older age threshold
        claims_min = max(claims_min, 2)
        claims_max = max(claims_max, 5)

    if row['bmi'] >= 30: # High BMI threshold
        claims_min = max(claims_min, 2)
        claims_max = max(claims_max, 5)

    return np.random.randint(claims_min, claims_max + 1)

# Load the dataset
insurance_dataset = pd.read_csv('insurance.csv')

# Add the marital_status column
insurance_dataset['marital_status'] = insurance_dataset.apply(get_marital_status, axis=1)

# Rename children to no_of_dependents
insurance_dataset.rename(columns={'children': 'no_of_dependents'}, inplace=True)

# Set no_of_dependents to 0 if single
insurance_dataset.loc[insurance_dataset['marital_status'] == 'single', 'no_of_dependents'] = 0

# Add the pre-existing_conditions column
insurance_dataset['pre-existing_conditions'] = insurance_dataset.apply(get_pre_existing_condition, axis=1)

# Engineer Financial Features

# Annual Income
insurance_dataset['annual_income'] = insurance_dataset['charges'] * np.random.uniform(5, 15, size=len(insurance_dataset))

# Employment Type
insurance_dataset['employment_type'] = np.random.choice(['Salaried', 'Self-employed', 'Unemployed'], size=len(insurance_dataset), p=[0.7, 0.2, 0.1])

# Credit Score
income_median = insurance_dataset['annual_income'].median()

def get_credit_score(row):
    if row['annual_income'] >= income_median and row['smoker'] == 'no':
        return np.random.randint(650, 851)
    elif row['annual_income'] >= income_median and row['smoker'] == 'yes':
        return np.random.randint(500, 751)
    elif row['annual_income'] < income_median and row['smoker'] == 'no':
        return np.random.randint(400, 651)
    else: # low income and smoker
        return np.random.randint(300, 501)

insurance_dataset['credit_score'] = insurance_dataset.apply(get_credit_score, axis=1)

# Existing Loans / EMIs
insurance_dataset['existing_loans'] = 0
insurance_dataset.loc[insurance_dataset['annual_income'] < income_median, 'existing_loans'] = np.random.choice([0, 1], size=len(insurance_dataset[insurance_dataset['annual_income'] < income_median]), p=[0.3, 0.7])
insurance_dataset.loc[insurance_dataset['annual_income'] >= income_median, 'existing_loans'] = np.random.choice([0, 1], size=len(insurance_dataset[insurance_dataset['annual_income'] >= income_median]), p=[0.7, 0.3])

# Type of Insurance
insurance_dataset['type_of_insurance'] = insurance_dataset['charges'].apply(get_insurance_type)

# Number of Insured Years
age_median = insurance_dataset['age'].median()
insurance_dataset['insured_years'] = 0
insurance_dataset.loc[insurance_dataset['age'] < age_median, 'insured_years'] = np.random.choice(range(1, 11), size=len(insurance_dataset[insurance_dataset['age'] < age_median]), p=np.linspace(0.2, 0.05, 10)/np.linspace(0.2, 0.05, 10).sum())
insurance_dataset.loc[insurance_dataset['age'] >= age_median, 'insured_years'] = np.random.randint(1, 11, size=len(insurance_dataset[insurance_dataset['age'] >= age_median]))

# Coverage Requested
insurance_dataset['coverage_requested'] = insurance_dataset['charges'].apply(get_coverage_requested)

# Past Claims
insurance_dataset['past_claims'] = insurance_dataset.apply(get_past_claims, axis=1)

# Classification Target (eligible)
insurance_dataset['eligible'] = ((insurance_dataset['credit_score'] > 600) | 
                                (insurance_dataset['past_claims'] <= 2) & 
                                (insurance_dataset['existing_loans'] == 0)).astype(int)


# Save the modified dataset
insurance_dataset.to_csv('insurance.csv', index=False)

print("Successfully updated insurance.csv with new eligible target.")
