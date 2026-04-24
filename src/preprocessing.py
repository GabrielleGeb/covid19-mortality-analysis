import numpy as np
import pandas as pd

from src.feature_engineering import (
    create_comorbidity_features,
    create_comorbidity_group,
    create_age_group
)

def preprocess_for_eda(path):
    df = pd.read_csv(path)

    df, _, _ = remove_duplicates(df)
    df = create_target(df)
    df, _, _ = clean_medical_values(df)
    df, _, _ = filter_confirmed_cases(df)

    df = create_comorbidity_features(df)
    df, _ = create_comorbidity_group(df)
    df = create_age_group(df)

    return df


# Data Quality Check
def check_data_quality(df):
    missing = df.isnull().sum()
    duplicated = df.duplicated().sum()
    return missing, duplicated


# Remove Duplicates
def remove_duplicates(df):
    before = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    after = df.duplicated().sum()
    return df, before, after


# Target Variable (DIED)
def create_target(df):
    """
    DATE_DIED = '9999-99-99' -> Alive (0)
    DATE_DIED valid date     -> Died (1)
    """
    df['DIED'] = np.where(df['DATE_DIED'] == '9999-99-99', 0, 1)
    return df

# Clean Medical Values
def clean_medical_values(df):
    medical_cols = [
        'INTUBED','PNEUMONIA','PREGNANT','DIABETES','COPD','ASTHMA',
        'INMSUPR','HIPERTENSION','OTHER_DISEASE','CARDIOVASCULAR',
        'OBESITY','RENAL_CHRONIC','TOBACCO','ICU'
    ]

    invalid_count = (
        (df[medical_cols] == 97).sum() +
        (df[medical_cols] == 98).sum() +
        (df[medical_cols] == 99).sum()
    )

    df.replace({97: np.nan, 98: np.nan, 99: np.nan}, inplace=True)
    missing_after = df[medical_cols].isnull().sum()

    return df, invalid_count, missing_after

# Filter Confirmed Cases
def filter_confirmed_cases(df):
    before = df.shape[0]
    df = df[df['CLASIFFICATION_FINAL'].isin([1, 2, 3])]
    after = df.shape[0]
    return df, before, after
