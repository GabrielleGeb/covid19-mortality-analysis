import numpy as np
import pandas as pd

# Age Grouping
def create_age_group(df):
    bins = [0, 17, 39, 59, 120]
    labels = ['0-17', '18-39', '40-59', '60+']

    df['AGE_GROUP'] = pd.cut(df['AGE'], bins=bins, labels=labels)

    age_dist = df['AGE_GROUP'].value_counts().sort_index()

    return df

# Comorbidity Features
def create_comorbidity_features(df):
    comorbid_cols = [
        'DIABETES','COPD','ASTHMA','INMSUPR','HIPERTENSION',
        'OTHER_DISEASE','CARDIOVASCULAR','OBESITY','RENAL_CHRONIC'
    ]

    df['COMORBIDITY_COUNT'] = df[comorbid_cols].eq(1).sum(axis=1)
    df['ANY_COMORBIDITY'] = (df['COMORBIDITY_COUNT'] > 0).astype(int)

    return df

# Comorbidity Grouping
def create_comorbidity_group(df):
    df['COMORBIDITY_GROUP'] = pd.cut(
        df['COMORBIDITY_COUNT'],
        bins=[-1, 0, 1, 2, 9],
        labels=['0', '1', '2', '3+']
    )

    group_dist = df['COMORBIDITY_GROUP'].value_counts().sort_index()

    return df, group_dist


# Basic EDA
def comorbidity_crosstab(df):
    tab_group = pd.crosstab(
        df['COMORBIDITY_GROUP'],
        df['DIED'],
        normalize='index'
    ) * 100

    tab_any = pd.crosstab(
        df['ANY_COMORBIDITY'],
        df['DIED'],
        normalize='index'
    ) * 100

    tab_count = pd.crosstab(
        df['COMORBIDITY_COUNT'],
        df['DIED'],
        normalize='index'
    ) * 100

    tab_group.columns = ['Alive_%', 'Died_%']
    tab_any.columns = ['Alive_%', 'Died_%']
    tab_count.columns = ['Alive_%', 'Died_%']

    return tab_group, tab_any, tab_count


if __name__ == "__main__":
    from data_loader import load_data
    from preprocessing import (
        remove_duplicates,
        create_target,
        clean_medical_values,
        filter_confirmed_cases
    )

    df = load_data()
    df, _, _ = remove_duplicates(df)
    df = create_target(df)
    df, _, _ = clean_medical_values(df)
    df, _, _ = filter_confirmed_cases(df)

    # Age group
    df, age_dist = create_age_group(df)
    print("Age Group Distribution:")
    print(age_dist)

    # Comorbidity
    df, count_dist, any_dist = create_comorbidity_features(df)
    print("\nComorbidity Count Distribution:")
    print(count_dist)

    print("\nAny Comorbidity Distribution:")
    print(any_dist)

    # Grouping
    df, group_dist = create_comorbidity_group(df)
    print("\nComorbidity Group Distribution:")
    print(group_dist)

    # Crosstab
    tab_group, tab_any, tab_count = comorbidity_crosstab(df)

    print("\nCrosstab - Comorbidity Group vs DIED:")
    print(tab_group)

    print("\nCrosstab - Any Comorbidity vs DIED:")
    print(tab_any)

    print("\nCrosstab - Comorbidity Count vs DIED:")
    print(tab_count)

def prepare_model_data(df):
    feature_cols = [
        'AGE', 'SEX', 'PATIENT_TYPE', 'PNEUMONIA', 'INTUBED',
        'DIABETES', 'COPD', 'ASTHMA', 'INMSUPR',
        'HIPERTENSION', 'OTHER_DISEASE', 'CARDIOVASCULAR',
        'OBESITY', 'RENAL_CHRONIC', 'TOBACCO'
    ]

    df_model = df[feature_cols + ['DIED']].copy()

    # Drop NaN hasil cleaning 97/98/99
    df_model.dropna(inplace=True)

    # Binary encoding
    binary_cols = [
        'PNEUMONIA','DIABETES','COPD','ASTHMA','INMSUPR',
        'HIPERTENSION','OTHER_DISEASE','CARDIOVASCULAR',
        'OBESITY','RENAL_CHRONIC','TOBACCO','INTUBED'
    ]

    for col in binary_cols:
        df_model[col] = (df_model[col] == 1).astype(int)

    # PATIENT_TYPE: Rawat Inap = 1
    df_model['PATIENT_TYPE'] = (df_model['PATIENT_TYPE'] == 2).astype(int)

    # SEX: Wanita = 1
    df_model['SEX'] = (df_model['SEX'] == 1).astype(int)

    # Feature tambahan: beban penyakit
    df_model['COMORBIDITY_COUNT'] = df_model[binary_cols[:-1]].sum(axis=1)

    return df_model