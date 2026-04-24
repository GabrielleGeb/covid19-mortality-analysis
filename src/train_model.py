from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score
import pandas as pd

from src.feature_engineering import prepare_model_data

def train_models(df):

    df_model = prepare_model_data(df)

    X = df_model.drop('DIED', axis=1)
    y = df_model['DIED']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100)
    }

    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision_Died": report['1']['precision'],
            "Recall_Died": report['1']['recall'],
            "F1_Macro": report['macro avg']['f1-score']
        })

    return pd.DataFrame(results)
