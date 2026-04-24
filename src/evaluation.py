import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    auc
)
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def train_with_smote(X_train, y_train, model_type="gb"):

    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)

    if model_type == "gb":
        model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    else:
        model = LogisticRegression(max_iter=1000, random_state=42)

    model.fit(X_res, y_res)
    return model

def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    plt.subplots_adjust(wspace=0.35)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['Alive', 'Died'])
    disp.plot(cmap='Blues', ax=axes[0], colorbar=False)

    tn, fp, fn, tp = cm.ravel()
    recall = tp / (tp + fn)
    precision = tp / (tp + fp)
    accuracy = (tp + tn) / cm.sum()

    axes[0].set_title(f'Confusion Matrix\n(Accuracy: {accuracy:.2f})')
    axes[0].set_xlabel(
        f"Predicted Label\n\nPrecision (Died): {precision:.2f} | Recall (Died): {recall:.2f}"
    )

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    # axes[1].plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.2f}')
    # axes[1].plot([0, 1], [0, 1], linestyle='--')
    # axes[1].set_title('ROC Curve')
    # axes[1].legend()
    # axes[1].grid(alpha=0.3)
    axes[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.05])
    axes[1].set_xlabel('False Positive Rate (1 - Specificity)')
    axes[1].set_ylabel('True Positive Rate (Sensitivity)')
    axes[1].set_title('Receiver Operating Characteristic (ROC)')
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)

    #  Feature Importance 
    if hasattr(model, "feature_importances_"):
        fi = pd.DataFrame({
            'Feature': X_test.columns,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False).head(10)

        sns.barplot(
            data=fi,
            x='Importance',
            y='Feature',
            ax=axes[2],
            palette='viridis'
        )
        axes[2].set_title('Top 10 Risk Factors\n(Gradient Boosting Importance)')
        axes[2].set_xlabel('Relative Importance Score')
        axes[2].set_ylabel('')
    
    elif hasattr(model, "coef_"):
    #Logistic Regression
        coef_df = pd.DataFrame({
            'Feature': X_test.columns,
            'Coefficient': model.coef_[0]
        })

        coef_df['AbsCoef'] = coef_df['Coefficient'].abs()
        coef_df = coef_df.sort_values('AbsCoef', ascending=False).head(10)

        sns.barplot(
            data=coef_df,
            x='Coefficient',
            y='Feature',
            ax=axes[2],
            palette='coolwarm'
        )
        axes[2].axvline(0, color='black', linestyle='--', linewidth=1)
        axes[2].set_title('Top 10 Influential Features\n(Logistic Regression Coefficients)')
        axes[2].set_xlabel('Coefficient Value (Log-Odds)')
        axes[2].set_ylabel('')

    st.pyplot(fig)

    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, output_dict=True)
    df_report = pd.DataFrame(report).transpose()
    st.dataframe(df_report)
