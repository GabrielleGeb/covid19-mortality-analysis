import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from matplotlib.ticker import PercentFormatter

sns.set_theme(style="whitegrid")

# Target Distribution 
def plot_target_distribution_combined(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    counts = df['DIED'].value_counts().sort_index()
    percentages = counts / counts.sum() * 100
    labels = ['Alive (0)', 'Died (1)']

    # count
    sns.barplot(
        ax=axes[0],
        x=labels,
        y=counts.values,
        palette='viridis'
    )
    axes[0].set_title('Jumlah Pasien COVID-19: Hidup vs Meninggal')
    axes[0].set_xlabel('Status Pasien')
    axes[0].set_ylabel('Jumlah Pasien')

    for i, v in enumerate(counts.values):
        axes[0].text(
            i, v + counts.max()*0.02,
            f'{v:,}',
            ha='center',
            fontsize=9
        )

    # persentase
    axes[1].pie(
        percentages.values,
        labels=labels,
        autopct='%1.1f%%',
        startangle=90,
        colors=sns.color_palette('viridis', 2)
    )
    axes[1].set_title('Persentase Pasien COVID-19 Berdasarkan Status Kehidupan')
    axes[1].axis('equal')

    fig.suptitle(
        'Jumlah dan Persentase Pasien COVID-19 Berdasarkan Status Hidup dan Meninggal',
        fontsize=14,
        fontweight='bold',
        y=0.98
    )

    plt.tight_layout()
    st.pyplot(fig)

# Comorbidity Analysis
def plot_comorbidity_analysis(df):
    fig, axes = plt.subplots(
        1, 3,
        figsize=(20, 6),
        gridspec_kw={'width_ratios': [1, 1, 1]}
    )

    # Binary
    sns.barplot(
        ax=axes[0],
        x='ANY_COMORBIDITY',
        y=df['DIED'],
        data=df,
        palette='viridis'
    )
    axes[0].set_title('Dampak Komorbiditas (Biner)')
    axes[0].set_xticklabels(['Tidak Ada Komorbid (0)', 'Ada Komorbid (1)'])
    axes[0].set_ylabel('Persentase Meninggal (%)')

    axes[0].set_ylim(0, 1)
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    for p in axes[0].patches:
        height = p.get_height()
        axes[0].annotate(
            f'{height*100:.1f}%',
            (p.get_x() + p.get_width() / 2., height),
            ha='center',
            va='bottom',
            fontsize=12
        )


    # Group
    group_order = ['0', '1', '2', '3+']
    sns.barplot(
        ax=axes[1],
        x='COMORBIDITY_GROUP',
        y='DIED',
        data=df,
        order=group_order,
        palette='magma'
    )
    axes[1].set_title('Jumlah Komorbid (Grup)')
    axes[1].set_xticklabels(['0', '1', '2', '≥3'])
    axes[1].set_ylabel('Proporsi Meninggal')

    axes[1].set_ylim(0, 1)
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    for p in axes[1].patches:
        value = p.get_height()
        axes[1].annotate(
            f'{value*100:.1f}%',
            (p.get_x() + p.get_width()/2, value),
            ha='center',
            va='bottom',
            fontsize=12
        )

    # Correlation
    specific_diseases = [
        'PNEUMONIA','DIABETES','COPD','ASTHMA','INMSUPR',
        'HIPERTENSION','CARDIOVASCULAR','OBESITY',
        'RENAL_CHRONIC','TOBACCO'
    ]
    corr = df[specific_diseases + ['DIED']].corr()['DIED'] \
            .sort_values(ascending=False).drop('DIED')

    sns.barplot(
        ax=axes[2],
        x=corr.values,
        y=corr.index,
        palette='coolwarm'
    )
    axes[2].set_title('Korelasi Penyakit Spesifik')
    axes[2].axvline(0, color='black', linewidth=0.8, linestyle='--')    
    axes[2].set_xlabel('Koefisien Korelasi')
    axes[2].set_ylabel('Penyakit')

    for i, v in enumerate(corr.values):
        axes[2].text(
            v,
            i,
            f'{v:.2f}',
            va='center',
            ha='left' if v > 0 else 'right',
            fontsize=10
        )

    fig.suptitle(
        'Analisis Dampak Komorbiditas terhadap Risiko Kematian Pasien COVID-19',
        fontsize=18,
        fontweight='bold',
        y=0.98
    )

    plt.tight_layout()
    st.pyplot(fig)


# Age Group
def plot_age_group(df):
    fig, ax = plt.subplots(figsize=(7, 4))
    age_order = ['0-17', '18-39', '40-59', '60+']
    sns.barplot(
        x='AGE_GROUP',
        y='DIED',
        data=df,
        order=age_order,
        palette='coolwarm',
        ax=ax
    )
    ax.set_title('Tingkat Kematian Berdasarkan Kelompok Usia')
    ax.set_ylabel('Proporsi Meninggal')

    ax.yaxis.set_major_formatter(PercentFormatter(1.0))

    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            f'{height*100:.1f}%',
            (p.get_x() + p.get_width() / 2., height),
            ha='center', va='bottom', fontsize=12
        )

    st.pyplot(fig)


# Correlation Heatmap
def plot_heatmap(df, medical_cols):
    fig, ax = plt.subplots(figsize=(14, 10))
    cols = medical_cols + ['AGE', 'DIED']
    corr = df[cols].corr()
    sns.heatmap(
        corr,
        annot=True,
        cmap='RdBu_r',
        fmt='.2f',
        linewidths=0.5,
        ax=ax
    )
    ax.set_title('Heatmap Korelasi Penyakit & Kematian')
    st.pyplot(fig)


# ICU vs INTUBED
def plot_icu_intubed(df):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    sns.countplot(x='ICU', hue='DIED', data=df, palette='viridis', ax=axes[0])
    axes[0].set_title('Hubungan ICU vs Kematian')
    axes[0].set_xlabel('Status ICU')
    axes[0].set_xticklabels([
        'Masuk ICU (1)',
        'Tidak Masuk ICU (2)'
    ])

    sns.countplot(x='INTUBED', hue='DIED', data=df, palette='magma', ax=axes[1])
    axes[1].set_title('Hubungan INTUBED vs Kematian')
    axes[1].set_xlabel('Status Intubasi')
    axes[1].set_xticklabels([
        'Diintubasi (1)',
        'Tidak Diintubasi (2)'
    ])

    for ax in axes:
        for p in ax.patches:
            height = p.get_height()
            if height > 0:
                ax.annotate(
                    f'{int(height):,}',
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center',
                    va='bottom',
                    fontsize=12
                )

    fig.suptitle(
        'Hubungan Perawatan Intensif (ICU & Intubasi) terhadap Status Kematian Pasien COVID-19',
        fontsize=18,
        fontweight='bold',
        y=0.98
    )

    plt.tight_layout()
    st.pyplot(fig)
