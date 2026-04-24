import sys
import os

# Path Configuration
BASE_DIR = os.path.dirname(__file__)
# SRC_DIR = os.path.join(BASE_DIR, "src")
# sys.path.append(SRC_DIR)

# Core Libraries
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier

# Project Modules

from src.preprocessing import preprocess_for_eda
from src.eda_visualization import (
    plot_target_distribution_combined,
    plot_comorbidity_analysis,
    plot_age_group,
    plot_heatmap,
    plot_icu_intubed
)
from src.feature_engineering import prepare_model_data
from src.evaluation import train_with_smote, evaluate_model

# Sidebar 
st.set_page_config(layout="wide")

left, center, right = st.columns([1, 3, 1])

with center:
    st.markdown(
        """
        <h1 style="text-align:center; white-space:nowrap;">
            COVID-19 MORTALITY ANALYSIS DASHBOARD
        </h1>
        """,
        unsafe_allow_html=True
    )

section = st.sidebar.radio(
    "Go to Section",
    [
        "Introduction",
        "Basic Visualization",
        "Machine Learning Modeling",
        "Final Conclusion"
    ]
)

# Load Data (ONCE)
DATA_PATH = os.path.join(BASE_DIR, "data", "Covid Data.csv")
df = preprocess_for_eda(DATA_PATH)

medical_cols = [
    'INTUBED','PNEUMONIA','PREGNANT','DIABETES','COPD','ASTHMA',
    'INMSUPR','HIPERTENSION','OTHER_DISEASE','CARDIOVASCULAR',
    'OBESITY','RENAL_CHRONIC','TOBACCO','ICU'
]

# DESKRIPSI LAPORAN
if section == "Introduction":

    st.markdown(
    """
    <div style="
        max-width: 900px;
        margin: auto;
    ">

    <div style="text-align:center; line-height:1.3; margin-bottom:30px;">
        <div style="font-size:25px; font-weight:600;">Disusun Oleh</div>
        <div style="font-size:20px; opacity:0.85;">
            Kenenza - C14230162 | Joshua - C14230283 | Gabrielle - C14240170
        </div>
    </div>

    <div style="text-align:center; line-height:1.3; margin-bottom:40px;">
        <div style="font-size:25px; font-weight:600;">Mata kuliah: Presentasi dan Visualisasi Data</div>
    </div>

    <div style="text-align:justify; line-height:1.4; margin-bottom:40px;">
        <div style="font-size:30px; font-weight:600;">PROJECT OVERVIEW</div>
        <div style="font-size:20px; opacity:0.85;">
            Pandemi COVID-19 menyebabkan peningkatan signifikan pada angka kesakitan dan kematian di seluruh dunia. Salah satu tantangan utama dalam penanganan pasien COVID-19 adalah mengidentifikasi pasien dengan risiko kematian tinggi secara dini, sehingga tenaga medis dapat melakukan intervensi yang lebih tepat dan cepat. <br>
            Dataset COVID-19 yang tersedia mengandung informasi demografis, kondisi medis, serta status klinis pasien yang dapat dimanfaatkan untuk analisis eksploratif dan pemodelan prediktif.
        </div>
    </div>

    <div style="text-align:justify; line-height:1.4; margin-bottom:40px;">
        <div style="font-size:30px; font-weight:600;">SUMBER DATASET</div>
        <div style="font-size:20px; opacity:0.85;">
            <a href="https://www.kaggle.com/datasets/meirnizri/covid19-dataset"
                target="_blank"
                style="color:#4da6ff; text-decoration:none;">
                https://www.kaggle.com/datasets/meirnizri/covid19-dataset
            </a>
        </div>
    </div>

    <div style="text-align:justify; line-height:1.4; margin-bottom:40px;">
        <div style="font-size:30px; font-weight:600;">ANALISIS YANG DIGUNAKAN</div>
        <div style="font-size:20px; opacity:0.85;">
            <ul>
                <li>Data Understanding & Initial Inspection</li>
                <li>Data Preprocessing & Logical Cleaning</li>
                <li>Feature Engineering</li>
                <li>Exploratory Data Analysis (EDA)</li>
                <li>Machine Learning Modeling</li>
                <li>Model Training & Comparison</li>
                <li>Model Evaluation & Interpretation</li>
            </ul>
        </div>
    </div>

    <div style="text-align:justify; line-height:1.4; margin-bottom:40px;">
        <div style="font-size:30px; font-weight:600;">TUJUAN UTAMA</div>
        <div style="font-size:20px; opacity:0.85;">
            <ul>
                <li>Mengidentifikasi variabel paling berpengaruh terhadap mortalitas</li>
                <li>Mengevaluasi performa model prediksi</li>
                <li>Membandingkan model dengan dan tanpa SMOTE</li>
            </ul>
        </div>
    </div>

    <div style="text-align:justify; line-height:1.4; margin-bottom:40px;">
        <div style="font-size:30px; font-weight:600; margin-bottom:10px;">
            VARIABEL YANG DIGUNAKAN DALAM DATASET
        </div>
        <table style="
            width:100%;
            border-collapse:collapse;
            font-size:18px;
        ">
            <thead>
                <tr style="background-color:#e6e6e6; color:#000;">
                    <th style="padding:12px; text-align:center; border:1px solid #ccc;">NO</th>
                    <th style="padding:12px; text-align:center; border:1px solid #ccc;">NAMA VARIABEL</th>
                    <th style="padding:12px; text-align:center; border:1px solid #ccc;">DESKRIPSI VARIABEL</th>
                </tr>
            </thead>
            <tbody>
                <tr> 
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">1</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">USMER</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien berasal dari unit pemantauan epidemiologi</td>
                </tr>
                <tr> 
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">2</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">MEDICAL_UNIT</td>
                    <td style="padding:10px; border:1px solid #ccc;">Jenis fasilitas kesehatan tempat pasien dirawat</td>
                </tr>
                <tr> 
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">3</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">SEX</td>
                    <td style="padding:10px; border:1px solid #ccc;">Jenis kelamin pasien</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">4</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">PATIENT_TYPE</td>
                    <td style="padding:10px; border:1px solid #ccc;">Jenis perawatan pasien</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">5</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">DATE_DIED</td>
                    <td style="padding:10px; border:1px solid #ccc;">Tanggal kematian pasien</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">6</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">INTUBED</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien membutuhkan ventilator</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">7</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">PNEUMONIA</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien memiliki riwayat pneumonia</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">8</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">AGE</td>
                    <td style="padding:10px; border:1px solid #ccc;">Usia pasien dalam tahun</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">9</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">PREGNANT</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien sedang hamil</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">10</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">DIABETES</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien memiliki riwayat diabetes</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">11</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">COPD</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien memiliki riwayat penyakit paru-paru kronis (COPD)</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">12</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">ASTHMA</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien memiliki riwayat asma</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">13</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">INMSUPR</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien pengguna imunosupresan</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">14</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">HIPERTENSION</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien memiliki tekanan darah tinggi hipertensi</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">15</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">OTHER_DISEASE</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien memiliki riwayat penyakit lainnya</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">16</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">CARDIOVASCULAR</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien memiliki penyakit jantung</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">17</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">OBESITY</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien memiliki kelebihan berat badan</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">18</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">RENAL_CHRONIC</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien memiliki penyakit ginjal kronis</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">19</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">TOBACCO</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien pengguna tembakau (perokok)</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">20</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">CLASSIFICATION_FINAL</td>
                    <td style="padding:10px; border:1px solid #ccc;">Hasil akhir diagnosis COVID-19</td>
                </tr>
                <tr>
                    <td style="padding:10px; text-align:center; border:1px solid #ccc;">21</td>
                    <td style="padding:10px; font-weight:500; border:1px solid #ccc;">ICU</td>
                    <td style="padding:10px; border:1px solid #ccc;">Apakah pasien masuk ke ruang Intensive Care Unit (ICU)</td>
                </tr>
            </tbody>
        </table>
    </div>

""",
unsafe_allow_html=True
)

# BASIC VISUALIZATION 
elif section == "Basic Visualization":

    st.markdown(
    """
    <div style="
        max-width: 900px;
        margin: auto;
    ">

    <div style="text-align:center; line-height:1.3; margin-bottom:30px;">
        <div style="font-size:40px; font-weight:600;">BASIC VISUALIZATION</div>
    </div>

""",
unsafe_allow_html=True
)

    # 1. Target Distribution
    st.subheader("1. Distribusi Target (Status Kematian Pasien)")
    plot_target_distribution_combined(df)

    with st.expander("Deskripsi Grafik (Jumlah Pasien COVID-19: Hidup vs Meninggal)"):
        st.markdown(
            """
            <div style="font-size:22px; line-height:1.6;">
                <ul>
                    <li><b>Jenis Plot:</b> Bar Chart (Vertical Bar Chart). Digunakan untuk membandingkan jumlah pasien pada setiap kategori status pasien</li>
                    <li><b>Variabel yang Digunakan</b></li>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X:</b> Variabel target <i>DIED</i> (0: Alive, 1: Died)</li>
                            <li><b>Sumbu Y:</b> Jumlah pasien pada setiap kategori status pasien
                        </ul>
                    <li><b>Aesthetics dan Mapping Data</b><br></li>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X (Position)</b>: Status pasien (data kategorikal / discrete)</li>
                            <li><b>Sumbu Y (Position)</b>: Jumlah pasien (data numerik / continuous)</li>
                            <li><b>Tinggi Batang</b>: Banyaknya pasien pada setiap status</li>
                            <li><b>Label Angka (Text)</b>: Menampilkan nilai jumlah pasien secara langsung di atas setiap batang.</li>
                        </ul>
                    <li><b>Warna sebagai <i>Aesthetic:</i></b> Palet <i>viridis</i> (#2e6f8e dan #29af7f)
                        <ul style="margin-left:25px;">
                            <li>Menggunakan <b><i>double hue</i></b> untuk membedakan dua kategori status pasien</li>
                            <li>Termasuk skema warna <b>discrete</b> karena merepresentasikan data kategorikal (status 0 dan 1)</li>
                            <li>Warna dipilih untuk memberikan kontras yang baik antara kedua kategori, sehingga memudahkan identifikasi visual</li>
                        </ul>
                    </li>
                    <li><b>Informasi Tambahan:</b> Setiap batang memiliki anotasi jumlah pasien di atasnya</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    with st.expander("Deskripsi Grafik (Persentase Pasien COVID-19 Berdasarkan Status Kehidupan')"):
        st.markdown(
            """
            <div style="font-size:22px; line-height:1.6;">
                <ul>
                    <li><b>Jenis Plot:</b> Pie Chart. Digunakan untuk menampilkan persentase pasien COVID-19 berdasarkan status kehidupan (Alive vs Died)</li>
                    <li><b>Variabel yang Digunakan</b>: Variabel target DIED</li>
                        <ul style="margin-left:25px;">
                            <li><b>0:</b> <i>Alive</i>(Pasien selamat)</li>
                            <li><b>1:</b> <i>Died</i>(Pasien meninggal)</li>
                        </ul>
                    <li><b>Aesthetics dan Mapping Data</b><br></li>
                        <ul style="margin-left:25px;">
                            <li><b>Sudut <i>(Angle)</i></b>: Proporsi pasien pada setiap kategori status</li>
                            <li><b>Luas Irisan</b>: Besar persentase masing-masing kategori terhadap total pasien</li>
                            <li><b>Label Teks</b>: Nilai persentase secara langsung di dalam masing-masing irisan</li>
                            <li><b>Orientasi Awal (startangle = 90°)</b>: Digunakan agar visualisasi lebih seimbang dan mudah dibaca</li>
                        </ul>
                    <li><b>Warna sebagai <i>Aesthetic:</i></b> Palet <i>viridis</i> (#2e6f8e dan #29af7f)
                        <ul style="margin-left:25px;">
                            <li>Menggunakan <b><i>double hue</i></b> untuk membedakan dua kategori status pasien</li>
                            <li>Termasuk skema warna <b>discrete</b> karena merepresentasikan data kategorikal (status 0 dan 1)</li>
                            <li>Warna dipilih untuk memberikan kontras yang baik antara kedua kategori, sehingga memudahkan identifikasi visual</li>
                        </ul>
                    </li>
                    <li><b>Informasi Tambahan:</b> Setiap batang memiliki anotasi jumlah pasien di atasnya</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    with st.expander("Analisis & Interpretasi (Jumlah dan Persentase Pasien COVID-19 Berdasarkan Status Hidup dan Meninggal)"):
        st.markdown(
            """
            <div style="font-size:25px; line-height:1.6;">
                <ul>
                    <li>Grafik ini menunjukkan bahwa dataset cenderung seimbang (balanced)</li>
                    <li>Terdapat 59.940 pasien yang selamat (Alive) dan 53.348 pasien yang meninggal (Died)</li>
                    <li>Jika dilihat dari persentase (pie chart), 52.9% pasien berada pada kategori Alive, dan 47.1% pasien berada pada kategori Died</li>
                    <li>Karena jumlah sampel antara kedua kelas tidak terpaut jauh, model Machine Learning nantinya tidak akan terlalu condong (bias) ke satu sisi, sehingga kemungkinan besar tidak memerlukan teknik khusus seperti SMOTE untuk menyeimbangkan data</li>
                    <li>Tetapi, karena kasus Died (kelas positif) memiliki implikasi yang lebih kritis, evaluasi model perlu memprioritaskan Recall untuk kelas Died, agar model mampu mendeteksi sebanyak mungkin pasien berisiko tinggi.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 2. Impact of Comorbidities
    st.subheader("2. Pengaruh Komorbiditas terhadap Risiko Kematian Pasien COVID-19")
    plot_comorbidity_analysis(df)
    with st.expander("Deskripsi Grafik (Dampak Komordibitas (Biner))"):
        st.markdown(
            """
            <div style="font-size:22px; line-height:1.6;">
                <ul>
                    <li><b>Jenis Plot:</b> Bar Chart (Vertical Bar Chart). Digunakan untuk membandingkan persentase kematian pasien COVID-19 berdasarkan status komorbiditas</li>
                    <li><b>Variabel yang Digunakan:</b></li>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X:</b> <i>ANY_COMORBIDITY</i> (0: Tidak ada komorbid ; 1: Ada komorbid)</li>
                            <li><b>Sumbu Y:</b> Persentase pasien meninggal (%)</li>
                        </ul>
                    <li><b>Aesthetics dan Mapping Data</b><br></li>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X <i>(Position)</i></b>: Status komorbiditas pasien (data kategorikal / discrete)</li>
                            <li><b>Sumbu Y<i> (Position)</i></b>: Persentase kematian pasien (data numerik / continuous) </li>
                            <li><b>Tinggi Batang</b>: Persentase pasien yang meninggal pada masing-masing kategori komorbiditas</li>
                            <li><b>Label Angka (Text)</b>: Menampilkan nilai persentase kematian (%) secara langsung di atas setiap batang</li>
                        </ul>
                    <li><b>Warna sebagai <i>Aesthetic:</i></b> Palet <i>viridis</i> (#2e6f8e (pasien tanpa komorbid) dan #29af7f (pasien dengan komorbid))
                        <ul style="margin-left:25px;">
                            <li>Menggunakan <b><i>double hue</i></b> untuk membedakan dua kategori status pasien</li>
                            <li>Termasuk skema warna <b>discrete</b> karena merepresentasikan kategori komorbiditas (0 dan 1)</li>
                            <li>Warna dipilih untuk memberikan kontras yang baik antara kedua kategori, sehingga memudahkan identifikasi visual</li>
                        </ul>
                    </li>
                    <li><b>Informasi Tambahan:</b> Setiap batang memiliki anotasi jumlah pasien di atasnya</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    with st.expander("Deskripsi Grafik (Jumlah Komorbid (Group))"):
        st.markdown(
            """
            <div style="font-size:22px; line-height:1.6;">
                <ul>
                    <li><b>Jenis Plot:</b> Bar Chart (Vertical Bar Chart). Digunakan untuk membandingkan proporsi kematian pasien COVID-19 berdasarkan jumlah komorbiditas yang dimiliki pasien</li>
                    <li><b>Variabel yang Digunakan:</b></li>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X:</b> <i>COMORBIDITY_GROUP</i>
                                <ul style="margin-left:25px;">
                                    <li><b>0:</b> Tidak ada komorbid</li>
                                    <li><b>1:</b> Memiliki 1 komorbid</li>
                                    <li><b>2:</b> Memiliki 2 komorbid</li>
                                    <li><b>≥3:</b> Memiliki 3 atau lebih komorbid</li>
                                </ul>
                            </li>
                            <li><b>Sumbu Y:</b> Persentase pasien meninggal (%)</li>
                        </ul>
                    <li><b>Aesthetics dan Mapping Data</b><br></li>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X <i>(Position)</i></b>: Kelompok jumlah komorbiditas (data kategorikal / discrete)</li>
                            <li><b>Sumbu Y<i> (Position)</i></b>: Persentase kematian pasien (data numerik / continuous) </li>
                            <li><b>Tinggi Batang</b>: Persentase pasien yang meninggal pada masing-masing kelompok jumlah komorbiditas</li>
                            <li><b>Label Angka (Text)</b>: Menampilkan nilai persentase kematian (%) secara langsung di atas setiap batang</li>
                        </ul>
                    <li><b>Warna sebagai <i>Aesthetic:</i></b> Palet <i>magma</i> 
                        <ul style="margin-left:25px;">
                            <li>#542788 (0 komorbid)</li>
                            <li>#f1616d (1 komorbid)</li>
                            <li>#fca636 (2 komorbid)</li>
                            <li>#f0f921 (≥3 komorbid)</li>
                        </ul>
                        <ul style="margin-left:25px;">
                            <li>Menggunakan <b><i>double hue</i></b> untuk membedakan empat kategori status pasien</li>
                            <li>Termasuk skema warna <b>discrete</b> karena setiap warna merepresentasikan kategori jumlah komorbiditas yang berbeda (0, 1, 2, ≥3)</li>
                        </ul>
                    </li>
                    <li><b>Informasi Tambahan:</b> Setiap batang memiliki anotasi jumlah pasien di atasnya</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    with st.expander("Deskripsi Grafik (Korelasi Penyakit Spesifik)"):
        st.markdown(
            """
            <div style="font-size:22px; line-height:1.6;">
                <ul>
                    <li><b>Jenis Plot:</b> Bar Chart (Horizontal Bar Chart). Digunakan untuk menunjukkan kekuatan dan arah hubungan (korelasi) antara komorbid dengan risiko kematian pasien COVID-19.</li>
                    <li><b>Variabel yang Digunakan:</b></li>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X:</b> Koefisien korelasi antara masing-masing penyakit dengan variabel target <i>DIED</i></li>
                            <li><b>Sumbu Y:</b> Jenis penyakit spesifik <i>(ASTHMA, TOBACCO, OBESITY, INMSUPR, CARDIOVASCULAR, COPD, RENAL_CHRONIC, HIPERTENSION, DIABETES, PNEUMONIA)</i></li>
                        </ul>
                    <li><b>Aesthetics dan Mapping Data</b><br></li>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X <i>(Position)</i></b>: Penyakit spesifik (data kategorikal / discrete)</li>
                            <li><b>Sumbu Y<i> (Position)</i></b>: Nilai koefisien korelasi (data numerik / continuous)</li>
                            <li><b>Panjang Batang</b>: Ukuran nilai korelasi</li>
                            <li><b>Arah Batang</b>
                                <ul style="margin-left:25px;">
                                    <li>Batang ke kanan (+): Korelasi positif antara penyakit dengan risiko kematian</li>
                                    <li>Batang ke kiri (-): Korelasi negatif antara penyakit dengan risiko kematian</li>
                                </ul>
                            </li>
                            <li><b>Garis Vertikal Putus-putus (x = 0):</b> Titik acuan untuk membedakan korelasi positif dan negatif</li>
                            <li><b>Label Angka:</b> Nilai koefisien korelasi secara langsung di ujung setiap batang</li>
                        </ul>
                    <li><b>Warna sebagai <i>Aesthetic:</i></b> Palet <i>coolwarm</i> 
                        <ul style="margin-left:25px;">
                            <li>#4575b4 untuk korelasi negatif</li>
                            <li>#d73027 untuk korelasi positif</li>
                            <li>Warna biru merepresentasikan korelasi positif, merah merepresentasikan korelasi negatif</li>
                            <li>Skema warna <b>diverging</b> digunakan untuk menonjolkan perbedaan arah korelasi (positif vs negatif)</li>
                            <li>Intensitas warna menunjukkan kekuatan korelasi (semakin gelap → semakin kuat)</li>
                            <li>Skema warna coolwarm dipilih karena merupakan palet divergen yang efektif untuk merepresentasikan arah dan intensitas nilai korelasi.</li>
                        </ul>
                    </li>
                    <li><b>Informasi Tambahan:</b> Setiap batang memiliki anotasi jumlah pasien di atasnya</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    with st.expander("Analisis & Interpretasi (Analisis Dampak Komorbiditas terhadap Risiko Kematian Pasien COVID-19)"):
        st.markdown(
            """
            <div style="font-size:25px; line-height:1.6;">
                <ul>
                    <li>Grafik Pertama (Dampak Komordibitas (Biner)):
                        <ul style="margin-left:25px;">
                            <li>Menunjukkan persentase kematian pasien terkait status komorbiditas</li>
                            <li>Analisis ini menghasilkan temuan yang cukup kontraintuitif, di mana kelompok 0 (Tidak memiliki komorbiditas) menunjukkan proporsi kematian yang lebih tinggi dibandingkan kelompok 1 (Memiliki komorbiditas)</li>
                            <li>Sebesar 52,4% pasien tanpa komorbiditas mengalami kematian, sedangkan pada kelompok dengan komorbiditas, persentase kematian tercatat sebesar 45,2%</li>
                        </ul>
                    </li>
                    <li>Grafik Kedua (Jumlah Komorbid (Group)):
                        <ul style="margin-left:25px;">
                            <li>Memberikan gambaran lebih detail berdasarkan intensitas atau jumlah penyakit yang diderita</li>
                            <li>Terlihat adanya tren kenaikan bertahap, di mana semakin banyak jumlah penyakit diderita (dari 1 ke 3+), proporsi kematiannya juga semakin meningkat</li>
                            <li>Terlihat pola menurun pada satu komorbid (44,3%) dibandingkan tanpa komorbid (52,4%), lalu meningkat kembali pada dua (45,6%) dan tiga atau lebih komorbid (46,4%)</li>
                            <li>Proporsi tertinggi tetap ada pada kelompok 0 yang kemungkinan disebabkan oleh faktor lain seperti usia lanjut</li>
                        </ul>
                    </li>
                    <li>Grafik Ketiga (Korelasi Penyakit Spesifik)
                        <ul style="margin-left:25px;">
                            <li>Memetakan penyakit spesifik mana yang paling berkaitan erat dengan kematian</li>
                            <li>PNEUMONIA adalah prediktor tunggal terkuat dengan korelasi negatif yang sangat signifikan (-0.39)</li>
                            <li>Korelasi negatif berarti keberadaan Pneumonia (nilai 1 --> nilai rendah di antara 1 & 2) sangat sering berujung pada status meninggal (nilai 1 --> nilai tinggi di antara 0 dan 1)</li>
                            <li>Penyakit dengan korelasi positif tertinggi adalah, ASTHMA (0,14), TOBACCO (0,11), OBESITY (0,08)</li>
                            <li>Variabel seperti COPD (0,02) dan RENAL_CHRONIC (-0.01) memiliki batang yang sangat pendek mendekati nol. Artinya, kedua penyakit ini memiliki pengaruh yang relatif kecil dalam menentukan tingkat kematian</li>
                        </ul>
                    </li>
                    <li>Error bar merepresentasikan interval kepercayaan (confidence interval) dari estimasi proporsi kematian, yang menunjukkan tingkat ketidakpastian estimasi pada setiap kategori</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 3. Age Group vs Mortality
    st.subheader("3. Age Group vs Mortality")
    plot_age_group(df)
    with st.expander("Deskripsi Grafik (Tingkat Kematian Berdasarkan Kelompok Usia Pasien COVID-19)"):
        st.markdown(
            """
            <div style="font-size:22px; line-height:1.6;">
                <ul>
                    <li><b>Jenis Plot:</b> Bar Chart (Vertical Bar Chart). Digunakan untuk membandingkan proporsi kematian pasien COVID-19 berdasarkan kelompok usia</li>
                    <li><b>Variabel yang Digunakan:</b></li>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X:</b> <i>AGE_GROUP</i></li>
                                <ul style="margin-left:25px;">
                                    <li><b>0-17:</b> Usia 0 hingga 17 tahun</li>
                                    <li><b>18-39:</b> Usia 18 hingga 39 tahun</li>
                                    <li><b>40-64:</b> Usia 40 hingga 64 tahun</li>
                                    <li><b>65+:</b> Usia 65 tahun ke atas</li>
                                </ul>
                            <li><b>Sumbu Y:</b> Persentase kematian pasien (%)</i></li>
                        </ul>
                    <li><b>Aesthetics dan Mapping Data</b><br></li>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X <i>(Position)</i></b>: Kelompok usia pasien (data kategorikal / discrete)</li>
                            <li><b>Sumbu Y<i> (Position)</i></b>: Persentase kematian pasien (data numerik / continuous)</li>
                            <li><b>Tinggi Batang</b>: Persentase pasien yang meninggal pada masing-masing kelompok usia</li>
                            <li><b>Label Angka (Text):</b> Persentase kematian pasien di atas setiap batang</li>
                            <li><b>Garis Vertikal Putus-putus (x = 0):</b> Titik acuan untuk membedakan korelasi positif dan negatif</li>
                        </ul>
                    <li><b>Warna sebagai <i>Aesthetic:</i></b> Palet <i>coolwarm</i>
                        <ul style="margin-left:25px;">
                            <li>Setiap warna merepresentasikan satu kategori kelompok usia (0–17, 18–39, 40–59, dan 60+)</li>
                            <li>Skema warna diperlakukan sebagai <b>discrete</b>, karena masing-masing warna digunakan untuk membedakan kategori usia yang bersifat kategorikal</li>
                            <li>Warna dengan nuansa lebih dingin (biru) digunakan untuk kelompok usia muda, sedangkan warna dengan nuansa lebih hangat (merah) digunakan untuk kelompok usia lanjut</li>
                            <li>Pemilihan palet <i>coolwarm</i> bertujuan untuk memberikan gradasi visual yang intuitif terhadap peningkatan usia, sehingga memudahkan pembaca dalam memahami pola kenaikan risiko kematian seiring bertambahnya kelompok usia</li>
                        </ul>
                    </li>
                    <li><b>Informasi Tambahan:</b> Setiap batang memiliki anotasi jumlah pasien di atasnya</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    with st.expander("Analisis & Interpretasi (Tingkat Kematian Berdasarkan Kelompok Usia Pasien COVID-19)"):
        st.markdown(
            """
            <div style="font-size:25px; line-height:1.6;">
                <p style="text-align=justify;">Grafik menunjukkan bahwa usia merupakan prediktor utama tingkat kematian COVID-19, dengan peningkatan risiko yang sangat tajam seiring bertambahnya usia. Proporsi kematian meningkat dari 7,6% pada kelompok 0–17 menjadi 62,3% pada kelompok usia 60+, menunjukkan adanya gradien risiko yang kuat. Perlu dicatat bahwa nilai ini merepresentasikan proporsi kematian dalam setiap kelompok usia, bukan distribusi total populasi. Temuan ini juga membantu menjelaskan hasil sebelumnya yang tampak kontradiktif, di mana <i>pasien tanpa komorbiditas (0) menunjukkan tingkat kematian lebih tinggi, dibanding pasien dengan komorbiditas (1).</i> Tingginya kematian pada kelompok "Tanpa Komorbiditas" kemungkinan besar didominasi oleh lansia yang secara fisiologis sudah rentan meskipun tidak memiliki riwayat penyakit kronis</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 4. Correlation Analysis
    st.subheader("4. Correlation Analysis")
    plot_heatmap(df, medical_cols)
    with st.expander("Deskripsi Grafik (Heatmap Korelasi Penyakit dan Kematian)"):
        st.markdown(
            """
            <div style="font-size:22px; line-height:1.6;">
                <ul>
                    <li><b>Jenis Plot:</b> Correlation Heatmap). Digunakan untuk memvisualisasikan hubungan (korelasi) antara berbagai penyakit bawaan, kondisi klinis, usia pasien, dan status kematian pasien COVID-19</li>
                    <li><b>Variabel yang Digunakan: Sumbu X dan Sumbu Y simetris: </b></li>
                        <ul style="margin-left:25px;">
                            <li>INTUBED (pasien terintubasi), PNEUMONIA, PREGNANT, DIABETES, COPD, ASTHMA, INMSUPR (imunosupresi), HIPERTENSION, OTHER_DISEASE, CARDIOVASCULAR, OBESITY, RENAL_CHRONIC, TOBACCO, ICU, AGE, DIED (status kematian)</li>
                            <li>Semua variabel bersifat numerik biner/kontinu, sehingga memungkinkan perhitungan koefisien korelasi</li>
                        </ul>
                    <li><b>Aesthetics dan Mapping Data</b><br></li>
                        <ul style="margin-left:25px;">
                            <li><b>Warna sebagai Aesthetic (Palet RdBu_r)</b>: Merah (korelasi positif), Biru (korelasi negatif)</li>
                            <li>RdBu_r merupakan palet diverging yang secara eksplisit memisahkan korelasi positif dan negatif</li>
                            <li><b>Skema Warna (Diverging): Karena korelasi memiliki dua arah (positif dan negatif). Titik tengah warna berada di 0, sehingga perbedaan arah korelasi terlihat jelas</li>
                            <li><b>Label Angka (Annot)</b>: Setiap sel menampilkan nilai koefisien korelasi (format dua desimal)</li>
                        </ul>
                    <li><b>Informasi Tambahan:</b>
                        <ul style="margin-left:25px;">
                            <li>Nilai koefisien korelasi berkisar antara -1 hingga +1</li>
                            <li>Korelasi Positif (+): Ketika satu variabel meningkat, variabel lainnya juga cenderung meningkat</li>
                            <li>Korelasi Negatif (-): Ketika satu variabel meningkat, variabel lainnya cenderung menurun</li>
                            <li>Korelasi Nol (0): Tidak ada hubungan linear antara dua variabel</li>
                        </ul>
                    </li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    with st.expander("Analisis & Interpretasi (Heatmap Korelasi Penyakit dan Kematian)"):
        st.markdown(
            """
            <div style="font-size:25px; line-height:1.6;">
                <ul style="margin-left:25px;">
                    <li>Berdasarkan baris terakhir pada heatmap, kita dapat mengidentifikasi faktor-faktor yang paling memengaruhi risiko kematian pasien:
                        <ul style="margin-left:25px;">
                            <li>Usia (AGE) adalah Faktor Utama: Variabel AGE memiliki korelasi positif tertinggi terhadap DIED sebesar 0.33. Ini menegaskan bahwa semakin tua usia pasien, semakin tinggi risiko kematiannya</li>
                            <li>Dampak Pneumonia: PNEUMONIA menunjukkan korelasi negatif sebesar -0.26 terhadap DIED. Karena pengkodean data medis (1=Ya, 2=Tidak), nilai negatif ini justru mengonfirmasi bahwa adanya pneumonia berkorelasi kuat dengan risiko kematian</li>
                        </ul>
                    </li>
                    <li>Heatmap juga mengungkap adanya hubungan antar variabel yang perlu diperhatikan agar tidak terjadi pemborosan data (redundancy) dalam model Machine Learning:
                        <ul>
                            <li>Terdapat korelasi 1.00 antara ICU dan INTUBED. Ini artinya hampir semua pasien yang dipasang alat bantu napas (intubasi) berada di unit perawatan intensif (ICU)</li>
                            <li>Dalam pemodelan, variabel ICU dan INTUBED dapat dianggap redundan karena korelasi sempurna antara keduanya</li>
                            <li>Variabel ICU dan INTUBED memiliki korelasi sempurna, sehingga dalam pemodelan, salah satunya dapat dihapus untuk menghindari redundansi</li>
                            <li>HIPERTENSION memiliki korelasi 0.27 dengan DIABETES. Pasien yang memiliki tekanan darah tinggi sering kali juga menderita diabetes dalam dataset ini</li>
                        </ul>
                    </li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 5. ICU vs Intubation
    st.subheader("5. ICU vs Intubation")
    plot_icu_intubed(df)
    with st.expander("Deskripsi Grafik (Hubungan ICU vs Kematian)"):
        st.markdown(
            """
            <div style="font-size:22px; line-height:1.6;">
                <ul>
                    <li>
                        <b>Jenis Plot:</b> Bar Chart (Vertical Bar Chart). 
                        Digunakan untuk membandingkan distribusi status kematian pasien COVID-19 
                        berdasarkan status perawatan ICU
                    </li>                    
                    <li> <b>Variabel yang Digunakan:</b></li>
                    <ul style="margin-left:25px;">
                        <li><b>Sumbu X:</b> Status ICU</li>
                        <li><b>1:</b> Pasien tercatat menjalani perawatan di ICU</li>
                        <li><b>2:</b> Pasien tidak tercatat menjalani perawatan di ICU</li>
                        <li><b>Sumbu Y:</b> Distribusi pasien</li>
                    </ul>
                    <li><b>Aesthetics dan Mapping Data</b></li>
                    <ul style="margin-left:25px;">
                        <li><b>Sumbu X (Position):</b> Status ICU pasien (data kategorikal / discrete)</li>
                        <li><b>Sumbu Y (Position):</b> Distribusi pasien (data diskrit)</li>
                        <li><b>Tinggi Batang:</b> Representasi distribusi status kematian pada masing-masing kategori ICU</li>
                        <li><b>Warna (Hue):</b> Status kematian pasien (DIED)</li>
                    </ul>
                    <li>
                    <b>Warna sebagai Aesthetic:</b>
                    </li>
                    <ul style="margin-left:25px;">
                        <li>
                            Palet warna <b>viridis</b> digunakan untuk membedakan status kematian pasien
                        </li>
                        <li>
                            Skema warna bersifat <b>discrete</b>, karena merepresentasikan kategori outcome
                            (meninggal dan tidak meninggal)
                        </li>
                        <li>
                            Kontras warna membantu memperjelas perbedaan pola outcome pasien 
                            berdasarkan status perawatan ICU
                        </li>
                    </ul>
                    <li>
                    <b>Informasi Tambahan:</b>
                    </li>
                    <ul style="margin-left:25px;">
                        <li>
                            Grafik ini membantu mengidentifikasi hubungan antara perawatan ICU 
                            dan status kematian pasien COVID-19
                        </li>
                        <li>
                            Visualisasi ini menekankan perbedaan pola outcome pasien 
                            yang menjalani dan tidak menjalani perawatan di ICU
                        </li>
                    </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    with st.expander("Deskripsi Grafik (Hubungan INTUBED vs Kematian)"):
        st.markdown(
            """
            <div style="font-size:22px; line-height:1.6;">
                <ul>
                    <li>
                        <b>Jenis Plot:</b> Bar Chart (Vertical Bar Chart). 
                        Digunakan untuk membandingkan distribusi status kematian pasien COVID-19 
                        berdasarkan status intubasi.
                    </li>
                    <li><b>Variabel yang Digunakan:</b>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X:</b> Status Intubasi (INTUBED)</li>
                            <li><b>1:</b> Pasien tercatat menjalani tindakan intubasi</li>
                            <li><b>2:</b> Pasien tidak tercatat menjalani tindakan intubasi</li>
                            <li><b>Sumbu Y:</b> Distribusi pasien</li>
                        </ul>
                    </li>
                    <li>
                        <b>Aesthetics dan Mapping Data</b>
                    </li>
                    <li>
                        <ul style="margin-left:25px;">
                            <li><b>Sumbu X (Position):</b> Status intubasi pasien (data kategorikal / discrete)</li>
                            <li><b>Sumbu Y (Position):</b> Distribusi pasien (data diskrit)</li>
                            <li><b>Tinggi Batang:</b> Representasi distribusi status kematian pada masing-masing kategori intubasi</li>
                            <li><b>Warna (Hue):</b> Status kematian pasien (DIED)</li>
                        </ul>
                    <li>
                        <b>Warna sebagai Aesthetic:</b>
                        <ul style="margin-left:25px;">
                            <li>Palet warna <b>magma</b> digunakan untuk membedakan status kematian pasien</li>
                            <li>Skema warna bersifat <b>discrete</b>, karena merepresentasikan kategori outcome pasien</li>
                            <li>
                                Perbedaan warna membantu memperjelas pola hubungan antara tindakan intubasi 
                                dan outcome klinis pasien
                            </li>
                        </ul>
                    </li>
                    <li>
                        <b>Informasi Tambahan:</b>
                        <ul style="margin-left:25px;">
                            <li>
                                Grafik ini memberikan gambaran hubungan antara tindakan intubasi 
                                dan status kematian pasien COVID-19
                            </li>
                            <li>
                                Visualisasi ini membantu mengidentifikasi perbedaan pola outcome 
                                pada pasien yang diintubasi dan tidak diintubasi
                            </li>
                        </ul>
                    </li>
                </ul>                    
            </div>
            """,
            unsafe_allow_html=True
        )

    with st.expander("Analisis & Interpretasi (Hubungan Perawatan Intensif (ICU & Intubasi) terhadap Status Kematian Pasien COVID-19)"):
        st.markdown(
            """
            <div style="font-size:25px; line-height:1.6;">
                <p>Meskipun Heatmap menunjukkan korelasi matematis yang sempurna (1.00) antara ICU dan INTUBED, observasi mendalam pada Count Plot mengungkap perbedaan substansial yang sangat krusial bagi akurasi model. <br> 
                Pasien yang meninggal dan tercatat menjalani intubasi (INTUBED = 1) memiliki jumlah yang jauh lebih tinggi dibandingkan pasien meninggal yang tercatat masuk ICU. 
                Perbedaannya bahkan mendekati dua kali lipat. Salah satu hipotesis yang paling masuk akal adalah <b>bahwa banyak pasien mengalami perburukan kondisi hingga membutuhkan 
                alat bantu napas, tetapi tidak sempat atau tidak memperoleh perawatan di ICU. Akibatnya, variabel INTUBED mampu menangkap lebih banyak variasi kondisi kritis pasien dibandingkan
                variabel ICU</b>. Oleh karena itu, fitur INTUBED dinilai memiliki informasi yang lebih kaya dan berpotensi lebih relevan untuk dipelajari oleh model Machine Learning.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

# MACHINE LEARNING MODELING
elif section == "Machine Learning Modeling":

    st.markdown(
        """
        <div style="
            max-width: 900px;
            margin: auto;
        ">

        <div style="text-align:center; line-height:1.3; margin-bottom:30px;">
            <div style="font-size:40px; font-weight:600;">MACHINE LEARNING MODELING</div>
        </div>

    """,
    unsafe_allow_html=True
    )

    # st.markdown("""
    # Pada bagian ini dilakukan pelatihan model Machine Learning
    # untuk memprediksi risiko kematian pasien COVID-19.
    # """)

    #  Prepare Data 
    df_model = prepare_model_data(df)

    X = df_model.drop("DIED", axis=1)
    y = df_model["DIED"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    #  Model Configuration 
    st.subheader("Model Configuration")

    col1, col2 = st.columns(2)

    with col1:
        model_choice = st.selectbox(
            "Choose Model",
            ["Gradient Boosting", "Logistic Regression"]
        )

    with col2:
        use_smote = st.checkbox(
            "Use SMOTE (Handle Class Imbalance)",
            value=True
        )

    #  Train Button 
    if st.button("Train & Evaluate Model"):

        if use_smote:
            model_type = "gb" if model_choice == "Gradient Boosting" else "lr"
            model = train_with_smote(X_train, y_train, model_type=model_type)
            st.session_state["model_info"] = "SMOTE"
        else:
            if model_choice == "Gradient Boosting":
                model = GradientBoostingClassifier(
                    n_estimators=100,
                    random_state=42
                )
            else:
                model = LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )

            model.fit(X_train, y_train)
            st.session_state["model_info"] = "NO SMOTE"

        st.session_state["model"] = model
        st.success("Model trained successfully!")

    #  Evaluation 
    if "model" in st.session_state:
        st.subheader(
            f"Model Evaluation Results ({st.session_state['model_info']})"
        )
        evaluate_model(st.session_state["model"], X_test, y_test)

        # Model-specific Insight
        #1. gradient Boosting no SMOTE
        if (
            model_choice == "Gradient Boosting"
            and not use_smote
        ):
            st.markdown("---")
            st.subheader("Insight Model (Gradient Boosting tanpa SMOTE)")

            st.markdown(
                """
                <div style="font-size:20px; line-height:1.7;">
                    <ul>
                        <li>
                            <b>Akurasi vs Keamanan Medis (Confusion Matrix):</b>
                            <ul style="margin-left:25px;">
                                <li>Recall (Died) sebesar 0.86: Ini adalah angka yang sangat krusial di dunia medis. Artinya, model berhasil mendeteksi 86% dari total 
                                pasien yang sebenarnya meninggal. Model ini "berhati-hati" karena lebih baik salah menduga pasien akan meninggal 
                                (agar diberi perawatan intensif) daripada salah menduga pasien akan selamat padahal kondisinya kritis.</li>
                                <li>Ini sangat penting dalam konteks medis, di mana mengidentifikasi pasien berisiko tinggi adalah prioritas utama.</li>
                                <li>Precision (Died) sebesar 0.74: Dari semua pasien yang diprediksi meninggal oleh model, 74% di antaranya memang meninggal.</li>
                            </ul>
                        </li>
                        <li>
                            <b>Kemampuan Prediksi yang Solid (ROC/AUC: 0.78)</b>
                            <ul style="margin-left:25px;">
                                <li> Skor AUC sebesar <b>0.78</b> menunjukkan bahwa model memiliki performa  <i>fair to good</i> dalam membedakan pasien berisiko meninggal dan pasien yang selamat.</li>
                                <li>Kurva ROC berada jauh di atas garis diagonal (random guess), menandakan bahwa model bekerja jauh lebih baik dibandingkan tebakan acak.</li>
                            </ul>
                        </li>    
                        <li>
                            <b>Faktor Risiko Utama (Feature Importance)</b>
                            <ul style="margin-left:25px;">
                                <li>
                                    INTUBED (Intubasi) adalah prediktor paling dominan. Ini menandakan bahwa 
                                    tindakan intubasi merepresentasikan kondisi pasien yang sudah sangat kritis.
                                </li>
                                <li>
                                    AGE (Usia) menempati posisi kedua. Ini memvalidasi data bahwa lansia memiliki kerentanan yang jauh lebih tinggi terhadap kematian akibat Covid-19.
                                </li>
                                <li>
                                    PNEUMONIA adalah faktor medis ketiga yang paling berpengaruh. Jika pasien sudah terjangkit pneumonia, peluang kematiannya meningkat secara signifikan.
                                </li>
                            </ul>
                        </li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True
            )
        #2. gradient Boosting SMOTE
        if (
            model_choice == "Gradient Boosting"
            and use_smote
        ):
            st.markdown("---")
            st.subheader("Insight Model (Gradient Boosting menggunakan SMOTE)")

            st.markdown(
                """
                <div style="font-size:20px; line-height:1.7;">
                    <ul>
                        <li>
                            Dari hasil SMOTE, terlihat model yang dihasilkan lebih stabil dalam mengenali pola orang yang selamat
                            (Recall pasien selamat menjadi 0.72) Ini menunjukkan kemampuan analisis data yang lebih canggih. Namun,
                            ini menyebabkan recall pasien meninggal turun menjadi 0.68, yang mana sangat berbahaya dalam dunia medis karena banyak
                            pasien mungkin tidak mendapatkan pengawasan ketat karena model menganggap mereka "Akan Selamat".
                        </li>
                        <li>
                            <b>Akurasi vs Keamanan Medis (Confusion Matrix):</b>
                            <ul style="margin-left:25px;">
                                <li>Recall (Died) sebesar 0.68. Model berhasil mendeteksi sekitar 68% pasien yang benar-benar meninggal.
                                Dibandingkan dengan model tanpa SMOTE, nilai ini lebih rendah, menandakan bahwa model menjadi kurang agresif dalam
                                mengklasifikasikan pasien sebagai berisiko tinggi.</li>
                                <li>Penurunan recall pada pasien meninggal ini menunjukkan adanya trade-off akibat penerapan SMOTE,
                                di mana model tidak lagi terlalu bias pada kelas minoritas, tetapi menjadi lebih seimbang dalam mengenali
                                kedua kelas.</li>
                                <li>Precision (Died) sebesar 0.81. Dari seluruh pasien yang diprediksi meninggal oleh model,
                                81% di antaranya memang benar-benar meninggal. Prediksi “meninggal” yang diberikan model relatif lebih dapat dipercaya
                                dan tidak terlalu banyak false alarm.</li>
                            </ul>
                        </li>  
                        <li>
                            <b>Faktor Risiko Utama (Feature Importance)</b>
                            <ul style="margin-left:25px;">
                                <li>
                                    INTUBED (Intubasi) adalah prediktor paling dominan. Ini menandakan bahwa 
                                    tindakan intubasi merepresentasikan kondisi pasien yang sudah sangat kritis.
                                </li>
                                <li>
                                    AGE (Usia) menempati posisi kedua. Ini memvalidasi data bahwa lansia memiliki kerentanan yang jauh lebih tinggi terhadap kematian akibat Covid-19.
                                </li>
                                <li>
                                    PNEUMONIA adalah faktor medis ketiga yang paling berpengaruh. Jika pasien sudah terjangkit pneumonia, peluang kematiannya meningkat secara signifikan.
                                </li>
                            </ul>
                        </li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True
            )
        #3. Logistic Regression no SMOTE
        if (
            model_choice == "Logistic Regression"
            and not use_smote
        ):
            st.markdown("---")
            st.subheader("Insight Model (Logistic Regression tanpa SMOTE)")

            st.markdown(
            """
            <div style="font-size:20px; line-height:1.7;">
                <ul>
                    <li>
                        <b>Akurasi vs Keamanan Medis (Confusion Matrix)</b>
                        <ul style="margin-left:25px;">
                            <li>
                                <b>Recall (Died) ≈ 0.84</b>, menunjukkan bahwa model berhasil mengidentifikasi 
                                sekitar 84% pasien yang benar-benar meninggal.
                            </li>
                            <li>
                                Dalam konteks medis, performa ini tergolong baik karena model relatif sensitif 
                                terhadap pasien berisiko tinggi, sehingga dapat membantu mencegah keterlambatan 
                                penanganan klinis.
                            </li>
                            <li>
                                <b>Precision (Died) ≈ 0.75</b>. Sebagian besar prediksi kematian 
                                yang dihasilkan model sesuai dengan kondisi aktual pasien.
                            </li>
                        </ul>
                    </li>
                    <li>
                        <b>Kemampuan Prediksi yang Cukup Baik (ROC/AUC ≈ 0.76)</b>
                        <ul style="margin-left:25px;">
                            <li>
                                Nilai AUC sebesar <b>0.76</b> = bahwa Logistic Regression memiliki kemampuan 
                                <i>fair</i> dalam membedakan pasien berisiko meninggal dan pasien yang selamat.
                            </li>
                            <li>
                                Kurva ROC berada secara konsisten di atas garis diagonal (random guess), 
                                menandakan bahwa model mampu menangkap pola risiko kematian yang bermakna.
                            </li>
                        </ul>
                    </li>
                    <li>
                        <b>Interpretasi Faktor Risiko (Koefisien Logistic Regression)</b>
                        <ul style="margin-left:25px;">
                            <li>
                                <b>INTUBED</b> memiliki koefisien positif paling besar, menandakan bahwa tindakan 
                                intubasi sangat kuat terkait dengan peningkatan probabilitas kematian pasien.
                            </li>
                            <li>
                                <b>PNEUMONIA</b> menunjukkan pengaruh positif yang signifikan, mengindikasikan 
                                bahwa komplikasi pernapasan berat meningkatkan risiko kematian.
                            </li>
                            <li>
                                <b>PATIENT_TYPE</b> memiliki koefisien negatif, yang memberikan informasi kalau pasien rawat jalan 
                                cenderung memiliki risiko kematian lebih rendah dibandingkan pasien rawat inap.
                            </li>
                        </ul>
                    </li>
                    <li>
                        <b>Kesimpulan</b>
                        <ul style="margin-left:25px;">
                            <li>
                                Logistic Regression tanpa SMOTE menghasilkan model yang cukup stabil dan, dengan keseimbangan yang baik antara performa prediksi 
                                dan transparansi faktor risiko.
                            </li>
                        </ul>
                    </li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
        #4. Logistic Regression SMOTE   
        if (
            model_choice == "Logistic Regression"
            and use_smote
        ):
            st.markdown("---")
            st.subheader("Insight Model (Logistic Regression menggunakan SMOTE)")

            st.markdown(
            """
            <div style="font-size:20px; line-height:1.7;">
                <ul>
                    <li>
                        <b>Dampak SMOTE terhadap Keseimbangan Kelas</b>
                        <ul style="margin-left:25px;">
                            <li>
                                Penerapan SMOTE meningkatkan keseimbangan distribusi kelas pada data latih,
                                sehingga model menjadi lebih terpapar pada karakteristik pasien meninggal. Hal ini tercermin dari perubahan pola prediksi, meskipun secara keseluruhan
                                akurasi model menurun menjadi sekitar <b>0.68</b>.
                            </li>
                        </ul>
                    </li>
                    <li>
                        <b>Performa Klasifikasi dan Trade-off</b>
                        <ul style="margin-left:25px;">
                            <li>
                                <b>Recall (Died) ≈ 0.67</b>, menunjukkan bahwa sekitar 67% pasien yang benar-benar
                                meninggal berhasil teridentifikasi oleh model.
                            </li>
                            <li>
                                <b>Precision (Died) ≈ 0.80</b>, yang berarti prediksi kematian yang dihasilkan
                                model relatif lebih akurat dibandingkan model tanpa SMOTE.
                            </li>
                            <li>
                                Kondisi ini menunjukkan adanya <i>trade-off</i>, di mana model menjadi lebih
                                selektif dalam memprediksi kematian, namun melewatkan sebagian pasien berisiko tinggi.
                            </li>
                        </ul>
                    </li>
                    <li>
                        <b>Kemampuan Diskriminasi Model</b>
                        <ul style="margin-left:25px;">
                            <li>
                                Nilai <b>AUC ≈ 0.76</b> menunjukkan bahwa secara umum kemampuan model dalam
                                membedakan pasien meninggal dan selamat tetap berada pada tingkat yang sama
                                dengan model tanpa SMOTE.
                            </li>
                            <li>
                                Ini mengindikasikan bahwa SMOTE lebih memengaruhi distribusi prediksi kelas
                                daripada kemampuan diskriminatif model secara keseluruhan.
                            </li>
                        </ul>
                    </li>
                    <li>
                        <b>Interpretasi Faktor Risiko</b>
                        <ul style="margin-left:25px;">
                            <li>
                                Variabel klinis seperti <b>PNEUMONIA</b>, <b>RENAL_CHRONIC</b>, dan <b>DIABETES</b>
                                memiliki koefisien positif yang besar, menunjukkan kontribusi signifikan terhadap
                                peningkatan risiko kematian pasien.
                            </li>
                            <li>
                                <b>COMORBIDITY_COUNT</b> memiliki koefisien negatif yang cukup kuat, yang dapat
                                mengindikasikan adanya interaksi kompleks antar penyakit penyerta setelah
                                proses oversampling.
                            </li>
                        </ul>
                    </li>
                    <li>
                        <b>Kesimpulan</b>
                        <ul style="margin-left:25px;">
                            <li>
                                Logistic Regression dengan SMOTE menghasilkan model yang lebih konservatif
                                dalam memprediksi kematian, dengan precision yang lebih tinggi tapi recall
                                yang lebih rendah dibandingkan model tanpa SMOTE.
                            </li>
                            <li>
                                Model ini lebih cocok digunakan ketika tujuan utama adalah mengurangi
                                <i>false positive</i>, tapi tidak optimal kalau yang dijaikan prioritas utama adalah
                                mendeteksi sebanyak mungkin pasien berisiko tinggi.
                            </li>
                        </ul>
                    </li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

elif section == "Final Conclusion":
    st.markdown("---")
    st.header("FINAL CONCLUSION")

    st.markdown(
        """
        <div style="font-size:18px; line-height:1.8;">
        
        <h3>Model Terbaik</h3>
        <p>
        Berdasarkan seluruh eksperimen yang dilakukan, <b>Gradient Boosting</b> menunjukkan performa paling konsisten
        dan stabil dibandingkan Logistic Regression, baik dengan maupun tanpa SMOTE.
        Oleh karena itu, model ini dipilih sebagai <b>model utama</b>,
        sementara Logistic Regression digunakan sebagai <i>baseline interpretatif</i>.
        </p>

        <h3>Temuan Utama Model (Gradient Boosting – No SMOTE)</h3>

        <ul>
            <li>
                <b>Performa Model</b>
                <ul>
                    <li>Akurasi: <b>±73%</b></li>
                    <li>Recall (Died): <b>0.86</b></li>
                    <li>ROC–AUC: <b>±0.78</b></li>
                </ul>
            </li>
            <li>
                <b>Karakteristik Prediksi</b>
                <ul>
                    <li>
                        Model bersifat sangat <b>waspada</b> (high sensitivity).
                        Ia berhasil mendeteksi <b>86% pasien yang benar-benar meninggal</b>,
                        namun memiliki kecenderungan <i>false positive</i> yang relatif tinggi.
                    </li>
                    <li>
                        Dalam konteks medis, pendekatan ini dinilai lebih aman karena memprioritaskan
                        identifikasi pasien berisiko tinggi, yang membuat risiko terlewatnya pasien dalam kondisi
                        kritis dapat diminimalisir.
                    </li>
                </ul>
            </li>
            <li>
                <b>Faktor Risiko Dominan</b>
                <ul>
                    <li>
                        <b>INTUBED</b> — Faktor paling dominan (importance ≈ <b>0.45</b>),
                        merepresentasikan kondisi gagal napas akut.
                    </li>
                    <li>
                        <b>AGE</b> — Usia lanjut tetap menjadi faktor biologis utama
                        yang meningkatkan risiko kematian.
                    </li>
                    <li>
                        <b>PNEUMONIA</b> — Infeksi paru-paru menjadi indikator klinis
                        yang secara signifikan memperbesar risiko.
                    </li>
                </ul>
            </li>
        </ul>
        <h3>Implikasi Praktis</h3>
        <p>
        Hasil ini membuktikan bahwa <b>intubasi bukan sekadar tindakan medis</b>,
        melainkan <b>prediktor kematian paling krusial</b> dalam dataset ini.
        Model Gradient Boosting dapat dimanfaatkan sebagai
        <b>sistem peringatan dini</b> untuk membantu rumah sakit
        memprioritaskan alokasi ICU dan alat bantu napas,
        khususnya pada pasien dengan kombinasi
        <b>usia lanjut (AGE)</b> dan <b>pneumonia (PNEUMONIA)</b>.
        </p>
        <h3>Catatan Tambahan (Logistic Regression)</h3>
        <p>
        Logistic Regression menunjukkan perubahan <i>feature importance</i>
        ketika SMOTE diterapkan, menandakan bahwa model linear
        lebih sensitif terhadap distribusi data.
        Sebaliknya, Gradient Boosting mempertahankan pola fitur yang konsisten,
        sehingga lebih stabil terhadap ketidakseimbangan kelas.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )
