import streamlit as st
import joblib
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import hstack

# ==============================================================================
# 1. KONFIGURASI HALAMAN & LAYOUT
# ==============================================================================
st.set_page_config(
    page_title="Hate Speech Analytics",
    layout="wide", # Menggunakan wide layout untuk dashboard analitik
    initial_sidebar_state="expanded"
)

# Custom CSS Gaya Desain Dashboard Modern
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stTextArea textarea { font-size: 15px !important; border-radius: 8px !important; }
    .metric-card { background-color: #ffffff; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); text-align: center; }
    .metric-value { font-size: 24px; font-weight: bold; color: #2F58CD; }
    .metric-label { font-size: 14px; color: #666; }
    </style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. PEMUATAN MODEL DENGAN SISTEM CACHING
# ==============================================================================
@st.cache_resource
def load_model_artifacts():
    return joblib.load('best_hate_speech_model.pkl')

try:
    artifacts = load_model_artifacts()
    kamus_dict = artifacts['kamus_dict']
    stop_words = artifacts['stop_words']
    stemmer = artifacts['stemmer']
    vec_word = artifacts['vec_word']
    vec_char = artifacts['vec_char']
    models = artifacts['models']
    LABELS = artifacts['labels']
    is_model_ready = True
except Exception as e:
    is_model_ready = False
    st.error(f"Gagal memuat file model. Error: {e}")

# Fungsi Pembersih Teks
def remove_noise(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_text(text):
    if not text: return ''
    text = remove_noise(text)
    text = ' '.join(kamus_dict.get(word, word) for word in text.split())
    text = ' '.join(word for word in text.split() if word not in stop_words)
    text = stemmer.stem(text)
    return text

# Fungsi untuk menghitung Probabilitas dari LinearSVC (Platt Scaling)
def calculate_probability(decision_value):
    return 1 / (1 + np.exp(-decision_value))

# ==============================================================================
# 3. SIDEBAR: DETAIL & DOKUMENTASI MODEL (Model Info)
# ==============================================================================
with st.sidebar:
    st.title("Detail")
    
    # Navigation Tabs di Sidebar
    page = st.radio("Menu ", ["Deteksi dan Analitik", "Informasi dan Parameter Model"])
    
    st.write("---")
    st.markdown("### Label Hate Speech")
    for lbl in LABELS:
        st.markdown(f"- {lbl.replace('HS_', '')}")

# ==============================================================================
# HALAMAN 1: DETEKSI & ANALITIK
# ==============================================================================
if page == "Deteksi dan Analitik" and is_model_ready:
    st.title("Multi-Label Hate Speech Detector dan Analytics")
    st.markdown("Masukkan teks di bawah ini untuk menguji model dan melihat visualisasi statistik.")
    st.write("---")

    # Layout Utama: 2 Kolom (Input & Hasil)
    col_input, col_results = st.columns([1, 1], gap="large")

    with col_input:
        st.markdown("### Input Data")
        user_input = st.text_area(
            label="Masukkan kalimat di sini:",
            placeholder="Contoh: dasar babi lo semua, gak punya otak",
            height=150
        )
        submit_btn = st.button("Analisis", type="primary")

    with col_results:
        st.markdown("### Hasil Klasifikasi")
        if submit_btn and user_input.strip() != "":
            with st.spinner("Menghitung probabilitas label..."):
                # Preprocessing & Ekstraksi
                clean_text = preprocess_text(user_input)
                feat_word = vec_word.transform([clean_text])
                feat_char = vec_char.transform([clean_text])
                feat_combined = hstack([feat_word, feat_char])

                # Hitung prediksi dan confidence score per label
                label_names = []
                confidence_scores = []
                status_prediction = []

                for label in LABELS:
                    dec_value = models[label].decision_function(feat_combined)[0]
                    prob = calculate_probability(dec_value)
                    pred = models[label].predict(feat_combined)[0]

                    friendly_name = label.replace("HS_", "")
                    label_names.append(friendly_name)
                    confidence_scores.append(prob * 100)
                    status_prediction.append("Hate Speech" if pred == 1 else "Bukan Hate Speech")

                # Buat DataFrame hasil analisis untuk visualisasi
                df_res = pd.DataFrame({
                    'Kategori': label_names,
                    'Confidence (%)': confidence_scores,
                    'Status': status_prediction
                }).sort_values(by='Confidence (%)', ascending=False)

                # Cek apakah ada hate speech yang terdeteksi
                is_hate_speech = "Hate Speech" in status_prediction

                # Tampilkan Status Utama Banner (Sesuai Permintaan)
                if is_hate_speech:
                    st.error("Hate Speech")
                else:
                    st.success("Bukan Hate Speech")

                # Buat Visualisasi Chart Batang Tingkat Confidence Score menggunakan Seaborn
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.set_theme(style="whitegrid")
                
                palette_colors = ['#E74C3C' if s == "Hate Speech" else '#BDC3C7' for s in df_res['Status']]
                
                sns.barplot(x='Confidence (%)', y='Kategori', data=df_res, palette=palette_colors, ax=ax)
                ax.set_xlim(0, 100)
                ax.set_title("Confidence Score per Label", fontsize=10, fontweight='bold')
                ax.set_xlabel("Confidence Score (%)", fontsize=9)
                ax.set_ylabel("Kategori", fontsize=9)
                ax.tick_params(labelsize=8)
                
                for p in ax.patches:
                    width = p.get_width()
                    ax.text(width + 1, p.get_y() + p.get_height()/2, f'{width:.1f}%', 
                            ha="left", va="center", fontsize=8, fontweight='bold')

                st.pyplot(fig)

                # Expander Detail Teknis
                with st.expander("Lihat Detail Hasil Preprocessing"):
                    st.caption("Hasil Tokenisasi dan Stemming Sastrawi:")
                    st.code(clean_text if clean_text else "[Semua kata terhapus oleh Stopwords]")
        else:
            st.info("Silakan masukkan teks dan klik tombol 'Analisis' untuk menampilkan dashboard statistik.")

    # ==============================================================================
    # 4. DASHBOARD ANALITIK GLOBAL
    # ==============================================================================
    st.write("---")
    st.markdown("### Dashboard Analitik Model")
    st.markdown("Berikut merupakan visualisasi dan ringkasan data statistik hasil pengujian validasi model pada data uji (Test Set).")

    # Baris 1: Kartu Metrik Utama
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown("<div class='metric-card'><div class='metric-value'>0.0960</div><div class='metric-label'>Hamming Loss (SMOTE)</div></div>", unsafe_allow_html=True)
    with m2:
        st.markdown("<div class='metric-card'><div class='metric-value'>61.73%</div><div class='metric-label'>Exact Match Accuracy</div></div>", unsafe_allow_html=True)
    with m3:
        st.markdown("<div class='metric-card'><div class='metric-value'>0.6577</div><div class='metric-label'>F1-Macro (SMOTE Terbaik)</div></div>", unsafe_allow_html=True)
    with m4:
        st.markdown("<div class='metric-card'><div class='metric-value'>13,169</div><div class='metric-label'>Total Korpus Dataset</div></div>", unsafe_allow_html=True)

    st.write("")
    
    # Baris 2: Grafik Komparasi Eksperimen
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        df_cmp = pd.DataFrame({
            'Eksperimen': ['A: Word Bigram', 'B: Char N-Gram', 'C: Word+Char Combine', 'D: Combine + SMOTE'],
            'F1 Macro (Metrik Utama)': [0.6519, 0.6337, 0.6521, 0.6577],
            'Exact Match Acc': [0.6143, 0.5558, 0.5945, 0.6173]
        })
        
        fig2, ax2 = plt.subplots(figsize=(6, 3.5))
        x_indices = np.arange(len(df_cmp))
        ax2.bar(x_indices - 0.2, df_cmp['F1 Macro (Metrik Utama)'], width=0.35, label='F1 Macro', color='#4A90E2')
        ax2.bar(x_indices + 0.2, df_cmp['Exact Match Acc'], width=0.35, label='Exact Match Acc', color='#50E3C2')
        ax2.set_xticks(x_indices)
        ax2.set_xticklabels(df_cmp['Eksperimen'], rotation=15, ha='right', fontsize=8)
        ax2.set_title("Perbandingan Skor Antar Eksperimen Fitur", fontsize=10, fontweight='bold')
        ax2.set_ylim(0, 0.8)
        ax2.legend(fontsize=8)
        st.pyplot(fig2)

    with col_chart2:
        df_dist = pd.DataFrame({
            'Label': ['HS', 'HS_Other', 'HS_Individual', 'HS_Group', 'HS_Religion', 'HS_Race', 'HS_Physical', 'HS_Gender'],
            'Jumlah': [5561, 3740, 3575, 1986, 793, 566, 323, 306]
        }).sort_values(by='Jumlah', ascending=True)
        
        fig3, ax3 = plt.subplots(figsize=(6, 3.5))
        ax3.barh(df_dist['Label'], df_dist['Jumlah'], color='#34495E')
        ax3.set_title("Distribusi Imbalance Data per Kelas Target (Dataset)", fontsize=10, fontweight='bold')
        ax3.set_xlabel("Jumlah Sampel Tweet", fontsize=8)
        ax3.tick_params(labelsize=8)
        st.pyplot(fig3)

# ==============================================================================
# HALAMAN 2: INFORMASI & PARAMETER MODEL (Model Info)
# ==============================================================================
elif page == "Informasi dan Parameter Model":
    st.title("Model Documentation dan Hyperparameters Info")
    st.markdown("Halaman dokumentasi teknis ini memuat parameter arsitektur algoritma hasil optimasi GridSearchCV.")
    st.write("---")
    
    st.markdown("### Konfigurasi Global Ekstraksi Fitur")
    st.json({
        "WORD_NGRAM_RANGE": [1, 2],
        "WORD_MAX_FEATURES": 50000,
        "CHAR_NGRAM_RANGE": [2, 4],
        "CHAR_MAX_FEATURES": 50000,
        "CROSS_VALIDATION_FOLDS": 5,
        "RANDOM_STATE": 42
    })
    
    st.markdown("### Best Hyperparameters Pemodelan per Kelas")
    st.markdown("Karena ketidakseimbangan kelas (Severe Class Imbalance), mayoritas kelas menggunakan penyeimbang bobot otomatis (class_weight: 'balanced').")
    
    param_data = {
        "Sub-Label": ["HS (General)", "HS_Individual", "HS_Group", "HS_Religion", "HS_Race", "HS_Physical", "HS_Gender", "HS_Other"],
        "Parameter Regulasi (C)": [0.1, 0.1, 0.1, 0.1, 1.0, 0.1, 0.1, 0.1],
        "Class Weight": ["balanced", "balanced", "balanced", "balanced", "None (SMOTE)", "balanced", "balanced", "balanced"],
        "Max Iterations": [2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000]
    }
    st.table(pd.DataFrame(param_data))