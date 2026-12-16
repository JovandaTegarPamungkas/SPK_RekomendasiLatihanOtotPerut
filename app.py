import streamlit as st
import pandas as pd
import math
import pickle

st.set_page_config(page_title="SPK Latihan Otot Perut Pemula", layout="wide")

st.title("Rekomendasi Variasi Latihan Otot Perut Pemula Tanpa Alat")
st.write("Metode: **Content-Based Filtering (Cosine Similarity)**")

# Load model (.pkl) dari Google Colab
with open('model_cbf_perut.pkl', 'rb') as file:
    tabel_alternatif = pickle.load(file)

# Input Preferensi User (Skala 1-5)
st.sidebar.header("Input Preferensi User (Skala 1–5)")
c1 = st.sidebar.slider("C1 - Efektivitas Gerakan", min_value=1, max_value=5, value=5)
c2 = st.sidebar.slider("C2 - Risiko Cedera (1 = Sangat Rendah, 5 = Tinggi)", min_value=1, max_value=5, value=2)
c3 = st.sidebar.slider("C3 - Tingkat Kesulitan (1 = Sangat Mudah, 5 = Sulit)", min_value=1, max_value=5, value=1)
c4 = st.sidebar.slider("C4 - Cakupan Area Otot", min_value=1, max_value=5, value=5)

input_user = [c1, c2, c3, c4]

# Perhitungan Content-Based Filtering (Cosine Similarity)
daftar_hasil = []

for nama_gerakan in tabel_alternatif.index:
    nilai_gerakan = tabel_alternatif.loc[nama_gerakan].tolist()

    # Dot Product (A * B)
    dot_product = (
        (nilai_gerakan[0] * input_user[0]) +
        (nilai_gerakan[1] * input_user[1]) +
        (nilai_gerakan[2] * input_user[2]) +
        (nilai_gerakan[3] * input_user[3])
    )

    # Normalisasi Gerakan ||A||
    norm_gerakan = math.sqrt(
        (nilai_gerakan[0] ** 2) +
        (nilai_gerakan[1] ** 2) +
        (nilai_gerakan[2] ** 2) +
        (nilai_gerakan[3] ** 2)
    )

    # Normalisasi User ||B||
    norm_user = math.sqrt(
        (input_user[0] ** 2) +
        (input_user[1] ** 2) +
        (input_user[2] ** 2) +
        (input_user[3] ** 2)
    )

    # Cosine Similarity
    cosine = dot_product / (norm_gerakan * norm_user)

    daftar_hasil.append({
        'Alternatif': nama_gerakan,
        'Dot Product': round(dot_product, 2),
        'Norm Gerakan': round(norm_gerakan, 4),
        'Norm User': round(norm_user, 4),
        'Cosine Similarity': round(cosine, 4),
    })

tabel_hasil = pd.DataFrame(daftar_hasil)
tabel_hasil['Peringkat'] = tabel_hasil['Cosine Similarity'].rank(ascending=False, method='min').astype(int)
tabel_hasil = tabel_hasil.sort_values(by='Peringkat').reset_index(drop=True)

# Menampilkan Hasil Rekomendasi
terbaik = tabel_hasil.iloc[0]
st.success(f"**Rekomendasi Utama:** {terbaik['Alternatif']} (Skor Cosine Similarity: {terbaik['Cosine Similarity']})")

st.subheader("Tabel Perhitungan & Peringkat Rekomendasi")
st.dataframe(tabel_hasil, use_container_width=True)