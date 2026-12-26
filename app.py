"""Antarmuka Streamlit sistem rekomendasi gim. Menjalankan: streamlit run app.py"""
from pathlib import Path
import streamlit as st
from recommender import CATEGORIES, load_model, recommend

st.set_page_config(page_title='Sistem Rekomendasi Gim', layout='wide')


@st.cache_resource
def get_model():
    return load_model(Path(__file__).parent / 'model')


data, matrix, params = get_model()

with st.sidebar:
    st.header('Pengaturan')
    title = st.selectbox('Gim acuan', sorted(data['name'].unique()))
    category = st.selectbox('Kategori durasi', CATEGORIES)
    hours = st.number_input('Durasi bermain yang diinginkan (jam)', min_value=0.0, value=10.0, step=0.5)
    alpha = st.slider('Bobot konten (α)', 0.0, 1.0, 0.05, 0.05)
    k = st.slider('Jumlah rekomendasi (K)', 1, 20, 5)
    run = st.button('Tampilkan rekomendasi')

st.title('Sistem Rekomendasi Gim')
st.caption('Content-Based Filtering dengan faktor durasi bermain')

if run:
    try:
        ref = data[data['name'] == title].iloc[0]
        st.markdown(f"**Gim acuan:** {ref['name']} | **Genre:** {ref['genres']} | **{category}:** {ref[category]:.2f} jam")
        result = recommend(data, matrix, params, title, category, hours, alpha, k)
        st.subheader('Rekomendasi untuk Anda')
        st.dataframe(result.rename(columns={'name': 'Judul', 'genres': 'Genre', 'platform': 'Platform',
                                            category: f'{category} (jam)', 'score': 'Skor'})
                     [['No', 'Judul', 'Genre', 'Platform', f'{category} (jam)', 'Skor']], hide_index=True)
    except ValueError as e:
        st.error(str(e))
