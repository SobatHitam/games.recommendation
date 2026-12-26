"""Modul rekomendasi gim: CBF (TF-IDF + Cosine Similarity) dengan faktor playtime."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

CATEGORIES = ['main_story', 'main_plus_sides', 'completionist', 'all_styles']


def load_model(model_dir):
    d = Path(model_dir)
    data = pd.read_csv(d / 'data.csv.gz')
    matrix = sparse.load_npz(d / 'tfidf.npz').tocsr()
    params = json.load(open(d / 'parameter_normalisasi.json'))
    return data, matrix, params


def normalize_duration(hours, category, params):
    """Min-max dengan parameter tersimpan; hasil dibatasi pada rentang 0 sampai 1."""
    lo, hi = params[category]['min'], params[category]['max']
    return float(np.clip((hours - lo) / (hi - lo), 0.0, 1.0))


def recommend(data, matrix, params, title, category, hours, alpha, k):
    # validasi masukan
    if category not in CATEGORIES:
        raise ValueError('Kategori durasi tidak valid.')
    if hours < 0:
        raise ValueError('Durasi bermain tidak boleh negatif.')
    if not 0 <= alpha <= 1:
        raise ValueError('Nilai alpha harus berada pada rentang 0 sampai 1.')
    if k < 1:
        raise ValueError('Jumlah rekomendasi minimal 1.')
    idx = data.index[data['name'].str.lower() == title.strip().lower()]
    if len(idx) == 0:
        raise ValueError('Judul gim tidak ditemukan pada dataset.')
    q = idx[0]

    p_user = normalize_duration(hours, category, params)                     # normalisasi masukan
    sim_content = cosine_similarity(matrix[q], matrix).ravel()               # kemiripan konten
    sim_playtime = 1.0 - np.abs(p_user - data[category + '_norm'].values)    # kemiripan playtime
    score = alpha * sim_content + (1 - alpha) * sim_playtime                 # skor akhir
    score[q] = -np.inf                                                       # gim acuan dikeluarkan
    top = np.argsort(-score)[:k]

    out = data.loc[top, ['name', 'genres', 'platform', category]].copy()
    out['sim_content'], out['sim_playtime'], out['score'] = sim_content[top], sim_playtime[top], score[top]
    out.insert(0, 'No', range(1, len(out) + 1))
    return out.reset_index(drop=True)
