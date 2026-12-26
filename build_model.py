"""Membentuk matriks TF-IDF dari dataset hasil preprocessing (subbab 4.4.1).
Penggunaan: python build_model.py hltb_bersih.csv.gz parameter_normalisasi.json model_dir
"""
import json, shutil, sys
from pathlib import Path
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

data_path, param_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(data_path)

# teks sudah melalui case folding, penghapusan tanda baca, dan stopword removal pada tahap preprocessing
vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)
X = vectorizer.fit_transform(df['text'])

sparse.save_npz(out / 'tfidf.npz', X)
df.to_csv(out / 'data.csv.gz', index=False)
shutil.copy(param_path, out / 'parameter_normalisasi.json')
print('Matriks TF-IDF:', X.shape, '| elemen bukan nol:', X.nnz)
