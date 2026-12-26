"""Preprocessing dataset HowLongToBeat (Bab IV, subbab 4.2).
Penggunaan: python -I preprocessing.py hltb_dataset.csv.gz keluaran_dir
"""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

SRC, OUT = sys.argv[1], Path(sys.argv[2]); OUT.mkdir(exist_ok=True, parents=True)
PLAYTIME = ['main_story', 'main_plus_sides', 'completionist', 'all_styles']
TEXT_COLS = ['type', 'platform', 'genres', 'developer', 'publisher']
log = {}

df = pd.read_csv(SRC)
log['awal'] = len(df)

# 1. seluruh jenis entri (type) dipertahankan karena type merupakan salah satu atribut konten
df = df.copy()

# 2. duplikasi berdasarkan seluruh atribut konten dan durasi (id dan source_url diabaikan)
dup_cols = ['name', 'type', 'platform', 'genres', 'developer', 'publisher', 'release_year'] + PLAYTIME
log['duplikat_ditemukan'] = int(df.duplicated(dup_cols).sum())
df = df.drop_duplicates(dup_cols); log['setelah_duplikat'] = len(df)

# 3. entri tanpa genre dikeluarkan
df = df[df['genres'].notna()]; log['punya_genre'] = len(df)

# 4. entri tanpa salah satu dari empat kategori durasi atau berdurasi <= 0 dikeluarkan
df = df[df[PLAYTIME].notna().all(axis=1)]; log['punya_empat_durasi'] = len(df)
df = df[(df[PLAYTIME] > 0).all(axis=1)]; log['durasi_positif'] = len(df)

# 5. nilai kosong pada atribut pelengkap diisi string kosong; tahun rilis tidak valid dikosongkan
log['kosong_developer'] = int(df['developer'].isna().sum())
log['kosong_publisher'] = int(df['publisher'].isna().sum())
log['kosong_platform'] = int(df['platform'].isna().sum())
yr = df['release_year']
log['tahun_tidak_valid'] = int(((yr <= 0) | (yr > 2026) | yr.isna()).sum())
df['release_year'] = yr.where((yr > 0) & (yr <= 2026))
for c in ['developer', 'publisher', 'platform']: df[c] = df[c].fillna('')
df = df.reset_index(drop=True)

# 6. preprocessing teks
# daftar stopword dibatasi pada kata fungsi; daftar standar tidak dipakai karena memuat kata seperti
# 'first' dan 'third' yang merupakan bagian dari genre First-Person dan Third-Person
STOP = {'a', 'an', 'and', 'at', 'by', 'for', 'from', 'in', 'of', 'on', 'or', 'the', 'to', 'with'}
def tokenize(text):
    text = text.lower()                                  # case folding
    text = re.sub(r'[^a-z0-9\s]', ' ', text)              # penghapusan tanda baca
    toks = text.split()                                  # tokenizing
    return [t for t in toks if t not in STOP and (len(t) > 1 or t.isdigit())]   # stopword removal dan token satu huruf

def build_tokens(row):
    toks = []
    for c in TEXT_COLS: toks += tokenize(str(row[c]))
    if pd.notna(row['release_year']): toks.append(str(int(row['release_year'])))
    return toks

df['tokens'] = df.apply(build_tokens, axis=1)
df['text'] = df['tokens'].str.join(' ')
log['dokumen_kosong'] = int((df['text'] == '').sum())
df = df[df['text'] != ''].reset_index(drop=True)
log['akhir'] = len(df)
n_tok = df['tokens'].str.len()
log['token_rata2'] = round(float(n_tok.mean()), 2); log['token_min'] = int(n_tok.min()); log['token_maks'] = int(n_tok.max())
log['kosakata_unik'] = len(set(t for ts in df['tokens'] for t in ts))

# 7. normalisasi min-max dan penyimpanan parameter
params = {}
for c in PLAYTIME:
    mn, mx = float(df[c].min()), float(df[c].max()); params[c] = {'min': mn, 'max': mx}
    df[c + '_norm'] = (df[c] - mn) / (mx - mn)
json.dump(params, open(OUT / 'parameter_normalisasi.json', 'w'), indent=2)
json.dump(log, open(OUT / 'log_preprocessing.json', 'w'), indent=2)
df.drop(columns=['tokens']).to_csv(OUT / 'hltb_bersih.csv.gz', index=False)
print(json.dumps(log, indent=1)); print(json.dumps(params, indent=1))
