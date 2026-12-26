# Sistem Rekomendasi Gim (Content-Based Filtering + Playtime)

Sistem rekomendasi gim berbasis konten menggunakan TF-IDF dan Cosine Similarity yang diintegrasikan dengan durasi bermain (*playtime*).
Skor akhir: `Skor = α · Sim_konten + (1 − α) · Sim_playtime`.

Data: [How Long to Beat Video Game Playtime Dataset](https://www.kaggle.com/datasets/b4n4n4p0wer/how-long-to-beat-video-game-playtime-dataset) (Kaggle).

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Berkas
| Berkas | Fungsi |
|---|---|
| `app.py` | Antarmuka Streamlit |
| `recommender.py` | Normalisasi, kemiripan konten, kemiripan playtime, skor akhir |
| `build_model.py` | Membentuk matriks TF-IDF dari dataset bersih |
| `preprocessing.py` | Preprocessing dataset mentah (`python preprocessing.py hltb_dataset.csv.gz out_dir`) |
| `model/` | Dataset bersih, matriks TF-IDF, dan parameter normalisasi |

## Deploy (Streamlit Community Cloud)
Buka https://share.streamlit.io, pilih repositori ini, branch `main`, dan berkas utama `app.py`.
