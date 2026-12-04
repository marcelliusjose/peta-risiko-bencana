# Peta Risiko Bencana Dunia (Clustering)

Aplikasi Streamlit untuk proyek Data Analysis GDACS 2000-2025. Teknik: Clustering (K-Means untuk profil negara, DBSCAN untuk hotspot).

Jalankan lokal:
    pip install -r requirements.txt
    streamlit run app.py

Deploy (Streamlit Community Cloud):
1. Unggah folder ini ke repository GitHub (app.py, klaster.py, requirements.txt, data/, .streamlit/).
2. Buka share.streamlit.io, login dengan GitHub, klik Create app.
3. Pilih repository, branch, dan file utama app.py, lalu Deploy. URL yang muncul dikumpulkan ke tugas.

Evaluasi: lihat Evaluasi_Klaster.ipynb (silhouette K=2..8, stabilitas ARI, perbandingan eps DBSCAN, penjelasan underfit/overfit/fit).
