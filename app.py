"""Peta Risiko Bencana Dunia - clustering (K-Means negara + DBSCAN hotspot) pada data GDACS 2000-2025.
Jalankan lokal:  streamlit run app.py"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from klaster import (FITUR, NAMA_FITUR, NAMA_JENIS, NAMA_KLASTER, hotspot, negara_mirip, ringkas_hotspot,
                     siapkan_negara, uji_eps, uji_k, uji_stabil)

st.set_page_config(page_title="Peta Risiko Bencana", page_icon="🌍", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.kartu {border-radius: 14px; padding: 20px 22px; margin-bottom: 10px;}
.kartu h2 {margin: 0 0 4px 0; font-size: 1.5rem;}
.kartu p {margin: 0; font-size: 0.95rem;}
.k1 {background: #FDECEA; border-left: 8px solid #D62828;}
.k2 {background: #FFF4E0; border-left: 8px solid #F4A261;}
.k3 {background: #E6F0FA; border-left: 8px solid #3A86C8;}
</style>
""", unsafe_allow_html=True)
WARNA = {1: "#D62828", 2: "#F4A261", 3: "#3A86C8"}
ANGKA = lambda x, f="{:,.0f}": f.format(x).replace(",", "X").replace(".", ",").replace("X", ".")


@st.cache_data
def muat():
    d, X, var = siapkan_negara(pd.read_csv("data/negara.csv"))
    return d, X, var, pd.read_csv("data/hotspot.csv")


@st.cache_data(show_spinner="Menghitung hotspot...")
def hitung_hotspot(eps, ms):
    _, _, _, h = muat()
    lab = hotspot(h, eps, ms)
    return lab, ringkas_hotspot(h, lab)


@st.cache_data(show_spinner="Menjalankan uji...")
def uji():
    d, X, _, h = muat()
    return uji_k(X), uji_stabil(X), uji_eps(h)


d, X, VAR, H = muat()
st.title("🌍 Peta Risiko Bencana Dunia")
st.markdown("Negara mana yang punya pola bencana serupa, dan di mana bencana parah (Orange/Red) menumpuk? "
            "Aplikasi ini mengelompokkan **115 negara** dan **685 kejadian Orange/Red** dari data GDACS 2000-2025 dengan *clustering*.")
tab1, tab2, tab3 = st.tabs(["Profil negara", "Peta hotspot", "Tentang dan uji model"])

with tab1:
    st.caption("Pilih negara untuk melihat kelompok risikonya dan negara mana yang pola bencananya paling mirip.")
    negara = st.selectbox("Negara", sorted(d.country_std), index=sorted(d.country_std).index("Indonesia"))
    r = d[d.country_std == negara].iloc[0]
    kl = int(r.klaster)
    rata = d[d.klaster == kl]
    kiri, kanan = st.columns([1, 1], gap="large")
    with kiri:
        st.markdown(f'<div class="kartu k{kl}"><h2>Klaster {kl}: {NAMA_KLASTER[kl]}</h2><p>{negara} satu kelompok dengan {len(rata)-1} negara lain.</p></div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        a.metric("Kejadian 2000-2025", ANGKA(r.n_events))
        b.metric("Berakhir Orange/Red", ANGKA(r.high_alert_rate, "{:.1f}") + "%",
                 delta=f"{r.high_alert_rate - rata.high_alert_rate.mean():+.1f} dari rata-rata klaster".replace(".", ","), delta_color="off")
        a, b = st.columns(2)
        a.metric("PDB per kapita", "US$ " + ANGKA(r.gdp))
        b.metric("Kepadatan", ANGKA(r.density) + " jiwa/km²")
        st.markdown("**Negara paling mirip:** " + ", ".join(negara_mirip(d, X, negara).country_std))
        st.caption("Kemiripan dihitung dari sembilan ciri (jumlah kejadian, persen Orange/Red, komposisi bahaya, PDB, kepadatan).")
    with kanan:
        komp = pd.DataFrame({"Bahaya": ["Gempa bumi", "Banjir", "Siklon", "Kebakaran hutan", "Kekeringan"],
                             "Negara ini": [r.share_eq, r.share_flood, r.share_cyclone, r.share_fire, r.share_drought],
                             "Rata-rata klaster": [rata[c].mean() for c in ["share_eq", "share_flood", "share_cyclone", "share_fire", "share_drought"]]})
        komp = komp.melt("Bahaya", var_name="Kelompok", value_name="Porsi")
        komp["Porsi"] *= 100
        gr = alt.Chart(komp).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Bahaya:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160)), yOffset="Kelompok:N", x=alt.X("Porsi:Q", title="Persen dari seluruh kejadian negara"),
            color=alt.Color("Kelompok:N", scale=alt.Scale(domain=["Negara ini", "Rata-rata klaster"], range=[WARNA[kl], "#9AA5B1"]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Bahaya", "Kelompok", alt.Tooltip("Porsi:Q", format=".1f")]).properties(height=alt.Step(26), title="Komposisi bahaya")
        st.altair_chart(gr, width="stretch")
    st.subheader("Posisi negara di antara semua negara")
    pt = d.assign(Klaster="Klaster " + d.klaster.astype(str), Negara=d.country_std)
    dasar = alt.Chart(pt).mark_circle(size=70, opacity=0.65).encode(
        x=alt.X("pc1:Q", title="Komponen 1", axis=alt.Axis(labels=False, ticks=False)), y=alt.Y("pc2:Q", title="Komponen 2", axis=alt.Axis(labels=False, ticks=False)),
        color=alt.Color("Klaster:N", scale=alt.Scale(domain=["Klaster 1", "Klaster 2", "Klaster 3"], range=[WARNA[1], WARNA[2], WARNA[3]]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Negara", "Klaster", alt.Tooltip("high_alert_rate:Q", title="Persen Orange/Red", format=".1f")])
    sel = alt.Chart(pt[pt.country_std == negara]).mark_point(size=260, shape="diamond", filled=True, color="black").encode(x="pc1:Q", y="pc2:Q")
    lbl = alt.Chart(pt[pt.country_std == negara]).mark_text(dy=-16, fontWeight="bold").encode(x="pc1:Q", y="pc2:Q", text="Negara:N")
    st.altair_chart((dasar + sel + lbl).properties(height=380), width="stretch")
    st.caption(f"Dua komponen ini merangkum {VAR*100:.0f}% perbedaan antarnegara. Negara yang berdekatan di grafik punya pola bencana mirip.".replace(".", ",", 0))

with tab2:
    st.markdown("Titik-titik di bawah adalah kejadian Orange/Red. Algoritma **DBSCAN** menandai area tempat kejadian parah menumpuk sebagai *hotspot*. "
                "Titik abu-abu adalah kejadian terisolasi (noise).")
    c1, c2 = st.columns(2)
    eps = c1.select_slider("Radius pencarian (km)", [300, 400, 500, 600, 800], value=400,
                           help="Dua kejadian dianggap bertetangga jika jaraknya kurang dari radius ini. Radius kecil: banyak hotspot kecil. Radius besar: hotspot menyatu.")
    ms = c2.slider("Minimal kejadian per hotspot", 3, 10, 5, help="Jumlah minimum kejadian agar suatu area dihitung hotspot.")
    lab, R = hitung_hotspot(eps, ms)
    Hh = H.assign(hotspot=lab)
    n_h = len(R)
    a, b, c = st.columns(3)
    a.metric("Jumlah hotspot", n_h)
    b.metric("Kejadian dalam hotspot", f"{(lab>=0).mean()*100:.1f}%".replace(".", ","))
    c.metric("Kejadian terisolasi", f"{(lab<0).mean()*100:.1f}%".replace(".", ","))
    Hh["Kelompok"] = np.where(Hh.hotspot < 0, "Terisolasi", "Hotspot " + Hh.hotspot.astype(str))
    Hh["Jenis"] = Hh.disaster_type.map(NAMA_JENIS)
    Hh["Negara"] = Hh.country_std
    urut = ["Terisolasi"] + ["Hotspot " + str(i) for i in R.Hotspot]
    warna = ["#C9D1D9"] + [f"hsl({(i*47)%360},65%,45%)" for i in range(len(R))]
    peta = alt.Chart(Hh).mark_circle(size=55, opacity=0.8).encode(
        x=alt.X("longitude:Q", title="Bujur", scale=alt.Scale(domain=[-180, 180])), y=alt.Y("latitude:Q", title="Lintang", scale=alt.Scale(domain=[-60, 80])),
        color=alt.Color("Kelompok:N", scale=alt.Scale(domain=urut, range=warna), legend=None),
        tooltip=["Kelompok", "Negara", "Jenis", "year", alt.Tooltip("alertlevel:N", title="Alert")]).properties(height=430)
    st.altair_chart(peta, width="stretch")
    st.subheader("Hotspot terbesar")
    st.dataframe(R.head(10), hide_index=True, width="stretch")
    if len(R):
        t3 = R.head(3)["Kejadian Orange/Red"].sum()
        st.info(f"Tiga hotspot terbesar memuat {t3} dari {len(H)} kejadian Orange/Red ({t3/len(H)*100:.1f}% ).".replace(".", ",").replace("% )", "%)"))
    st.caption("Pengaturan awal (400 km, minimal 5) sama dengan laporan: 21 hotspot memuat 75,8% kejadian Orange/Red. Kejadian tanpa negara tercatat sebagai Region/tidak teridentifikasi.")

with tab3:
    tabel_k, ari, tabel_eps = uji()
    st.subheader("Cara kerja")
    st.markdown("- **K-Means** mengelompokkan negara menjadi tiga klaster dari sembilan ciri yang sudah distandarkan, lalu klaster diberi nomor dari persentase Orange/Red tertinggi.\n"
                "- **DBSCAN** mengelompokkan kejadian Orange/Red berdasarkan jarak di permukaan bumi (haversine) tanpa perlu menentukan jumlah kelompok di awal.")
    st.subheader("Evaluasi 1: berapa jumlah klaster yang pas? (K-Means)")
    st.markdown("**Silhouette** menilai seberapa jelas negara terpisah dari klaster lain (−1 sampai 1, makin tinggi makin baik).")
    ga = alt.Chart(tabel_k).mark_line(point=True, color="#E76F51").encode(x=alt.X("K:O", title="Jumlah klaster (K)", axis=alt.Axis(labelAngle=0)), y=alt.Y("Silhouette:Q", scale=alt.Scale(domain=[0.15, 0.32])),
                                                                         tooltip=["K", "Silhouette", "Inertia"]).properties(height=240)
    kolom = st.columns([1, 1])
    kolom[0].altair_chart(ga, width="stretch")
    kolom[1].dataframe(tabel_k, hide_index=True, width="stretch")
    st.markdown(f"Silhouette tertinggi pada **K = 3 ({tabel_k.Silhouette.max():.3f})**".replace(".", ",") + ". Nilai ini tergolong sedang, artinya klaster cukup masuk akal tetapi tidak terpisah tegas.")
    st.subheader("Evaluasi 2: stabilitas")
    st.markdown(f"K-Means dijalankan ulang dengan 10 nilai acak berbeda lalu dibandingkan dengan model final (adjusted Rand index, 1 = identik). Rata-rata **{np.mean(ari):.3f}**, terendah {min(ari):.3f}.".replace(".", ","))
    st.subheader("Underfit, overfit, atau fit?")
    st.markdown("- **K = 2 (underfit):** silhouette 0,268 lebih rendah dan kelompok terlalu kasar, gempa bumi dan kebakaran hutan bercampur.\n"
                "- **K = 3 (fit):** silhouette tertinggi, ketiga klaster punya karakter jelas (banjir, kebakaran hutan, gempa bumi), dan hasilnya nyaris sama di semua inisialisasi.\n"
                "- **K = 4 sampai 8 (cenderung overfit):** silhouette turun dan klaster terpecah kecil, misalnya K = 4 menghasilkan satu klaster hanya 8 negara. Inertia terus turun, tetapi itu wajar karena makin banyak klaster pasti makin kecil jaraknya.")
    st.subheader("Evaluasi 3: radius DBSCAN")
    st.dataframe(tabel_eps, hide_index=True, width="content")
    st.markdown("Radius **400 km** dipilih sebagai kompromi: 300 km membuang hampir 38% kejadian sebagai noise (terlalu rinci), sedangkan 600-800 km menyatukan wilayah berbeda menjadi hotspot raksasa (terlalu kasar).")
    st.subheader("Keterbatasan")
    st.markdown("- Silhouette 0,289 berarti klaster tumpang tindih sebagian; negara di perbatasan klaster bisa dianggap mirip dengan kelompok lain.\n"
                "- Hanya 115 negara dengan minimal 10 kejadian dan data PDB serta kepadatan yang dipakai.\n"
                "- Klaster menggambarkan pola, bukan sebab. Negara satu klaster belum tentu punya penyebab risiko yang sama.\n"
                "- Alert GDACS sendiri bergantung pada aturan penentuan alert, dan pencatatan berubah selama 2000-2025.")
