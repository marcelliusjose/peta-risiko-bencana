"""Fungsi inti clustering: K-Means profil negara dan DBSCAN hotspot (data GDACS 2000-2025)."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FITUR = ["log_events", "high_alert_rate", "share_eq", "share_flood", "share_cyclone", "share_fire", "share_drought", "log_gdp", "log_density"]
NAMA_FITUR = {"log_events": "Jumlah kejadian", "high_alert_rate": "Persen Orange/Red", "share_eq": "Porsi gempa bumi", "share_flood": "Porsi banjir",
              "share_cyclone": "Porsi siklon", "share_fire": "Porsi kebakaran hutan", "share_drought": "Porsi kekeringan", "log_gdp": "PDB per kapita", "log_density": "Kepadatan penduduk"}
NAMA_KLASTER = {1: "Rentan banjir, alert tinggi", 2: "Kebakaran hutan dominan", 3: "Gempa bumi, kejadian sering"}
NAMA_JENIS = {"Earthquake": "Gempa bumi", "Flood": "Banjir", "Tropical Cyclone": "Siklon tropis", "Eruption": "Erupsi", "Drought": "Kekeringan", "Forest Fire": "Kebakaran hutan"}


def siapkan_negara(d, k=3, seed=42):
    """K-Means pada 9 fitur terstandar; nomor klaster diurutkan dari persentase Orange/Red tertinggi."""
    X = StandardScaler().fit_transform(d[FITUR])
    km = KMeans(k, n_init=20, random_state=seed).fit(X)
    d = d.copy()
    lab = km.labels_
    laju = {c: d.n_high[lab == c].sum() / d.n_events[lab == c].sum() for c in range(k)}
    urut = {c: i + 1 for i, c in enumerate(sorted(laju, key=laju.get, reverse=True))}
    d["klaster"] = [urut[c] for c in lab]
    p = PCA(2, random_state=0).fit(X)
    d["pc1"], d["pc2"] = p.transform(X)[:, 0], p.transform(X)[:, 1]
    return d, X, p.explained_variance_ratio_.sum()


def uji_k(X, ks=range(2, 9), seed=42):
    out = []
    for k in ks:
        km = KMeans(k, n_init=20, random_state=seed).fit(X)
        out.append({"K": k, "Inertia": round(km.inertia_, 1), "Silhouette": round(silhouette_score(X, km.labels_), 3),
                    "Klaster terkecil (negara)": int(np.bincount(km.labels_).min())})
    return pd.DataFrame(out)


def uji_stabil(X, k=3, n=10):
    ref = KMeans(k, n_init=20, random_state=42).fit_predict(X)
    return [adjusted_rand_score(ref, KMeans(k, n_init=20, random_state=s).fit_predict(X)) for s in range(n)]


def negara_mirip(d, X, nama, n=5):
    i = d.index[d.country_std == nama][0]
    jarak = np.linalg.norm(X - X[i], axis=1)
    idx = np.argsort(jarak)[1:n + 1]
    return d.iloc[idx]


def hotspot(h, eps_km=400, min_samples=5):
    R = np.radians(h[["latitude", "longitude"]].values)
    return DBSCAN(eps=eps_km / 6371.0, min_samples=min_samples, metric="haversine", algorithm="ball_tree").fit_predict(R)


def ringkas_hotspot(h, lab):
    h = h.assign(hotspot=lab)
    baris = []
    for c, g in h[h.hotspot >= 0].groupby("hotspot"):
        neg = [n for n in g.country_std.value_counts().index if not n.startswith("Region")][:3]
        jen = g.disaster_type.map(NAMA_JENIS).value_counts().head(2)
        baris.append({"Hotspot": int(c), "Kejadian Orange/Red": len(g), "Red": int((g.alertlevel == "Red").sum()), "Negara utama": ", ".join(neg),
                      "Bahaya utama": ", ".join(f"{k} ({v})" for k, v in jen.items()), "Porsi seluruh alert (%)": round(len(g) / len(h) * 100, 1)})
    return pd.DataFrame(baris).sort_values("Kejadian Orange/Red", ascending=False).reset_index(drop=True)


def uji_eps(h, eps=(300, 400, 600, 800), min_samples=5):
    out = []
    for e in eps:
        lab = hotspot(h, e, min_samples)
        besar = np.bincount(lab[lab >= 0]).max() if (lab >= 0).any() else 0
        out.append({"eps (km)": e, "Jumlah hotspot": len(set(lab)) - (1 if -1 in lab else 0), "Noise (%)": round((lab == -1).mean() * 100, 1), "Hotspot terbesar": int(besar)})
    return pd.DataFrame(out)
