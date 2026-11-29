"""
Dashboard Segmentasi Pelanggan Telco (K-Prototypes)
Assignment W13 - Data Mining and Visualization

Jalankan:  streamlit run app.py
Data    :  taruh WA_Fn-UseC_-Telco-Customer-Churn.csv di folder ini atau di data/,
           atau unggah lewat sidebar.
"""
import hashlib
import io
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from kmodes.kprototypes import KPrototypes
from sklearn.metrics import adjusted_rand_score, silhouette_score

# ----------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Segmentasi Pelanggan Telco", page_icon="📡", layout="wide")

SEED = 42
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
       "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
       "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
       "Contract", "PaperlessBilling", "PaymentMethod"]
LAYANAN = ["MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
           "TechSupport", "StreamingTV", "StreamingMovies"]
CANDIDATES = ["data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
              "WA_Fn-UseC_-Telco-Customer-Churn.csv",
              "data/telco.csv", "telco.csv"]
RED = "#dc2626"
PALETTE = ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6", "#06b6d4", "#ec4899", "#64748b"]


# ----------------------------------------------------------------------------
# 1. Data: baca, bersihkan, siapkan
# ----------------------------------------------------------------------------
def find_default_file():
    for p in CANDIDATES:
        if os.path.exists(p):
            return p
    return None


@st.cache_data(show_spinner=False)
def read_csv_bytes(b: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(b))


@st.cache_data(show_spinner=False)
def clean_data(raw: pd.DataFrame):
    """Pembersihan sesuai notebook; mengembalikan (df_bersih, laporan)."""
    df = raw.copy()
    rep = {
        "baris": len(df), "kolom": df.shape[1],
        "dup_baris": int(df.duplicated().sum()),
        "dup_id": int(df["customerID"].duplicated().sum()),
        "na": int(df.isna().sum().sum()),
        "tc_dtype": str(raw["TotalCharges"].dtype),
    }
    tc_num = pd.to_numeric(df["TotalCharges"], errors="coerce")
    gagal = df[tc_num.isna()]
    rep["tc_gagal"] = gagal[["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]].copy()
    rep["tc_nilai"] = gagal["TotalCharges"].map(repr).unique().tolist()
    rep["tc_korelasi"] = float(tc_num.corr(df["tenure"] * df["MonthlyCharges"]))
    df["TotalCharges"] = tc_num.fillna(0)

    rep["layanan_sebelum"] = {c: raw[c].value_counts().to_dict() for c in LAYANAN}
    df[LAYANAN] = df[LAYANAN].replace({"No phone service": "No", "No internet service": "No"})
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    rows = []
    for c in NUM:
        q1, q3 = df[c].quantile([.25, .75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({"variabel": c, "Q1": q1, "Q3": q3, "batas bawah": lo, "batas atas": hi,
                     "jumlah outlier": int(((df[c] < lo) | (df[c] > hi)).sum()),
                     "skewness": df[c].skew()})
    rep["outlier"] = pd.DataFrame(rows).round(2)
    return df, rep


def gower_dist(d: pd.DataFrame) -> np.ndarray:
    n = len(d)
    tot = np.zeros((n, n))
    for c in NUM:
        v = d[c].to_numpy(float)
        tot += np.abs(v[:, None] - v[None, :]) / (v.max() - v.min())
    for c in CAT:
        v = d[c].to_numpy(object)
        tot += (v[:, None] != v[None, :])
    return tot / (len(NUM) + len(CAT))


@st.cache_resource(show_spinner="Menyiapkan data (standardisasi dan matriks Gower)...")
def prepare(_df: pd.DataFrame, sig: str):
    X = _df[NUM + CAT].copy()
    mu = X[NUM].mean()
    sd = X[NUM].std(ddof=0)
    X[NUM] = (X[NUM] - mu) / sd
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(_df), min(2000, len(_df)), replace=False)
    return {"M": X.to_numpy(dtype=object), "mu": mu, "sd": sd, "idx": idx,
            "G": gower_dist(_df.iloc[idx][NUM + CAT]),
            "cat_idx": list(range(len(NUM), len(NUM) + len(CAT)))}


CACHE_DIR = "cache"


def disk_cache(name, fn):
    """Simpan hasil hitung berat ke folder cache/ agar pengunjung tidak perlu menunggu."""
    import pickle
    path = os.path.join(CACHE_DIR, name + ".pkl")
    try:
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
    except Exception:
        pass
    res = fn()
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(res, f)
    except Exception:
        pass
    return res


# ----------------------------------------------------------------------------
# 2. Model (di-cache; hanya dijalankan saat tombol ditekan)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Menghitung elbow (K-Prototypes untuk beberapa k)...")
def calc_elbow(_p, sig, kmax):
    return disk_cache(f"elbow_{sig[:8]}_{kmax}", lambda: _calc_elbow(_p, kmax))


def _calc_elbow(_p, kmax):
    out = {}
    for k in range(2, kmax + 1):
        kp = KPrototypes(n_clusters=k, init="Cao", gamma=0.5, n_init=3, random_state=SEED)
        kp.fit_predict(_p["M"], categorical=_p["cat_idx"])
        out[k] = float(kp.cost_)
    return out


@st.cache_data(show_spinner="Menghitung silhouette (jarak Gower pada sampel)...")
def calc_silhouette(_p, sig, kmax):
    return disk_cache(f"sil_{sig[:8]}_{kmax}", lambda: _calc_sil(_p, kmax))


def _calc_sil(_p, kmax):
    out = {}
    for k in range(2, kmax + 1):
        kp = KPrototypes(n_clusters=k, init="Cao", gamma=0.5, n_init=3, random_state=SEED)
        lab = kp.fit_predict(_p["M"], categorical=_p["cat_idx"])
        out[k] = float(silhouette_score(_p["G"], lab[_p["idx"]], metric="precomputed"))
    return out


@st.cache_data(show_spinner="Membandingkan nilai gamma...")
def calc_gamma(_p, sig, k, gammas):
    return disk_cache(f"gamma_{sig[:8]}_{k}", lambda: _calc_gamma(_p, k, gammas))


def _calc_gamma(_p, k, gammas):
    rows = []
    for g in gammas:
        kp = KPrototypes(n_clusters=k, init="Cao", gamma=g, n_init=3, random_state=SEED)
        lab = kp.fit_predict(_p["M"], categorical=_p["cat_idx"])
        rows.append({"gamma": g,
                     "silhouette": round(float(silhouette_score(_p["G"], lab[_p["idx"]], metric="precomputed")), 3),
                     "ukuran klaster": str(np.bincount(lab).tolist())})
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner="Membentuk klaster K-Prototypes...")
def fit_final(_p, sig, k, gamma, n_init):
    def run():
        kp = KPrototypes(n_clusters=k, init="Cao", gamma=gamma, n_init=n_init, random_state=SEED)
        return kp, kp.fit_predict(_p["M"], categorical=_p["cat_idx"])
    return disk_cache(f"fit_{sig[:8]}_{k}_{gamma}_{n_init}", run)


@st.cache_data(show_spinner="Menjalankan K-Medoids (PAM) dengan jarak Gower...")
def calc_medoids(_p, _labels, key, k):
    return disk_cache("med_" + hashlib.md5(key.encode()).hexdigest()[:10], lambda: _calc_medoids(_p, _labels, k))


def _calc_medoids(_p, _labels, k):
    import kmedoids
    res = kmedoids.pam(_p["G"], k, random_state=SEED)
    lab_kp = np.asarray(_labels)[_p["idx"]]
    return {
        "loss": float(res.loss), "labels": np.asarray(res.labels), "medoids": np.asarray(res.medoids),
        "sil_med": float(silhouette_score(_p["G"], res.labels, metric="precomputed")),
        "sil_kp": float(silhouette_score(_p["G"], lab_kp, metric="precomputed")),
        "ari": float(adjusted_rand_score(lab_kp, res.labels)),
    }


# ----------------------------------------------------------------------------
# 3. Penamaan dan profil segmen
# ----------------------------------------------------------------------------
def name_segments(d: pd.DataFrame):
    """Nama otomatis dari profil klaster (bukan dari nomor klaster)."""
    names, tipe = {}, {}
    for c, sub in d.groupby("Cluster"):
        loyal = sub["tenure"].mean() >= 30
        high = sub["MonthlyCharges"].mean() >= 65
        fiber_mtm = (sub["InternetService"].mode()[0] == "Fiber optic"
                     and sub["Contract"].mode()[0] == "Month-to-month")
        if (not loyal) and high and fiber_mtm:
            nm, tp = "Pelanggan Baru Fiber Optic Kontrak Bulanan", "baru_fiber"
        else:
            nm = f"Pelanggan {'Setia' if loyal else 'Baru'} {'Premium' if high else 'Hemat'}"
            tp = f"{'setia' if loyal else 'baru'}_{'premium' if high else 'hemat'}"
        names[c], tipe[c] = nm, tp
    dup = pd.Series(names).value_counts()
    for c, nm in list(names.items()):
        if dup[nm] > 1:
            names[c] = f"{nm} (Klaster {c})"
    return names, tipe


REKOMENDASI = {
    "baru_fiber": ("Prioritas utama. Pelanggan relatif baru dengan layanan fiber optic bertagihan tinggi, tanpa layanan tambahan, "
                   "berkontrak bulanan, dan umumnya membayar dengan electronic check. Usulan: (1) insentif beralih dari kontrak bulanan "
                   "ke kontrak satu atau dua tahun, misalnya diskon atau potongan biaya; (2) uji coba layanan tambahan "
                   "(OnlineSecurity, TechSupport) pada periode awal; (3) ajakan beralih ke pembayaran otomatis; "
                   "(4) pemantauan kualitas layanan fiber optic pada pelanggan baru."),
    "baru_hemat": ("Pelanggan baru dengan tagihan rendah. Usulan: program penyambutan pada bulan-bulan awal, penawaran upgrade paket "
                   "yang terjangkau, dan insentif beralih ke kontrak yang lebih panjang agar menjadi pelanggan setia."),
    "setia_premium": ("Pelanggan lama dengan tagihan dan penggunaan layanan tertinggi, sehingga bernilai besar bagi pendapatan. "
                      "Usulan: program loyalitas, prioritas layanan, dan penawaran perpanjangan kontrak."),
    "setia_hemat": ("Segmen paling stabil. Usulan: komunikasi rutin, pengingat perpanjangan kontrak, dan penawaran upgrade "
                    "secara selektif tanpa mengganggu kenyamanan pelanggan."),
    "baru_premium": ("Pelanggan baru dengan tagihan tinggi. Usulan: pantau kepuasan sejak awal dan tawarkan kontrak jangka panjang."),
    "setia_fiber": ""
}


def build_segments(df: pd.DataFrame, labels):
    d = df.copy()
    d["Cluster"] = labels
    names, tipe = name_segments(d)
    d["Segmen"] = d["Cluster"].map(names)
    d["_tipe"] = d["Cluster"].map(tipe)
    tot_churn = int((d["Churn"] == "Yes").sum())
    prof = d.groupby("Segmen").agg(
        Klaster=("Cluster", "first"), jumlah=("customerID", "count"),
        tenure=("tenure", "mean"), MonthlyCharges=("MonthlyCharges", "mean"),
        TotalCharges=("TotalCharges", "mean"), churn=("Churn", lambda s: int((s == "Yes").sum())),
        tipe=("_tipe", "first"))
    prof["pct_pelanggan"] = prof["jumlah"] / len(d) * 100
    prof["churn_persen"] = prof["churn"] / prof["jumlah"] * 100
    prof["pct_dari_churn"] = prof["churn"] / tot_churn * 100
    prof = prof.sort_values("churn_persen", ascending=False)
    avg = (d["Churn"] == "Yes").mean() * 100
    prof["risiko"] = np.where(prof["churn_persen"] >= 1.5 * avg, "Tinggi",
                              np.where(prof["churn_persen"] >= 0.75 * avg, "Sedang", "Rendah"))
    others = iter(PALETTE)
    cmap = {}
    for i, s in enumerate(prof.index):
        cmap[s] = RED if i == 0 and prof.loc[s, "risiko"] == "Tinggi" else next(others)
    return d.drop(columns="_tipe"), prof, cmap, avg


def rekomendasi_teks(row):
    tp = row["tipe"]
    base = REKOMENDASI.get(tp) or ""
    if not base:
        base = ("Sesuaikan strategi dengan profil segmen; prioritaskan segmen dengan tingkat churn di atas rata-rata "
                "dan jaga segmen yang stabil.")
    return base


# ----------------------------------------------------------------------------
# 4. Tampilan dasar
# ----------------------------------------------------------------------------
def fig_style(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    return fig


st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    div[data-testid="stMetric"] {border-radius: 10px;}
    .hero {padding: 1.1rem 1.4rem; border-radius: 12px; background: linear-gradient(120deg,#be185d,#ec4899 55%,#f9a8d4); color: #fff; position: relative; overflow: hidden;}
    .hero .stk {position: absolute; right: 1.2rem; top: 1rem; font-size: 2.4rem; letter-spacing: .4rem; opacity: .95;}
    .hero h1 {margin: 0; font-size: 1.9rem; color: #fff;}
    .hero p {margin: .3rem 0 0 0; opacity: .9;}
    </style>
    """, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# 5. Sidebar: data dan parameter
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Data")
    with st.expander("Ganti dataset (opsional)"):
        up = st.file_uploader("Unggah CSV Telco", type="csv")
    default_path = find_default_file()
    if up is not None:
        raw_bytes = up.getvalue()
        st.caption("Memakai file yang diunggah.")
    elif default_path:
        with open(default_path, "rb") as f:
            raw_bytes = f.read()
        st.caption(f"Memakai `{default_path}`")
    else:
        st.error("File data belum ada. Taruh `WA_Fn-UseC_-Telco-Customer-Churn.csv` di folder `data/` "
                 "atau unggah lewat tombol di atas.")
        st.stop()

raw = read_csv_bytes(raw_bytes)
missing = [c for c in ["customerID", "Churn"] + NUM + CAT if c not in raw.columns]
if missing:
    st.error(f"Kolom berikut tidak ditemukan di data: {missing}")
    st.stop()

sig = hashlib.md5(raw_bytes).hexdigest()
df, rep = clean_data(raw)
P = prepare(df, sig)
churn_all = (df["Churn"] == "Yes").mean() * 100

with st.sidebar:
    st.header("Parameter segmentasi")
    k_sel = st.slider("Jumlah klaster (k)", 2, 8, 4)
    g_sel = st.select_slider("Bobot γ", options=[0.25, 0.5, 1.0, 2.0], value=0.5,
                             help="γ menyeimbangkan bagian numerik dan kategorik pada jarak K-Prototypes. "
                                  "Nilai bawaan 0,5 untuk fitur numerik yang sudah distandardisasi.")
    n_init = st.select_slider("Jumlah inisialisasi (n_init)", options=[3, 5, 10], value=10,
                              help="Semakin besar, hasil lebih teliti tetapi lebih lama.")
    if st.button("Bentuk segmen", type="primary", width="stretch"):
        st.session_state["fit"] = {"k": k_sel, "gamma": g_sel, "n_init": n_init}
    st.caption("Pembentukan segmen butuh sekitar 1 menit; elbow dan silhouette lebih lama.")
    st.divider()
    st.caption("Assignment W13 · Data Mining and Visualization\n\nZahwa Erinda Putri")

# Segmen default (k=4, γ=0,5) langsung dibentuk saat dashboard dibuka,
# sehingga pengunjung tidak perlu menekan apa pun untuk melihat analisis.
st.session_state.setdefault("kd_on", 6)
st.session_state.setdefault("g_on", 4)
st.session_state.setdefault("med_on", True)
fit = st.session_state.get("fit") or {"k": 4, "gamma": 0.5, "n_init": 10}
seg = None
if fit:
    kp, labels = fit_final(P, sig, fit["k"], fit["gamma"], fit["n_init"])
    dseg, prof, cmap, avg = build_segments(df, labels)
    seg = {"kp": kp, "labels": labels, "d": dseg, "prof": prof, "cmap": cmap, "avg": avg, **fit}

# ----------------------------------------------------------------------------
# 6. Halaman
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><div class="stk">📡 📱 💖 ✨</div><h1>✨ Segmentasi Pelanggan Telco</h1>'
    '<p>Mengelompokkan pelanggan dengan K-Prototypes (data campuran numerik dan kategorik) '
    'untuk menemukan segmen berisiko churn dan menyusun strategi retensi.</p></div>', unsafe_allow_html=True)
st.write("")

tabs = st.tabs(["Ringkasan", "Data Cleaning", "EDA", "Menentukan k dan γ",
                "Segmen", "Pembanding K-Medoids", "Rekomendasi dan Kesimpulan", "Cek Pelanggan"])

# ------------------------------- Ringkasan ----------------------------------
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Pelanggan", f"{len(df):,}".replace(",", "."), border=True)
    c[1].metric("Tingkat churn", f"{churn_all:.1f}%", border=True)
    c[2].metric("Variabel klaster", f"{len(NUM) + len(CAT)}", f"{len(NUM)} numerik · {len(CAT)} kategorik", delta_color="off", border=True)
    c[3].metric("Segmen terbentuk", f"{seg['k']}" if seg else "-", border=True)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Alur analisis")
        st.markdown(
            "1. **Pembersihan data**: perbaikan tipe `TotalCharges`, penyatuan kategori, pengecekan outlier.\n"
            "2. **EDA**: sebaran variabel dan hubungannya dengan churn.\n"
            "3. **Standardisasi** tiga variabel numerik (z-score, simpangan baku populasi).\n"
            "4. **Menentukan k dan γ**: elbow, silhouette (jarak Gower), dan perbandingan γ.\n"
            "5. **Klaster akhir K-Prototypes**, profil segmen, dan tingkat churn tiap segmen.\n"
            "6. **Pembanding K-Medoids** dengan jarak Gower.\n"
            "7. **Rekomendasi retensi** dan kesimpulan.")
        st.info("Segmen sudah dibentuk dengan parameter bawaan (k = 4, γ = 0,5) sesuai notebook. Ubah parameter di sidebar lalu tekan **Bentuk segmen** untuk mencoba yang lain.")
    with right:
        st.subheader("Mengapa K-Prototypes?")
        st.write("Data memuat variabel numerik dan kategorik sekaligus. K-Means hanya untuk numerik dan K-Modes hanya untuk kategorik, "
                 "sehingga K-Prototypes dipakai: pusat klaster berupa rata-rata (numerik) dan modus (kategorik), dengan jarak")
        st.latex(r"d(x,q)=\sum_r (x_r-q_r)^2+\gamma\sum_s \delta(x_s,q_s)")

    if seg:
        st.subheader("Temuan utama")
        top = seg["prof"].iloc[0]
        st.success(
            f"Segmen paling berisiko: **{seg['prof'].index[0]}** dengan tingkat churn **{top['churn_persen']:.1f}%** "
            f"(rata-rata keseluruhan {seg['avg']:.1f}%). Segmen ini berisi {top['pct_pelanggan']:.1f}% pelanggan "
            f"tetapi menyumbang **{top['pct_dari_churn']:.1f}%** dari seluruh pelanggan yang churn.")

# ----------------------------- Data Cleaning --------------------------------
with tabs[1]:
    st.subheader("Kondisi data awal")
    c = st.columns(4)
    c[0].metric("Baris", rep["baris"], border=True)
    c[1].metric("Baris duplikat", rep["dup_baris"], border=True)
    c[2].metric("customerID duplikat", rep["dup_id"], border=True)
    c[3].metric("Missing value (isna)", rep["na"], border=True)
    st.write(f"Tipe awal `TotalCharges` adalah **{rep['tc_dtype']}** padahal isinya angka. "
             "Duplikat dan missing value tidak ada, jadi penyebabnya perlu diselidiki.")

    st.subheader("1. `TotalCharges`")
    n_gagal = len(rep["tc_gagal"])
    st.write(f"Saat dikonversi ke angka, **{n_gagal} nilai gagal**; nilai aslinya adalah {rep['tc_nilai']} (hanya spasi, bukan NaN), "
             "sehingga `isna()` tidak mendeteksinya. Semua baris itu memiliki `tenure` = 0, yaitu pelanggan baru yang belum pernah ditagih.")
    st.dataframe(rep["tc_gagal"], width="stretch", hide_index=True)
    st.write(f"Untuk baris lain, korelasi `TotalCharges` dengan `tenure × MonthlyCharges` adalah **{rep['tc_korelasi']:.3f}**, "
             "sehingga nilai kosong diisi **0** dan baris dipertahankan.")

    st.subheader("2. Konsistensi kategori")
    st.write("Kategori 'No phone service' (pada `MultipleLines`) dan 'No internet service' (pada enam kolom layanan internet) sudah "
             "terwakili oleh `PhoneService` dan `InternetService`, sehingga digabung menjadi 'No'. "
             "`SeniorCitizen` diubah dari 0/1 menjadi 'No'/'Yes' agar dibaca sebagai kategorik.")
    col = st.selectbox("Lihat kolom", LAYANAN)
    a, b = st.columns(2)
    a.caption("Sebelum")
    a.dataframe(pd.Series(rep["layanan_sebelum"][col], name="jumlah").to_frame(), width="stretch")
    b.caption("Sesudah")
    b.dataframe(df[col].value_counts().rename("jumlah").to_frame(), width="stretch")

    st.subheader("3. Pengecekan outlier (aturan IQR)")
    st.dataframe(rep["outlier"], width="stretch", hide_index=True)
    st.write("Tidak ada outlier menurut aturan IQR, sehingga rata-rata layak dipakai sebagai pusat klaster. "
             "`TotalCharges` agak miring ke kanan karena merupakan akumulasi tagihan, dan tidak ditransformasi.")
    st.download_button("Unduh data bersih (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "telco_clean.csv", "text/csv")

# ---------------------------------- EDA --------------------------------------
with tabs[2]:
    st.subheader("Proporsi churn")
    cc = df["Churn"].value_counts()
    f = px.pie(values=cc.values, names=cc.index, hole=.55, color=cc.index,
               color_discrete_map={"Yes": RED, "No": "#94a3b8"})
    f.update_traces(textinfo="label+percent")
    c1, c2 = st.columns([1, 2])
    c1.plotly_chart(fig_style(f, 300), width="stretch")
    c2.markdown(f"Dari {len(df):,} pelanggan, **{cc.get('No', 0):,}** masih berlangganan dan **{cc.get('Yes', 0):,}** "
                f"({churn_all:.1f}%) sudah berhenti. Data tidak seimbang namun tidak ekstrem. `Churn` tidak dipakai "
                "membentuk klaster, hanya untuk memprofilkan segmen.".replace(",", "."))

    st.subheader("Variabel numerik")
    v = st.selectbox("Pilih variabel", NUM, key="eda_num")
    split = st.checkbox("Pisahkan berdasarkan Churn", value=True)
    a, b = st.columns(2)
    fh = px.histogram(df, x=v, nbins=30, color="Churn" if split else None, marginal="box" if not split else None,
                      barmode="overlay", opacity=.7, color_discrete_map={"Yes": RED, "No": "#2563eb"},
                      title=f"Distribusi {v}")
    a.plotly_chart(fig_style(fh), width="stretch")
    fb = px.box(df, x="Churn", y=v, color="Churn", color_discrete_map={"Yes": RED, "No": "#2563eb"},
                title=f"{v} berdasarkan Churn")
    b.plotly_chart(fig_style(fb), width="stretch")
    st.dataframe(df[NUM].describe().round(2), width="stretch")

    st.subheader("Variabel kategorik")
    cv = st.selectbox("Pilih variabel", CAT, index=CAT.index("Contract"), key="eda_cat")
    a, b = st.columns(2)
    cnt = df[cv].value_counts().reset_index()
    cnt.columns = [cv, "jumlah"]
    a.plotly_chart(fig_style(px.bar(cnt, x=cv, y="jumlah", title=f"Jumlah pelanggan per {cv}", text="jumlah",
                                    color_discrete_sequence=["#2563eb"])), width="stretch")
    rate = (df.groupby(cv)["Churn"].apply(lambda s: (s == "Yes").mean() * 100).round(1)).reset_index()
    rate.columns = [cv, "churn (%)"]
    fr = px.bar(rate, x=cv, y="churn (%)", title=f"Tingkat churn per {cv} (%)", text="churn (%)",
                color_discrete_sequence=[RED])
    fr.add_hline(y=churn_all, line_dash="dash", annotation_text="rata-rata")
    b.plotly_chart(fig_style(fr), width="stretch")

    st.subheader("Korelasi variabel numerik")
    corr = df[NUM].corr().round(2)
    st.plotly_chart(fig_style(px.imshow(corr, text_auto=True, color_continuous_scale="Blues", zmin=-1, zmax=1), 360),
                    width="stretch")
    st.write("`tenure` dan `TotalCharges` berkorelasi kuat karena total tagihan adalah akumulasi tagihan bulanan "
             "selama masa berlangganan; `MonthlyCharges` dengan `tenure` hanya berkorelasi lemah.")

# ------------------------------ Menentukan k dan γ ---------------------------
with tabs[3]:
    st.subheader("Memilih jumlah klaster (k)")
    st.write("**Elbow** melihat kekompakan klaster lewat biaya (jumlah jarak pelanggan ke prototipe); "
             "k dipilih di tikungan kurva. **Silhouette** (jarak Gower, sampel 2.000 pelanggan) menilai kekompakan sekaligus "
             "keterpisahan klaster; k dipilih pada nilai tertinggi. Keduanya dipakai sebagai petunjuk, "
             "ditambah pertimbangan apakah segmennya bermakna secara bisnis.")
    kmax = st.slider("k maksimum", 4, 8, 6, key="kmax", help="Makin besar makin lama (bisa beberapa menit).")
    if st.button("Hitung elbow dan silhouette"):
        st.session_state["kd_on"] = kmax
    if st.session_state.get("kd_on"):
        km = st.session_state["kd_on"]
        el = calc_elbow(P, sig, km)
        si = calc_silhouette(P, sig, min(km, 6))
        a, b = st.columns(2)
        fe = go.Figure(go.Scatter(x=list(el), y=list(el.values()), mode="lines+markers"))
        fe.update_layout(title="Elbow K-Prototypes", xaxis_title="Jumlah klaster (k)", yaxis_title="Biaya")
        a.plotly_chart(fig_style(fe), width="stretch")
        fs = go.Figure(go.Scatter(x=list(si), y=list(si.values()), mode="lines+markers"))
        fs.update_layout(title="Silhouette (jarak Gower)", xaxis_title="Jumlah klaster (k)", yaxis_title="Silhouette")
        b.plotly_chart(fig_style(fs), width="stretch")
        tab = pd.DataFrame({"k": list(el), "biaya": [round(x, 1) for x in el.values()]})
        tab["penurunan biaya"] = (-tab["biaya"].diff()).round(1)
        tab["silhouette"] = [round(si[k], 3) if k in si else None for k in el]
        st.dataframe(tab, width="stretch", hide_index=True)
        best = max(si, key=si.get)
        st.info(f"Silhouette tertinggi pada k = {best} ({si[best]:.3f}), sedangkan tikungan elbow ada di kisaran k = 4 sampai 5. "
                "Semua nilai silhouette rendah (di bawah 0,3), artinya batas antarsegmen tidak tegas. "
                "k = 4 dipilih sebagai kompromi: masih di rentang elbow dan menghasilkan segmen yang lebih spesifik daripada k = 2.")

    st.subheader("Membandingkan bobot γ")
    st.write("γ mengatur seberapa besar pengaruh variabel kategorik dibanding numerik pada jarak. "
             "Nilai bawaan paket `kmodes` adalah 0,5 × rata-rata simpangan baku fitur numerik, sehingga 0,5 setelah standardisasi.")
    gk = st.slider("k untuk perbandingan γ", 2, 8, 4, key="gk")
    if st.button("Bandingkan γ"):
        st.session_state["g_on"] = gk
    if st.session_state.get("g_on"):
        gt = calc_gamma(P, sig, st.session_state["g_on"], (0.25, 0.5, 1.0, 2.0))
        st.dataframe(gt, width="stretch", hide_index=True)
        st.write("Jika ukuran klaster hampir sama untuk dua nilai γ, pengelompokan relatif stabil. Silhouette Gower condong naik pada γ besar "
                 "karena Gower memberi bobot sama pada tiap variabel (kategorik mendominasi), sehingga tidak otomatis berarti klaster lebih baik.")

# --------------------------------- Segmen ------------------------------------
with tabs[4]:
    if not seg:
        st.info("Tekan **Bentuk segmen** di sidebar untuk menjalankan K-Prototypes.")
    else:
        d, prof, cmap, avg = seg["d"], seg["prof"], seg["cmap"], seg["avg"]
        st.caption(f"Parameter aktif: k = {seg['k']}, γ = {seg['gamma']}, n_init = {seg['n_init']} · "
                   f"biaya akhir = {seg['kp'].cost_:,.1f}".replace(",", "."))
        if (seg["k"], seg["gamma"], seg["n_init"]) != (k_sel, g_sel, n_init):
            st.warning("Parameter di sidebar berbeda dari parameter aktif. Tekan **Bentuk segmen** untuk memperbarui.")

        cols = st.columns(len(prof))
        for col, (nm, r) in zip(cols, prof.iterrows()):
            col.metric(nm, f"{r['churn_persen']:.1f}% churn", f"{int(r['jumlah']):,} pelanggan".replace(",", "."),
                       delta_color="off", border=True)

        st.subheader("Ringkasan segmen")
        show = prof[["jumlah", "pct_pelanggan", "tenure", "MonthlyCharges", "TotalCharges",
                     "churn_persen", "pct_dari_churn", "risiko"]].round(1)
        show.columns = ["Jumlah", "% pelanggan", "tenure (rata-rata)", "MonthlyCharges (rata-rata)",
                        "TotalCharges (rata-rata)", "% churn di segmen", "% dari seluruh churn", "Risiko"]
        st.dataframe(show, width="stretch")

        a, b = st.columns(2)
        ch = prof["churn_persen"].sort_values()
        fc = go.Figure(go.Bar(x=ch.values, y=ch.index, orientation="h",
                              marker_color=[cmap[s] for s in ch.index],
                              text=[f"{v:.1f}%" for v in ch.values], textposition="outside"))
        fc.add_vline(x=avg, line_dash="dash", line_color="red", annotation_text=f"rata-rata {avg:.1f}%")
        fc.update_layout(title="Tingkat churn per segmen", xaxis_title="% churn")
        a.plotly_chart(fig_style(fc, 400), width="stretch")
        sh = prof["pct_dari_churn"].sort_values()
        fk = go.Figure(go.Bar(x=sh.values, y=sh.index, orientation="h",
                              marker_color=[cmap[s] for s in sh.index],
                              text=[f"{v:.1f}%" for v in sh.values], textposition="outside"))
        fk.update_layout(title="Kontribusi tiap segmen terhadap seluruh churn", xaxis_title="% dari seluruh pelanggan yang churn")
        b.plotly_chart(fig_style(fk, 400), width="stretch")

        st.subheader("Peta segmen")
        pilih = st.multiselect("Tampilkan segmen", list(prof.index), default=list(prof.index))
        dd = d[d["Segmen"].isin(pilih)]
        fsct = px.scatter(dd, x="tenure", y="MonthlyCharges", color="Segmen", color_discrete_map=cmap,
                          opacity=.55, hover_data=["Contract", "InternetService", "Churn"],
                          title="tenure vs MonthlyCharges")
        st.plotly_chart(fig_style(fsct, 480), width="stretch")
        st.caption("Sebagian titik bercampur karena klaster juga dibentuk oleh 16 variabel kategorik yang tidak tampak pada diagram ini.")

        st.subheader("Karakteristik kategorik tiap segmen")
        cv2 = st.selectbox("Pilih variabel kategorik", CAT, index=CAT.index("Contract"), key="seg_cat")
        ct = pd.crosstab(d["Segmen"], d[cv2], normalize="index").mul(100).round(1).reset_index().melt(
            id_vars="Segmen", var_name=cv2, value_name="persen")
        fst = px.bar(ct, x="persen", y="Segmen", color=cv2, orientation="h", barmode="stack",
                     title=f"Komposisi {cv2} per segmen (%)")
        st.plotly_chart(fig_style(fst, 360), width="stretch")
        with st.expander("Modus tiap variabel per segmen"):
            st.dataframe(d.groupby("Segmen")[CAT].agg(lambda s: s.mode()[0]).T, width="stretch")

        st.subheader("Jelajahi pelanggan")
        sel = st.selectbox("Segmen", ["Semua"] + list(prof.index))
        tbl = d if sel == "Semua" else d[d["Segmen"] == sel]
        out_cols = ["customerID", "Segmen", "Churn"] + NUM + CAT
        st.dataframe(tbl[out_cols], width="stretch", hide_index=True, height=300)
        st.download_button("Unduh data bersegmen (CSV)", d[out_cols].to_csv(index=False).encode("utf-8"),
                           "telco_segmented.csv", "text/csv")

# ----------------------------- Pembanding K-Medoids --------------------------
with tabs[5]:
    st.subheader("K-Medoids dengan jarak Gower")
    st.write("K-Medoids memakai **medoid** (pelanggan nyata) sebagai pusat klaster dan hanya memerlukan matriks jarak, "
             "sehingga dapat dipakai pada data campuran dengan **jarak Gower** (selisih ternormalisasi untuk numerik, "
             "ketidakcocokan untuk kategorik). Perbandingan dilakukan pada sampel acak 2.000 pelanggan agar komputasi PAM ringan.")
    if not seg:
        st.info("Bentuk segmen terlebih dahulu (sidebar) agar ada hasil K-Prototypes yang dibandingkan.")
    else:
        if st.button("Jalankan K-Medoids"):
            st.session_state["med_on"] = True
        if st.session_state.get("med_on"):
            try:
                key = f"{sig}-{seg['k']}-{seg['gamma']}-{seg['n_init']}"
                md = calc_medoids(P, seg["labels"], key, seg["k"])
            except ImportError:
                st.error("Paket `kmedoids` belum terpasang. Jalankan `pip install kmedoids`.")
                md = None
            if md:
                samp = df.iloc[P["idx"]].copy()
                samp["Medoid"] = md["labels"]
                c = st.columns(4)
                c[0].metric("Silhouette K-Medoids", f"{md['sil_med']:.3f}", border=True)
                c[1].metric("Silhouette K-Prototypes", f"{md['sil_kp']:.3f}", border=True)
                c[2].metric("ARI kedua metode", f"{md['ari']:.3f}", border=True)
                c[3].metric("Total biaya (TC)", f"{md['loss']:.1f}", border=True)
                a, b = st.columns(2)
                a.markdown("**Profil kelompok K-Medoids (sampel)**")
                pm = samp.groupby("Medoid").agg(jumlah=("customerID", "count"), tenure=("tenure", "mean"),
                                                MonthlyCharges=("MonthlyCharges", "mean"),
                                                churn_persen=("Churn", lambda s: (s == "Yes").mean() * 100)).round(1)
                a.dataframe(pm, width="stretch")
                b.markdown("**Medoid (pelanggan nyata)**")
                b.dataframe(samp.iloc[md["medoids"]][NUM + ["Contract", "InternetService"]], width="stretch")
                st.write("ARI mendekati 1 berarti dua pengelompokan identik dan mendekati 0 berarti hampir tidak sesuai. "
                         "Total biaya K-Medoids tidak dapat dibandingkan langsung dengan biaya K-Prototypes karena skala jaraknya berbeda. "
                         "Jarak Gower memberi bobot sama pada tiap variabel, sehingga lebih condong ke variabel kategorik.")

                st.subheader("Interpretasi perbandingan")
                top_med = pm["churn_persen"].max()
                if top_med >= 1.5 * churn_all:
                    konsis = (f"Salah satu kelompok K-Medoids juga memiliki churn tinggi ({top_med:.1f}% dibanding rata-rata sampel "
                              f"{(samp['Churn'] == 'Yes').mean() * 100:.1f}%), sehingga temuan utama bahwa ada kelompok pelanggan berisiko churn tinggi "
                              "konsisten pada kedua metode.")
                else:
                    konsis = ("Kelompok K-Medoids tidak menunjukkan satu kelompok dengan churn yang jauh di atas rata-rata, sehingga "
                              "temuan kelompok berisiko tinggi tidak sepenuhnya terulang pada metode pembanding.")
                st.markdown(
                    f"Silhouette K-Medoids ({md['sil_med']:.3f}) dan K-Prototypes ({md['sil_kp']:.3f}) sama-sama rendah, di bawah 0,25, "
                    "sehingga kedua metode menghasilkan klaster dengan struktur lemah dan batas antarsegmen tidak tegas. Selisih kecil itu tidak "
                    "dapat langsung dibaca sebagai K-Medoids lebih baik, karena K-Medoids dibentuk langsung dari jarak Gower sedangkan silhouette "
                    "juga dihitung dengan jarak Gower, sehingga penilaiannya cenderung menguntungkan K-Medoids. "
                    f"Nilai ARI sebesar {md['ari']:.3f} menunjukkan kemiripan kedua pengelompokan rendah sampai sedang "
                    "(1 berarti identik, 0 berarti seperti acak), sehingga pembagian pelanggan dipengaruhi oleh pilihan metode dan jarak. "
                    "Total biaya K-Medoids tidak dibandingkan dengan biaya K-Prototypes karena skala jaraknya berbeda.")
                st.markdown(
                    f"{konsis} K-Medoids dipakai sebagai pembanding, bukan pengganti. K-Prototypes tetap dipertahankan sebagai hasil utama "
                    "karena pusat klasternya (rata-rata dan modus) lebih mudah diinterpretasi pada data campuran.")

# ---------------------------- Rekomendasi dan Kesimpulan ----------------------
with tabs[6]:
    if not seg:
        st.info("Tekan **Bentuk segmen** di sidebar untuk menampilkan rekomendasi per segmen.")
    else:
        prof, avg = seg["prof"], seg["avg"]
        st.subheader("Rekomendasi retensi per segmen")
        st.caption("Rekomendasi adalah usulan berdasarkan profil segmen. Data ini menunjukkan hubungan, bukan sebab-akibat, "
                   "sehingga efektivitasnya perlu diuji lebih lanjut.")
        for nm, r in prof.iterrows():
            badge = {"Tinggi": "🔴", "Sedang": "🟠", "Rendah": "🟢"}[r["risiko"]]
            with st.expander(f"{badge} {nm} · churn {r['churn_persen']:.1f}% · {int(r['jumlah'])} pelanggan",
                             expanded=(nm == prof.index[0])):
                st.write(f"Rata-rata `tenure` {r['tenure']:.1f} bulan, `MonthlyCharges` {r['MonthlyCharges']:.1f}, "
                         f"`TotalCharges` {r['TotalCharges']:.1f}. Risiko churn: **{r['risiko']}**.")
                st.write(rekomendasi_teks(r))

        st.subheader("Kesimpulan")
        top = prof.iloc[0]
        st.markdown(
            f"Segmentasi memakai K-Prototypes karena data terdiri atas {len(NUM)} variabel numerik dan {len(CAT)} variabel kategorik. "
            f"Dengan k = {seg['k']} dan γ = {seg['gamma']}, terbentuk {seg['k']} segmen. "
            f"Segmen paling berisiko adalah **{prof.index[0]}** dengan churn {top['churn_persen']:.1f}% "
            f"(rata-rata keseluruhan {avg:.1f}%), berisi {top['pct_pelanggan']:.1f}% pelanggan dan menyumbang "
            f"{top['pct_dari_churn']:.1f}% dari seluruh pelanggan yang churn. Program retensi sebaiknya diprioritaskan pada segmen ini.")
        st.markdown(
            "**Keterbatasan.** Nilai silhouette rendah (di bawah 0,3) sehingga batas antarsegmen tidak tegas dan terdapat tumpang tindih; "
            "elbow dan silhouette memberi petunjuk berbeda sehingga pemilihan k dan γ melibatkan pertimbangan subjektif; "
            "dan hasil ini menunjukkan hubungan antara karakteristik pelanggan dan churn, bukan hubungan sebab-akibat.")

# ------------------------------- Cek Pelanggan --------------------------------
with tabs[7]:
    st.subheader("Cek segmen pelanggan")
    if not seg:
        st.info("Bentuk segmen terlebih dahulu (sidebar). Setelah itu kamu bisa memasukkan profil pelanggan "
                "dan melihat ia masuk ke segmen mana.")
    else:
        st.write("Masukkan profil pelanggan. Aplikasi menetapkannya ke segmen dengan prototipe terdekat "
                 "(variabel numerik distandardisasi dengan μ dan σ yang sama seperti data latih).")
        modes = {c: df[c].mode()[0] for c in CAT}
        with st.form("cek"):
            a, b = st.columns(2)
            ten = a.slider("tenure (bulan)", 0, 72, 12)
            mc = b.slider("MonthlyCharges", 18.0, 120.0, 70.0, 0.05)
            st.caption("TotalCharges diperkirakan sebagai tenure × MonthlyCharges.")
            grid = st.columns(4)
            vals = {}
            for i, c_ in enumerate(CAT):
                opts = sorted(df[c_].unique().tolist())
                vals[c_] = grid[i % 4].selectbox(c_, opts, index=opts.index(modes[c_]))
            ok = st.form_submit_button("Tentukan segmen", type="primary")
        if ok:
            row = pd.DataFrame([{**{"tenure": ten, "MonthlyCharges": mc, "TotalCharges": ten * mc}, **vals}])[NUM + CAT]
            row[NUM] = (row[NUM] - P["mu"]) / P["sd"]
            lab = int(seg["kp"].predict(row.to_numpy(dtype=object), categorical=P["cat_idx"])[0])
            nm = seg["d"].loc[seg["d"]["Cluster"] == lab, "Segmen"].iloc[0]
            r = seg["prof"].loc[nm]
            st.success(f"Pelanggan ini masuk ke segmen **{nm}** (risiko churn {r['risiko']}).")
            c = st.columns(3)
            c[0].metric("Churn rata-rata segmen", f"{r['churn_persen']:.1f}%", border=True)
            c[1].metric("Rata-rata keseluruhan", f"{seg['avg']:.1f}%", border=True)
            c[2].metric("Ukuran segmen", f"{int(r['jumlah'])}", border=True)
            st.write(rekomendasi_teks(r))
            st.caption("Ini penetapan segmen, bukan prediksi pasti bahwa pelanggan akan churn.")
