"""Platform Deteksi Dini Pneumonia Berbasis Siklus Napas.

Jalankan:  streamlit run app_platform.py   (atau klik dua kali buka_platform.bat)

Halaman 1  Modul Belajar  : judul, deskripsi, sinyal yang dipakai, alur, rincian tiap tahap, tanya-jawab.
Halaman 2  Uji Rekaman    : masukkan .wav, lalu saksikan sinyal diproses stasiun demi stasiun.

Semua perhitungan memakai fungsi yang sama dengan pipeline (folder napas/), jadi yang tampil di sini
adalah persis yang dihitung model.
"""
import inspect
import io
import json
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfreqz, welch
from sklearn.decomposition import PCA
from sklearn.svm import SVC

import platform_konten as K
from napas import config as C
from napas import tahap1_praproses as T1, tahap2_segmentasi as T2, tahap3_fitur as T3, tahap4_model as T4
from napas import tahap5_evaluasi as T5
from napas.tahap0_data import baca_wav, info_kauh

st.set_page_config(page_title="Deteksi Dini Pneumonia · Siklus Napas", page_icon="🫁", layout="wide",
                   initial_sidebar_state="collapsed")

# ===================================================================== warna & gaya
NAVY, INK, MUTED, GRID = "#0f172a", "#334155", "#64748b", "#e2e8f0"
TEAL, INDIGO, CORAL, AMBER, SKY, VIOLET = "#0d9488", "#4f46e5", "#e11d48", "#f59e0b", "#0ea5e9", "#8b5cf6"
SIKLUS_WARNA = ["#99f6e4", "#c7d2fe"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#cbd5e1",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eef2f7",
    "grid.linewidth": 0.8, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": NAVY, "axes.titlelocation": "left",
    "font.size": 9.5, "axes.axisbelow": True, "legend.frameon": False, "axes.prop_cycle": plt.cycler(color=[INDIGO, TEAL, CORAL, AMBER]),
})

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, [data-testid="stMetricValue"] {
  font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important; }
.stApp { background: #f6f8fc; }
.block-container { max-width: 1260px; padding-top: 3.6rem; padding-bottom: 4rem; }
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3 { color: #0f172a; letter-spacing: -0.01em; }

/* ---------- navigasi ---------- */
.brand { display:flex; align-items:center; gap:10px; font-weight:800; color:#0f172a; font-size:1.05rem; }
.brand .logo { width:34px; height:34px; border-radius:10px; display:grid; place-items:center;
  background: linear-gradient(135deg,#4f46e5,#0d9488); color:white; font-size:18px; }
.brand small { display:block; color:#64748b; font-weight:500; font-size:.72rem; }
div[data-testid="stButton"] > button { border-radius: 12px; font-weight: 700; padding: .55rem 1rem; }
div[data-testid="stButton"] > button[kind="primary"] { background: linear-gradient(135deg,#4f46e5,#0d9488); border: none; }

/* ---------- hero ---------- */
.hero { position:relative; overflow:hidden; border-radius:28px; padding:46px 50px 40px; color:white;
  background: radial-gradient(circle at 88% 20%, rgba(45,212,191,.35), transparent 40%),
              radial-gradient(circle at 10% 110%, rgba(129,140,248,.45), transparent 45%),
              linear-gradient(135deg,#0f172a 0%,#1e1b4b 55%,#134e4a 100%); }
.hero .eyebrow { color:#5eead4; }
.hero h1 { color:white; font-size:2.65rem; line-height:1.08; font-weight:800; margin:.35rem 0 .8rem; max-width:820px; }
.hero p { color:#cbd5e1; font-size:1.05rem; max-width:760px; line-height:1.6; }
.hero svg.gelombang { position:absolute; right:-20px; top:30px; width:46%; height:150px; opacity:.22; }
.chips { display:flex; flex-wrap:wrap; gap:8px; margin-top:20px; position:relative; }
.chip { background: rgba(255,255,255,.1); border:1px solid rgba(255,255,255,.18); color:#e2e8f0;
  padding:6px 13px; border-radius:999px; font-size:.82rem; font-weight:600; backdrop-filter: blur(4px); }
.chip b { color:white; }

/* ---------- judul seksi ---------- */
.eyebrow { text-transform:uppercase; letter-spacing:.14em; font-size:.72rem; font-weight:800; color:#0d9488; }
.sec { margin: 46px 0 14px; }
.sec h2 { font-size:1.7rem; font-weight:800; margin:.15rem 0 .3rem; }
.sec p { color:#475569; margin:0; max-width:820px; }

/* ---------- kartu ---------- */
.grid { display:grid; gap:14px; }
.g4 { grid-template-columns: repeat(4, minmax(0,1fr)); }
.g3 { grid-template-columns: repeat(3, minmax(0,1fr)); }
.g2 { grid-template-columns: repeat(2, minmax(0,1fr)); }
.g5 { grid-template-columns: repeat(5, minmax(0,1fr)); }
@media (max-width: 900px) { .g4,.g3,.g5 { grid-template-columns: repeat(2, minmax(0,1fr)); } }
.card { background:white; border:1px solid #e2e8f0; border-radius:18px; padding:18px 20px;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -18px rgba(15,23,42,.25); height:100%; }
.card .ik { font-size:1.6rem; }
.card h4 { margin:.35rem 0 .3rem; font-size:1.02rem; font-weight:800; color:#0f172a; }
.card p { margin:0; color:#475569; font-size:.9rem; line-height:1.55; }
.stat { background:white; border:1px solid #e2e8f0; border-radius:18px; padding:16px 18px; }
.stat .v { font-size:1.75rem; font-weight:800; color:#0f172a; line-height:1.1; }
.stat .l { color:#64748b; font-size:.8rem; font-weight:600; }
.stat.aksen { background: linear-gradient(135deg,#fff1f2,#ffe4e6); border-color:#fecdd3; }
.stat.aksen .v { color:#be123c; }

/* ---------- anatomi nama file ---------- */
.anatomi { display:flex; flex-wrap:wrap; gap:6px; align-items:flex-end; font-family: ui-monospace, Consolas, monospace; }
.anatomi .bag { text-align:center; }
.anatomi .kode { padding:8px 12px; border-radius:10px; font-weight:800; font-size:1.05rem; color:white; }
.anatomi .ket { font-family:'Plus Jakarta Sans',sans-serif; font-size:.72rem; color:#475569; margin-top:5px; font-weight:600; }

/* ---------- flow ---------- */
.flow { display:flex; align-items:stretch; gap:0; overflow-x:auto; padding:6px 2px 12px; }
.node { flex: 1 0 128px; background:white; border:1px solid #e2e8f0; border-radius:18px; padding:14px 12px;
  text-align:center; box-shadow: 0 8px 24px -20px rgba(15,23,42,.4); position:relative; }
.node .n { position:absolute; top:-10px; left:50%; transform:translateX(-50%); background:#0f172a; color:white;
  font-size:.68rem; font-weight:800; padding:2px 9px; border-radius:999px; }
.node .ik { font-size:1.7rem; margin-top:4px; }
.node b { display:block; font-size:.88rem; color:#0f172a; margin-top:4px; }
.node span { display:block; font-size:.72rem; color:#64748b; margin-top:3px; line-height:1.35; }
.node.on { border:2px solid #4f46e5; background: linear-gradient(180deg,#eef2ff,#ffffff); }
.panah { flex: 0 0 26px; display:grid; place-items:center; color:#94a3b8; font-size:1.2rem; font-weight:800; }

/* ---------- detail tahap ---------- */
.tahap-head { display:flex; gap:16px; align-items:center; background:white; border:1px solid #e2e8f0;
  border-radius:20px; padding:18px 22px; margin-bottom:12px; }
.tahap-head .bulat { width:58px; height:58px; border-radius:16px; display:grid; place-items:center; font-size:1.8rem;
  background: linear-gradient(135deg,#eef2ff,#ccfbf1); }
.tahap-head h3 { margin:0; font-size:1.35rem; font-weight:800; }
.tahap-head p { margin:2px 0 0; color:#64748b; font-size:.88rem; }
.kotak { border-radius:16px; padding:14px 18px; margin-bottom:10px; }
.kotak h5 { margin:0 0 4px; font-size:.78rem; text-transform:uppercase; letter-spacing:.1em; font-weight:800; }
.kotak p, .kotak li { margin:0; font-size:.92rem; line-height:1.6; color:#1e293b; }
.kotak ol { margin:4px 0 0; padding-left:20px; }
.apa { background:#eef2ff; } .apa h5 { color:#4338ca; }
.kenapa { background:#f0fdfa; } .kenapa h5 { color:#0f766e; }
.bagaimana { background:white; border:1px solid #e2e8f0; } .bagaimana h5 { color:#0f172a; }
.hitung { background:#fffbeb; border:1px dashed #fbbf24; } .hitung h5 { color:#b45309; }
.param { width:100%; border-collapse:collapse; font-size:.86rem; background:white; border-radius:14px; overflow:hidden; }
.param th { text-align:left; background:#0f172a; color:white; padding:9px 12px; font-weight:700; }
.param td { padding:9px 12px; border-bottom:1px solid #eef2f7; vertical-align:top; color:#1e293b; }
.param td:first-child { font-weight:700; white-space:nowrap; }
.param td:nth-child(2) { font-family: ui-monospace, Consolas, monospace; color:#4338ca; min-width:120px; }
.kode-file { display:inline-block; font-family: ui-monospace, Consolas, monospace; font-size:.8rem; background:#0f172a;
  color:#a5f3fc; padding:4px 10px; border-radius:8px; }

/* ---------- tracker (cuci mobil) ---------- */
.track { display:flex; gap:6px; background:white; border:1px solid #e2e8f0; border-radius:20px; padding:12px; overflow-x:auto; }
.stn { flex:1 0 92px; text-align:center; border-radius:14px; padding:9px 6px; font-size:.72rem; font-weight:700; color:#94a3b8;
  background:#f8fafc; border:1px solid #eef2f7; position:relative; }
.stn .ik { font-size:1.35rem; display:block; filter: grayscale(1); opacity:.55; }
.stn.done { background:#f0fdfa; color:#0f766e; border-color:#99f6e4; }
.stn.done .ik { filter:none; opacity:1; }
.stn.done::after { content:"✓"; position:absolute; top:4px; right:8px; color:#0d9488; font-weight:900; }
.stn.aktif { background: linear-gradient(135deg,#4f46e5,#0d9488); color:white; border-color:transparent;
  box-shadow: 0 10px 24px -12px rgba(79,70,229,.8); animation: denyut 1.2s ease-in-out infinite; }
.stn.aktif .ik { filter:none; opacity:1; }
@keyframes denyut { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-3px); } }

.stasiun-head { display:flex; align-items:center; gap:12px; }
.stasiun-head .no { background:#0f172a; color:white; font-weight:800; border-radius:10px; padding:4px 10px; font-size:.8rem; }
.stasiun-head h3 { margin:0; font-size:1.2rem; font-weight:800; }
.stasiun-head .sub { color:#64748b; font-size:.86rem; }
.log { font-family: ui-monospace, Consolas, monospace; font-size:.8rem; background:#0f172a; color:#a7f3d0;
  border-radius:12px; padding:10px 14px; line-height:1.6; }
.log .r { color:#fda4af; } .log .k { color:#fde68a; }

/* ---------- hasil ---------- */
.hasil { border-radius:24px; padding:28px 32px; color:white; }
.hasil.ya { background: linear-gradient(135deg,#881337,#e11d48); }
.hasil.tidak { background: linear-gradient(135deg,#134e4a,#0d9488); }
.hasil .big { font-size:3rem; font-weight:800; line-height:1; }
.hasil p { color: rgba(255,255,255,.88); margin:.4rem 0 0; }
.meter { height:16px; border-radius:999px; background: linear-gradient(90deg,#14b8a6,#facc15 50%,#e11d48); position:relative; }
.meter .jarum { position:absolute; top:-6px; width:4px; height:28px; background:#0f172a; border-radius:3px; }
.cta { border-radius:24px; padding:30px 34px; background: linear-gradient(135deg,#eef2ff,#ccfbf1); border:1px solid #c7d2fe; }
.cta h3 { margin:0 0 6px; font-weight:800; }
.catatan { font-size:.8rem; color:#64748b; }
div[data-testid="stExpander"] details { border-radius:14px; background:white; }

/* ---------- cara pakai ---------- */
.carapakai { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:10px; margin: 4px 0 16px; }
.cp { display:flex; gap:10px; align-items:flex-start; background:white; border:1px dashed #c7d2fe; border-radius:14px; padding:10px 12px; }
.cp b { display:block; font-size:.86rem; color:#0f172a; }
.cp small { color:#64748b; font-size:.76rem; line-height:1.35; display:block; margin-top:2px; }
.cpn { flex:0 0 26px; height:26px; border-radius:50%; background:#4f46e5; color:white; display:grid; place-items:center;
  font-weight:800; font-size:.8rem; }
@media (max-width: 900px) { .carapakai { grid-template-columns: repeat(2, minmax(0,1fr)); } }

/* ---------- fase & simpul alur (bisa diklik) ---------- */
.fase { border-top:4px solid var(--w); background: color-mix(in srgb, var(--w) 7%, white); border-radius:12px;
  padding:7px 10px; margin-bottom:8px; height:62px; overflow:hidden; }
.fase span { font-size:.64rem; font-weight:800; letter-spacing:.12em; color:var(--w); }
.fase b { display:block; font-size:.82rem; color:#0f172a; line-height:1.2; }
.fase small { display:block; font-size:.7rem; color:#64748b; line-height:1.3; margin-top:2px; }
[class*="st-key-node_"] { background:white; border:1px solid #e2e8f0; border-radius:16px; padding:8px 6px 8px; min-height:128px;
  position:relative; gap:4px !important; box-shadow: 0 6px 18px -16px rgba(15,23,42,.5); transition: all .15s ease; }
[class*="st-key-node_"]:hover { transform: translateY(-2px); border-color:#a5b4fc; box-shadow: 0 12px 24px -16px rgba(79,70,229,.6); }
[class*="st-key-node_"][class*="_on"] { border:2px solid #4f46e5; background: linear-gradient(180deg,#eef2ff,#fff); }
[class*="st-key-node_"]:not([class*="_end"])::after { content:"➜"; position:absolute; right:-14px; top:40%;
  color:#94a3b8; font-size:.95rem; z-index:2; }
[class*="st-key-node_"] div[data-testid="stButton"] > button { padding:.35rem .3rem; font-size:.8rem; min-height:0;
  border-radius:10px; line-height:1.15; }
.nodetop { display:flex; justify-content:space-between; align-items:center; padding:0 4px; }
.nno { font-size:.66rem; font-weight:800; color:white; background:var(--w); border-radius:999px; padding:1px 7px; }
.nik { font-size:1.45rem; }
.nsub { text-align:center; font-size:.68rem; color:#64748b; line-height:1.25; padding:0 2px; }

/* ---------- panel detail ---------- */
.st-key-panel_tahap { background:white; border:1px solid #e2e8f0; border-radius:22px; padding:20px 22px 14px;
  box-shadow: 0 14px 40px -30px rgba(15,23,42,.45); }
.detail-head { display:flex; gap:16px; align-items:center; position:relative; padding-bottom:14px; }
.dh-ik { flex:0 0 64px; height:64px; border-radius:18px; display:grid; place-items:center; font-size:2rem;
  background: color-mix(in srgb, var(--w) 14%, white); }
.dh-meta { font-size:.68rem; font-weight:800; letter-spacing:.12em; color:var(--w); }
.dh-teks h3 { margin:.1rem 0 .2rem; font-size:1.5rem; font-weight:800; }
.dh-teks p { margin:0; color:#334155; font-size:.98rem; line-height:1.55; max-width:900px; }
.dh-fase { margin-top:6px; font-size:.78rem; color:#64748b; }
.dh-prog { position:absolute; left:0; right:0; bottom:0; height:5px; background:#eef2f7; border-radius:9px; overflow:hidden; }
.dh-prog div { height:100%; background: var(--w); border-radius:9px; }
.io { display:flex; align-items:stretch; gap:8px; margin:14px 0 6px; }
.io-box { flex:1; border:1px solid #e2e8f0; background:#f8fafc; border-radius:14px; padding:10px 14px; }
.io-box small { display:block; font-size:.64rem; font-weight:800; letter-spacing:.12em; color:#64748b; }
.io-box b { font-size:.9rem; color:#0f172a; }
.io-proses { background: color-mix(in srgb, var(--w) 9%, white); border-color: color-mix(in srgb, var(--w) 35%, white); }
.io-proses .kode-file { display:block; width:max-content; margin-top:6px; font-size:.7rem; }
.io-arrow { display:grid; place-items:center; color:#94a3b8; font-weight:800; font-size:1.3rem; }
.analogi { background: linear-gradient(135deg,#fef3c7,#fffbeb); } .analogi h5 { color:#b45309; }
.perhatikan { background:#eff6ff; border-left:4px solid #3b82f6; border-radius:12px; padding:10px 16px; margin:6px 0 12px; }
.perhatikan b { color:#1d4ed8; font-size:.85rem; }
.perhatikan ul { margin:4px 0 0; padding-left:18px; } .perhatikan li { font-size:.88rem; color:#1e293b; line-height:1.55; }
.stat.mini { padding:10px 14px; } .stat.mini .v { font-size:1.2rem; margin:2px 0; }
.titik { text-align:center; color:#4f46e5; letter-spacing:6px; font-size:.9rem; padding-top:8px; }
.st-key-peraga { background:white; border:1px solid #e2e8f0; border-radius:16px; padding:10px 16px 4px; margin-bottom:14px; }
@media (max-width: 900px) { .io { flex-direction:column; } .io-arrow { transform: rotate(90deg); } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

GELOMBANG_SVG = """<svg class="gelombang" viewBox="0 0 600 160" preserveAspectRatio="none">
<polyline fill="none" stroke="#5eead4" stroke-width="2" points="{}"/></svg>"""


def _titik_gelombang():
    rng = np.random.default_rng(3)
    t = np.linspace(0, 1, 600)
    y = np.sin(2 * np.pi * 3 * t) ** 2 * (0.6 + 0.4 * rng.standard_normal(600) * 0.3)
    for c in (0.18, 0.21, 0.52, 0.55, 0.86):
        y[int(c * 600)] += 1.3
    y = 80 - 55 * y * np.sign(np.sin(2 * np.pi * 37 * t))
    return " ".join(f"{i},{v:.1f}" for i, v in enumerate(y))


# ===================================================================== utilitas
def tipis(t, y, maks=5000):
    """Kurangi titik untuk digambar (min-max per kelompok) agar grafik ringan tapi lonjakan tetap terlihat."""
    n = len(y)
    if n <= maks:
        return t, y
    k = int(np.ceil(n / (maks // 2)))
    m = n // k * k
    yy = y[:m].reshape(-1, k)
    tt = t[:m].reshape(-1, k)[:, 0]
    return np.repeat(tt, 2), np.column_stack([yy.min(1), yy.max(1)]).ravel()


def gambar(ph, fig):
    (ph or st).pyplot(fig, clear_figure=True)
    plt.close(fig)


def sec(eyebrow, judul, teks=""):
    st.markdown(f'<div class="sec"><div class="eyebrow">{eyebrow}</div><h2>{judul}</h2><p>{teks}</p></div>',
                unsafe_allow_html=True)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def ribu(n):
    return f"{int(n):,}".replace(",", ".")


def angka(v, d=2):
    return f"{v:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def baca_anotasi4(teks):
    """Anotasi ICBHI: mulai, selesai, crackle, wheeze. Kolom 3-4 boleh tidak ada."""
    out = []
    for b in teks.splitlines():
        p = b.split()
        if len(p) >= 2:
            try:
                out.append((float(p[0]), float(p[1]),
                            int(p[2]) if len(p) > 2 else None, int(p[3]) if len(p) > 3 else None))
            except ValueError:
                continue
    return out


def stem_asli(nama):
    stem = nama.rsplit(".", 1)[0]
    for awalan in ("Pneumonia_", "Healthy_"):
        stem = stem.removeprefix(awalan)
    return stem


def info_nama(nama):
    """Pecah nama file ICBHI (pasien_rekaman_lokasi_mode_alat) atau KAUH (EP41_pneumonia,Crep,P R M,51,M)."""
    stem = stem_asli(nama)
    k = info_kauh(stem + ".wav")
    if k:
        return {"pasien": k["pasien"], "rekaman": stem.split("_")[0], "lokasi": k["lokasi"] or "–",
                "mode": f"mode {k['mode']}", "alat": "Littmann 3200 (KAUH)", "sumber": "KAUH",
                "diagnosis": k["diagnosis"]}
    p = stem.split("_")
    if len(p) == 5 and p[0].isdigit():
        return {"pasien": p[0], "rekaman": p[1], "lokasi": K.LOKASI.get(p[2], p[2]), "mode": K.MODE.get(p[3], p[3]),
                "alat": p[4], "sumber": "ICBHI"}
    return None


# ===================================================================== sumber daya
@st.cache_resource
def sumber_daya():
    d = C.AKAR / "hasil"
    if not (d / "4_model" / "model.pkl").exists():
        d = C.AKAR / "hasil_uji"
    out = {"dir": d}
    out["ringkasan"] = json.loads((d / "ringkasan.json").read_text(encoding="utf-8"))
    out["v2"] = out["ringkasan"].get("versi", 1) >= 2
    for kunci, path in (("inventaris", "0_data/inventaris.csv"), ("skor", "5_evaluasi/skor_per_pasien.csv"),
                        ("skor_rek", "5_evaluasi/skor_per_rekaman.csv"),
                        ("fitur", "3_fitur/fitur_per_rekaman.csv" if out["v2"] else "3_fitur/fitur_per_pasien.csv")):
        p = d / path
        out[kunci] = pd.read_csv(p, dtype={"pasien": str}) if p.exists() else None
    out["loso_rek"] = ({str(a): float(b) for a, b in zip(out["skor_rek"]["rekaman"], out["skor_rek"]["f_loso"])}
                       if out["skor_rek"] is not None else {})
    with open(d / "4_model" / "model.pkl", "rb") as f:   # dibuat run_pipeline.py di folder ini sendiri
        model = pickle.load(f)
    fit = out["fitur"]
    if not isinstance(model[-1], SVC):
        # hasil lama masih menyimpan model lain: latih ulang SVM dari fitur per pasien (sama seperti run_pipeline.py)
        if fit is None:
            raise FileNotFoundError("fitur_per_pasien.csv")
        model = T4.buat_model("SVM").fit(fit[T3.NAMA_RINGKAS].to_numpy(), fit["pneumonia"].to_numpy())
        out["dilatih_ulang"] = True
    out["model"] = model
    # hanya SVM yang ditampilkan
    r = out["ringkasan"]
    r["model"] = {k: v for k, v in r["model"].items() if k == "SVM"}
    if r.get("satu_alat"):
        r["satu_alat"]["model"] = {k: v for k, v in r["satu_alat"]["model"].items() if k == "SVM"}
    if fit is not None:
        Xs = model[0].transform(fit[T3.NAMA_RINGKAS].to_numpy())
        out["pca"] = PCA(2, random_state=0).fit(Xs)
        out["latih_2d"] = out["pca"].transform(Xs)
        out["latih_y"] = fit["pneumonia"].to_numpy()
        out["latih_id"] = fit["pasien"].astype(str).to_numpy()
        out["latih_grup"] = out["latih_id"]
        out["latih_sumber"] = fit["sumber"].to_numpy() if "sumber" in fit else np.array(["ICBHI"] * len(fit))
    return out


@st.cache_data(show_spinner=False)
def analisis(data: bytes, teks_anotasi: str | None):
    """Seluruh pipeline untuk satu rekaman. Mengembalikan semua hasil antara untuk ditampilkan."""
    fs, x = baca_wav(io.BytesIO(data))
    H = {"fs": fs, "x": x, "durasi": len(x) / fs}
    r = T1.resample(x, fs)
    bp = T1.bandpass(r)
    z = T1.zscore(bp)
    H.update(r=r, bp=bp, z=z, mu=float(bp.mean()), sd=float(bp.std()))
    H["waktu_e"], H["e"] = T2.envelope(z)
    H["auto"] = T2.segmentasi(z)
    anot = baca_anotasi4(teks_anotasi) if teks_anotasi else []
    if anot:
        H["siklus"] = [(a, b) for a, b, _, _ in anot]
        H["ahli"] = [c for _, _, c, _ in anot]
        H["otomatis"] = False
    else:
        H["siklus"] = T2.siklus_otomatis(z)
        H["ahli"] = [None] * len(H["siklus"])
        H["otomatis"] = True
    baris, crk, dipakai = [], [], []
    for a, b in H["siklus"]:
        pot = z[int(a * C.FS):int(b * C.FS)]
        if len(pot) >= C.SIKLUS_MIN * C.FS:
            f = T3.fitur_siklus(pot)
            baris.append(f)
            crk.append([a + t for t in T2.deteksi_crackle(pot)])
            dipakai.append(True)
        else:
            crk.append([])
            dipakai.append(False)
    H["crackle"], H["dipakai"] = crk, dipakai
    H["F"] = pd.DataFrame(baris, columns=C.NAMA_FITUR)
    if len(baris):
        H["vektor"] = T3.ringkas(H["F"].to_numpy())
    return H


@st.cache_data(show_spinner=False)
def baca_contoh(nama):
    p = C.AKAR / "contoh" / nama
    t = p.with_suffix(".txt")
    return p.read_bytes(), (t.read_text() if t.exists() else None)


def keputusan(H):
    """Rincian SVM untuk rekaman ini. D['f'] = nilai keputusan, sama dengan model.decision_function."""
    sd = sumber_daya()
    D = T4.rincian_keputusan(sd["model"], H["vektor"])
    ids = sd.get("latih_id")
    D["pasien"] = ids[D["indeks"]] if ids is not None else np.array([f"#{i}" for i in D["indeks"]])
    if "pca" in sd:
        D["xy"] = sd["pca"].transform(D["z"][None, :])[0]
    return D


# ===================================================================== navigasi
if "halaman" not in st.session_state:
    st.session_state.halaman = "modul"


def ke(h):
    st.session_state.halaman = h


kiri, _, n1, n2 = st.columns([3.2, 1.2, 1.3, 1.3], vertical_alignment="center")
kiri.markdown('<div class="brand"><div class="logo">🫁</div><div>SinyalBio Pneumonia'
              '<small>Deteksi dini berbasis siklus napas</small></div></div>', unsafe_allow_html=True)
n1.button("📘 Modul Belajar", width="stretch", on_click=ke, args=("modul",),
          type="primary" if st.session_state.halaman == "modul" else "secondary")
n2.button("🧪 Uji Rekaman", width="stretch", on_click=ke, args=("uji",),
          type="primary" if st.session_state.halaman == "uji" else "secondary")

try:
    SD = sumber_daya()
except FileNotFoundError:
    st.error("Model belum ada. Jalankan MULAI.bat menu 3 (data ICBHI) atau menu 4 (sintetis) terlebih dahulu.")
    st.stop()
RK = SD["ringkasan"]
if RK.get("sintetis"):
    st.warning("Model dibuat dari data SINTETIS (uji instalasi). Angka tidak punya arti klinis.")


# ===================================================================== grafik modul
def fig_data(H):
    fig, ax = plt.subplots(figsize=(11, 3.1))
    t = np.arange(len(H["x"])) / H["fs"]
    ax.plot(*tipis(t, H["x"]), color=INK, lw=0.5)
    for i, ((a, b), c) in enumerate(zip(H["siklus"], H["ahli"])):
        ax.axvspan(a, b, color=SIKLUS_WARNA[i % 2], alpha=0.55, lw=0)
        ax.text((a + b) / 2, 1.02, f"S{i + 1}", ha="center", va="bottom", fontsize=8, color=NAVY, fontweight="bold",
                transform=ax.get_xaxis_transform())
        if c:
            ax.text((a + b) / 2, 0.9, "● crackle (ahli)", ha="center", fontsize=7.5, color=CORAL,
                    transform=ax.get_xaxis_transform())
    ax.set_xlabel("waktu (detik)")
    ax.set_ylabel("amplitudo")
    ax.set_title("Rekaman asli + batas siklus dari anotasi (warna berselang)", pad=14)
    ax.set_xlim(0, t[-1])
    fig.tight_layout()
    return fig


def fig_praproses(H):
    fig = plt.figure(figsize=(11, 6.4))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.3)
    # spektrum sebelum vs sesudah
    a1 = fig.add_subplot(gs[0, :])
    f0, p0 = welch(H["r"], fs=C.FS, nperseg=1024)
    f1, p1 = welch(H["bp"], fs=C.FS, nperseg=1024)
    a1.semilogy(f0, p0, color="#94a3b8", lw=1.2, label="sesudah resampling (sebelum filter)")
    a1.semilogy(f1, p1 + 1e-12, color=INDIGO, lw=1.6, label="sesudah band-pass")
    a1.axvspan(*C.BAND, color=TEAL, alpha=0.12, label="pita yang diloloskan 50–500 Hz")
    a2r = a1.twinx()
    sos = butter(4, C.BAND, btype="bandpass", fs=C.FS, output="sos")
    w, h = sosfreqz(sos, worN=2048, fs=C.FS)
    a2r.plot(w, np.abs(h) ** 2, color=TEAL, lw=1.4, ls="--", label="|H(f)|² filtfilt")
    a2r.set_ylim(0, 1.15)
    a2r.set_ylabel("penguatan filter", color=TEAL)
    a2r.grid(False)
    a2r.spines["right"].set_visible(True)
    a1.set_xlim(0, 2000)
    a1.set_xlabel("frekuensi (Hz)")
    a1.set_ylabel("daya (log)")
    a1.set_title("Spektrum daya: yang di luar 50–500 Hz ditekan")
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2r.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    # zoom waktu
    a3 = fig.add_subplot(gs[1, 0])
    i0 = int(len(H["r"]) * 0.4)
    seg = slice(i0, i0 + int(0.25 * C.FS))
    tt = np.arange(len(H["r"]))[seg] / C.FS
    a3.plot(tt, H["r"][seg] / (np.abs(H["r"][seg]).max() + 1e-12), color="#94a3b8", lw=0.9, label="sebelum")
    a3.plot(tt, H["bp"][seg] / (np.abs(H["bp"][seg]).max() + 1e-12), color=INDIGO, lw=1.1, label="sesudah filter")
    a3.set_title("Zoom 250 ms", fontsize=10)
    a3.set_xlabel("detik")
    a3.legend(fontsize=8, loc="lower right")
    # histogram z
    a4 = fig.add_subplot(gs[1, 1])
    a4.hist(H["bp"], bins=80, color="#94a3b8")
    a4.set_title(f"Sebelum z-score\nμ={H['mu']:.4f}, σ={H['sd']:.4f}", fontsize=10)
    a4.set_xlabel("amplitudo")
    a5 = fig.add_subplot(gs[1, 2])
    a5.hist(H["z"], bins=80, color=TEAL)
    a5.set_title("Sesudah z-score\nμ=0, σ=1", fontsize=10)
    a5.set_xlabel("z")
    return fig


def fig_segmentasi(H):
    fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
    t = np.arange(len(H["z"])) / C.FS
    ax[0].plot(*tipis(t, H["z"]), color=INK, lw=0.4)
    for i, (a, b) in enumerate(H["siklus"]):
        ax[0].axvspan(a, b, color=SIKLUS_WARNA[i % 2], alpha=0.6, lw=0)
    ax[0].set_title("Sinyal bersih (z-score) dan siklus napas")
    k = 40
    e = H["e"]
    halus = np.convolve(np.pad(e, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    lo, hi = np.percentile(halus, [5, 95])
    ax[1].plot(H["waktu_e"], e, color="#cbd5e1", lw=0.6, label="garis energi (20 ms)")
    ax[1].plot(H["waktu_e"], halus, color=INDIGO, lw=1.6, label="dihaluskan 200 ms")
    ax[1].axhline(lo + 0.5 * (hi - lo), color=CORAL, ls="--", lw=1.2, label="ambang P5 + 0,5(P95 − P5)")
    for a, b in H["auto"]:
        ax[1].axvspan(a, b, ymin=0, ymax=0.06, color=TEAL)
    ax[1].set_title("Garis energi → bagian beraliran udara (pita hijau di bawah = deteksi otomatis)")
    ax[1].set_xlabel("waktu (detik)")
    ax[1].set_ylabel("log var")
    ax[1].legend(fontsize=8, loc="upper right", ncol=3)
    ax[1].set_xlim(0, t[-1])
    fig.tight_layout()
    return fig


def fig_crackle(H, i=None, kali=C.CRACKLE_KALI):
    if i is None:
        i = int(np.argmax([len(c) for c in H["crackle"]]))
    a, b = H["siklus"][i]
    pot = H["z"][int(a * C.FS):int(b * C.FS)]
    t = a + np.arange(len(pot)) / C.FS
    env = T2.energi_pendek(pot)
    lok = median_filter(env, int(0.1 * C.FS))
    fig = plt.figure(figsize=(11, 5.2))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.28)
    a1 = fig.add_subplot(gs[0, :])
    a1.plot(t, pot, color=INK, lw=0.5)
    for c in H["crackle"][i]:
        a1.axvline(c, color=CORAL, lw=1, alpha=0.8)
    a1.set_title(f"Siklus {i + 1} ({a:.2f}–{b:.2f} s): garis merah = dugaan crackle ({len(H['crackle'][i])})")
    a2 = fig.add_subplot(gs[1, :2])
    a2.plot(t, env, color=INDIGO, lw=0.9, label="energi pendek e (5 ms)")
    a2.plot(t, kali * lok, color=AMBER, lw=1.4, label=f"{kali:g} × median 100 ms")
    a2.axhline(1, color=MUTED, ls=":", lw=1, label="batas mutlak 1")
    for c in H["crackle"][i]:
        a2.plot(c, env[min(int((c - a) * C.FS), len(env) - 1)], "v", color=CORAL, ms=7)
    a2.set_title("Aturan: e > 3 × latar dan e > 1")
    a2.set_xlabel("waktu (detik)")
    a2.legend(fontsize=7.5, loc="upper right")
    a3 = fig.add_subplot(gs[1, 2])
    if H["crackle"][i]:
        c = H["crackle"][i][0]
        j = int((c - a) * C.FS)
        s = slice(max(j - 80, 0), j + 80)
        a3.plot((np.arange(len(pot))[s] - j) / C.FS * 1000, pot[s], color=CORAL, lw=1.2)
        a3.set_title("Zoom 40 ms satu crackle")
        a3.set_xlabel("ms dari puncak")
    else:
        a3.text(0.5, 0.5, "tidak ada crackle\ndi siklus ini", ha="center", va="center", transform=a3.transAxes)
        a3.set_axis_off()
    return fig


def fig_fitur(H, i=0):
    a, b = H["siklus"][i]
    pot = H["z"][int(a * C.FS):int(b * C.FS)]
    f, p = T3.spektrum(pot)
    c = T3.centroid(f, p)
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for (lo, hi), w in zip(((50, 150), (150, 300), (300, 500)), ("#e0e7ff", "#ccfbf1", "#ffe4e6")):
        ax.axvspan(lo, hi, color=w, alpha=0.9, lw=0)
        frac = p[(f >= lo) & (f < hi if hi < 500 else f <= hi)].sum() / p.sum()
        ax.text((lo + hi) / 2, 0.92, f"{lo}–{hi} Hz\n{frac:.0%} daya", ha="center", va="top", fontsize=8.5,
                transform=ax.get_xaxis_transform(), color=NAVY, fontweight="bold")
    ax.fill_between(f, p, color=INDIGO, alpha=0.25)
    ax.plot(f, p, color=INDIGO, lw=1.6)
    ax.axvline(c, color=CORAL, ls="--", lw=1.4)
    ax.text(c, 0.55, f"  centroid {c:.0f} Hz", color=CORAL, transform=ax.get_xaxis_transform(), fontweight="bold")
    fp = f[np.argmax(p)]
    ax.plot(fp, p.max(), "o", color=AMBER, ms=8)
    ax.annotate(f"puncak {fp:.0f} Hz", (fp, p.max()), xytext=(8, -4), textcoords="offset points", color="#b45309",
                fontweight="bold")
    ax.set_xlim(50, 500)
    ax.set_xlabel("frekuensi (Hz)")
    ax.set_ylabel("daya")
    ax.set_title(f"Spektrum Welch siklus {i + 1}")
    fig.tight_layout()
    return fig


def fig_peta(D=None, ax=None):
    """Peta 2D (PCA) semua pasien latih; vektor pendukung dilingkari; rekaman ini = bintang."""
    sd = SD
    sendiri = ax is None
    if sendiri:
        fig, ax = plt.subplots(figsize=(6.2, 4.6))
    xy, y = sd["latih_2d"], sd["latih_y"]
    sv = np.zeros(len(y), bool)
    sv[SD["model"][-1].support_] = True
    ax.scatter(*xy[(y == 0)].T, s=26, color="#a5b4fc", alpha=.8, label="bukan pneumonia", zorder=2)
    ax.scatter(*xy[(y == 1)].T, s=60, color=CORAL, label="pneumonia", zorder=3, edgecolor="white", lw=.8)
    ax.scatter(*xy[sv].T, s=150, facecolor="none", edgecolor=NAVY, lw=1, label="vektor pendukung", zorder=4)
    if D is not None and "xy" in D:
        ax.scatter(*D["xy"], s=420, marker="*", color=AMBER, edgecolor=NAVY, lw=1.2, zorder=6, label="rekaman ini")
    ax.set_xlabel("komponen utama 1")
    ax.set_ylabel("komponen utama 2")
    ax.set_title("Peta pasien latih (proyeksi PCA 2D dari 20 fitur)")
    ax.legend(fontsize=7.5, loc="best")
    if sendiri:
        fig.tight_layout()
        return fig


def fig_rbf(ax):
    g = SD["model"][-1]._gamma
    d = np.linspace(0, 14, 300)
    ax.plot(d, np.exp(-g * d ** 2), color=INDIGO, lw=2.2)
    for dd in (2, 4, 6, 8):
        k = np.exp(-g * dd ** 2)
        ax.plot(dd, k, "o", color=AMBER, ms=6)
        ax.annotate(f"{k:.2f}", (dd, k), xytext=(6, 4), textcoords="offset points", fontsize=8, color=NAVY)
    ax.set_xlabel("jarak ‖x − xᵢ‖ di ruang 20 fitur terstandar")
    ax.set_ylabel("kemiripan K")
    ax.set_title(f"Kernel RBF: K = exp(−γ·jarak²), γ = {g:.3f}")
    ax.set_ylim(0, 1.08)


def fig_tarikan(D, n_tampil=12, sampai=None, ax=None):
    """Sumbangan αᵢyᵢK tiap vektor pendukung (yang terbesar), plus bias b."""
    sendiri = ax is None
    if sendiri:
        fig, ax = plt.subplots(figsize=(6.2, 4.6))
    urut = np.argsort(-np.abs(D["sumbangan"]))
    tampil = urut[:n_tampil][::-1]
    aktif = set(urut[:sampai]) if sampai is not None else set(urut)
    lbl = [f"pasien {D['pasien'][j]} ({'pneu' if D['kelas'][j] == 1 else 'bukan'}) K={D['K'][j]:.2f}" for j in tampil]
    warna = [(CORAL if D["sumbangan"][j] > 0 else TEAL) if j in aktif else "#e2e8f0" for j in tampil]
    ax.barh(lbl, D["sumbangan"][tampil], color=warna)
    ax.axvline(0, color=NAVY, lw=.8)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlabel("sumbangan αᵢ·yᵢ·K")
    ax.set_title(f"{n_tampil} vektor pendukung paling berpengaruh\nmerah → ke pneumonia · hijau → ke bukan")
    if sendiri:
        fig.tight_layout()
        return fig


def fig_model(D=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    fig_peta(D, ax[0])
    fig_rbf(ax[1])
    fig.tight_layout()
    return fig


def fig_neraca(D):
    """Neraca f(x): bias + tarikan pneumonia + tarikan bukan = f."""
    pos = D["sumbangan"][D["sumbangan"] > 0].sum()
    neg = D["sumbangan"][D["sumbangan"] < 0].sum()
    lab = ["bias b", "tarikan dari\nSV pneumonia", "tarikan dari\nSV bukan", "f(x)"]
    val = [D["b"], pos, neg, D["f"]]
    awal = [0, D["b"], D["b"] + pos, 0]
    fig, ax = plt.subplots(figsize=(11, 2.9))
    warna = [MUTED, CORAL, TEAL, CORAL if D["f"] >= 0 else TEAL]
    ax.bar(lab, val, bottom=awal, color=warna, width=.55)
    for i, (v, a0) in enumerate(zip(val, awal)):
        ax.text(i, a0 + v + (0.08 if v >= 0 else -0.08), f"{v:+.3f}", ha="center",
                va="bottom" if v >= 0 else "top", fontweight="bold", color=NAVY)
    ax.axhline(0, color=NAVY, lw=1)
    ax.set_title("Neraca nilai keputusan: f(x) = b + Σ sumbangan SV pneumonia + Σ sumbangan SV bukan")
    lo = min(0, D["b"], D["b"] + pos + neg, D["f"], D["b"] + pos) - .5
    hi = max(0, D["b"], D["b"] + pos, D["f"])
    hi += 0.18 * (hi - lo) + .3
    ax.set_ylim(lo, hi)
    fig.tight_layout()
    return fig


def fig_confusion():
    model = RK["model"]
    fig, axs = plt.subplots(1, len(model), figsize=(11, 3.3))
    for ax, (nama, m) in zip(np.atleast_1d(axs), model.items()):
        t = np.array([[m["TP"], m["FN"]], [m["FP"], m["TN"]]])
        warna = np.array([["#ccfbf1", "#ffe4e6"], ["#ffe4e6", "#ccfbf1"]])
        for i in range(2):
            for j in range(2):
                ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, color=warna[i, j], ec="white", lw=3))
                ax.text(j + .5, 1.5 - i, f"{['TP', 'FN', 'FP', 'TN'][2 * i + j]}\n{t[i, j]}", ha="center",
                        va="center", fontsize=12, fontweight="bold", color=NAVY)
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_xticks([.5, 1.5], ["tebak pneumonia", "tebak bukan"])
        ax.set_yticks([1.5, .5], ["pneumonia", "bukan"])
        ax.grid(False)
        ax.set_title(f"{nama}\nsens {m['sensitivitas']:.0%} · spes {m['spesifisitas']:.0%}", fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    return fig


def fig_dataset():
    inv = SD["inventaris"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
    pas = inv.groupby("diagnosis")["pasien"].nunique().sort_values()
    ax[0].barh(pas.index, pas.values, color=[CORAL if d == "Pneumonia" else "#a5b4fc" for d in pas.index])
    for i, v in enumerate(pas.values):
        ax[0].text(v + 0.8, i, str(v), va="center", fontsize=8.5, fontweight="bold", color=NAVY)
    ax[0].set_title("Jumlah pasien per diagnosis")
    ax[0].set_xlabel("pasien")
    kel = np.where(inv["diagnosis"] == "Pneumonia", "Pneumonia", "Bukan pneumonia")
    tab = pd.crosstab(kel, inv["alat"])
    tab = tab.div(tab.sum(axis=1), axis=0) * 100
    kiri = np.zeros(len(tab))
    warna = {"AKGC417L": "#a5b4fc", "LittC2SE": CORAL, "Litt3200": AMBER, "Meditron": TEAL}
    for alat in tab.columns:
        ax[1].barh(tab.index, tab[alat], left=kiri, color=warna.get(alat, MUTED), label=alat)
        for j, v in enumerate(tab[alat]):
            if v > 7:
                ax[1].text(kiri[j] + v / 2, j, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white",
                           fontweight="bold")
        kiri += tab[alat].to_numpy()
    ax[1].set_title("Jenis stetoskop per kelas (% rekaman) → bias alat")
    ax[1].legend(fontsize=7.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.42))
    ax[1].set_xlim(0, 100)
    fig.tight_layout()
    return fig


def fig_perjalanan(H, f):
    """Satu rekaman di setiap tahap, untuk diagram alur."""
    fig, ax = plt.subplots(1, 6, figsize=(12, 1.9))
    t = np.arange(len(H["x"])) / H["fs"]
    tz = np.arange(len(H["z"])) / C.FS
    a, b = H["siklus"][min(2, len(H["siklus"]) - 1)]
    ax[0].plot(*tipis(t, H["x"], 1500), color="#94a3b8", lw=0.4)
    ax[1].plot(*tipis(tz, H["z"], 1500), color=INDIGO, lw=0.4)
    ax[2].plot(*tipis(tz, H["z"], 1500), color=INK, lw=0.3)
    for i, (s, e) in enumerate(H["siklus"]):
        ax[2].axvspan(s, e, color=SIKLUS_WARNA[i % 2], lw=0)
    seg = H["z"][int(a * C.FS):int(b * C.FS)]
    ax[3].plot(a + np.arange(len(seg)) / C.FS, seg, color=INK, lw=0.4)
    for c in H["crackle"][min(2, len(H["siklus"]) - 1)]:
        ax[3].axvline(c, color=CORAL, lw=1)
    vals = H["F"].median().to_numpy()
    ax[4].bar(range(10), (vals - vals.min()) / (np.ptp(vals) + 1e-12) + 0.1,
              color=[INDIGO, TEAL, CORAL, AMBER, SKY, VIOLET, INDIGO, TEAL, CORAL, AMBER])
    ax[5].barh([0], [f], color=CORAL if f >= 0 else TEAL)
    ax[5].barh([0], [3], left=-1.5, color="#eef2f7", zorder=0)
    ax[5].axvline(0, color=NAVY, lw=1)
    ax[5].text(0, 0.45, f"f(x) = {f:+.2f}", ha="center", va="bottom", fontweight="bold", color=NAVY)
    ax[5].set_xlim(-1.5, 1.5)
    ax[5].set_ylim(-0.6, 0.9)
    for x_, j in zip(ax, ["mentah", "bersih", "siklus", "crackle", "10 fitur", "SVM"]):
        x_.set_xticks([])
        x_.set_yticks([])
        x_.grid(False)
        for s in x_.spines.values():
            s.set_visible(False)
        x_.set_title(j, fontsize=9, loc="center", color=MUTED)
    fig.tight_layout()
    return fig


# ===================================================================== HALAMAN 1: MODUL
def halaman_modul():
    inv = SD["inventaris"]
    n_pas, n_pneu, n_sik, n_rek = RK["pasien"], RK["pneumonia"], RK["siklus"], RK["rekaman"]
    html(f"""<div class="hero">
      {GELOMBANG_SVG.format(_titik_gelombang())}
      <div class="eyebrow">{K.MATA_KULIAH}</div>
      <h1>{K.JUDUL}</h1>
      <p>{K.SUBJUDUL}</p>
      <div class="chips">
        <span class="chip">📂 <b>{' + '.join(RK.get('per_sumber', {'ICBHI': 0}).keys())}</b> respiratory sound database</span>
        <span class="chip">🎙️ <b>{n_rek}</b> rekaman</span>
        <span class="chip">🧑‍🤝‍🧑 <b>{n_pas}</b> pasien · <b>{n_pneu}</b> pneumonia</span>
        <span class="chip">🫁 <b>{ribu(n_sik)}</b> siklus napas</span>
        <span class="chip">🧠 SVM kernel RBF · tanpa deep learning</span>
      </div></div>""")

    # ---------------- deskripsi
    sec("01 · Deskripsi", "Apa yang dilakukan platform ini?",
        "Platform menerima rekaman suara napas, lalu menjalankan rantai pengolahan sinyal yang setiap langkahnya "
        "bisa dilihat, dihitung, dan dijelaskan.")
    html('<div class="grid g4">' + "".join(
        f'<div class="card"><div class="ik">{i}</div><h4>{j}</h4><p>{t}</p></div>' for i, j, t in K.DESKRIPSI) + "</div>")
    st.write("")
    html('<div class="grid g4">' + "".join(
        f'<div class="card" style="background:#f8fafc"><h4>{q}</h4><p>{a}</p></div>' for q, a in K.LATAR) + "</div>")

    # ---------------- sinyal yang dipakai
    sec("02 · Sinyal yang dipakai", "Mengenal datanya dulu",
        "Rekaman suara paru dari ICBHI 2017 (Rocha dkk., 2019, Physiological Measurement 40, 035001)"
        + (" dan KAUH (Fraiwan dkk., 2021, Data in Brief 35, 106913)" if "KAUH" in RK.get("per_sumber", {}) else "")
        + ". Semua angka di bawah dibaca langsung dari hasil pipeline kalian.")
    ps = RK.get("per_sumber", {})
    if len(ps) > 1:
        html('<div class="grid g2">' + "".join(
            f'<div class="card"><div class="ik">{"🇵🇹" if k == "ICBHI" else "🇯🇴"}</div><h4>{k}</h4><p>'
            + (f"{v['pasien']} pasien · {v['rekaman']} rekaman · <b>{v['pasien_pneumonia']} pasien pneumonia</b> · "
               f"{ribu(v['siklus'])} siklus. ")
            + ("Portugal & Yunani, 4 jenis stetoskop, 4–44,1 kHz, siklus dianotasi ahli."
               if k == "ICBHI" else
               f"Yordania, Littmann 3200, 4 kHz, 5–30 s, tanpa anotasi siklus (dipotong otomatis). "
               f"Hanya mode filter {RK.get('kauh_mode', 'E')} dipakai.")
            + "</p></div>" for k, v in ps.items()) + "</div>")
        st.write("")
    if inv is not None:
        rek_pneu = int((inv["diagnosis"] == "Pneumonia").sum())
        sik_pneu = int(inv.loc[inv["diagnosis"] == "Pneumonia", "siklus"].sum())
        fs_txt = " · ".join(f"{int(k) / 1000:g} kHz ({v})" for k, v in inv["fs"].value_counts().sort_index().items())
        html(f"""<div class="grid g5">
          <div class="stat"><div class="v">{n_rek}</div><div class="l">rekaman .wav</div></div>
          <div class="stat"><div class="v">{n_pas}</div><div class="l">pasien</div></div>
          <div class="stat"><div class="v">{ribu(n_sik)}</div><div class="l">siklus napas</div></div>
          <div class="stat aksen"><div class="v">{n_pneu}</div><div class="l">pasien pneumonia</div></div>
          <div class="stat aksen"><div class="v">{rek_pneu} / {sik_pneu}</div><div class="l">rekaman / siklus pneumonia</div></div>
        </div>""")
        st.write("")
        gambar(None, fig_dataset())
        st.caption(f"Frekuensi sampling asli: {fs_txt} rekaman → semuanya disamakan ke 4 kHz di pra-proses. "
                   f"Pneumonia hanya {n_pneu} pasien, dan rekamannya terkumpul pada sedikit jenis stetoskop.")
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        st.markdown("**Membaca nama file**")
        bag = [("135", "pasien", NAVY), ("2b1", "indeks rekaman", INDIGO), ("Al", "lokasi: anterior kiri", TEAL),
               ("mc", "mode: multi-kanal", AMBER), ("LittC2SE", "stetoskop Littmann Classic II SE", CORAL)]
        html('<div class="anatomi">' + '<span style="padding-bottom:26px;color:#94a3b8">_</span>'.join(
            f'<div class="bag"><div class="kode" style="background:{w}">{k}</div><div class="ket">{t}</div></div>'
            for k, t, w in bag) + '<div class="bag"><div class="kode" style="background:#e2e8f0;color:#0f172a">.wav</div>'
            '<div class="ket">+ .txt anotasi</div></div></div>')
        st.write("")
        st.markdown("**Stetoskop di ICBHI**: AKGC417L (mikrofon AKG C417L), LittC2SE (Littmann Classic II SE), "
                    "Litt3200 (Littmann 3200), Meditron (WelchAllyn Meditron).  \n"
                    "**Lokasi**: " + ", ".join(f"{k} = {v.lower()}" for k, v in K.LOKASI.items()) + ".")
    with c2:
        st.markdown("**Isi file anotasi .txt** (satu baris = satu siklus)")
        st.dataframe(pd.DataFrame({"mulai (s)": [0.193, 3.236, 7.236], "selesai (s)": [3.236, 7.236, 10.621],
                                   "crackle": [0, 0, 1], "wheeze": [0, 1, 0]}), hide_index=True, width="stretch")
        st.caption("Kolom crackle/wheeze = penanda ahli per siklus (1 = ada). Platform memakai kolom 1–2 untuk "
                   "memotong siklus, dan menampilkan kolom 3 sebagai pembanding detektor crackle.")

    # ---------------- alur (interaktif)
    sec("03 · Alur pengolahan", "Dari suara napas mentah sampai keputusan",
        "Sepuluh proses berurutan, dikelompokkan dalam lima fase. Klik satu kotak untuk membuka penjelasan lengkap "
        "dan eksperimen interaktifnya tepat di bawah diagram.")
    html('<div class="carapakai">' + "".join(
        f'<div class="cp"><span class="cpn">{n}</span><div><b>{j}</b><small>{t}</small></div></div>'
        for n, j, t in K.CARA_PAKAI) + "</div>")
    contoh = sorted((C.AKAR / "contoh").glob("*.wav"))
    if not contoh:
        st.info("Folder contoh kosong. Jalankan pipeline (MULAI.bat menu 3) untuk menyalin rekaman contoh.")
        return
    awal = next((i for i, p in enumerate(contoh) if p.name.startswith("Pneumonia_135")), 0)
    with st.container(key="peraga"):
        k1, k2 = st.columns([1.3, 1], vertical_alignment="bottom")
        pilih = k1.selectbox("🎧 Rekaman peraga yang dipakai di semua eksperimen", contoh, index=awal,
                             format_func=label_contoh, key="peraga_pilih")
        nama_c = pilih.name
        data_c, anot_c = baca_contoh(nama_c)
        k2.audio(data_c, format="audio/wav")
    HC = analisis(data_c, anot_c)

    if "tahap" not in st.session_state:
        st.session_state.tahap = 0
    aktif = st.session_state.tahap
    peta = {t["id"]: t for t in K.TAHAP}
    lebar = [len(f["tahap"]) for f in K.FASE]
    kol_fase = st.columns(lebar, gap="small")
    for kf, f in zip(kol_fase, K.FASE):
        with kf:
            html(f'<div class="fase" style="--w:{f["warna"]}" title="{f["inti"]}"><span>FASE {f["id"]}</span>'
                 f'<b>{f["nama"]}</b></div>')
            sub = st.columns(len(f["tahap"]), gap="small")
            for sc, tid in zip(sub, f["tahap"]):
                t = peta[tid]
                terakhir = t["no"] == len(K.TAHAP) - 1
                with sc.container(key=f"node_{t['no']}_{'on' if t['no'] == aktif else 'off'}{'_end' if terakhir else ''}"):
                    html(f'<div class="nodetop" style="--w:{f["warna"]}"><span class="nno">{t["no"] + 1:02d}</span>'
                         f'<span class="nik">{t["ikon"]}</span></div>')
                    st.button(t["nama"], key=f"btn_tahap_{t['no']}", on_click=pilih_tahap, args=(t["no"],),
                              type="primary" if t["no"] == aktif else "secondary", width="stretch")
                    html(f'<div class="nsub">{t["singkat"]}</div>')

    T = K.TAHAP[aktif]
    F = next(f for f in K.FASE if f["id"] == T["fase"])
    st.write("")
    with st.container(key="panel_tahap"):
        html(f"""<div class="detail-head" style="--w:{F['warna']}">
          <div class="dh-ik">{T['ikon']}</div>
          <div class="dh-teks">
            <div class="dh-meta">PROSES {T['no'] + 1} DARI {len(K.TAHAP)} · FASE {F['id']} · {F['nama'].upper()}</div>
            <h3>{T['nama']}</h3>
            <p>{T['awam']}</p>
            <div class="dh-fase">Fase {F['id']} · {F['inti']}</div>
          </div>
          <div class="dh-prog"><div style="width:{(T['no'] + 1) / len(K.TAHAP) * 100:.0f}%"></div></div>
        </div>
        <div class="io">
          <div class="io-box"><small>MASUK</small><b>{T['masuk']}</b></div>
          <div class="io-arrow">→</div>
          <div class="io-box io-proses" style="--w:{F['warna']}"><small>PROSES</small><b>{T['ikon']} {T['nama']}</b>
            <span class="kode-file">{T['file']}</span></div>
          <div class="io-arrow">→</div>
          <div class="io-box"><small>KELUAR</small><b>{T['keluar']}</b></div>
        </div>""")
        tb = st.tabs(["💡 Gambaran", "🔬 Eksperimen interaktif", "🧮 Cara kerja & rumus", "✍️ Hitung tangan",
                      f"❓ Tanya jawab ({len(T['tanya'])})"])
        with tb[0]:
            html(f'<div class="kotak analogi"><h5>🪄 Perumpamaan</h5><p>{T["analogi"]}</p></div>')
            c1, c2 = st.columns(2, gap="medium")
            c1.markdown(f'<div class="kotak apa"><h5>Apa yang dilakukan</h5><p>{T["apa"]}</p></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="kotak kenapa"><h5>Mengapa perlu</h5><p>{T["kenapa"]}</p></div>', unsafe_allow_html=True)
            html('<div class="kotak bagaimana"><h5>Langkah singkat</h5><ol>' +
                 "".join(f"<li>{s}</li>" for s in T["langkah"]) + "</ol></div>")
            st.caption("➜ Buka tab **🔬 Eksperimen interaktif** untuk melihat proses ini pada rekaman peraga.")
        with tb[1]:
            html('<div class="perhatikan"><b>👀 Perhatikan</b><ul>' +
                 "".join(f"<li>{s}</li>" for s in T["perhatikan"]) + "</ul></div>")
            LAB[T["id"]](HC, nama_c, anot_c)
        with tb[2]:
            st.markdown("**Langkah lengkap**")
            html('<div class="kotak bagaimana"><ol>' + "".join(f"<li>{s}</li>" for s in T["langkah"]) + "</ol></div>")
            st.markdown("**Rumus**")
            for rumus, ket in T["rumus"]:
                with st.container(border=True):
                    st.latex(rumus)
                    if ket:
                        st.caption(ket)
            st.markdown("**Parameter dan alasannya**")
            html('<table class="param"><tr><th>Parameter</th><th>Nilai</th><th>Alasan</th></tr>' +
                 "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in T["parameter"]) + "</table>")
            if KODE.get(T["id"]):
                with st.expander("💻 Kode Python yang benar-benar dijalankan"):
                    st.code("\n\n".join(inspect.getsource(fn) for fn in KODE[T["id"]]), language="python")
        with tb[3]:
            html(f'<div class="kotak hitung"><h5>✍️ Coba di kertas dulu</h5><p>{T["hitung"]}</p></div>')
            if T["id"] in KALKULATOR:
                st.markdown("**Cocokkan dengan kalkulator**")
                KALKULATOR[T["id"]]()
        with tb[4]:
            for q, a in T["tanya"]:
                with st.expander(q):
                    st.write(a)
        st.write("")
        b1, b2, b3 = st.columns([1.2, 2, 1.2])
        if aktif > 0:
            b1.button(f"← {K.TAHAP[aktif - 1]['ikon']} {K.TAHAP[aktif - 1]['nama']}", width="stretch",
                      on_click=pilih_tahap, args=(aktif - 1,), key="nav_prev")
        b2.markdown(f'<div class="titik">{"".join("●" if i == aktif else "○" for i in range(len(K.TAHAP)))}</div>',
                    unsafe_allow_html=True)
        if aktif < len(K.TAHAP) - 1:
            b3.button(f"{K.TAHAP[aktif + 1]['ikon']} {K.TAHAP[aktif + 1]['nama']} →", width="stretch", type="primary",
                      on_click=pilih_tahap, args=(aktif + 1,), key="nav_next")
    with st.expander("🛤️ Ringkasan perjalanan satu rekaman (semua proses dalam satu gambar)"):
        if "vektor" in HC:
            gambar(None, fig_perjalanan(HC, keputusan(HC)["f"]))
            st.caption(f"Rekaman peraga: {nama_c}")

    # ---------------- tanya jawab
    sec("04 · Bank pertanyaan", "Mengapa & bagaimana",
        "Semua pertanyaan dari setiap proses ditambah pertanyaan umum, dikumpulkan untuk latihan sebelum ujian.")
    kelompok = dict(K.FAQ)
    for t in K.TAHAP:
        kelompok[f"{t['ikon']} {t['nama']}"] = t["tanya"]
    tabs = st.tabs(list(kelompok))
    for tb_, (_, daftar) in zip(tabs, kelompok.items()):
        with tb_:
            for q, a in daftar:
                with st.expander(q):
                    st.write(a)

    sec("05 · Glosarium", "Istilah penting", "")
    html('<div class="grid g4">' + "".join(
        f'<div class="card" style="padding:12px 16px"><h4 style="margin-top:0">{a}</h4><p>{b}</p></div>'
        for a, b in K.GLOSARIUM) + "</div>")

    st.write("")
    st.write("")
    with st.container():
        html('<div class="cta"><div class="eyebrow">Siap mencoba?</div><h3>Masukkan rekaman dan saksikan '
             'prosesnya tahap demi tahap</h3><p class="catatan">Seperti masuk ke mesin cuci mobil: kamu ikut di '
             'dalamnya dan melihat sinyal dibersihkan, dipotong, diperiksa, sampai keluar hasilnya.</p></div>')
        st.button("🧪 Buka Uji Rekaman →", type="primary", on_click=ke, args=("uji",))
    st.caption("Alat belajar, bukan alat diagnosis.")


def pilih_tahap(n):
    st.session_state.tahap = n


def label_contoh(p):
    inf = info_nama(p.name)
    if inf and inf["sumber"] == "KAUH":
        dx = inf["diagnosis"]
        kel = "🔴 Pneumonia" if dx == "Pneumonia" else ("🟢 Sehat" if dx == "Healthy" else f"🟡 {dx}")
        return f"{kel} · KAUH pasien {inf['pasien']} · {inf['lokasi']} · Littmann 3200"
    kel = "🔴 Pneumonia" if p.name.startswith("Pneumonia") else "🟢 Sehat"
    return f"{kel} · ICBHI pasien {inf['pasien']} · {inf['lokasi']} · {inf['alat']}" if inf else p.name


# ===================================================================== EKSPERIMEN INTERAKTIF PER PROSES
def _nilai(kolom, label, nilai, ket=""):
    kolom.markdown(f'<div class="stat mini"><div class="l">{label}</div><div class="v">{nilai}</div>'
                   f'<div class="l">{ket}</div></div>', unsafe_allow_html=True)


def lab_data(H, nama, anot):
    gambar(None, fig_data(H))
    inf = info_nama(nama)
    c = st.columns(5)
    _nilai(c[0], "Pasien", inf["pasien"] if inf else "–")
    _nilai(c[1], "Lokasi", inf["lokasi"] if inf else "–")
    _nilai(c[2], "Stetoskop", inf["alat"] if inf else "–")
    _nilai(c[3], "Sampling asli", f"{ribu(H['fs'])} Hz")
    _nilai(c[4], "Durasi · siklus", f"{H['durasi']:.1f} s · {len(H['siklus'])}")
    st.write("")
    k1, k2 = st.columns([1, 1.2], gap="large")
    with k1:
        st.markdown("**Isi file anotasi .txt rekaman ini**")
        if anot:
            rows = baca_anotasi4(anot)
            st.dataframe(pd.DataFrame([{"siklus": i + 1, "mulai (s)": a, "selesai (s)": b, "durasi (s)": round(b - a, 3),
                                        "crackle": c_, "wheeze": w} for i, (a, b, c_, w) in enumerate(rows)]),
                         hide_index=True, width="stretch", height=260)
        else:
            st.info("Rekaman ini tidak punya anotasi.")
    with k2:
        st.markdown("**Seratus sampel pertama: seperti inilah sinyal di dalam komputer**")
        n = 100
        fig, ax = plt.subplots(figsize=(6.4, 2.8))
        ax.stem(np.arange(n), H["x"][:n], linefmt=INDIGO, markerfmt="o", basefmt=" ")
        ax.set_xlabel(f"indeks sampel (1 sampel = 1/{H['fs']} s = {1e6 / H['fs']:.1f} µs)")
        ax.set_ylabel("amplitudo")
        ax.set_title("Sinyal digital = deret angka")
        fig.tight_layout()
        gambar(None, fig)
        st.caption(f"Angka pertama: {', '.join(f'{v:.3f}' for v in H['x'][:6])}, …")


def lab_resample(H, nama, anot):
    pilihan = [1000, 2000, 4000, 8000]
    fs_t = st.select_slider("Frekuensi sampling tujuan (Hz)", pilihan, value=C.FS, key="lab_fs",
                            format_func=lambda v: f"{v:,} Hz".replace(",", ".") + ("  ← dipakai platform" if v == C.FS else ""))
    if fs_t >= H["fs"]:
        st.warning(f"Rekaman asli hanya {H['fs']} Hz. Menaikkan sampling tidak menambah informasi.")
    r2 = T1.resample(H["x"], H["fs"], fs_t)
    ny = fs_t / 2
    c = st.columns(4)
    _nilai(c[0], "Sampel asli", ribu(len(H["x"])), f"{ribu(H['fs'])} Hz")
    _nilai(c[1], "Sampel baru", ribu(len(r2)), f"{ribu(fs_t)} Hz")
    _nilai(c[2], "Nyquist baru", f"{ribu(ny)} Hz", "frekuensi tertinggi yang tersisa")
    aman = ny >= 2 * C.BAND[1]
    _nilai(c[3], "Pita 50–500 Hz", "✅ aman" if aman else ("⚠️ mepet" if ny >= C.BAND[1] else "❌ terpotong"),
           f"Nyquist {ny / C.BAND[1]:.1f}× batas atas")
    st.write("")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw={"width_ratios": [1.2, 1]})
    i0 = int(len(H["x"]) * 0.45)
    dur = 0.010
    xa = H["x"][i0:i0 + int(dur * H["fs"])]
    ta = np.arange(len(xa)) / H["fs"] * 1000
    j0 = int(i0 / H["fs"] * fs_t)
    xr = r2[j0:j0 + int(dur * fs_t)]
    tr = np.arange(len(xr)) / fs_t * 1000
    ax[0].plot(ta, xa, color="#cbd5e1", lw=1)
    ax[0].plot(ta, xa, "o", color="#94a3b8", ms=2.5, label=f"asli ({len(xa)} titik)")
    ax[0].plot(tr, xr, "o-", color=INDIGO, ms=7, lw=1.2, label=f"baru {fs_t} Hz ({len(xr)} titik)")
    ax[0].set_title("Zoom 10 ms: titik sampel asli vs baru")
    ax[0].set_xlabel("milidetik")
    ax[0].legend(fontsize=8, loc="upper right")
    f0, p0 = welch(H["x"], fs=H["fs"], nperseg=2048)
    ax[1].semilogy(f0, p0 + 1e-14, color="#94a3b8", lw=1)
    ax[1].axvspan(*C.BAND, color=TEAL, alpha=.15, label="pita dipakai 50–500 Hz")
    ax[1].axvspan(ny, f0.max(), color=CORAL, alpha=.08, label="hilang (di atas Nyquist)")
    ax[1].axvline(ny, color=CORAL, ls="--", lw=1.4)
    ax[1].set_xlim(0, min(H["fs"] / 2, 5000))
    ax[1].set_xlabel("frekuensi (Hz)")
    ax[1].set_title("Spektrum asli & batas Nyquist baru")
    ax[1].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    gambar(None, fig)
    st.caption(f"Rasio {fs_t}/{H['fs']} → setiap {H['fs'] / fs_t:.2f} sampel asli diwakili 1 sampel baru.")


def lab_bandpass(H, nama, anot):
    lo, hi = st.slider("Batas filter band-pass (Hz)", 10, 1500, C.BAND, step=10, key="lab_band",
                       help="Nilai yang dipakai platform: 50–500 Hz")
    if lo >= hi - 20:
        st.warning("Batas bawah harus jauh di bawah batas atas.")
        return
    bp = T1.bandpass(H["r"], band=(lo, hi))
    f0, p0 = welch(H["r"], fs=C.FS, nperseg=1024)
    f1, p1 = welch(bp, fs=C.FS, nperseg=1024)
    sos = butter(4, (lo, hi), btype="bandpass", fs=C.FS, output="sos")
    w, h = sosfreqz(sos, worN=2048, fs=C.FS)
    buang = 1 - p1.sum() / p0.sum()
    c = st.columns(4)
    _nilai(c[0], "Pita", f"{lo}–{hi} Hz", "dipakai platform: 50–500" if (lo, hi) != C.BAND else "✓ sama dengan platform")
    _nilai(c[1], "Pusat f₀", f"{np.sqrt(lo * hi):.0f} Hz", "√(bawah × atas)")
    _nilai(c[2], "Daya dibuang", f"{buang:.0%}", "di luar pita")
    _nilai(c[3], "Daya tersisa", f"{1 - buang:.0%}", "di dalam pita")
    st.write("")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax[0].semilogy(f0, p0 + 1e-14, color="#94a3b8", lw=1.2, label="sebelum")
    ax[0].semilogy(f1, p1 + 1e-14, color=INDIGO, lw=1.6, label="sesudah")
    ax[0].axvspan(lo, hi, color=TEAL, alpha=.12)
    a2 = ax[0].twinx()
    a2.plot(w, np.abs(h) ** 2, color=TEAL, ls="--", lw=1.3)
    a2.set_ylim(0, 1.15)
    a2.set_ylabel("penguatan filter (filtfilt)", color=TEAL)
    a2.grid(False)
    ax[0].set_xlim(0, 2000)
    ax[0].set_xlabel("frekuensi (Hz)")
    ax[0].set_title("Spektrum daya sebelum vs sesudah")
    ax[0].legend(fontsize=8, loc="upper right")
    i0 = int(len(H["r"]) * 0.4)
    seg = slice(i0, i0 + int(0.25 * C.FS))
    tt = np.arange(len(H["r"]))[seg] / C.FS
    ax[1].plot(tt, H["r"][seg] / (np.abs(H["r"][seg]).max() + 1e-12), color="#cbd5e1", lw=1, label="sebelum")
    ax[1].plot(tt, bp[seg] / (np.abs(bp[seg]).max() + 1e-12), color=INDIGO, lw=1.1, label="sesudah")
    ax[1].set_title("Gelombang, zoom 250 ms")
    ax[1].set_xlabel("detik")
    ax[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    gambar(None, fig)
    c1, c2 = st.columns(2)
    c1.caption("🔈 sebelum filter")
    c1.audio(H["r"] / (np.abs(H["r"]).max() + 1e-12), sample_rate=C.FS)
    c2.caption(f"🔊 sesudah filter {lo}–{hi} Hz")
    c2.audio(bp / (np.abs(bp).max() + 1e-12), sample_rate=C.FS)


def lab_zscore(H, nama, anot):
    t_pilih = st.slider("Pilih satu sampel (detik ke-)", 0.0, float(len(H["bp"]) / C.FS) - 0.001, 5.0, 0.001,
                        key="lab_z", format="%.3f")
    n = int(t_pilih * C.FS)
    x, mu, sd = H["bp"][n], H["mu"], H["sd"]
    st.latex(rf"z[{n}] = \frac{{x - \mu}}{{\sigma}} = \frac{{{x:.5f} - ({mu:.5f})}}{{{sd:.5f}}} = \mathbf{{{(x - mu) / sd:+.3f}}}")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    ax[0].hist(H["bp"], bins=80, color="#cbd5e1")
    ax[0].axvline(mu, color=NAVY, lw=1.2)
    ax[0].axvline(x, color=AMBER, lw=2)
    ax[0].set_title(f"Sebelum: μ={mu:.4f}, σ={sd:.4f}", fontsize=10)
    ax[1].hist(H["z"], bins=80, color=TEAL)
    ax[1].axvline(0, color=NAVY, lw=1.2)
    ax[1].axvline((x - mu) / sd, color=AMBER, lw=2)
    ax[1].set_title("Sesudah: μ=0, σ=1", fontsize=10)
    s = slice(max(n - 200, 0), n + 200)
    tt = np.arange(len(H["z"]))[s] / C.FS
    ax[2].plot(tt, H["z"][s], color=INDIGO, lw=.9)
    ax[2].plot(n / C.FS, H["z"][n], "o", color=AMBER, ms=9, mec=NAVY)
    for k in (-1, 1):
        ax[2].axhline(k, color=MUTED, ls=":", lw=1)
    ax[2].set_title("Sampel terpilih dalam sinyal z (±1 σ)", fontsize=10)
    ax[2].set_xlabel("detik")
    fig.tight_layout()
    gambar(None, fig)
    st.caption("Garis kuning = sampel terpilih. Bentuk histogram tidak berubah; hanya skalanya.")


def lab_energi(H, nama, anot):
    k1, k2 = st.columns(2)
    jendela = k1.slider("Panjang jendela (ms)", 5, 100, int(C.JENDELA * 1000), 5, key="lab_win",
                        help="Platform memakai 20 ms")
    dur = len(H["z"]) / C.FS
    pos = k2.slider("Posisi jendela (detik)", 0.0, dur - 0.11, min(5.0, dur / 2), 0.01, key="lab_pos")
    we, e = T2.envelope(H["z"], jendela=jendela / 1000)
    N = int(jendela / 1000 * C.FS)
    a = int(pos * C.FS)
    isi = H["z"][a:a + N]
    v = isi.var()
    st.latex(rf"N = {jendela}\ \text{{ms}} \times 4000 = {N}\ \text{{sampel}},\quad"
             rf"\operatorname{{var}} = {v:.3f},\quad E = \log({v:.3f}) = \mathbf{{{np.log(v + 1e-12):.3f}}}")
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.4), gridspec_kw={"height_ratios": [1, 1.1]})
    s0, s1 = max(pos - 0.5, 0), min(pos + 0.5, dur)
    m = slice(int(s0 * C.FS), int(s1 * C.FS))
    ax[0].plot(np.arange(len(H["z"]))[m] / C.FS, H["z"][m], color=INK, lw=.5)
    ax[0].axvspan(pos, pos + jendela / 1000, color=AMBER, alpha=.45)
    ax[0].set_title(f"Zoom 1 detik di sekitar jendela (kotak kuning = {jendela} ms)")
    ax[0].set_xlim(s0, s1)
    we0, e0 = T2.envelope(H["z"])
    ax[1].plot(we0, e0, color="#cbd5e1", lw=.6, label="jendela 20 ms (platform)")
    ax[1].plot(we, e, color=INDIGO, lw=1.1, label=f"jendela {jendela} ms")
    ax[1].axvline(pos, color=AMBER, lw=2)
    for i, (sa, sb) in enumerate(H["siklus"]):
        ax[1].axvspan(sa, sb, ymin=0, ymax=.05, color=SIKLUS_WARNA[i % 2])
    ax[1].set_title("Garis energi seluruh rekaman (pita bawah = siklus dari anotasi)")
    ax[1].set_xlabel("detik")
    ax[1].set_ylabel("log var")
    ax[1].legend(fontsize=8, loc="upper right", ncol=2)
    ax[1].set_xlim(0, dur)
    fig.tight_layout()
    gambar(None, fig)
    st.caption(f"{ribu(len(e))} nilai energi untuk {dur:.1f} s sinyal (geser 5 ms = 200 nilai per detik).")


def _segmentasi_dengan(z, faktor):
    waktu, e = T2.envelope(z)
    k = 40
    hal = np.convolve(np.pad(e, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    lo, hi = np.percentile(hal, [5, 95])
    th = lo + faktor * (hi - lo)
    aktif = hal > th
    tepi = np.flatnonzero(np.diff(np.r_[0, aktif.astype(int), 0]))
    bag = [(float(waktu[a]), float(waktu[b - 1])) for a, b in zip(tepi[::2], tepi[1::2]) if waktu[b - 1] - waktu[a] >= 0.4]
    sik = [(bag[i][0], bag[i + 1][1]) for i in range(0, len(bag) - 1, 2)]
    return waktu, hal, th, bag, sik


def lab_segmentasi(H, nama, anot):
    k1, k2 = st.columns(2)
    faktor = k1.slider("Ambang otomatis θ = P5 + faktor × (P95 − P5)", 0.2, 0.8, 0.5, 0.05, key="lab_th",
                       help="Platform memakai 0,5")
    S = H["siklus"]
    i = k2.selectbox("Perbesar siklus nomor", range(1, len(S) + 1), key="lab_sik") - 1
    waktu, hal, th, bag, sik = _segmentasi_dengan(H["z"], faktor)
    dur = len(H["z"]) / C.FS
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
    t = np.arange(len(H["z"])) / C.FS
    ax[0].plot(*tipis(t, H["z"]), color=INK, lw=.35)
    for j, (a, b) in enumerate(S):
        ax[0].axvspan(a, b, ymin=.55, ymax=1, color=SIKLUS_WARNA[j % 2], alpha=.8, lw=0)
        ax[0].text((a + b) / 2, .96, f"S{j + 1}", ha="center", va="top", fontsize=7.5, fontweight="bold",
                   transform=ax[0].get_xaxis_transform(), color=NAVY)
    for j, (a, b) in enumerate(sik):
        ax[0].axvspan(a, b, ymin=0, ymax=.45, color=["#fde68a", "#fecdd3"][j % 2], alpha=.9, lw=0)
    ax[0].axvspan(*S[i], color=CORAL, alpha=.15, lw=0)
    ax[0].set_title("Atas: siklus dari anotasi ahli · Bawah: siklus tebakan otomatis")
    ax[1].plot(waktu, hal, color=INDIGO, lw=1.4, label="garis energi dihaluskan 200 ms")
    ax[1].axhline(th, color=CORAL, ls="--", lw=1.3, label=f"ambang θ (faktor {faktor:.2f})")
    for a, b in bag:
        ax[1].axvspan(a, b, ymin=0, ymax=.06, color=TEAL)
    ax[1].set_xlabel("detik")
    ax[1].legend(fontsize=8, loc="upper right", ncol=2)
    ax[1].set_xlim(0, dur)
    fig.tight_layout()
    gambar(None, fig)
    dS = np.array([b - a for a, b in S])
    dA = np.array([b - a for a, b in sik]) if sik else np.array([np.nan])
    c = st.columns(4)
    _nilai(c[0], "Siklus anotasi", len(S), f"laju {60 / dS.mean():.1f}/menit")
    _nilai(c[1], "Siklus otomatis", len(sik), f"laju {60 / np.nanmean(dA):.1f}/menit" if sik else "–")
    _nilai(c[2], "Bagian beraliran udara", len(bag), "≥ 0,4 s")
    a, b = S[i]
    _nilai(c[3], f"Siklus {i + 1}", f"{b - a:.2f} s", f"{a:.2f} → {b:.2f} s")
    pot = H["z"][int(a * C.FS):int(b * C.FS)]
    fig, ax = plt.subplots(figsize=(11, 2.2))
    ax.plot(a + np.arange(len(pot)) / C.FS, pot, color=INDIGO, lw=.5)
    ax.set_title(f"Siklus {i + 1} diperbesar")
    ax.set_xlabel("detik")
    fig.tight_layout()
    gambar(None, fig)
    st.audio(pot / (np.abs(pot).max() + 1e-12), sample_rate=C.FS)
    if not H["otomatis"]:
        st.caption("Platform memakai batas dari anotasi bila ada. Tebakan otomatis dipakai untuk rekaman baru tanpa .txt.")


def _crackle_dengan(pot, kali, mutlak):
    env = T2.energi_pendek(pot)
    lok = median_filter(env, int(0.1 * C.FS))
    idx = np.flatnonzero((env > kali * lok) & (env > mutlak))
    if len(idx) == 0:
        return env, lok, []
    kel = np.split(idx, np.flatnonzero(np.diff(idx) > int(0.010 * C.FS)) + 1)
    return env, lok, [int(g[np.argmax(env[g])]) for g in kel]


def lab_crackle(H, nama, anot):
    S = H["siklus"]
    k1, k2, k3 = st.columns(3)
    awal = int(np.argmax([len(c) for c in H["crackle"]]))
    i = k1.selectbox("Siklus", range(1, len(S) + 1), index=awal, key="lab_cs") - 1
    kali = k2.slider("Kali ambang (× latar)", 1.5, 6.0, C.CRACKLE_KALI, 0.1, key="lab_kali", help="Platform: 3")
    mutlak = k3.slider("Batas mutlak (z)", 0.0, 3.0, 1.0, 0.1, key="lab_mut", help="Platform: 1")
    a, b = S[i]
    pot = H["z"][int(a * C.FS):int(b * C.FS)]
    env, lok, pos = _crackle_dengan(pot, kali, mutlak)
    t = a + np.arange(len(pot)) / C.FS
    fig = plt.figure(figsize=(11, 4.8))
    gs = fig.add_gridspec(2, 3, hspace=.55, wspace=.28)
    a1 = fig.add_subplot(gs[0, :])
    a1.plot(t, pot, color=INK, lw=.5)
    for j in pos:
        a1.axvline(t[j], color=CORAL, lw=1, alpha=.85)
    a1.set_title(f"Siklus {i + 1}: {len(pos)} dugaan crackle (garis merah)")
    a2 = fig.add_subplot(gs[1, :2])
    a2.plot(t, env, color=INDIGO, lw=.9, label="energi pendek e (5 ms)")
    a2.plot(t, kali * lok, color=AMBER, lw=1.4, label=f"{kali:g} × latar (median 100 ms)")
    a2.axhline(mutlak, color=MUTED, ls=":", lw=1, label=f"batas mutlak {mutlak:g}")
    for j in pos:
        a2.plot(t[j], env[j], "v", color=CORAL, ms=7)
    a2.set_xlabel("detik")
    a2.legend(fontsize=7.5, loc="upper right")
    a3 = fig.add_subplot(gs[1, 2])
    if pos:
        j = pos[int(np.argmax(env[pos]))]
        s = slice(max(j - 80, 0), j + 80)
        a3.plot((np.arange(len(pot))[s] - j) / C.FS * 1000, pot[s], color=CORAL, lw=1.2)
        a3.set_title("Zoom 40 ms crackle terkuat")
        a3.set_xlabel("ms dari puncak")
    else:
        a3.text(.5, .5, "tidak ada yang\nmelewati batas", ha="center", va="center", transform=a3.transAxes)
        a3.set_axis_off()
    gambar(None, fig)
    st.markdown("**Semua siklus dengan pengaturan ini**")
    baris = []
    for j, (sa, sb) in enumerate(S):
        p_ = H["z"][int(sa * C.FS):int(sb * C.FS)]
        n_ = len(_crackle_dengan(p_, kali, mutlak)[2]) if len(p_) > 400 else 0
        ahli = H["ahli"][j]
        baris.append({"siklus": j + 1, "durasi (s)": round(sb - sa, 2), "dugaan crackle": n_,
                      "crackle/detik": round(n_ / (sb - sa), 2),
                      "anotasi ahli": "–" if ahli is None else ("✔ ada crackle" if ahli else "tidak ada")})
    st.dataframe(pd.DataFrame(baris), hide_index=True, width="stretch", height=min(40 + 35 * len(baris), 320))
    st.caption("Detektor mencari lonjakan per titik; anotasi ahli hanya menandai ada/tidaknya crackle per siklus. "
               "Model memakai pengaturan bawaan (3× dan 1), bukan nilai slider.")


def lab_fitur(H, nama, anot):
    idx = [i for i, d in enumerate(H["dipakai"]) if d]
    k1, k2 = st.columns(2)
    i = k1.selectbox("Spektrum siklus nomor", [j + 1 for j in idx], key="lab_fs_sik") - 1
    fitur = k2.selectbox("Ciri yang ingin dilihat sebarannya", C.NAMA_FITUR, index=2, key="lab_fitur",
                         format_func=lambda n: K.FITUR[n][0])
    gambar(None, fig_fitur(H, i))
    F = H["F"]
    v = F[fitur].to_numpy()
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    fig, ax = plt.subplots(figsize=(11, 2.4))
    ax.axvspan(q1, q3, color=TEAL, alpha=.15, label=f"IQR = Q3 − Q1 = {q3 - q1:.3f}")
    ax.axvline(med, color=TEAL, lw=3, label=f"median = {med:.3f}")
    ax.scatter(v, np.random.default_rng(1).uniform(-.2, .2, len(v)), s=55, color=INDIGO, zorder=3, label="tiap siklus")
    for j, (vv, nn) in enumerate(zip(v, idx)):
        ax.annotate(f"S{nn + 1}", (vv, .25), ha="center", fontsize=7, color=MUTED)
    ax.set_yticks([])
    ax.set_ylim(-.6, .6)
    nm, sat, arti = K.FITUR[fitur]
    ax.set_title(f"{nm} ({sat}): {len(v)} siklus → 2 angka ringkasan")
    ax.legend(fontsize=8, loc="upper right", ncol=3)
    fig.tight_layout()
    gambar(None, fig)
    st.caption(f"**{nm}**: {arti}")
    tabel = pd.DataFrame({"ciri": [K.FITUR[n][0] for n in C.NAMA_FITUR], "satuan": [K.FITUR[n][1] for n in C.NAMA_FITUR],
                          f"siklus {i + 1}": F.iloc[idx.index(i)].round(3).to_numpy(),
                          "median (semua siklus)": F.median().round(3).to_numpy(),
                          "IQR": (F.quantile(.75) - F.quantile(.25)).round(3).to_numpy(),
                          "arti": [K.FITUR[n][2] for n in C.NAMA_FITUR]})
    st.dataframe(tabel, hide_index=True, width="stretch")


@st.cache_data(show_spinner=False)
def loso_svm(C_, gamma):
    """LOSO dengan C dan γ pilihan. Hasil lama: satu baris = pasien. Hasil v2: satu baris = rekaman, dikelompokkan per pasien."""
    fit = SD["fitur"]
    X, y = fit[T3.NAMA_RINGKAS].to_numpy(), fit["pneumonia"].to_numpy()
    grup = fit["pasien"].astype(str).to_numpy()
    if SD["v2"]:
        _, nilai = T4.loso("SVM", X, y, grup, C_=C_, gamma=gamma)
        akhir = T4.latih(X, y, grup, C_=C_, gamma=gamma)
        yp, fp, _ = T5.ke_pasien(y, nilai, grup)
        return fp, yp, akhir
    nilai = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        nilai[i] = T4.buat_model(C_=C_, gamma=gamma).fit(X[tr], y[tr]).decision_function(X[i:i + 1])[0]
    return nilai, y, T4.buat_model(C_=C_, gamma=gamma).fit(X, y)


def lab_model(H, nama, anot):
    D = keputusan(H)
    gambar(None, fig_model(D))
    k1, k2 = st.columns([1, 1.3], gap="large")
    with k1:
        jarak = st.slider("Coba: jarak antara dua pasien di ruang 20 fitur", 0.0, 12.0, 4.0, 0.1, key="lab_jarak")
        g = D["gamma"]
        st.latex(rf"K = e^{{-{g:.3f}\cdot {jarak:.1f}^2}} = e^{{-{g * jarak ** 2:.3f}}} = \mathbf{{{np.exp(-g * jarak ** 2):.3f}}}")
        st.caption("K ≈ 1 → sangat mirip, pasien itu berpengaruh besar. K ≈ 0 → tidak mirip, hampir tidak berpengaruh.")
    with k2:
        urut = np.argsort(-np.abs(D["sumbangan"]))[:6]
        st.markdown("**6 vektor pendukung paling berpengaruh untuk rekaman peraga**")
        st.dataframe(pd.DataFrame({"pasien latih": D["pasien"][urut],
                                   "kelas": np.where(D["kelas"][urut] == 1, "pneumonia", "bukan"),
                                   "jarak": D["jarak"][urut].round(2), "K": D["K"][urut].round(3),
                                   "α": D["alpha"][urut].round(2), "sumbangan": D["sumbangan"][urut].round(3)}),
                     hide_index=True, width="stretch")
    gambar(None, fig_neraca(D))
    st.markdown("#### 🎛️ Apa yang terjadi jika C dan γ diubah?")
    st.caption("Untuk memahami parameter saja. Memilih C dan γ berdasarkan hasil uji yang sama adalah kecurangan "
               "(kebocoran), karena itu platform tetap memakai nilai bawaan C = 1 dan γ = 0,05.")
    k1, k2 = st.columns(2)
    C_ = k1.select_slider("C (toleransi kesalahan)", [0.01, 0.1, 1.0, 10.0, 100.0], value=1.0, key="lab_C")
    gamma = k2.select_slider("γ (jangkauan pengaruh)", [0.005, 0.02, 0.05, 0.2, 1.0], value=0.05, key="lab_g")
    with st.spinner(f"Melatih ulang SVM sekali untuk setiap pasien (LOSO, {SD['ringkasan']['pasien']} kali)…"):
        nilai, y, akhir = loso_svm(C_, gamma)
    pred = (nilai >= 0).astype(int)
    tp, fn = int(((y == 1) & (pred == 1)).sum()), int(((y == 1) & (pred == 0)).sum())
    tn, fp = int(((y == 0) & (pred == 0)).sum()), int(((y == 0) & (pred == 1)).sum())
    from sklearn.metrics import roc_auc_score
    c = st.columns(5)
    _nilai(c[0], "Vektor pendukung", int(akhir[-1].n_support_.sum()),
           f"dari {len(SD['fitur'])} {'rekaman' if SD['v2'] else 'pasien'}")
    _nilai(c[1], "Sensitivitas (LOSO, pasien)", f"{tp / max(tp + fn, 1):.0%}", f"{tp} dari {tp + fn} pneumonia")
    _nilai(c[2], "Spesifisitas (LOSO, pasien)", f"{tn / max(tn + fp, 1):.0%}", f"{tn} dari {tn + fp}")
    _nilai(c[3], "AUC (LOSO)", f"{roc_auc_score(y, nilai):.2f}")
    f_baru = float(akhir.decision_function(H["vektor"][None, :])[0])
    _nilai(c[4], "f(x) rekaman peraga", f"{f_baru:+.2f}", "pengaturan ini")


def lab_evaluasi(H, nama, anot):
    sk = SD["skor"]
    if sk is None or "SVM" not in sk:
        st.info("Skor LOSO belum ada. Jalankan MULAI.bat menu 3.")
        return
    if SD["v2"]:
        visual_tiga_lapis()
        st.markdown("#### 🎚️ Geser ambang pada hasil LOSO gabungan")
        k1, k2 = st.columns(2)
        tingkat = k1.radio("Satuan yang dinilai", ["Per pasien", "Per rekaman"], horizontal=True, key="ev_tingkat",
                           help="Per pasien: nilai f semua rekaman seorang pasien dirata-rata.")
        bagian = k2.radio("Bagian data", ["Gabungan"] + sorted(sk["sumber"].unique()), horizontal=True, key="ev_bag")
        tabel = sk.rename(columns={"SVM": "f"}) if tingkat == "Per pasien" else \
            SD["skor_rek"].rename(columns={"f_loso": "f"})
        if bagian != "Gabungan":
            tabel = tabel[tabel["sumber"] == bagian]
        y, s = tabel["pneumonia"].to_numpy(), tabel["f"].to_numpy()
        if y.sum() == 0 or y.sum() == len(y):
            st.info("Bagian ini hanya berisi satu kelas.")
            return
    else:
        y = sk["pneumonia"].to_numpy()
        s = sk["SVM"].to_numpy()
    amb = st.slider("Ambang keputusan: f(x) ≥ ambang → tebak pneumonia", float(np.floor(s.min() * 10) / 10),
                    float(np.ceil(s.max() * 10) / 10), 0.0, 0.05, key="lab_amb", help="Platform memakai 0")
    pred = (s >= amb).astype(int)
    tp, fn = int(((y == 1) & (pred == 1)).sum()), int(((y == 1) & (pred == 0)).sum())
    fp, tn = int(((y == 0) & (pred == 1)).sum()), int(((y == 0) & (pred == 0)).sum())
    sens, spes = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    ws = T5.wilson(tp, tp + fn)
    c = st.columns(4)
    _nilai(c[0], "Sensitivitas", f"{sens:.0%}", f"IK95% {ws[0]:.0%}–{ws[1]:.0%}")
    _nilai(c[1], "Spesifisitas", f"{spes:.0%}", f"{tn} dari {tn + fp}")
    _nilai(c[2], "Akurasi", f"{(tp + tn) / len(y):.0%}", "mudah menipu")
    _nilai(c[3], "Alarm palsu", fp, f"pneumonia terlewat: {fn}")
    from sklearn.metrics import roc_curve, roc_auc_score
    fpr, tpr, _ = roc_curve(y, s)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    t = np.array([[tp, fn], [fp, tn]])
    warna = np.array([["#ccfbf1", "#ffe4e6"], ["#ffe4e6", "#ccfbf1"]])
    for i in range(2):
        for j in range(2):
            ax[0].add_patch(plt.Rectangle((j, 1 - i), 1, 1, color=warna[i, j], ec="white", lw=3))
            ax[0].text(j + .5, 1.5 - i, f"{['TP', 'FN', 'FP', 'TN'][2 * i + j]}\n{t[i, j]}", ha="center", va="center",
                       fontsize=12, fontweight="bold", color=NAVY)
    ax[0].set_xlim(0, 2)
    ax[0].set_ylim(0, 2)
    ax[0].set_xticks([.5, 1.5], ["tebak pneu", "tebak bukan"])
    ax[0].set_yticks([1.5, .5], ["pneumonia", "bukan"])
    ax[0].grid(False)
    ax[0].set_title("Confusion matrix")
    ax[1].plot(fpr, tpr, color=INDIGO, lw=2)
    ax[1].plot([0, 1], [0, 1], color=MUTED, ls=":")
    ax[1].plot(1 - spes, sens, "o", color=AMBER, ms=11, mec=NAVY)
    ax[1].set_xlabel("1 − spesifisitas")
    ax[1].set_ylabel("sensitivitas")
    ax[1].set_title(f"ROC · AUC = {roc_auc_score(y, s):.2f}")
    rng = np.random.default_rng(0)
    for lab, wn in ((0, "#a5b4fc"), (1, CORAL)):
        v = s[y == lab]
        ax[2].scatter(v, lab + rng.uniform(-.15, .15, len(v)), s=20, color=wn, alpha=.8)
    ax[2].axvline(amb, color=NAVY, lw=2)
    ax[2].axvspan(amb, s.max() + .3, color=CORAL, alpha=.06)
    ax[2].set_yticks([0, 1], ["bukan", "pneumonia"])
    ax[2].set_xlabel("nilai keputusan f(x) saat LOSO")
    ax[2].set_title("Kanan garis = ditebak pneumonia")
    fig.tight_layout()
    gambar(None, fig)
    visual_evaluasi_tambahan()


def _sel(m):
    if m is None:
        return ["–"] * 4
    auc = m["auc"]
    return [f"{m['TP']}/{m['TP'] + m['FN']} ({m['sensitivitas']:.0%})",
            f"{m['wilson_sens'][0]:.0%}–{m['wilson_sens'][1]:.0%}",
            f"{m['TN']}/{m['TN'] + m['FP']} ({m['spesifisitas']:.0%})",
            "–" if not auc else (f"{auc[0]:.2f}" if auc[1] == auc[2] else f"{auc[0]:.2f} ({auc[1]:.2f}–{auc[2]:.2f})")]


def visual_tiga_lapis():
    ev = RK["evaluasi"]
    baris = []
    def tambah(lapis, latih, uji, d):
        if d:
            p_, r_ = _sel(d["pasien"]), d["rekaman"]
            baris.append([lapis, latih, uji, *p_, f"{r_['TP']}/{r_['TP'] + r_['FN']}", f"{r_['TN']}/{r_['TN'] + r_['FP']}"])
    tambah("1 · eksternal", "ICBHI", "KAUH", ev["lintas"].get("ICBHI->KAUH"))
    tambah("2 · eksternal", "KAUH", "ICBHI", ev["lintas"].get("KAUH->ICBHI"))
    tambah("3 · LOSO gabungan", "ICBHI + KAUH", "semua pasien", ev["loso_gabungan"])
    for nm, d in ev.get("loso_gabungan_per_sumber", {}).items():
        tambah("3 · LOSO gabungan", "ICBHI + KAUH", f"bagian {nm}", d)
    for nm, d in ev.get("loso_sendiri", {}).items():
        tambah("pembanding", f"hanya {nm}", f"{nm} (LOSO)", d)
    st.markdown("#### 🧪 Evaluasi tiga lapis")
    st.caption("Setiap angka berasal dari pasien yang tidak pernah dipakai melatih model yang mengujinya. "
               "Per pasien = nilai f semua rekaman pasien itu dirata-rata; f ≥ 0 → tebak pneumonia.")
    st.dataframe(pd.DataFrame(baris, columns=["Lapis", "Latih dengan", "Uji pada", "Sensitivitas (pasien)",
                                              "IK95% sens", "Spesifisitas (pasien)", "AUC (pasien)",
                                              "Sens (rekaman)", "Spes (rekaman)"]),
                 hide_index=True, width="stretch")
    ps = RK.get("per_sumber", {})
    if ps:
        st.caption(" · ".join(f"**{k}**: {v['pasien']} pasien ({v['pasien_pneumonia']} pneumonia), {v['rekaman']} rekaman"
                              for k, v in ps.items()))
    b = ev.get("bias_dataset")
    if b and b.get("auc") is not None:
        html(f"""<div class="grid g2"><div class="stat aksen"><div class="v">{b['auc']:.2f}</div>
          <div class="l">AUC model yang menebak asal dataset (ICBHI atau KAUH) dari 20 fitur yang sama. 0,5 = tidak bisa
          dibedakan; mendekati 1 = perbedaan alat/rumah sakit sangat kuat dan bisa mengecoh model pneumonia.</div></div>
          <div class="stat"><div class="v">{RK['svm']['vektor_pendukung'][0] + RK['svm']['vektor_pendukung'][1]}</div>
          <div class="l">vektor pendukung model akhir ({RK['svm']['vektor_pendukung'][1]} pneumonia), dilatih dari
          {RK['rekaman']} rekaman, tiap pasien berbobot sama</div></div></div>""")
        st.write("")


def visual_evaluasi_tambahan():
    kb = RK["kebocoran"]
    if SD["v2"]:
        html(f"""<div class="grid g2">
          <div class="stat aksen"><div class="v">{kb['acak_per_siklus']:.0%}</div>
            <div class="l">balanced accuracy per siklus jika siklus dibagi acak (BOCOR: pasien sama di latih & uji)</div></div>
          <div class="stat"><div class="v">{kb['per_pasien']:.0%}</div>
            <div class="l">balanced accuracy per siklus jika dipisah per pasien (jujur)</div></div></div>""")
        s1 = RK.get("satu_alat")
        if s1:
            st.write("")
            st.markdown(f"**Kendali bias alat** · hanya ICBHI {s1['alat']} ({s1['pasien']} pasien, {s1['pneumonia']} "
                        "pneumonia), LOSO")
            st.dataframe(pd.DataFrame([["per pasien", *_sel(s1["hasil"]["pasien"])],
                                       ["per rekaman", *_sel(s1["hasil"]["rekaman"])]],
                                      columns=["satuan", "sensitivitas", "IK95% sens", "spesifisitas", "AUC"]),
                         hide_index=True, width="stretch")
        return
    st.dataframe(tabel_model(RK["model"]), hide_index=True, width="stretch")
    html(f"""<div class="grid g3">
      <div class="stat"><div class="v">{1 - RK['pneumonia'] / RK['pasien']:.0%}</div>
        <div class="l">akurasi jika menebak 'bukan' untuk semua pasien (sensitivitas 0%) → akurasi menipu</div></div>
      <div class="stat aksen"><div class="v">{kb['acak_per_siklus']:.0%}</div>
        <div class="l">balanced accuracy jika siklus dibagi acak (BOCOR: pasien sama di latih & uji)</div></div>
      <div class="stat"><div class="v">{kb['per_pasien']:.0%}</div>
        <div class="l">balanced accuracy per pasien (jujur, {kb.get('model', 'Random Forest')} per siklus)</div></div></div>""")
    if kb.get("model") != "SVM":
        st.caption("Angka kebocoran ini dari hasil pipeline lama (Random Forest). Jalankan MULAI.bat menu 3 agar "
                   "dihitung ulang dengan SVM.")
    if RK.get("satu_alat"):
        s1 = RK["satu_alat"]
        st.markdown(f"**Kendali bias alat** · hanya {s1['alat']} ({s1['pasien']} pasien, {s1['pneumonia']} pneumonia)")
        st.dataframe(tabel_model(s1["model"]), hide_index=True, width="stretch")


LAB = {"data": lab_data, "resample": lab_resample, "bandpass": lab_bandpass, "zscore": lab_zscore,
       "energi": lab_energi, "segmentasi": lab_segmentasi, "crackle": lab_crackle, "fitur": lab_fitur,
       "model": lab_model, "evaluasi": lab_evaluasi}


# ---------------------------------------------------------------- kalkulator hitung tangan
def kalk_zscore():
    teks = st.text_input("Angka, pisahkan koma", "2, 4, 6", key="k_z")
    try:
        a = np.array([float(v) for v in teks.split(",")])
        st.write(f"μ = {a.mean():.3f} · σ = {a.std():.3f} · z = {np.round(T1.zscore(a), 3).tolist()}")
    except ValueError:
        st.write("Isi dengan angka.")


def kalk_resample():
    k = st.columns(2)
    fa = k[0].number_input("f_s asli (Hz)", 100, 200000, 44100, key="k_fa")
    d = k[1].number_input("Durasi (s)", 0.1, 600.0, 20.0, key="k_d")
    st.write(f"Sampel asli = {ribu(fa * d)} → sesudah = {ribu(fa * d * C.FS / fa)} · Nyquist baru = {C.FS // 2} Hz")


def kalk_energi():
    teks = st.text_input("Isi satu jendela (pisahkan koma)", "1, -1, 1, -1", key="k_e")
    try:
        a = np.array([float(v) for v in teks.split(",")])
        st.write(f"varians = {a.var():.4f} · E = log(varians) = {np.log(a.var() + 1e-12):.4f}")
    except ValueError:
        st.write("Isi dengan angka.")


def kalk_ritme():
    k = st.columns(2)
    ti = k[0].number_input("Ti (detik)", 0.2, 10.0, 1.2, key="k_ti")
    te = k[1].number_input("Te (detik)", 0.2, 10.0, 1.8, key="k_te")
    rr, ei = T2.ritme(ti, te)
    st.write(f"Laju napas = 60/{ti + te:.2f} = **{rr:.1f} per menit** · I:E = 1 : {ei:.2f}")


def kalk_crackle():
    k = st.columns(3)
    lat = k[0].number_input("Latar (median)", 0.0, 10.0, 0.4, key="k_lat")
    kal = k[1].number_input("Kali ambang", 1.0, 10.0, 3.0, key="k_kal")
    en = k[2].number_input("Energi titik", 0.0, 20.0, 1.5, key="k_en")
    batas = max(kal * lat, 1.0)
    st.write(f"Batas = maks({kal:g} × {lat:g}, 1) = {batas:.2f} → **{'crackle' if en > batas else 'bukan crackle'}**")


def kalk_centroid():
    f = st.text_input("Frekuensi (Hz)", "100, 200, 400", key="k_f")
    p = st.text_input("Daya", "5, 3, 2", key="k_p")
    try:
        ff, pp = [float(v) for v in f.split(",")], [float(v) for v in p.split(",")]
        st.write(f"centroid = Σ f·P / Σ P = {T3.centroid(ff, pp):.1f} Hz")
    except (ValueError, ZeroDivisionError):
        st.write("Isi dengan angka, jumlahnya sama.")


def kalk_kernel():
    k = st.columns(3)
    g = k[0].number_input("γ", 0.001, 5.0, 0.05, key="k_g")
    d = k[1].number_input("jarak²", 0.0, 500.0, 4.0, key="k_d2")
    a = k[2].number_input("α · y", -20.0, 20.0, 2.0, key="k_a")
    K_ = np.exp(-g * d)
    st.write(f"K = e^(−{g:g}·{d:g}) = {K_:.3f} · sumbangan α·y·K = {a * K_:+.3f}")


def kalk_confusion():
    k = st.columns(4)
    tp, fn, fp, tn = (k[i].number_input(n, 0, 10000, v, key=f"k_{n}") for i, (n, v) in
                      enumerate((("TP", 8), ("FN", 3), ("FP", 10), ("TN", 90))))
    if tp + fn and tn + fp:
        st.write(f"Sensitivitas {tp / (tp + fn):.0%} · spesifisitas {tn / (tn + fp):.0%} · "
                 f"akurasi {(tp + tn) / (tp + fn + fp + tn):.0%}")


KALKULATOR = {"resample": kalk_resample, "zscore": kalk_zscore, "energi": kalk_energi, "segmentasi": kalk_ritme,
              "crackle": kalk_crackle, "fitur": kalk_centroid, "model": kalk_kernel, "evaluasi": kalk_confusion}

KODE = {"data": [baca_wav], "resample": [T1.resample], "bandpass": [T1.bandpass], "zscore": [T1.zscore],
        "energi": [T2.envelope], "segmentasi": [T2.segmentasi, T2.siklus_otomatis],
        "crackle": [T2.energi_pendek, T2.deteksi_crackle], "fitur": [T3.spektrum, T3.fitur_siklus, T3.ringkas],
        "model": [T4.buat_model, T4.rincian_keputusan], "evaluasi": [T4.loso, T5.metrik, T5.wilson]}


def tabel_model(d):
    return pd.DataFrame([{"model": n, "sensitivitas": f"{m['sensitivitas']:.0%}",
                          "IK95% sens": f"{m['wilson_sens'][0]:.0%}–{m['wilson_sens'][1]:.0%}",
                          "spesifisitas": f"{m['spesifisitas']:.0%}", "akurasi": f"{m['akurasi']:.0%}",
                          "AUC (IK95%)": f"{m['auc'][0]:.2f} ({m['auc'][1]:.2f}–{m['auc'][2]:.2f})"}
                         for n, m in d.items()])


# ===================================================================== HALAMAN 2: UJI (cuci mobil)
STASIUN = [
    ("masuk", "🗂️", "Data", "Membaca file"),
    ("resample", "🔁", "Resampling", "Samakan ke 4000 Hz"),
    ("bandpass", "🎚️", "Band-pass", "Saring 50–500 Hz"),
    ("zscore", "⚖️", "Z-score", "Setarakan volume"),
    ("energi", "📈", "Garis energi", "Ukur kekuatan napas"),
    ("potong", "✂️", "Potong siklus", "Tarik + buang napas"),
    ("crackle", "🔍", "Cari crackle", "Letupan pendek"),
    ("fitur", "🧮", "Fitur", "10 ciri → 20 angka"),
    ("putusan", "🧠", "Keputusan SVM", "Nilai keputusan f(x)"),
]
KECEPATAN = {"🐢 Lambat": 1.8, "🚗 Normal": 1.0, "🚀 Cepat": 0.35}


def tracker(ph, selesai, aktif=None):
    isi = []
    for i, (_, ik, nama, _) in enumerate(STASIUN):
        k = "done" if i < selesai else ("aktif" if i == aktif else "")
        isi.append(f'<div class="stn {k}"><span class="ik">{ik}</span>{nama}</div>')
    ph.markdown('<div class="track">' + "".join(isi) + "</div>", unsafe_allow_html=True)


def kepala_stasiun(i):
    _, ik, nama, sub = STASIUN[i]
    k1, k2 = st.columns([5, 1.3], vertical_alignment="center")
    k1.markdown(f'<div class="stasiun-head"><span class="no">STASIUN {i + 1}/{len(STASIUN)}</span>'
                f'<h3>{ik} {nama}</h3><span class="sub">· {sub}</span></div>', unsafe_allow_html=True)
    k2.button("📘 Pelajari di modul", key=f"pelajari_{i}", on_click=ke_modul, args=(i,), width="stretch")


def ke_modul(i):
    st.session_state.halaman = "modul"
    st.session_state.tahap = i


class Pemutar:
    """Mengatur jeda animasi. anim=False → langsung frame terakhir."""

    def __init__(self, anim, faktor):
        self.anim, self.faktor = anim, faktor

    def jeda(self, s=0.35):
        if self.anim:
            time.sleep(s * self.faktor)

    def frames(self, n):
        return range(n) if self.anim else [n - 1]


def log(ph, baris):
    ph.markdown('<div class="log">' + "<br>".join(baris) + "</div>", unsafe_allow_html=True)


# ---- stasiun 1
def s_masuk(H, P, nama):
    kepala_stasiun(0)
    st.caption("Sinyal dibaca dari file, kanal stereo dirata-rata, lalu dibagi nilai absolut terbesar agar rentangnya −1 … 1.")
    lg, gph = st.empty(), st.empty()
    t = np.arange(len(H["x"])) / H["fs"]
    tt, yy = tipis(t, H["x"], 6000)
    for k in P.frames(8):
        fig, ax = plt.subplots(figsize=(11, 2.4))
        n = int(len(tt) * (k + 1) / 8)
        ax.plot(tt[:n], yy[:n], color=INK, lw=0.5)
        ax.set_xlim(0, t[-1])
        ax.set_ylim(-1.05, 1.05)
        ax.set_title("Sinyal mentah masuk ke mesin")
        ax.set_xlabel("detik")
        fig.tight_layout()
        gambar(gph, fig)
        log(lg, [f"› membaca <span class='k'>{nama}</span>",
                 f"› {H['fs']:,} sampel/detik × {H['durasi']:.2f} s = {len(H['x']):,} sampel".replace(",", "."),
                 f"› memuat … {int(100 * (k + 1) / 8)}%"])
        P.jeda(0.12)
    c = st.columns(4)
    c[0].metric("Durasi", f"{H['durasi']:.1f} s")
    c[1].metric("Sampling asli", f"{H['fs']:,} Hz".replace(",", "."))
    c[2].metric("Jumlah sampel", f"{len(H['x']):,}".replace(",", "."))
    c[3].metric("Siklus", f"{len(H['siklus'])}", "dari anotasi" if not H["otomatis"] else "ditebak otomatis",
                delta_color="off")


# ---- stasiun 2
def s_resample(H, P):
    kepala_stasiun(1)
    st.caption("Semua rekaman disamakan ke 4000 sampel per detik. Filter anti-aliasing membuang frekuensi di atas 2000 Hz dulu.")
    lg, gph = st.empty(), st.empty()
    i0 = int(len(H["x"]) * 0.45)
    dur = 0.012
    xa = H["x"][i0:i0 + int(dur * H["fs"])]
    ta = np.arange(len(xa)) / H["fs"] * 1000
    j0 = int(i0 / H["fs"] * C.FS)
    xr = H["r"][j0:j0 + int(dur * C.FS)]
    tr = np.arange(len(xr)) / C.FS * 1000
    for k in P.frames(3):
        fig, ax = plt.subplots(figsize=(11, 2.6))
        ax.plot(ta, xa, color="#cbd5e1", lw=1)
        ax.plot(ta, xa, "o", color="#94a3b8", ms=3, label=f"asli {H['fs']} Hz ({len(xa)} titik)")
        if k >= 1:
            ax.plot(tr, xr, "o-", color=INDIGO, ms=7, lw=1.4, label=f"baru {C.FS} Hz ({len(xr)} titik)")
        ax.set_title("Zoom 12 ms: titik sampel sebelum dan sesudah")
        ax.set_xlabel("milidetik")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        gambar(gph, fig)
        baris = [f"› rasio {C.FS}/{H['fs']} → resample_poly (filter polifase)"]
        if k >= 1:
            baris.append(f"› {len(H['x']):,} → {len(H['r']):,} sampel".replace(",", "."))
        if k >= 2:
            baris.append(f"› Nyquist baru = {C.FS // 2} Hz ✓ pita 50–500 Hz aman")
        log(lg, baris)
        P.jeda(0.6)


# ---- stasiun 3
def s_bandpass(H, P):
    kepala_stasiun(2)
    st.caption("Butterworth orde 4, 50–500 Hz, maju-mundur (fase nol). Dengung rendah dan desis tinggi dibuang.")
    lg, gph = st.empty(), st.empty()
    f0, p0 = welch(H["r"], fs=C.FS, nperseg=1024)
    f1, p1 = welch(H["bp"], fs=C.FS, nperseg=1024)
    sos = butter(4, C.BAND, btype="bandpass", fs=C.FS, output="sos")
    w, h = sosfreqz(sos, worN=1024, fs=C.FS)
    t = np.arange(len(H["r"])) / C.FS
    buang = 1 - p1.sum() / p0.sum()
    for k in P.frames(4):
        fig, ax = plt.subplots(1, 2, figsize=(11, 3), gridspec_kw={"width_ratios": [1, 1.3]})
        ax[0].semilogy(f0, p0, color="#94a3b8", lw=1.2, label="sebelum")
        if k >= 1:
            ax[0].axvspan(*C.BAND, color=TEAL, alpha=0.12)
            a2 = ax[0].twinx()
            a2.plot(w, np.abs(h) ** 2, color=TEAL, ls="--", lw=1.3)
            a2.set_ylim(0, 1.2)
            a2.set_yticks([])
            a2.grid(False)
        if k >= 2:
            ax[0].semilogy(f1, p1 + 1e-12, color=INDIGO, lw=1.6, label="sesudah")
        ax[0].set_xlim(0, 2000)
        ax[0].set_title("Spektrum daya")
        ax[0].set_xlabel("Hz")
        ax[0].legend(fontsize=8, loc="upper right")
        ax[1].plot(*tipis(t, H["r"] / (np.abs(H["r"]).max() + 1e-12)), color="#cbd5e1", lw=0.5, label="sebelum")
        if k >= 3:
            ax[1].plot(*tipis(t, H["bp"] / (np.abs(H["bp"]).max() + 1e-12)), color=INDIGO, lw=0.5, label="sesudah")
        ax[1].set_title("Gelombang (dinormalkan)")
        ax[1].set_xlabel("detik")
        ax[1].legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        gambar(gph, fig)
        log(lg, ["› menyusun filter Butterworth orde 4 (bentuk SOS)",
                 "› memasang pita 50–500 Hz" if k >= 1 else "› …",
                 f"› menyaring maju lalu mundur · {buang:.0%} daya di luar pita dibuang" if k >= 2 else "› …",
                 "› selesai ✓" if k >= 3 else "› …"])
        P.jeda(0.55)
    c1, c2 = st.columns(2)
    c1.caption("🔈 dengarkan sebelum")
    c1.audio(H["r"] / (np.abs(H["r"]).max() + 1e-12), sample_rate=C.FS)
    c2.caption("🔊 dengarkan sesudah")
    c2.audio(H["bp"] / (np.abs(H["bp"]).max() + 1e-12), sample_rate=C.FS)


# ---- stasiun 4
def s_zscore(H, P):
    kepala_stasiun(3)
    lg, gph = st.empty(), st.empty()
    for k in P.frames(2):
        fig, ax = plt.subplots(1, 2, figsize=(11, 2.7))
        ax[0].hist(H["bp"], bins=90, color="#cbd5e1")
        ax[0].axvline(H["mu"], color=CORAL, lw=1.4)
        ax[0].set_title(f"Sebelum: μ = {H['mu']:.4f}, σ = {H['sd']:.4f}")
        if k >= 1:
            ax[1].hist(H["z"], bins=90, color=TEAL)
            ax[1].axvline(0, color=CORAL, lw=1.4)
            ax[1].set_title("Sesudah: μ = 0, σ = 1")
        else:
            ax[1].set_axis_off()
        fig.tight_layout()
        gambar(gph, fig)
        log(lg, [f"› μ = {H['mu']:.5f}   σ = {H['sd']:.5f}",
                 "› z[n] = (x[n] − μ) / σ  untuk setiap sampel" + (" ✓" if k >= 1 else " …"),
                 f"› contoh: x = {H['bp'][1000]:.4f} → z = {H['z'][1000]:.3f}" if k >= 1 else ""])
        P.jeda(0.7)
    st.latex(rf"z = \frac{{x - {H['mu']:.4f}}}{{{H['sd']:.4f}}}")


# ---- stasiun 5
def s_energi(H, P):
    kepala_stasiun(4)
    st.caption("Jendela 20 ms digeser setiap 5 ms. Di setiap posisi dihitung log varians: garis energi naik saat ada aliran udara.")
    lg, gph = st.empty(), st.empty()
    tz = np.arange(len(H["z"])) / C.FS
    zt = tipis(tz, H["z"])
    we, e = H["waktu_e"], H["e"]
    nf = 14
    for k in P.frames(nf):
        n = int(len(e) * (k + 1) / nf)
        fig, ax = plt.subplots(2, 1, figsize=(11, 3.8), sharex=True)
        ax[0].plot(*zt, color=INK, lw=0.4)
        pos = we[n - 1]
        ax[0].axvspan(pos - 0.25, pos + 0.25, color=AMBER, alpha=0.35, lw=0)
        ax[0].set_title("Jendela bergerak menyusuri sinyal (kotak kuning diperbesar agar terlihat)")
        ax[1].plot(we[:n], e[:n], color=INDIGO, lw=0.8)
        ax[1].set_xlim(0, tz[-1])
        ax[1].set_ylim(e.min() - 0.3, e.max() + 0.3)
        ax[1].set_title("Garis energi E = log var(jendela)")
        ax[1].set_xlabel("detik")
        fig.tight_layout()
        gambar(gph, fig)
        log(lg, [f"› jendela ke-{n:,} dari {len(e):,}   t = {pos:.2f} s   E = {e[n - 1]:.2f}".replace(",", ".")])
        P.jeda(0.12)


# ---- stasiun 6
def s_potong(H, P):
    kepala_stasiun(5)
    if H["otomatis"]:
        st.warning("Tidak ada anotasi .txt → batas siklus ditebak dari garis energi (asumsi: dua bagian berurutan = satu napas).")
    else:
        st.caption("Batas siklus diambil dari anotasi ahli (.txt). Gunting memotong di setiap batas.")
    lg, gph = st.empty(), st.empty()
    tz = np.arange(len(H["z"])) / C.FS
    zt = tipis(tz, H["z"])
    S = H["siklus"]
    for k in P.frames(len(S)):
        fig, ax = plt.subplots(figsize=(11, 2.8))
        ax.plot(*zt, color="#cbd5e1", lw=0.4)
        for i, (a, b) in enumerate(S[:k + 1]):
            ax.axvspan(a, b, color=SIKLUS_WARNA[i % 2], alpha=0.75, lw=0)
            ax.axvline(a, color=NAVY, lw=0.8, ls="--")
            ax.text((a + b) / 2, 0.93, f"S{i + 1}", ha="center", transform=ax.get_xaxis_transform(),
                    fontsize=8, fontweight="bold", color=NAVY)
        a, b = S[k]
        m = (tz >= a) & (tz < b)
        ax.plot(*tipis(tz[m], H["z"][m]), color=INDIGO, lw=0.5)
        ax.text(a, 0.04, " ✂", transform=ax.get_xaxis_transform(), fontsize=14, color=CORAL)
        ax.set_xlim(0, tz[-1])
        ax.set_title(f"Memotong siklus {k + 1} dari {len(S)}")
        ax.set_xlabel("detik")
        fig.tight_layout()
        gambar(gph, fig)
        log(lg, [f"› siklus {k + 1}: {a:.2f} → {b:.2f} s  (durasi {b - a:.2f} s)" +
                 ("  <span class='r'>terlalu pendek, dilewati</span>" if not H["dipakai"][k] else "")])
        P.jeda(0.4)
    dur = np.array([b - a for a, b in S])
    c = st.columns(4)
    c[0].metric("Jumlah siklus", len(S))
    c[1].metric("Rata-rata durasi", f"{dur.mean():.2f} s")
    c[2].metric("Laju napas", f"{60 / dur.mean():.1f} /menit")
    c[3].metric("Siklus dipakai", f"{sum(H['dipakai'])}", "≥ 0,2 s", delta_color="off")


# ---- stasiun 7
def s_crackle(H, P):
    kepala_stasiun(6)
    st.caption("Setiap siklus diperiksa: energi pendek (5 ms) dibandingkan dengan 3 × median 100 ms di sekitarnya. "
               "Lonjakan yang lolos = dugaan crackle (garis merah).")
    lg, gph, tph = st.empty(), st.empty(), st.empty()
    tz = np.arange(len(H["z"])) / C.FS
    zt = tipis(tz, H["z"])
    S = H["siklus"]
    def baris(i):
        a, b = S[i]
        return {"siklus": i + 1, "mulai–selesai (s)": f"{a:.2f}–{b:.2f}", "durasi (s)": round(b - a, 2),
                "dugaan crackle": len(H["crackle"][i]),
                "crackle/detik": round(len(H["crackle"][i]) / (b - a), 2) if H["dipakai"][i] else None,
                "anotasi ahli": ("ada" if H["ahli"][i] else "tidak") if H["ahli"][i] is not None else "–"}

    for k in P.frames(len(S)):
        tabel = [baris(i) for i in range(k + 1)]
        a, b = S[k]
        pot = H["z"][int(a * C.FS):int(b * C.FS)]
        tp = a + np.arange(len(pot)) / C.FS
        fig = plt.figure(figsize=(11, 4.2))
        gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.2], hspace=0.55)
        a0 = fig.add_subplot(gs[0])
        a0.plot(*zt, color="#cbd5e1", lw=0.4)
        semua = [c for j in range(k + 1) for c in H["crackle"][j]]
        for c in semua:
            a0.axvline(c, color=CORAL, lw=0.7, alpha=0.8)
        a0.axvspan(a, b, color=AMBER, alpha=0.3, lw=0)
        a0.set_xlim(0, tz[-1])
        a0.set_title(f"Pemindai di siklus {k + 1} · total ditemukan sejauh ini: {len(semua)}")
        a1 = fig.add_subplot(gs[1])
        if len(pot) > 10:
            env = T2.energi_pendek(pot)
            lok = median_filter(env, int(0.1 * C.FS))
            a1.plot(tp, pot / (np.abs(pot).max() + 1e-12) * env.max(), color="#cbd5e1", lw=0.5, label="sinyal (skala)")
            a1.plot(tp, env, color=INDIGO, lw=0.9, label="energi pendek")
            a1.plot(tp, C.CRACKLE_KALI * lok, color=AMBER, lw=1.4, label="3 × latar")
            for c in H["crackle"][k]:
                a1.axvline(c, color=CORAL, lw=1.2)
            a1.legend(fontsize=7.5, loc="upper right", ncol=3)
        a1.set_title(f"Siklus {k + 1} diperbesar · {len(H['crackle'][k])} dugaan crackle")
        a1.set_xlabel("detik")
        gambar(gph, fig)
        ahli = H["ahli"][k]
        log(lg, [f"› memindai siklus {k + 1}/{len(S)}  ({a:.2f}–{b:.2f} s)",
                 f"› <span class='r'>{len(H['crackle'][k])} lonjakan</span> melewati ambang" if H["crackle"][k]
                 else "› tidak ada lonjakan yang melewati ambang",
                 f"› anotasi ahli: {'crackle ADA' if ahli else 'tidak ada crackle'}" if ahli is not None else "› anotasi ahli: –"])
        tph.dataframe(pd.DataFrame(tabel), hide_index=True, width="stretch", height=min(38 + 35 * len(tabel), 300))
        P.jeda(0.55)
    st.caption("Dugaan crackle belum tervalidasi: ketukan stetoskop atau bunyi jantung bisa ikut tertandai. "
               "Kolom 'anotasi ahli' adalah pembanding per siklus dari ICBHI.")


# ---- stasiun 8
def s_fitur(H, P):
    kepala_stasiun(7)
    st.caption("Untuk setiap siklus: spektrum Welch → 10 ciri. Lalu semua siklus diringkas menjadi median dan IQR = 20 angka.")
    lg, gph, tph = st.empty(), st.empty(), st.empty()
    F = H["F"]
    idx = [i for i, d in enumerate(H["dipakai"]) if d]
    for k in P.frames(len(idx)):
        i = idx[k]
        gambar(gph, fig_fitur(H, i))
        tampil = F.iloc[:k + 1].copy()
        tampil.insert(0, "siklus", [j + 1 for j in idx[:k + 1]])
        tph.dataframe(tampil.round(3), hide_index=True, width="stretch", height=min(38 + 35 * (k + 1), 260))
        log(lg, [f"› siklus {i + 1}: centroid {F.iloc[k]['centroid']:.0f} Hz · puncak {F.iloc[k]['frek_puncak']:.0f} Hz "
                 f"· entropi {F.iloc[k]['entropi']:.2f} · crackle/s {F.iloc[k]['crackle_per_detik']:.2f}"])
        P.jeda(0.4)
    st.markdown("**Ringkasan rekaman: 20 angka yang masuk ke model**")
    q1, q3 = F.quantile(0.25), F.quantile(0.75)
    st.dataframe(pd.DataFrame({"fitur": [K.FITUR[n][0] for n in C.NAMA_FITUR], "satuan": [K.FITUR[n][1] for n in C.NAMA_FITUR],
                               "median": F.median().round(4).to_numpy(), "IQR (Q3−Q1)": (q3 - q1).round(4).to_numpy(),
                               "arti": [K.FITUR[n][2] for n in C.NAMA_FITUR]}),
                 hide_index=True, width="stretch")


# ---- stasiun 9
def s_putusan(H, P):
    kepala_stasiun(8)
    st.caption("20 angka distandarkan, lalu dibandingkan dengan setiap vektor pendukung (pasien latih di dekat batas). "
               "Tiap vektor pendukung menyumbang αᵢ·yᵢ·K; semua dijumlah dengan bias b menjadi nilai keputusan f(x).")
    D = keputusan(H)
    lg, gph, mph = st.empty(), st.empty(), st.empty()
    urut = np.argsort(-np.abs(D["sumbangan"]))
    n_sv = len(urut)
    nf = 10
    for f in P.frames(nf):
        n = int(np.ceil(n_sv * (f + 1) / nf))
        pilih = urut[:n]
        nilai = D["b"] + D["sumbangan"][pilih].sum()
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
        fig_peta(D, ax[0])
        fig_tarikan(D, 12, n, ax[1])
        fig.tight_layout()
        gambar(gph, fig)
        mph.markdown(meter(nilai), unsafe_allow_html=True)
        j = urut[n - 1]
        log(lg, [f"› standarisasi 20 fitur ✓ · γ = {D['gamma']:.3f} · bias b = {D['b']:+.3f}",
                 f"› membandingkan dengan vektor pendukung {n}/{n_sv} … terakhir: pasien {D['pasien'][j]} "
                 f"({'pneumonia' if D['kelas'][j] == 1 else 'bukan'}), jarak {D['jarak'][j]:.2f}, K = {D['K'][j]:.3f}",
                 f"› f(x) sementara = b + Σ sumbangan = <span class='k'>{nilai:+.3f}</span>"])
        P.jeda(0.3)
    gambar(None, fig_neraca(D))
    with st.expander("Tabel lengkap: semua vektor pendukung dan sumbangannya"):
        st.dataframe(pd.DataFrame({"pasien latih": D["pasien"],
                                   "kelas": np.where(D["kelas"] == 1, "pneumonia", "bukan"),
                                   "α": D["alpha"].round(3), "jarak": D["jarak"].round(3), "K": D["K"].round(4),
                                   "sumbangan α·y·K": D["sumbangan"].round(4)}).iloc[urut],
                     hide_index=True, width="stretch")
        st.latex(rf"f(x) = {D['b']:.3f} + ({D['sumbangan'].sum():+.3f}) = {D['f']:+.3f}")
    with st.expander("Nilai 20 fitur rekaman ini setelah distandarkan (z)"):
        st.dataframe(pd.DataFrame({"fitur": T3.NAMA_RINGKAS, "nilai asli": H["vektor"].round(4),
                                   "z = (nilai − rata-rata latih)/sd": D["z"].round(3)}),
                     hide_index=True, width="stretch")
        st.caption("z besar (positif/negatif) = fitur ini jauh dari rata-rata pasien latih. Ini bukan bobot model; "
                   "SVM RBF memakai seluruh 20 nilai sekaligus lewat jarak.")


def meter(f, batas=3.0):
    pos = (np.clip(f, -batas, batas) + batas) / (2 * batas) * 100
    return (f'<div style="margin:6px 0 4px;font-weight:700;color:#0f172a">Nilai keputusan SVM f(x) = {f:+.3f}</div>'
            f'<div class="meter"><div class="jarum" style="left:calc({pos:.1f}% - 2px)"></div></div>'
            '<div style="display:flex;justify-content:space-between;font-size:.75rem;color:#64748b;margin-top:4px">'
            f'<span>≤ −{batas:g} · jelas sisi bukan</span><span>0 · batas keputusan</span>'
            f'<span>≥ +{batas:g} · jelas sisi pneumonia</span></div>')


def peringatan_rekaman(H, nama):
    """Daftar peringatan agar hasil tidak salah dibaca."""
    out = []
    n_sik = sum(H["dipakai"])
    if n_sik < C.SIKLUS_SEDIKIT:
        out.append(f"Hanya **{n_sik} siklus** yang bisa dihitung. Angka IQR (sebaran antar siklus) dari "
                   f"{n_sik} siklus hampir tidak bermakna, sehingga 10 dari 20 fitur tidak bisa dipercaya. "
                   "Gunakan rekaman lebih panjang (≥ 15 detik).")
    inf = info_nama(nama)
    sumber_latih = set(np.unique(SD.get("latih_sumber", np.array(["ICBHI"]))))
    if inf is None:
        out.append("Nama file bukan format ICBHI atau KAUH, jadi asal alat dan pasiennya tidak diketahui. Model hanya "
                   f"pernah belajar dari {' dan '.join(sorted(sumber_latih))}; rekaman dari alat atau tempat lain bisa "
                   "dinilai keliru (pergeseran domain).")
    elif inf["sumber"] not in sumber_latih:
        out.append(f"Rekaman ini dari dataset **{inf['sumber']}**, sedangkan model hanya dilatih dengan "
                   f"{' dan '.join(sorted(sumber_latih))}. Hasilnya adalah uji lintas dataset, bukan pemakaian normal. "
                   "Jalankan MULAI.bat menu 3 agar model belajar dari ICBHI + KAUH.")
    if H["otomatis"]:
        out.append("Tanpa anotasi .txt: batas siklus ditebak otomatis (dua bagian berurutan dianggap satu napas).")
    return out


def kartu_hasil(H, nama):
    D = keputusan(H)
    f = D["f"]
    f_jujur = SD["loso_rek"].get(stem_asli(nama))
    ya = (f_jujur if f_jujur is not None else f) >= 0
    urut = np.argsort(-D["K"])[:3]
    mirip = ", ".join(f"pasien {D['pasien'][j]} ({'pneumonia' if D['kelas'][j] == 1 else 'bukan'}, K={D['K'][j]:.2f})"
                      for j in urut)
    pos = D["sumbangan"][D["sumbangan"] > 0].sum()
    neg = D["sumbangan"][D["sumbangan"] < 0].sum()
    tot_c = sum(len(c) for c in H["crackle"])
    dur = np.mean([b_ - a_ for a_, b_ in H["siklus"]])
    if f_jujur is not None:
        utama, ket_utama = f_jujur, "nilai keputusan jujur (LOSO)"
        catatan = (f"Rekaman ini ada di data latih. Angka besar di kiri berasal dari model yang <b>tidak pernah melihat "
                   f"pasien ini</b> (LOSO), jadi itulah nilai yang jujur. Model akhir di platform (sudah pernah "
                   f"melihatnya) memberi f(x) = {f:+.2f}; uraian di stasiun 9 memakai model akhir.")
    else:
        utama, ket_utama = f, "nilai keputusan SVM f(x)"
        catatan = "Rekaman ini tidak ada di data latih, jadi model belum pernah melihatnya."
    html(f"""<div class="hasil {'ya' if ya else 'tidak'}">
      <div class="eyebrow" style="color:rgba(255,255,255,.75)">✨ Selesai diproses · {nama}</div>
      <div style="display:flex;gap:40px;align-items:flex-end;flex-wrap:wrap;margin-top:8px">
        <div><div class="big">{utama:+.2f}</div><p>{ket_utama}</p></div>
        <div><div style="font-size:1.6rem;font-weight:800">{'Mirip pola pneumonia' if ya else 'Tidak mirip pola pneumonia'}</div>
        <p>{sum(H['dipakai'])} siklus · laju napas ≈ {60 / dur:.1f}/menit · {tot_c} dugaan crackle</p></div>
      </div>
      <p style="margin-top:14px">Neraca model akhir: bias {D['b']:+.2f} · tarikan pneumonia <b>{pos:+.2f}</b> ·
      tarikan bukan <b>{neg:+.2f}</b> → f(x) = {f:+.2f}<br>Paling mirip dengan: <b>{mirip}</b></p>
      <p style="font-size:.85rem">{catatan}</p></div>""")
    for w in peringatan_rekaman(H, nama):
        st.warning(w, icon="⚠️")
    inf = info_nama(nama)
    fit = SD["fitur"]
    if not SD["v2"] and inf and fit is not None and (fit["pasien"].astype(str) == inf["pasien"]).any():
        baris = fit[fit["pasien"].astype(str) == inf["pasien"]]
        f_pas = float(SD["model"].decision_function(baris[T3.NAMA_RINGKAS].to_numpy())[0])
        st.info(f"**Model lama (per pasien).** Pasien {inf['pasien']} di data latih: f(x) = **{f_pas:+.2f}** bila semua "
                f"rekamannya digabung, sedangkan dari satu rekaman ini f(x) = **{f:+.2f}**. Jalankan MULAI.bat menu 3 agar "
                "model dilatih per rekaman (sama dengan yang dinilai di sini).")
    st.caption("Ini bukan diagnosis. Pasien pneumonia di data latih sangat sedikit dan model terpengaruh jenis stetoskop.")
    sr = SD.get("skor_rek")
    if sr is not None:
        fig, ax = plt.subplots(figsize=(11, 2.1))
        rng = np.random.default_rng(0)
        for lab, wn, nm_ in ((0, "#a5b4fc", "rekaman bukan pneumonia"), (1, CORAL, "rekaman pneumonia")):
            v = sr.loc[sr["pneumonia"] == lab, "f_loso"]
            ax.scatter(v, lab + rng.uniform(-.15, .15, len(v)), s=12 if lab == 0 else 26, color=wn, alpha=.6,
                       label=f"{nm_} (LOSO)")
        ax.axvline(utama, color=NAVY, lw=2)
        ax.text(utama, 1.45, f" rekaman ini {utama:+.2f}", fontweight="bold", color=NAVY)
        ax.axvline(0, color=MUTED, ls=":", lw=1)
        ax.set_yticks([0, 1], ["bukan", "pneumonia"])
        ax.set_xlim(min(sr["f_loso"].min(), utama) - .3, max(sr["f_loso"].max(), utama) + .3)
        ax.set_ylim(-.5, 1.8)
        ax.set_xlabel("nilai keputusan SVM f(x)")
        ax.set_title("Posisi rekaman ini dibanding nilai LOSO semua rekaman latih (kanan garis titik = ditebak pneumonia)")
        ax.legend(fontsize=7.5, loc="upper left", ncol=2)
        fig.tight_layout()
        gambar(None, fig)
    elif SD["skor"] is not None and "SVM" in SD["skor"]:
        sk = SD["skor"]
        fig, ax = plt.subplots(figsize=(11, 1.9))
        rng = np.random.default_rng(0)
        for lab, wn, nm_ in ((0, "#a5b4fc", "pasien bukan pneumonia"), (1, CORAL, "pasien pneumonia")):
            v = sk.loc[sk["pneumonia"] == lab, "SVM"]
            ax.scatter(v, lab + rng.uniform(-.15, .15, len(v)), s=22, color=wn, alpha=.75, label=f"{nm_} (LOSO)")
        ax.axvline(f, color=NAVY, lw=2)
        ax.text(f, 1.45, f" rekaman ini {f:+.2f}", fontweight="bold", color=NAVY)
        ax.axvline(0, color=MUTED, ls=":", lw=1)
        ax.set_yticks([0, 1], ["bukan", "pneumonia"])
        ax.set_xlim(min(sk["SVM"].min(), f) - .3, max(sk["SVM"].max(), f) + .3)
        ax.set_ylim(-.5, 1.8)
        ax.set_xlabel("nilai keputusan SVM f(x)")
        ax.set_title("Posisi rekaman ini dibanding nilai keputusan semua pasien saat evaluasi LOSO")
        ax.legend(fontsize=7.5, loc="upper left", ncol=2)
        fig.tight_layout()
        gambar(None, fig)
    unduh = H["F"].copy()
    unduh.insert(0, "siklus", [i + 1 for i, d in enumerate(H["dipakai"]) if d])
    st.download_button("⬇️ Unduh fitur per siklus (.csv)", unduh.to_csv(index=False).encode(), "fitur_per_siklus.csv",
                       "text/csv")


def halaman_uji():
    html('<div class="sec" style="margin-top:20px"><div class="eyebrow">Uji rekaman</div>'
         '<h2>Masukkan suara napas, lalu ikuti prosesnya</h2><p>Seperti mobil yang masuk mesin cuci: sinyal melewati '
         '9 stasiun. Di setiap stasiun kamu melihat apa yang sedang dikerjakan dan hasilnya.</p></div>')
    with st.container(border=True):
        c1, c2 = st.columns([1.25, 1], gap="large")
        with c1:
            sumber = st.radio("Sumber rekaman", ["📂 Contoh ICBHI", "⬆️ Unggah file sendiri"], horizontal=True)
            data = anot = nama = None
            if sumber.startswith("📂"):
                contoh = sorted((C.AKAR / "contoh").glob("*.wav"))
                if not contoh:
                    st.info("Folder contoh kosong. Unggah file sendiri.")
                else:
                    pilih = st.selectbox("Pilih rekaman", contoh, format_func=label_contoh)
                    data, anot = baca_contoh(pilih.name)
                    nama = pilih.name
            else:
                u1, u2 = st.columns(2)
                fw = u1.file_uploader("Rekaman .wav", type=["wav"])
                ft = u2.file_uploader("Anotasi .txt (opsional)", type=["txt"])
                if fw:
                    data, nama = fw.getvalue(), fw.name
                    anot = ft.getvalue().decode(errors="ignore") if ft else None
        with c2:
            mode = st.radio("Cara menonton", ["▶️ Otomatis", "⏭️ Langkah demi langkah"], horizontal=True)
            kec = st.select_slider("Kecepatan animasi", list(KECEPATAN), value="🚗 Normal")
            if data is not None:
                st.audio(data, format="audio/wav")

    if data is None:
        st.info("Pilih contoh atau unggah file .wav untuk memulai.")
        return
    try:
        H = analisis(data, anot)
    except Exception as e:  # file rusak / format tidak didukung
        st.error(f"File tidak bisa dibaca sebagai WAV: {e}")
        return
    if H["durasi"] < 2:
        st.error("Rekaman terlalu pendek (minimal 2 detik).")
        return
    if "vektor" not in H:
        st.error("Tidak ada siklus napas yang cukup panjang untuk dihitung.")
        return

    kunci = (nama, len(data), anot is not None)
    U = st.session_state.setdefault("uji", {})
    if U.get("kunci") != kunci:
        U.clear()
        U.update(kunci=kunci, selesai=0, jalan=False)

    b1, b2, b3, _ = st.columns([1.3, 1.3, 1.3, 3])
    otomatis = mode.startswith("▶")
    if U["selesai"] == 0:
        if b1.button("🚿 Mulai proses", type="primary", width="stretch"):
            U["jalan"] = True
    if U["selesai"] > 0:
        if b1.button("🔄 Ulangi dari awal", width="stretch"):
            U.update(selesai=0, jalan=True)
    if U["selesai"] < len(STASIUN):
        if b3.button("⏩ Lewati animasi", width="stretch"):
            U.update(selesai=len(STASIUN), jalan=False)

    st.write("")
    tph = st.empty()
    tracker(tph, U["selesai"])
    fungsi = [lambda P: s_masuk(H, P, nama), lambda P: s_resample(H, P), lambda P: s_bandpass(H, P),
              lambda P: s_zscore(H, P), lambda P: s_energi(H, P), lambda P: s_potong(H, P),
              lambda P: s_crackle(H, P), lambda P: s_fitur(H, P), lambda P: s_putusan(H, P)]
    diam = Pemutar(False, 1)
    for i in range(U["selesai"]):
        with st.container(border=True):
            fungsi[i](diam)
    if U["jalan"] and U["selesai"] < len(STASIUN):
        gerak = Pemutar(True, KECEPATAN[kec])
        akhir = len(STASIUN) if otomatis else U["selesai"] + 1
        for i in range(U["selesai"], akhir):
            tracker(tph, i, aktif=i)
            with st.container(border=True):
                fungsi[i](gerak)
            U["selesai"] = i + 1
            tracker(tph, U["selesai"])
            gerak.jeda(0.4)
        U["jalan"] = False
    if U["selesai"] < len(STASIUN) and U["selesai"] > 0:
        _, nb, _ = st.columns([2, 1.4, 2])
        if nb.button(f"Lanjut ke stasiun {U['selesai'] + 1}: {STASIUN[U['selesai']][2]} ▶", type="primary", width="stretch"):
            U["jalan"] = True
            st.rerun()
    if U["selesai"] == len(STASIUN):
        st.write("")
        kartu_hasil(H, nama)


# ===================================================================== jalankan
if st.session_state.halaman == "modul":
    halaman_modul()
else:
    halaman_uji()
