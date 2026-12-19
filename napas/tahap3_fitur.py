"""Tahap 3: 10 fitur per siklus, diringkas per pasien menjadi 20 angka."""
import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis
from . import config as C
from .tahap2_segmentasi import deteksi_crackle


def centroid(frekuensi, daya):
    """Titik berat frekuensi."""
    frekuensi, daya = np.asarray(frekuensi, float), np.asarray(daya, float)
    return float((frekuensi * daya).sum() / daya.sum())


def spektrum(x, fs=C.FS):
    f, p = welch(x, fs=fs, nperseg=min(512, len(x)))
    pita = (f >= C.BAND[0]) & (f <= C.BAND[1])
    return f[pita], p[pita]


def fitur_siklus(x, fs=C.FS):
    f, p = spektrum(x, fs)
    total = p.sum() + 1e-12
    q = p / total
    return {
        "durasi": len(x) / fs,
        "rms": float(np.sqrt(np.mean(x ** 2))),
        "centroid": centroid(f, p),
        "frek_puncak": float(f[np.argmax(p)]),
        "entropi": float(-(q * np.log(q + 1e-12)).sum()),
        "pita_50_150": float(p[f < 150].sum() / total),
        "pita_150_300": float(p[(f >= 150) & (f < 300)].sum() / total),
        "pita_300_500": float(p[f >= 300].sum() / total),
        "kurtosis": float(kurtosis(x)),
        "crackle_per_detik": len(deteksi_crackle(x, fs)) / (len(x) / fs),
    }


def fitur_rekaman(z, siklus):
    """Matriks (jumlah siklus x 10) dari sinyal yang sudah dipra-proses."""
    baris = []
    for a, b in siklus:
        potongan = z[int(a * C.FS):int(b * C.FS)]
        if len(potongan) >= C.SIKLUS_MIN * C.FS:
            baris.append(list(fitur_siklus(potongan).values()))
    return np.array(baris).reshape(-1, len(C.NAMA_FITUR))


def ringkas(X):
    """Median dan IQR dari semua siklus."""
    q75, q25 = np.percentile(X, [75, 25], axis=0)
    return np.r_[np.median(X, axis=0), q75 - q25]


NAMA_RINGKAS = [f"median_{n}" for n in C.NAMA_FITUR] + [f"iqr_{n}" for n in C.NAMA_FITUR]


def per_pasien(X, y, pasien):
    ids = np.unique(pasien)
    return (np.array([ringkas(X[pasien == i]) for i in ids]),
            np.array([y[pasien == i][0] for i in ids]), ids)
