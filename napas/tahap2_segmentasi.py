"""Tahap 2: segmentasi napas dan dugaan crackle."""
import numpy as np
from scipy.ndimage import median_filter
from . import config as C


def envelope(x, fs=C.FS, jendela=C.JENDELA, geser=C.GESER):
    """Garis energi: log-variance pada jendela yang digeser."""
    n, h = int(jendela * fs), int(geser * fs)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::h]
    waktu = (np.arange(len(frames)) * h + n / 2) / fs
    return waktu, np.log(frames.var(axis=1) + 1e-12)


def segmentasi(x, fs=C.FS, min_durasi=0.4):
    """Bagian yang ada aliran udara: list (mulai, selesai) dalam detik."""
    waktu, e = envelope(x, fs)
    k = 40  # perhalus 200 ms
    e = np.convolve(np.pad(e, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    lo, hi = np.percentile(e, [5, 95])
    aktif = e > lo + 0.5 * (hi - lo)
    tepi = np.flatnonzero(np.diff(np.r_[0, aktif.astype(int), 0]))
    return [(float(waktu[a]), float(waktu[b - 1])) for a, b in zip(tepi[::2], tepi[1::2])
            if waktu[b - 1] - waktu[a] >= min_durasi]


def siklus_otomatis(x, fs=C.FS):
    """Untuk rekaman tanpa anotasi. ASUMSI: dua bagian berurutan = inspirasi + ekspirasi."""
    bagian = segmentasi(x, fs)
    siklus = [(bagian[i][0], bagian[i + 1][1]) for i in range(0, len(bagian) - 1, 2)]
    if siklus:
        return siklus
    n = len(x) / fs
    return [(t, min(t + 3.0, n)) for t in np.arange(0, max(n - 1.0, 0.1), 3.0)]


def energi_pendek(x, fs=C.FS):
    n = int(0.005 * fs)
    return np.sqrt(np.convolve(x ** 2, np.ones(n) / n, mode="same"))


def deteksi_crackle(x, fs=C.FS, kali=C.CRACKLE_KALI):
    """Posisi (detik) lonjakan pendek. Input harus sudah di-z-score.

    Ambangnya lokal (kali x median 100 ms). Detektor sederhana dan belum tervalidasi.
    """
    env = energi_pendek(x, fs)
    lokal = median_filter(env, int(0.1 * fs))
    idx = np.flatnonzero((env > kali * lokal) & (env > 1.0))
    if len(idx) == 0:
        return []
    kelompok = np.split(idx, np.flatnonzero(np.diff(idx) > int(0.010 * fs)) + 1)
    return [float(g[np.argmax(env[g])] / fs) for g in kelompok]


def ritme(ti, te):
    """Laju napas per menit dan rasio E/I, tanpa jeda."""
    return 60.0 / (ti + te), te / ti


def posisi_relatif(t_crackle, mulai_inspirasi, ti):
    return (t_crackle - mulai_inspirasi) / ti
