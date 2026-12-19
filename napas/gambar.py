"""Gambar tiap tahap, dipakai pipeline, aplikasi, demo, dan laporan."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from . import config as C
from .tahap1_praproses import resample, bandpass, zscore
from .tahap2_segmentasi import envelope, deteksi_crackle
from .tahap3_fitur import spektrum, centroid


def praproses(x, fs):
    r = resample(x, fs)
    bp = bandpass(r)
    t = np.arange(len(r)) / C.FS
    fig, ax = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    for a, s, judul in zip(ax, (r, bp, zscore(bp)),
                           ("Sesudah resampling", "Sesudah band-pass 50-500 Hz", "Sesudah z-score")):
        a.plot(t, s, lw=0.5)
        a.set_title(judul)
    ax[-1].set_xlabel("detik")
    fig.tight_layout()
    return fig


def segmentasi(z, siklus, kali=C.CRACKLE_KALI):
    t = np.arange(len(z)) / C.FS
    fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    ax[0].plot(t, z, lw=0.5)
    for i, (a, b) in enumerate(siklus):
        ax[0].axvspan(a, b, alpha=0.2, color="orange" if i % 2 == 0 else "green")
    for c in deteksi_crackle(z, kali=kali):
        ax[0].axvline(c, color="red", lw=0.7)
    ax[0].set_title("Warna berselang = siklus napas, garis merah = dugaan crackle")
    waktu, e = envelope(z)
    ax[1].plot(waktu, e, lw=0.8)
    ax[1].set_title("Garis energi (log-variance, jendela 20 ms)")
    ax[1].set_xlabel("detik")
    fig.tight_layout()
    return fig


def spektrum_siklus(potongan):
    f, p = spektrum(potongan)
    c = centroid(f, p)
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(f, p)
    ax.axvline(c, color="red", ls="--", label=f"centroid {c:.0f} Hz")
    ax.set_xlabel("Hz")
    ax.set_ylabel("daya")
    ax.legend()
    fig.tight_layout()
    return fig


def confusion(daftar):
    """daftar: list (nama, metrik)."""
    fig, ax = plt.subplots(1, len(daftar), figsize=(4 * len(daftar), 3.8), squeeze=False)
    for a, (nama, m) in zip(ax[0], daftar):
        t = np.array([[m["TP"], m["FN"]], [m["FP"], m["TN"]]])
        a.imshow(t / t.sum(axis=1, keepdims=True).clip(1), cmap="Blues", vmin=0, vmax=1.4)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{['TP', 'FN', 'FP', 'TN'][2 * i + j]} = {t[i, j]}", ha="center", va="center",
                       bbox=dict(fc="white"))
        a.set_title(nama)
        a.set_xticks([0, 1], ["tebak pneu", "tebak bukan"])
        a.set_yticks([0, 1], ["pneu", "bukan"])
    fig.tight_layout()
    return fig
