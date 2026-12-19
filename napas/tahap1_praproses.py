"""Tahap 1: pra-proses. Resampling, band-pass, z-score."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly
from . import config as C


def resample(x, fs_asal, fs=C.FS):
    """Samakan jumlah sampel per detik."""
    x = np.asarray(x, dtype=float)
    return x if fs_asal == fs else resample_poly(x, fs, fs_asal)


def bandpass(x, fs=C.FS, band=C.BAND):
    """Hanya loloskan rentang frekuensi yang berguna."""
    sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def zscore(x):
    """z = (x - rata-rata) / simpangan baku."""
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-12)


def praproses(x, fs_asal):
    return zscore(bandpass(resample(x, fs_asal)))
