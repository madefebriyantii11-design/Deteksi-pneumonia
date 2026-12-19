"""Tahap 0: data. Membaca ICBHI 2017 atau membuat suara sintetis."""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt
from . import config as C


def cari_dataset():
    """Folder dataset ICBHI pertama yang berisi rekaman .wav."""
    for d in (C.AKAR / "ICBHI_final_database", C.AKAR / "data", Path.home() / "Downloads" / "archive"):
        if d.is_dir() and next(d.rglob("*.wav"), None):
            return d
    return None


def cari_kauh():
    """Folder dataset KAUH (Fraiwan dkk., 2021): berisi file seperti EP41_pneumonia,Crep,....wav."""
    calon = [C.AKAR / "KAUH", C.AKAR / "data_kauh"]
    unduhan = Path.home() / "Downloads"
    if unduhan.is_dir():
        calon += sorted(p for p in unduhan.iterdir() if p.is_dir())
    for d in calon:
        try:
            if d.is_dir() and next(d.rglob(f"{C.KAUH_MODE}P*_*.wav"), None):
                return d
        except OSError:
            continue
    return None


def baca_diagnosis(folder):
    kandidat = [p for p in Path(folder).rglob("*")
                if p.is_file() and "diagnosis" in p.name.lower() and p.suffix.lower() in (".txt", ".csv")]
    if not kandidat:
        cadangan = C.AKAR / "napas" / "diagnosis_icbhi.csv"   # disalin dari hasil run sebelumnya
        if not cadangan.exists():
            raise SystemExit(f"File diagnosis ICBHI tidak ditemukan di {folder}")
        kandidat = [cadangan]
    hasil = {}
    for baris in kandidat[0].read_text().splitlines():
        bagian = baris.replace(",", " ").split()
        if len(bagian) >= 2 and bagian[0].isdigit():
            hasil[bagian[0]] = bagian[1]
    return hasil


def baca_wav(sumber):
    fs, x = wavfile.read(sumber)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(float)
    return fs, x / (np.abs(x).max() + 1e-12)


def baca_anotasi(teks):
    return [tuple(map(float, b.split()[:2])) for b in teks.splitlines() if b.strip()]


def muat_icbhi(folder):
    """Satu dict per rekaman."""
    diagnosis = baca_diagnosis(folder)
    unik = {p.name: p for p in sorted(Path(folder).rglob("*.wav"))}
    for nama in sorted(unik):
        wav = unik[nama]
        pasien, anotasi = nama.split("_")[0], wav.with_suffix(".txt")
        if pasien not in diagnosis or not anotasi.exists():
            continue
        fs, x = baca_wav(wav)
        yield {"rekaman": wav.stem, "pasien": pasien, "label": int(diagnosis[pasien] == "Pneumonia"),
               "diagnosis": diagnosis[pasien], "alat": wav.stem.split("_")[-1], "fs": fs, "x": x,
               "siklus": baca_anotasi(anotasi.read_text()), "path": wav, "sumber": "ICBHI", "anotasi": True}


def info_kauh(nama):
    """Pecah nama file KAUH: EP41_pneumonia,Crep,P R M,51,M -> dict, atau None jika bukan format KAUH."""
    stem = Path(nama).stem
    if "_" not in stem or stem[:2] not in ("BP", "DP", "EP"):
        return None
    kepala, ekor = stem.split("_", 1)
    bagian = [b.strip() for b in ekor.split(",")]
    if not kepala[2:].isdigit() or len(bagian) < 2:
        return None
    dx = bagian[0].lower()
    return {"pasien": f"K{kepala[2:]}", "mode": kepala[0], "diagnosis": "Pneumonia" if dx == "pneumonia" else
            ("Healthy" if dx == "n" else bagian[0].title()), "suara": bagian[1] if len(bagian) > 1 else "",
            "lokasi": bagian[2] if len(bagian) > 2 else "", "usia": bagian[3] if len(bagian) > 3 else "",
            "kelamin": bagian[4] if len(bagian) > 4 else ""}


def muat_kauh(folder, siklus_otomatis):
    """Satu dict per rekaman KAUH (hanya mode C.KAUH_MODE). Tanpa anotasi: siklus dipotong otomatis."""
    from .tahap1_praproses import praproses
    for wav in sorted(Path(folder).rglob(f"{C.KAUH_MODE}P*_*.wav")):
        inf = info_kauh(wav.name)
        if inf is None:
            continue
        fs, x = baca_wav(wav)
        yield {"rekaman": wav.stem, "pasien": inf["pasien"], "label": int(inf["diagnosis"] == "Pneumonia"),
               "diagnosis": inf["diagnosis"], "alat": "Litt3200-KAUH", "fs": fs, "x": x,
               "siklus": siklus_otomatis(praproses(x, fs)), "path": wav, "sumber": "KAUH", "anotasi": False}


def napas_sintetis(rng, pneumonia, durasi=15.0, fs=C.FS):
    """Suara BUATAN, bukan rekaman pasien. Hanya untuk menguji bahwa kode berjalan."""
    n = int(durasi * fs)
    x = 0.01 * rng.standard_normal(n)
    periode = 60.0 / np.clip(rng.normal(24 if pneumonia else 18, 3), 12, 32)
    punya_crackle = rng.random() < (0.75 if pneumonia else 0.2)
    sos = butter(4, [80, rng.uniform(300, 600)], btype="bandpass", fs=fs, output="sos")
    warna = sosfiltfilt(sos, rng.standard_normal(n))
    warna /= warna.std()
    siklus, t0 = [], 0.2
    while t0 + periode <= durasi:
        ti, te = 0.40 * periode, 0.45 * periode
        for mulai, lama, kuat in ((t0, ti, 0.30), (t0 + ti + 0.05 * periode, te, 0.17)):
            a, m = int(mulai * fs), int(lama * fs)
            x[a:a + m] += kuat * np.sin(np.linspace(0, np.pi, m)) ** 0.5 * warna[a:a + m]
        if punya_crackle:
            for _ in range(rng.integers(2, 6)):
                a = int((t0 + ti * rng.uniform(0.4, 0.95)) * fs)
                tt = np.arange(int(0.012 * fs)) / fs
                x[a:a + len(tt)] += 1.6 * np.exp(-tt / 0.003) * np.sin(2 * np.pi * 350 * tt)
        siklus.append((t0, t0 + periode))
        t0 += periode
    return x / np.abs(x).max(), siklus


def muat_sintetis(n_sakit=11, n_lain=33, seed=42):
    rng = np.random.default_rng(seed)
    for i in range(n_sakit + n_lain):
        label = int(i < n_sakit)
        x, siklus = napas_sintetis(rng, label)
        yield {"rekaman": f"S{i:03d}_sintetis", "pasien": f"S{i:03d}", "label": label,
               "diagnosis": "Pneumonia" if label else "Healthy", "alat": "sintetis", "fs": C.FS,
               "x": x, "siklus": siklus, "path": None, "sumber": "ICBHI" if i % 4 else "KAUH",
               "anotasi": True}
