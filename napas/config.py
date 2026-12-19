"""Semua parameter pipeline beserta alasannya."""
from pathlib import Path

AKAR = Path(__file__).resolve().parent.parent

FS = 4000                 # Hz, disamakan untuk semua rekaman
BAND = (50, 500)          # Hz, filter KAUH tidak lebih dari 500 Hz
JENDELA = 0.020           # detik, jendela garis energi
GESER = 0.005             # detik
CRACKLE_KALI = 3.0        # crackle jika energi > 3 x median sekitarnya
SIKLUS_MIN = 0.2          # detik, siklus lebih pendek diabaikan
SEED = 0

NAMA_FITUR = ["durasi", "rms", "centroid", "frek_puncak", "entropi",
              "pita_50_150", "pita_150_300", "pita_300_500", "kurtosis", "crackle_per_detik"]

MODEL_APLIKASI = "SVM"    # satu-satunya model: SVM kernel RBF
SVM_C = 1.0               # seberapa keras kesalahan latih dihukum
SVM_GAMMA = "scale"       # 1 / (jumlah fitur x varians) = 1/20 setelah distandarkan

# ---- dataset
# Satuan latih = REKAMAN (satu file = satu baris), sama dengan yang dinilai platform.
# Pembagian uji selalu per PASIEN agar tidak bocor.
KAUH_MODE = "E"           # KAUH: B (bell), D (diaphragm), E (extended) = rekaman sama, filter beda.
                          # Hanya satu mode dipakai agar satu pasien tidak terhitung tiga kali.
BOBOT_PER_PASIEN = True   # tiap pasien berbobot sama walau jumlah rekamannya berbeda (1 / jumlah rekaman)
SIKLUS_SEDIKIT = 3        # rekaman dengan siklus < ini ditandai: IQR kurang bermakna
