"""Tahap 5: evaluasi. Unit penilaian adalah pasien."""
import numpy as np
from sklearn.metrics import roc_auc_score
from . import config as C


def wilson(benar, total, z=1.96):
    """Interval kepercayaan 95% untuk proporsi."""
    if total == 0:
        return 0.0, 0.0
    p = benar / total
    d = 1 + z * z / total
    tengah = (p + z * z / (2 * total)) / d
    lebar = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return max(0.0, float(tengah - lebar)), min(1.0, float(tengah + lebar))


def metrik(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else 0.0
    spes = tn / (tn + fp) if tn + fp else 0.0
    return {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "sensitivitas": sens, "spesifisitas": spes,
            "akurasi": (tp + tn) / len(y), "balanced": (sens + spes) / 2}


def auc_bootstrap(y, nilai, n=1000):
    """AUC dengan interval 95% dari pengambilan ulang pasien, per kelas."""
    rng = np.random.default_rng(C.SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    sampel = [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(n)]
    semua = [roc_auc_score(y[i], nilai[i]) for i in sampel]
    bawah, atas = np.percentile(semua, [2.5, 97.5])
    return float(roc_auc_score(y, nilai)), float(bawah), float(atas)


def auc_aman(y, nilai):
    """AUC, atau None bila hanya ada satu kelas."""
    y = np.asarray(y)
    return float(roc_auc_score(y, nilai)) if 0 < y.sum() < len(y) else None


def ke_pasien(y, nilai, grup):
    """Gabungkan nilai f per rekaman menjadi satu nilai per pasien (rata-rata). Tebak pneumonia jika >= 0."""
    grup = np.asarray(grup)
    ids = np.unique(grup)
    yp = np.array([y[grup == g][0] for g in ids])
    fp = np.array([np.mean(nilai[grup == g]) for g in ids])
    return yp, fp, ids


def laporan(y, pred, nilai, auc_ci=False):
    """Metrik lengkap + interval Wilson (+ AUC bootstrap bila diminta)."""
    m = metrik(np.asarray(y), np.asarray(pred))
    m["n"] = int(len(y))
    m["n_pneumonia"] = int(np.sum(y))
    m["wilson_sens"] = wilson(m["TP"], m["TP"] + m["FN"])
    m["wilson_spes"] = wilson(m["TN"], m["TN"] + m["FP"])
    a = auc_aman(y, nilai)
    if a is None:
        m["auc"] = None
    elif auc_ci and np.sum(y) >= 2:
        m["auc"] = list(auc_bootstrap(np.asarray(y), np.asarray(nilai)))
    else:
        m["auc"] = [a, a, a]
    return m


def dua_tingkat(y, nilai, grup):
    """Metrik per rekaman dan per pasien dari nilai f yang sama."""
    y, nilai = np.asarray(y), np.asarray(nilai)
    rek = laporan(y, (nilai >= 0).astype(int), nilai, auc_ci=True)
    yp, fp, _ = ke_pasien(y, nilai, grup)
    pas = laporan(yp, (fp >= 0).astype(int), fp, auc_ci=True)
    return {"rekaman": rek, "pasien": pas}
