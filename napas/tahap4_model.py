"""Tahap 4: model klasifikasi. Hanya SVM (Support Vector Machine) kernel RBF.

Satuan latih = rekaman. Pembagian uji = pasien (LOSO), agar pasien yang diuji tidak pernah ikut melatih.
"""
import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from . import config as C

NAMA_MODEL = ["SVM"]


def buat_model(nama="SVM", C_=None, gamma=None):
    """StandardScaler lalu SVC RBF. class_weight='balanced' karena pneumonia hanya sedikit."""
    return make_pipeline(StandardScaler(),
                         SVC(kernel="rbf", C=C.SVM_C if C_ is None else C_,
                             gamma=C.SVM_GAMMA if gamma is None else gamma, class_weight="balanced"))


def bobot_pasien(grup):
    """1 / jumlah rekaman pasien itu, dinormalkan rata-rata 1. Pasien dengan 13 rekaman tidak mendominasi."""
    grup = np.asarray(grup)
    if not C.BOBOT_PER_PASIEN:
        return np.ones(len(grup))
    _, inv, n = np.unique(grup, return_inverse=True, return_counts=True)
    w = 1.0 / n[inv]
    return w / w.mean()


def latih(X, y, grup, **kw):
    return buat_model(**kw).fit(X, y, svc__sample_weight=bobot_pasien(grup))


def skor(model, X):
    """Nilai keputusan f(x). Positif = sisi pneumonia, negatif = sisi bukan pneumonia."""
    return model.decision_function(X)


def loso(nama, X, y, grup, **kw):
    """Satu pasien diuji, sisanya melatih. Mengembalikan (tebakan, skor) per baris."""
    pred, nilai = np.zeros_like(y), np.zeros(len(y))
    for a, b in LeaveOneGroupOut().split(X, y, grup):
        if len(np.unique(y[a])) < 2:
            continue
        m = latih(X[a], y[a], grup[a], **kw)
        pred[b], nilai[b] = m.predict(X[b]), skor(m, X[b])
    return pred, nilai


def lintas(X, y, grup, sumber, latih_dari, uji_di):
    """Latih hanya dengan satu dataset, uji pada dataset lain (uji eksternal)."""
    a, b = sumber == latih_dari, sumber == uji_di
    m = latih(X[a], y[a], grup[a])
    return m.predict(X[b]), skor(m, X[b]), b


def acak_per_siklus(nama, X, y):
    """Cara yang BOCOR, hanya sebagai pembanding."""
    pred = np.zeros_like(y)
    for a, b in StratifiedKFold(10, shuffle=True, random_state=C.SEED).split(X, y):
        pred[b] = buat_model(nama).fit(X[a], y[a]).predict(X[b])
    return pred


def per_pasien_kfold(nama, X, y, grup, k=10):
    """Cara JUJUR untuk data per siklus: pasien yang sama tidak terbelah (GroupKFold)."""
    pred = np.zeros_like(y)
    for a, b in GroupKFold(k).split(X, y, grup):
        pred[b] = buat_model(nama).fit(X[a], y[a]).predict(X[b])
    return pred


def rincian_keputusan(model, vektor):
    """Uraikan f(x) = b + sum(alpha_i y_i K(x_i, x)) per vektor pendukung.

    Mengembalikan dict: z (vektor terstandar), sumbangan tiap vektor pendukung, kelasnya,
    kemiripan K, b, dan f. Jumlah sumbangan + b sama persis dengan decision_function.
    """
    skala, svm = model[0], model[-1]
    z = skala.transform(np.asarray(vektor, float)[None, :])[0]
    sv = svm.support_vectors_
    gamma = svm._gamma
    jarak2 = ((sv - z) ** 2).sum(axis=1)
    K = np.exp(-gamma * jarak2)
    ay = svm.dual_coef_[0]                       # alpha_i * y_i (y = -1 bukan, +1 pneumonia)
    sumbangan = ay * K
    b = float(svm.intercept_[0])
    kelas = svm.classes_[(ay > 0).astype(int)]   # 1 = pneumonia
    return {"z": z, "sumbangan": sumbangan, "kelas": kelas, "K": K, "jarak": np.sqrt(jarak2),
            "alpha": np.abs(ay), "b": b, "f": float(b + sumbangan.sum()), "gamma": float(gamma),
            "indeks": svm.support_}
