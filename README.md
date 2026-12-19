# Deteksi Dini Pneumonia Berbasis Siklus Napas

Platform pembelajaran interaktif untuk mata kuliah Pengolahan Sinyal Biomedik, Departemen Teknologi Kedokteran, Institut Teknologi Sepuluh Nopember (ITS), 2026.

Platform ini memiliki dua tab:

- **Modul Belajar**: 10 proses pengolahan sinyal suara paru, dari data mentah sampai klasifikasi SVM, masing-masing dengan gambaran, eksperimen interaktif, rumus, hitung tangan, dan tanya jawab.
- **Uji Rekaman**: unggah rekaman `.wav` (opsional dengan anotasi `.txt` ICBHI) atau pilih rekaman contoh, lalu lihat setiap tahap pemrosesan sampai keputusan model.

> **Alat belajar, bukan alat diagnosis.** Hasil platform tidak boleh dipakai untuk keputusan medis.

## Metode singkat

Resampling ke 4 kHz → band-pass Butterworth 50–500 Hz (zero-phase) → z-score → segmentasi siklus napas → 10 fitur per siklus (median + IQR = 20 fitur per rekaman) → SVM kernel RBF. Evaluasi dilakukan per pasien (leave-one-subject-out dan uji lintas dataset).

## Data

Model dilatih dari dua dataset publik. Folder `contoh/` berisi beberapa rekaman dari kedua dataset untuk dicoba di platform.

- B. M. Rocha *et al.*, "An open access database for the evaluation of respiratory sound classification algorithms," *Physiol. Meas.*, vol. 40, no. 3, 035001, 2019, doi: 10.1088/1361-6579/ab03ea.
- M. Fraiwan, L. Fraiwan, B. Khassawneh, and A. Ibnian, "A dataset of lung sounds recorded from the chest wall using an electronic stethoscope," *Data in Brief*, vol. 35, 106913, 2021, doi: 10.1016/j.dib.2021.106913. Data: Mendeley Data, V3, doi: 10.17632/jwyy9np4gv.3.

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run app_platform.py
```

## Tim (Kelompok 5)

Ni Made Febriyanti Pasma Putri · Balqis Thaqifah Ghassani Badzlin · Rifda Nur Afifa · Muhammad Rafli Ibrahim · Ruth Grace Rouli Marpaung · Ratu Andianti Pane

Dosen pengampu: Prof. Dr. Ir. Adhi Dharma Wibawa, S.T., M.T.
