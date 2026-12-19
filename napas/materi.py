"""Teks penjelasan bersama untuk aplikasi, demo HTML, dan draf laporan."""

TAHAP = {
    "praproses": {
        "judul": "1. Pra-proses",
        "kenapa": "Alat dan volume rekaman berbeda-beda, jadi harus disetarakan dulu.",
        "alur": "Rekaman asli -> resampling 4000 Hz -> band-pass 50-500 Hz -> z-score",
        "rumus": r"z = \frac{x - \mu}{\sigma}",
        "hitung": "Data 2, 4, 6: rata-rata 4, simpangan baku 1,63. Hasil -1,22 ; 0 ; 1,22.",
    },
    "segmentasi": {
        "judul": "2. Segmentasi dan crackle",
        "kenapa": "Ciri dihitung per napas, dan crackle adalah petunjuk cairan di alveoli.",
        "alur": "Sinyal bersih -> garis energi -> potongan napas -> dugaan crackle",
        "rumus": r"E_k = \log\left(\mathrm{var}(x_k)\right), \qquad \text{crackle jika } e(t) > 3 \times \mathrm{median}_{100ms}",
        "hitung": "Ti 1,2 s dan Te 1,8 s: laju napas 60 / 3 = 20 per menit, I:E = 1 : 1,5.",
    },
    "fitur": {
        "judul": "3. Fitur",
        "kenapa": "Model tidak membaca gelombang mentah, melainkan angka ringkasan yang bisa dijelaskan.",
        "alur": "Tiap siklus -> 10 angka -> median dan IQR per pasien -> 20 angka",
        "rumus": r"\text{centroid} = \frac{\sum f_i P_i}{\sum P_i}",
        "hitung": "Daya 5, 3, 2 pada 100, 200, 400 Hz: (500 + 600 + 800) / 10 = 190 Hz.",
    },
    "model": {
        "judul": "4. Klasifikasi",
        "kenapa": "Menggabungkan 20 angka menjadi satu keputusan. SVM mencari batas dengan margin terlebar antara pasien pneumonia dan bukan.",
        "alur": "20 angka -> distandardkan -> kemiripan RBF ke vektor pendukung -> f(x) = b + jumlah sumbangan -> tanda f(x)",
        "rumus": r"f(x) = b + \sum_i \alpha_i y_i \, e^{-\gamma \lVert x - x_i \rVert^2}",
        "hitung": "Jarak kuadrat 4, gamma 0,05: K = e^(-0,2) = 0,82. Jika f(x) > 0 maka sisi pneumonia.",
    },
    "evaluasi": {
        "judul": "5. Evaluasi",
        "kenapa": "Akurasi saja menipu pada data timpang, dan pasien yang sama tidak boleh ada di latih dan uji.",
        "alur": "LOSO per pasien -> confusion matrix -> sensitivitas, spesifisitas, AUC",
        "rumus": r"\text{sens} = \frac{TP}{TP+FN}, \qquad \text{spes} = \frac{TN}{TN+FP}",
        "hitung": "TP 8, FN 3, FP 10, TN 90: sensitivitas 73%, spesifisitas 90%, akurasi 88%.",
    },
}

TANYA_JAWAB = [
    ("Kenapa memakai suara napas?", "Pneumonia mengubah ritme napas dan bisa memunculkan crackle. Stetoskop digital murah untuk skrining."),
    ("Kenapa resampling ke 4000 Hz?", "Supaya semua rekaman setara. Frekuensi sampai 2000 Hz tetap tersimpan."),
    ("Kenapa band-pass 50-500 Hz?", "Membuang dengung dan gesekan. Batas 500 Hz agar bisa dibandingkan dengan dataset KAUH."),
    ("Apa itu z-score?", "Angka dikurangi rata-rata lalu dibagi simpangan baku, supaya keras-pelan setara."),
    ("Bagaimana memotong napas?", "ICBHI sudah punya anotasi siklus. Tanpa anotasi, dipakai lembah garis energi."),
    ("Bisakah membedakan inspirasi dan ekspirasi?", "Belum. Proposal memakai CNN-BiGRU dan itu belum dibuat."),
    ("Apakah crackle yang ditandai pasti crackle?", "Tidak. Itu dugaan. Bunyi jantung atau gesekan bisa ikut tertandai."),
    ("Kenapa SVM?", "Data kecil (126 pasien, 20 fitur). SVM bekerja baik pada data kecil karena hanya bergantung pada vektor pendukung, dan kernel RBF menangkap batas yang tidak lurus."),
    ("Kenapa tidak langsung deep learning?", "Pasien pneumonia hanya 6, dan fitur sederhana bisa dihitung serta dijelaskan."),
    ("Kenapa LOSO?", "Supaya model tidak sekadar menghafal suara pasien yang sama."),
    ("Akurasi tinggi, berarti bagus?", "Belum tentu. Menebak 'bukan' untuk semua pasien sudah sangat akurat tetapi sensitivitasnya 0%."),
    ("Apa kelemahan terbesar?", "Subjek pneumonia sedikit, dan hampir semua rekamannya dari satu jenis stetoskop."),
    ("Apa langkah berikutnya?", "Detektor fase, validasi crackle, uji lintas dataset KAUH, dan data yang alatnya seimbang."),
]
