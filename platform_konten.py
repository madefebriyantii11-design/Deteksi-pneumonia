"""Teks modul untuk app_platform.py.

Semua teks penjelasan dikumpulkan di sini supaya mudah direvisi tanpa menyentuh kode tampilan.
Angka hasil (jumlah pasien, sensitivitas, dll.) TIDAK ditulis di sini; aplikasi membacanya langsung
dari folder hasil supaya selalu sama dengan pipeline terakhir.
"""

JUDUL = "Deteksi Dini Pneumonia Berbasis Siklus Napas"
SUBJUDUL = ("Platform pembelajaran pengolahan sinyal suara paru: dari rekaman stetoskop digital, "
            "dibersihkan, dipotong per siklus napas, dicari crackle-nya, diringkas menjadi angka, "
            "lalu dinilai seberapa mirip dengan pola pneumonia.")
MATA_KULIAH = "EAS Pengolahan Sinyal Biomedik · Teknologi Kedokteran ITS"

# ---------------------------------------------------------------- deskripsi platform
DESKRIPSI = [
    ("🎧", "Masukan", "Rekaman suara napas (.wav) dari stetoskop digital, boleh disertai anotasi siklus (.txt) "
                      "format ICBHI."),
    ("🧽", "Proses", "Sinyal disetarakan, disaring, dipotong per siklus napas, lalu setiap siklus diperiksa "
                    "apakah ada letupan pendek (crackle)."),
    ("🧮", "Ringkasan", "Setiap siklus diubah menjadi 10 angka ciri. Semua siklus diringkas jadi 20 angka "
                       "(median dan IQR)."),
    ("🧠", "Keputusan", "SVM kernel RBF membandingkan 20 angka itu dengan pasien latih terdekat (vektor pendukung) "
                       "dan menghasilkan nilai keputusan f(x): positif = mirip pola pneumonia."),
]

LATAR = [
    ("Apa itu pneumonia?",
     "Infeksi yang membuat alveolus (kantong udara kecil di paru) terisi cairan atau nanah. Pertukaran oksigen "
     "terganggu sehingga pasien cenderung bernapas lebih cepat dan dangkal."),
    ("Apa hubungannya dengan suara?",
     "Saat alveolus atau saluran kecil yang tertutup cairan tiba-tiba terbuka ketika menarik napas, muncul "
     "letupan sangat singkat yang disebut crackle (ronki basah). Dokter mendengarnya dengan stetoskop."),
    ("Kenapa per siklus napas?",
     "Satu siklus = satu kali tarik (inspirasi) + satu kali buang napas (ekspirasi). Crackle pneumonia "
     "biasanya muncul pada fase tertentu, dan ritme napas (lama siklus) juga ikut berubah. Jadi siklus "
     "adalah satuan yang bermakna secara klinis, bukan potongan waktu sembarang."),
    ("Kenapa disebut deteksi dini?",
     "Stetoskop digital murah dan tidak memakai radiasi seperti rontgen. Analisis otomatis bisa menjadi "
     "penyaring awal (skrining) sebelum pemeriksaan lanjutan. Platform ini adalah alat belajar, bukan alat diagnosis."),
]

# ---------------------------------------------------------------- tahap modul
TAHAP = [
    {
        "id": "data", "no": 0, "ikon": "🗂️", "nama": "Data", "singkat": "ICBHI + KAUH",
        "file": "napas/tahap0_data.py",
        "apa": "Membaca rekaman suara napas, label diagnosis tiap pasien, dan anotasi awal–akhir setiap siklus napas.",
        "kenapa": "Model hanya sebaik datanya. Kita perlu tahu dari mana sinyal berasal, berapa banyak pasien "
                  "pneumonia yang benar-benar ada, dan alat apa yang merekamnya, karena semua itu memengaruhi hasil.",
        "langkah": [
            "Cari folder dataset (ICBHI_final_database, data, atau Downloads\\archive).",
            "Baca file diagnosis: nomor pasien → penyakit. Label 1 jika Pneumonia, 0 untuk lainnya.",
            "Baca setiap .wav. Jika stereo, rata-ratakan kanal; lalu bagi dengan nilai absolut terbesar agar rentang −1…1.",
            "Baca anotasi .txt pasangan rekaman: tiap baris = mulai, selesai, crackle (0/1), wheeze (0/1).",
            "Catat jenis stetoskop dari nama file (bagian terakhir) untuk memeriksa bias alat.",
        ],
        "rumus": [(r"x_{\text{norm}}[n] = \frac{x[n]}{\max_n |x[n]|}",
                   "Normalisasi puncak: rekaman dari alat berbeda punya skala bilangan berbeda (16-bit, 24-bit, float).")],
        "parameter": [
            ("Dataset", "ICBHI 2017 + KAUH 2021", "ICBHI: dataset publik suara paru beranotasi siklus terbesar. KAUH: rumah sakit dan stetoskop lain, menambah pasien pneumonia dan menguji generalisasi."),
            ("Mode KAUH", "E (extended)", "Setiap pasien KAUH direkam sekali lalu disimpan dengan 3 filter (B, D, E). Hanya satu dipakai agar satu pasien tidak dihitung tiga kali."),
            ("Label", "Pneumonia = 1, lainnya = 0", "Tugas biner: pneumonia vs bukan pneumonia (sehat + penyakit paru lain)."),
            ("Satuan latih", "Rekaman", "Satu file = satu baris data, sama dengan yang dinilai platform saat pengguna mengunggah satu rekaman."),
            ("Satuan pembagian uji", "Pasien", "Semua rekaman seorang pasien selalu berada di sisi yang sama (latih atau uji), agar tidak bocor."),
        ],
        "hitung": "Nama 135_2b1_Al_mc_LittC2SE → pasien 135, rekaman ke-2b1, lokasi dada anterior kiri (Al), "
                  "multi-kanal (mc), stetoskop Littmann Classic II SE.",
        "tanya": [
            ("Kenapa pakai ICBHI dan bukan rekaman sendiri?",
             "ICBHI sudah punya label diagnosis dan batas siklus yang ditandai ahli, sehingga kita bisa fokus "
             "pada pengolahan sinyal dan bisa membandingkan dengan penelitian lain."),
            ("Kenapa penyakit lain (PPOK, asma, dll.) digabung jadi 'bukan pneumonia'?",
             "Di dunia nyata, alat skrining harus membedakan pneumonia dari semua kondisi lain, bukan hanya dari orang sehat. "
             "Ini lebih sulit tetapi lebih jujur."),
            ("Kenapa rekamannya dinormalisasi?",
             "Agar skala angka dari berbagai alat sama sebelum diproses. Z-score di tahap berikutnya akan menyetarakan lebih jauh."),
        ],
    },
    {
        "id": "resample", "no": 1, "ikon": "🔁", "nama": "Resampling", "singkat": "Samakan ke 4000 Hz",
        "file": "napas/tahap1_praproses.py → resample",
        "apa": "Mengubah jumlah sampel per detik semua rekaman menjadi sama: 4000 sampel per detik (4000 Hz).",
        "kenapa": "Rekaman ICBHI direkam dengan 3 frekuensi sampling berbeda (4 kHz, 10 kHz, 44,1 kHz) karena memakai "
                  "4 jenis stetoskop. Jika tidak disamakan, satu 'detik' berisi jumlah angka yang berbeda-beda, sehingga "
                  "jendela, filter, dan fitur tidak bisa dibandingkan antar rekaman.",
        "langkah": [
            "Hitung rasio sampling baru : lama, misalnya 4000 : 44100 = 40 : 441.",
            "resample_poly menaikkan sampling 40× lalu menurunkannya 441× dengan filter polifase.",
            "Sebelum diturunkan, filter low-pass anti-aliasing membuang frekuensi di atas 2000 Hz (Nyquist baru).",
            "Hasil: 20 detik rekaman 44,1 kHz (882.000 sampel) menjadi 80.000 sampel.",
        ],
        "rumus": [
            (r"f_{\text{Nyquist}} = \frac{f_s}{2} = \frac{4000}{2} = 2000\ \text{Hz}",
             "Teorema Nyquist: frekuensi tertinggi yang masih bisa diwakili adalah setengah frekuensi sampling."),
            (r"N_{\text{baru}} = N_{\text{lama}} \cdot \frac{f_s^{\text{baru}}}{f_s^{\text{lama}}}",
             "Jumlah sampel berubah sebanding rasio sampling."),
        ],
        "parameter": [
            ("f_s baru", "4000 Hz", "Informasi yang dipakai ada di 50–500 Hz, jauh di bawah Nyquist 2000 Hz. Hitungan juga 11× lebih ringan daripada 44,1 kHz."),
            ("Metode", "resample_poly", "Filter anti-aliasing sudah terpasang di dalamnya; cepat dan stabil."),
        ],
        "hitung": "Rekaman 20 s pada 44.100 Hz = 882.000 sampel. Setelah resampling: 882.000 × 4000/44.100 = 80.000 sampel. "
                  "Nyquist baru = 4000/2 = 2000 Hz.",
        "tanya": [
            ("Kenapa 4000 Hz, bukan tetap 44,1 kHz?",
             "Informasi yang dipakai ada di bawah 500 Hz. 4000 Hz sudah lebih dari cukup (Nyquist 2000 Hz), "
             "lebih cepat dihitung, dan semua rekaman jadi setara."),
            ("Apa itu aliasing dan bagaimana dicegah?",
             "Frekuensi di atas Nyquist 'terlipat' menjadi frekuensi palsu yang lebih rendah. resample_poly memasang "
             "filter low-pass sebelum menurunkan sampling, jadi frekuensi tinggi dibuang dulu."),
            ("Apakah informasi hilang?",
             "Ya, semua komponen di atas 2000 Hz hilang. Itu disengaja karena tahap berikutnya hanya memakai 50–500 Hz."),
        ],
    },
    {
        "id": "bandpass", "no": 2, "ikon": "🎚️", "nama": "Band-pass", "singkat": "Saring 50–500 Hz",
        "file": "napas/tahap1_praproses.py → bandpass",
        "apa": "Hanya meloloskan frekuensi 50–500 Hz, tempat suara napas dan crackle berada; sisanya ditekan.",
        "kenapa": "Rekaman stetoskop bercampur derau: dengung listrik dan gesekan di nada rendah, desis dan gesekan kulit di "
                  "nada tinggi. Derau itu bisa membuat model belajar kondisi rekaman, bukan kondisi paru.",
        "langkah": [
            "Rancang filter Butterworth band-pass orde 4, batas 50 Hz dan 500 Hz, dalam bentuk SOS (second-order sections).",
            "Saring sinyal maju (kiri → kanan) lalu mundur (kanan → kiri) dengan sosfiltfilt.",
            "Pergeseran fase dari dua arah saling meniadakan, sehingga posisi waktu crackle tidak bergeser.",
        ],
        "rumus": [
            (r"|H(f)|^2 = \frac{1}{1 + \left(\frac{f^2 - f_0^2}{f\,B}\right)^{2N}},\quad f_0=\sqrt{50\cdot500}\approx 158\ \text{Hz},\ B = 450\ \text{Hz}",
             "Respons Butterworth band-pass: datar di dalam pita, turun mulus di luar pita."),
            (r"|H_{\text{filtfilt}}(f)| = |H(f)|^2", "Menyaring dua arah = menguadratkan respons, sehingga efektif orde 8."),
        ],
        "parameter": [
            ("Pita", "50–500 Hz", "Di bawah 50 Hz: dengung listrik, gesekan, sebagian bunyi jantung. Batas atas 500 Hz disamakan dengan dataset KAUH agar bisa diuji lintas dataset."),
            ("Jenis", "Butterworth", "Respons di dalam pita datar (tanpa riak)."),
            ("Orde", "4 (efektif 8)", "Cukup tajam tanpa membuat sinyal berdering (ringing)."),
            ("Arah", "maju-mundur (filtfilt)", "Fase nol: crackle tetap di waktu aslinya."),
        ],
        "hitung": "Pusat pita f₀ = √(50 × 500) = √25.000 ≈ 158 Hz. Lebar pita B = 500 − 50 = 450 Hz. "
                  "Pada f = 50 Hz dan 500 Hz, respons satu arah turun ke 1/2 daya (−3 dB); setelah filtfilt menjadi 1/4 (−6 dB).",
        "tanya": [
            ("Kenapa batas atas 500 Hz? Bukankah crackle bisa sampai 2000 Hz?",
             "Benar, sebagian energi crackle di atas 500 Hz ikut terpotong. Ini kompromi yang disengaja: derau gesekan "
             "berkurang dan hasil bisa dibandingkan dengan dataset KAUH yang sudah difilter ≤ 500 Hz. Lonjakan crackle "
             "tetap terlihat karena bentuknya tajam di waktu."),
            ("Kenapa Butterworth?",
             "Respons di dalam pita datar, sehingga komponen 50–500 Hz tidak diubah besarnya. Standar untuk sinyal biomedik."),
            ("Kenapa filtfilt, bukan filter biasa?",
             "Filter biasa menggeser fase sehingga letupan crackle tampak bergeser waktunya. filtfilt menyaring maju "
             "lalu mundur sehingga pergeseran saling meniadakan."),
            ("Apakah bunyi jantung ikut terbuang?",
             "Sebagian besar energi bunyi jantung ada di bawah ±150 Hz, jadi hanya sebagian yang tertekan (yang < 50 Hz). "
             "Sisanya masih bisa ikut tertandai sebagai crackle; ini salah satu keterbatasan."),
        ],
    },
    {
        "id": "zscore", "no": 3, "ikon": "⚖️", "nama": "Z-score", "singkat": "Setarakan volume",
        "file": "napas/tahap1_praproses.py → zscore",
        "apa": "Mengurangi setiap sampel dengan rata-rata rekaman lalu membaginya dengan simpangan baku, sehingga rata-rata "
               "menjadi 0 dan simpangan baku menjadi 1.",
        "kenapa": "Volume rekaman bergantung pada tekanan stetoskop, alat, dan tebal dinding dada. Setelah z-score, rekaman keras "
                  "dan pelan berada di skala yang sama, sehingga ambang crackle (> 1) dan fitur RMS bermakna sama untuk semua pasien.",
        "langkah": [
            "Hitung rata-rata μ seluruh sampel hasil band-pass (hampir 0 karena filter membuang komponen DC).",
            "Hitung simpangan baku σ.",
            "Untuk setiap sampel: z = (x − μ) / σ.",
        ],
        "rumus": [
            (r"\mu = \frac{1}{N}\sum_{n} x[n],\qquad \sigma = \sqrt{\frac{1}{N}\sum_{n}(x[n]-\mu)^2}", ""),
            (r"z[n] = \frac{x[n] - \mu}{\sigma}", "Setelah ini: rata-rata 0, simpangan baku 1. Satuan z = 'berapa kali simpangan baku'."),
        ],
        "parameter": [
            ("Cakupan", "per rekaman", "Setiap rekaman disetarakan terhadap dirinya sendiri."),
            ("Pengganti", "bukan min-max", "Min-max mudah terseret satu lonjakan (ketukan stetoskop)."),
        ],
        "hitung": "Data 2, 4, 6 → μ = 4. σ = √(((2−4)² + 0² + (6−4)²)/3) = √(8/3) = 1,63. "
                  "z = (2−4)/1,63 = −1,22 ; (4−4)/1,63 = 0 ; (6−4)/1,63 = +1,22.",
        "tanya": [
            ("Kenapa z-score, bukan min-max?",
             "Min-max sangat dipengaruhi satu lonjakan (misalnya ketukan stetoskop). Z-score memakai rata-rata dan "
             "simpangan baku seluruh rekaman sehingga lebih stabil."),
            ("Apakah bentuk gelombangnya berubah?",
             "Tidak. Z-score hanya menggeser dan memperbesar/memperkecil skala. Bentuk, waktu, dan spektrum relatif tetap sama."),
            ("Apa arti z = 3?",
             "Sampel itu 3 kali simpangan baku dari rata-rata, artinya jauh lebih keras dari biasanya; kandidat lonjakan."),
        ],
    },
    {
        "id": "energi", "no": 4, "ikon": "📈", "nama": "Garis energi", "singkat": "Ukur kekuatan napas",
        "file": "napas/tahap2_segmentasi.py → envelope",
        "apa": "Menghitung seberapa kuat suara di setiap saat, menghasilkan garis yang naik saat ada aliran udara dan turun saat jeda.",
        "kenapa": "Gelombang suara naik-turun ratusan kali per detik sehingga sulit dibaca. Garis energi meringkasnya menjadi "
                  "'kekuatan' yang berubah pelan mengikuti napas, dasar untuk memotong siklus tanpa anotasi.",
        "langkah": [
            "Ambil jendela 20 ms (80 sampel) dari awal sinyal.",
            "Hitung varians sampel di jendela itu (= daya rata-rata), lalu ambil log-nya.",
            "Geser jendela 5 ms (20 sampel), ulangi sampai akhir sinyal → 200 nilai per detik.",
            "Untuk segmentasi otomatis: haluskan garis ini dengan rata-rata bergerak 200 ms.",
        ],
        "rumus": [
            (r"E_k = \log\!\left(\operatorname{var}\big(x[kH : kH+N]\big)\right),\quad N = 80,\ H = 20\ \text{sampel}",
             "Garis energi: jendela 20 ms digeser 5 ms pada 4000 Hz."),
        ],
        "parameter": [
            ("Jendela N", "20 ms (80 sampel)", "Cukup pendek untuk mengikuti perubahan napas, cukup panjang agar varians stabil."),
            ("Geser H", "5 ms (20 sampel)", "Garis energi halus: 200 titik per detik."),
            ("Log", "ya", "Bagian pelan dan keras sama-sama terlihat; ambang lebih mudah dipasang."),
        ],
        "hitung": "Jendela berisi 1, −1, 1, −1 → μ = 0, varians = (1+1+1+1)/4 = 1 → E = log(1) = 0. "
                  "Jika isinya 2, −2, 2, −2 → varians 4 → E = log 4 = 1,39.",
        "tanya": [
            ("Kenapa memakai log varians?",
             "Varians = daya sinyal dalam jendela. Log membuat bagian pelan dan keras sama-sama terlihat jelas, "
             "sehingga ambang lebih mudah dipasang."),
            ("Kenapa jendelanya saling tumpang tindih?",
             "Geser 5 ms lebih kecil dari jendela 20 ms, sehingga garis energi halus dan tidak melompat-lompat."),
        ],
    },
    {
        "id": "segmentasi", "no": 5, "ikon": "✂️", "nama": "Potong siklus", "singkat": "Tarik + buang napas",
        "file": "napas/tahap2_segmentasi.py → siklus_otomatis",
        "apa": "Memotong sinyal panjang menjadi siklus-siklus napas. Satu siklus = satu tarik napas (inspirasi) + satu buang napas (ekspirasi).",
        "kenapa": "Ciri suara paru berubah sepanjang satu napas. Menghitung ciri per siklus membuat angka bisa dibandingkan antar "
                  "pasien dan memberi informasi ritme (laju napas). Napas cepat (takipnea) adalah salah satu tanda pneumonia.",
        "langkah": [
            "Jika ada anotasi ICBHI: pakai batas siklus dari ahli (paling akurat).",
            "Jika tidak ada: haluskan garis energi 200 ms.",
            "Ambang θ = P5 + 0,5 × (P95 − P5). Bagian di atas ambang = ada aliran udara.",
            "Buang bagian < 0,4 s. Dua bagian berurutan dianggap satu siklus (inspirasi + ekspirasi).",
            "Siklus < 0,2 s tidak dihitung fiturnya.",
        ],
        "rumus": [
            (r"\theta = P_5 + 0{,}5\,(P_{95} - P_5)", "Ambang adaptif: di tengah antara energi 'diam' dan energi 'napas'."),
            (r"\text{laju napas} = \frac{60}{\bar{T}_{\text{siklus}}}\ \text{per menit}", "Dari rata-rata lama siklus."),
        ],
        "parameter": [
            ("Sumber batas", "anotasi ahli, cadangan otomatis", "Anotasi ICBHI paling akurat; otomatis dipakai untuk rekaman baru."),
            ("Penghalus", "200 ms", "Menghilangkan naik-turun kecil agar batas napas tidak terpecah."),
            ("Durasi minimum", "0,4 s bagian, 0,2 s siklus", "Bagian lebih pendek kemungkinan derau, bukan napas."),
        ],
        "hitung": "Ti = 1,2 s, Te = 1,8 s → satu siklus 3,0 s → laju napas 60/3 = 20 per menit; rasio I:E = 1 : 1,5. "
                  "Laju dewasa normal ±12–20 per menit.",
        "tanya": [
            ("Apakah segmentasi otomatis bisa membedakan inspirasi dan ekspirasi?",
             "Belum. Ia hanya berasumsi dua bagian berurutan = satu napas. Detektor fase (misalnya CNN-BiGRU di proposal) belum dibuat. "
             "Karena itu anotasi ICBHI dipakai saat tersedia."),
            ("Kenapa siklus, bukan potongan tetap (misalnya 3 detik)?",
             "Potongan tetap bisa memotong napas di tengah. Siklus mengikuti fisiologi, dan lamanya sendiri adalah informasi."),
            ("Kenapa ambangnya pakai persentil?",
             "P5 ≈ energi saat jeda, P95 ≈ energi saat napas kuat. Titik tengahnya menyesuaikan diri dengan setiap rekaman, "
             "jadi tidak perlu satu angka tetap untuk semua alat."),
        ],
    },
    {
        "id": "crackle", "no": 6, "ikon": "🔍", "nama": "Deteksi crackle", "singkat": "Cari letupan pendek",
        "file": "napas/tahap2_segmentasi.py → deteksi_crackle",
        "apa": "Menandai lonjakan energi yang sangat singkat dan jauh lebih kuat dari sekitarnya: kandidat crackle.",
        "kenapa": "Crackle adalah tanda khas cairan di alveolus pada pneumonia. Jumlah crackle per detik menjadi salah satu ciri.",
        "langkah": [
            "Hitung energi pendek: RMS dalam jendela 5 ms (20 sampel).",
            "Hitung energi 'latar': median energi dalam 100 ms di sekitarnya.",
            "Tandai titik yang energinya > 3 × latar DAN > 1 (dalam satuan z).",
            "Gabungkan titik yang jaraknya < 10 ms menjadi satu kejadian; posisinya = puncak energi.",
            "Crackle per detik = jumlah kejadian ÷ durasi siklus.",
        ],
        "rumus": [
            (r"e[n] = \sqrt{\tfrac{1}{M}\sum_{m} x^2[n-m]},\quad M = 20\ (5\ \text{ms})", "Energi pendek (RMS bergerak)."),
            (r"\text{crackle jika } e[n] > 3 \cdot \operatorname{median}_{100\,\text{ms}}(e) \;\wedge\; e[n] > 1",
             "Ambang lokal: dibandingkan dengan sekitarnya, bukan dengan seluruh rekaman."),
        ],
        "parameter": [
            ("Jendela energi", "5 ms", "Crackle berlangsung singkat (umumnya < 20 ms); jendela harus lebih pendek dari itu."),
            ("Latar", "median 100 ms", "Median tidak terpengaruh oleh lonjakan itu sendiri; 100 ms ≈ panjang beberapa crackle."),
            ("Kali ambang", "3×", "Cukup selektif agar napas biasa tidak tertandai."),
            ("Batas mutlak", "> 1 (z)", "Mencegah bagian sunyi dengan lonjakan kecil ikut tertandai."),
            ("Gabung", "10 ms", "Satu crackle tidak dihitung berkali-kali."),
        ],
        "hitung": "Latar = 0,4, kali ambang = 3 → batas 1,2. Energi 1,5 → crackle. Energi 1,0 → bukan (di bawah 1,2).",
        "tanya": [
            ("Apakah yang ditandai pasti crackle?",
             "Tidak. Itu dugaan. Ketukan stetoskop, gesekan kulit, atau bunyi jantung yang tajam bisa ikut tertandai. "
             "Detektor ini belum divalidasi terhadap anotasi crackle ahli secara titik-per-titik."),
            ("Kenapa ambang lokal, bukan satu ambang untuk seluruh rekaman?",
             "Kekerasan napas naik-turun. Ambang lokal membandingkan dengan sekitarnya, jadi crackle saat napas pelan tetap terdeteksi."),
            ("Kenapa median, bukan rata-rata?",
             "Rata-rata ikut naik karena lonjakan crackle itu sendiri, sehingga ambang terlalu tinggi. Median tahan terhadap lonjakan."),
            ("Bagaimana dengan wheeze?",
             "Wheeze (mengi) adalah bunyi kontinu bernada, lebih khas asma/PPOK. Tidak dideteksi khusus; pengaruhnya tertangkap "
             "lewat ciri spektrum (frekuensi puncak, entropi)."),
        ],
    },
    {
        "id": "fitur", "no": 7, "ikon": "🧮", "nama": "Ekstraksi fitur", "singkat": "10 ciri → 20 angka",
        "file": "napas/tahap3_fitur.py",
        "apa": "Mengubah setiap siklus menjadi 10 angka ciri, lalu meringkas semua siklus menjadi 20 angka (median + IQR).",
        "kenapa": "Model tidak membaca gelombang mentah. Angka ciri yang bermakna fisik membuat keputusan bisa dijelaskan dan "
                  "cocok untuk data sedikit (pasien pneumonia hanya belasan).",
        "langkah": [
            "Untuk setiap siklus hitung spektrum daya dengan metode Welch (segmen 512 sampel), ambil 50–500 Hz.",
            "Hitung 10 ciri: durasi, RMS, centroid, frekuensi puncak, entropi spektral, porsi daya 3 pita, kurtosis, crackle/detik.",
            "Kumpulkan semua siklus satu pasien/rekaman.",
            "Median = nilai khas; IQR (Q3 − Q1) = seberapa berubah-ubah antar siklus. 10 × 2 = 20 angka.",
        ],
        "rumus": [
            (r"\text{centroid} = \frac{\sum_i f_i P_i}{\sum_i P_i}", "Titik berat frekuensi: makin tinggi, suara makin 'tajam'."),
            (r"H = -\sum_i q_i \ln q_i,\quad q_i = \frac{P_i}{\sum P}", "Entropi spektral: tinggi = daya menyebar (mirip desis), rendah = terpusat."),
            (r"\text{kurtosis} = \frac{\mathrm{E}[(x-\mu)^4]}{\sigma^4} - 3", "Kurtosis tinggi = banyak lonjakan tajam (khas crackle)."),
            (r"\text{IQR} = Q_3 - Q_1", "Sebaran antar siklus yang tahan pencilan."),
        ],
        "parameter": [
            ("Welch nperseg", "512 sampel (128 ms)", "Resolusi ≈ 7,8 Hz; dirata-rata sehingga spektrum tidak berisik."),
            ("Pita", "50–150 · 150–300 · 300–500 Hz", "Rendah / tengah / tinggi; porsinya menunjukkan pergeseran nada napas."),
            ("Ringkasan", "median & IQR", "Tahan pencilan; satu siklus aneh tidak merusak ringkasan."),
        ],
        "hitung": "Daya 5, 3, 2 pada 100, 200, 400 Hz → centroid = (5·100 + 3·200 + 2·400) / (5+3+2) = 1900/10 = 190 Hz.",
        "tanya": [
            ("Kenapa 10 fitur ini?",
             "Masing-masing menjawab pertanyaan fisik: seberapa lama (durasi), seberapa keras (RMS), nada di mana (centroid, puncak, pita), "
             "seberapa acak (entropi), seberapa banyak lonjakan (kurtosis, crackle/detik)."),
            ("Kenapa median dan IQR, bukan rata-rata dan simpangan baku?",
             "Siklus yang terganggu (batuk, ketukan) menjadi pencilan. Median dan IQR tidak mudah terseret pencilan."),
            ("Kenapa Welch, bukan FFT langsung?",
             "FFT satu kali sangat berisik. Welch memotong sinyal jadi beberapa segmen, menghitung FFT masing-masing, lalu "
             "merata-ratakan, sehingga spektrumnya lebih stabil."),
            ("Kenapa tidak deep learning (CNN/spektrogram)?",
             "Pasien pneumonia hanya belasan. Deep learning butuh data jauh lebih banyak dan mudah menghafal. Fitur sederhana bisa "
             "dihitung tangan dan dijelaskan."),
        ],
    },
    {
        "id": "model", "no": 8, "ikon": "🧠", "nama": "Klasifikasi SVM", "singkat": "Nilai keputusan f(x)",
        "file": "napas/tahap4_model.py",
        "apa": "Menggabungkan 20 angka ringkasan menjadi satu nilai keputusan f(x). Tanda f(x) menentukan kelas: "
               "positif = sisi pneumonia, negatif = sisi bukan pneumonia.",
        "kenapa": "Support Vector Machine (SVM) mencari batas pemisah dengan margin (jarak aman) terlebar antara dua kelas. "
                  "Keputusan hanya bergantung pada sedikit pasien di dekat batas, yaitu vektor pendukung, sehingga cocok "
                  "untuk data kecil seperti ini (sekitar 240 pasien, 20 fitur). Kernel RBF membuat batasnya boleh melengkung, "
                  "tidak harus garis lurus. Pada evaluasi LOSO, SVM juga memberi sensitivitas dan AUC tertinggi dibanding "
                  "Logistic Regression dan Random Forest yang dicoba sebelumnya.",
        "langkah": [
            "Standarkan 20 angka (StandardScaler): z = (nilai − rata-rata latih) / sd latih, agar fitur ber-Hz tidak "
            "mengalahkan fitur 0–1.",
            "Saat latihan, SVM memilih vektor pendukung (pasien latih di dekat batas) dan bobot αᵢ masing-masing.",
            "Untuk rekaman baru, hitung kemiripan RBF ke setiap vektor pendukung: K = exp(−γ · jarak²). "
            "Makin dekat, K makin mendekati 1.",
            "Setiap vektor pendukung menyumbang αᵢ·yᵢ·K: pasien pneumonia (yᵢ = +1) menarik ke atas, "
            "pasien bukan pneumonia (yᵢ = −1) menarik ke bawah.",
            "Jumlahkan semua sumbangan, tambah bias b → f(x). Jika f(x) ≥ 0 → 'mirip pola pneumonia'.",
            "class_weight='balanced': kesalahan pada kelas pneumonia (sedikit) dihukum jauh lebih berat daripada kelas lain.",
            "Bobot per pasien: setiap rekaman diberi bobot 1/(jumlah rekaman pasiennya), sehingga pasien dengan 13 rekaman tidak mendominasi pasien dengan 1 rekaman.",
        ],
        "rumus": [
            (r"f(\mathbf{x}) = b + \sum_{i \in SV} \alpha_i\, y_i\, K(\mathbf{x}_i, \mathbf{x})",
             "Nilai keputusan. Kelas = tanda f(x)."),
            (r"K(\mathbf{x}_i, \mathbf{x}) = \exp\!\left(-\gamma \lVert \mathbf{x}_i - \mathbf{x} \rVert^2\right),"
             r"\qquad \gamma = \frac{1}{20 \cdot \mathrm{Var}(z)} = 0{,}05",
             "Kernel RBF: kemiripan 0–1 berdasarkan jarak di ruang 20 fitur terstandar."),
            (r"\min_{w,b,\xi}\; \tfrac12\lVert w\rVert^2 + C\sum_i c_{y_i}\,\xi_i"
             r"\quad \text{s.t.}\; y_i f(\mathbf{x}_i) \ge 1-\xi_i",
             "Yang dioptimalkan saat latihan: margin lebar (‖w‖ kecil) sambil menghukum pelanggaran ξ. "
             "c = bobot kelas (balanced)."),
        ],
        "parameter": [
            ("Model", "SVC (scikit-learn)", "Satu-satunya model di platform ini."),
            ("Kernel", "RBF", "Batas boleh melengkung; cukup satu parameter γ."),
            ("C", "1,0", "Nilai bawaan. Besar = batas mengikuti data latih ketat (rawan hafalan); kecil = margin lebar."),
            ("γ (gamma)", "'scale' = 0,05", "1/(20 fitur × varians 1). Besar = pengaruh tiap pasien sangat lokal."),
            ("class_weight", "balanced", "n/(2·nₖ). Contoh 1000 rekaman, 50 pneumonia: pneumonia 1000/100 = 10; bukan 1000/1900 = 0,53."),
            ("Bobot sampel", "1 / rekaman per pasien", "Setiap pasien bersuara sama besar dalam pelatihan."),
            ("Ambang", "f(x) = 0", "Batas keputusan SVM. Bisa digeser bila ingin sensitivitas lebih tinggi."),
        ],
        "hitung": "Satu fitur saja, γ = 0,05. Rekaman baru z = 1,0. Vektor pendukung A (pneumonia, α = 2, z = 1,5) dan "
                  "B (bukan, α = 1, z = −1,0), b = −0,5.<br>K(A) = e^(−0,05·0,25) = 0,988 → sumbangan +2 × 0,988 = +1,975.<br>"
                  "K(B) = e^(−0,05·4) = 0,819 → sumbangan −1 × 0,819 = −0,819.<br>"
                  "f = −0,5 + 1,975 − 0,819 = <b>+0,656 &gt; 0 → sisi pneumonia</b>.",
        "tanya": [
            ("Kenapa SVM, bukan Logistic Regression atau Random Forest?",
             "Pada evaluasi LOSO, SVM memberi sensitivitas dan AUC tertinggi di antara ketiganya. SVM juga cocok untuk data "
             "kecil karena keputusannya hanya bergantung pada vektor pendukung. Namun interval kepercayaan masih lebar "
             "(pasien pneumonia sangat sedikit), jadi selisih antar model belum bisa dianggap pasti."),
            ("Apa itu vektor pendukung (support vector)?",
             "Pasien latih yang berada di dekat atau melanggar margin. Hanya mereka yang punya α > 0 dan ikut menentukan "
             "keputusan; pasien yang jauh dari batas tidak berpengaruh sama sekali."),
            ("Apa itu margin, dan kenapa dibuat selebar mungkin?",
             "Margin = jarak antara batas dan titik terdekat tiap kelas. Margin lebar berarti batas tidak terlalu menempel "
             "pada data latih, sehingga lebih tahan terhadap pasien baru (generalisasi lebih baik)."),
            ("Kenapa kernel RBF?",
             "Pola pneumonia belum tentu terpisah oleh garis/bidang lurus. RBF mengukur kemiripan berdasarkan jarak, "
             "sehingga batas bisa melengkung mengikuti kelompok data. Ini setara dengan memetakan data ke ruang berdimensi "
             "sangat tinggi tanpa menghitungnya secara langsung (kernel trick)."),
            ("Apa arti C dan γ?",
             "C mengatur toleransi kesalahan latih: C besar = batas mengikuti data ketat (rawan overfitting). γ mengatur "
             "jangkauan pengaruh tiap pasien: γ besar = sangat lokal (rawan overfitting), γ kecil = batas halus. "
             "Platform memakai nilai bawaan C = 1 dan γ = 'scale' supaya tidak menyetel parameter pada data uji yang sama."),
            ("Kenapa fitur harus distandarkan sebelum SVM?",
             "Kernel RBF memakai jarak. Tanpa standarisasi, fitur ber-Hz (ratusan) mendominasi jarak dan fitur 0–1 "
             "hampir tidak berpengaruh."),
            ("Apakah f(x) = 1,5 berarti 150% atau pasti pneumonia?",
             "Tidak. f(x) adalah jarak bertanda terhadap batas keputusan, bukan probabilitas. Makin jauh dari 0, makin jelas "
             "rekaman berada di satu sisi menurut model. Itu tetap bukan diagnosis."),
            ("Bisakah SVM RBF dijelaskan per fitur seperti bobot regresi?",
             "Tidak langsung, karena kernelnya tidak linear. Yang bisa diuraikan secara tepat adalah sumbangan tiap vektor "
             "pendukung (pasien latih mana yang paling mirip). Platform menampilkan uraian itu, dan jumlahnya sama persis "
             "dengan f(x)."),
        ],
    },
    {
        "id": "evaluasi", "no": 9, "ikon": "📊", "nama": "Evaluasi", "singkat": "Tiga lapis uji",
        "file": "napas/tahap5_evaluasi.py",
        "apa": "Mengukur seberapa baik model pada pasien yang belum pernah dilihatnya, dalam tiga lapis: dua uji lintas dataset dan satu LOSO gabungan.",
        "kenapa": "Akurasi saja menipu pada data timpang, dan siklus dari pasien yang sama tidak boleh ada di data latih dan uji sekaligus.",
        "langkah": [
            "Lapis 1 (eksternal): latih hanya dengan ICBHI, uji pada semua pasien KAUH.",
            "Lapis 2 (eksternal): latih hanya dengan KAUH, uji pada semua pasien ICBHI.",
            "Lapis 3 (LOSO gabungan): satu pasien dikeluarkan, model dilatih dari semua pasien lain (ICBHI + KAUH), "
            "lalu menilai rekaman pasien itu. Diulang untuk setiap pasien. Inilah angka utama.",
            "Nilai f setiap rekaman → dinilai per rekaman, dan dirata-rata per pasien untuk penilaian per pasien.",
            "Susun confusion matrix: TP, FN, FP, TN.",
            "Hitung sensitivitas, spesifisitas, akurasi, dan AUC.",
            "Interval kepercayaan 95%: Wilson untuk proporsi, bootstrap 1000× untuk AUC.",
            "Uji pembanding: (a) acak per siklus (bocor) vs per pasien, (b) hanya satu jenis stetoskop, "
            "(c) seberapa mudah model menebak asal dataset (bias dataset).",
            "Model akhir di platform dilatih dari semua data; klaim kinerjanya diambil dari ketiga lapis ini.",
        ],
        "rumus": [
            (r"\text{Sensitivitas} = \frac{TP}{TP+FN},\qquad \text{Spesifisitas} = \frac{TN}{TN+FP}", ""),
            (r"\text{Akurasi} = \frac{TP+TN}{TP+TN+FP+FN}", "Mudah menipu: menebak 'bukan' untuk semua pasien tetap tinggi."),
        ],
        "parameter": [
            ("Validasi", "LOSO", "Meniru situasi nyata: pasien baru yang belum pernah dilihat model."),
            ("Pembagian", "per pasien", "Semua rekaman seorang pasien selalu di sisi yang sama; tidak ada pasien yang 'mengintip'."),
            ("Uji eksternal", "ICBHI ↔ KAUH", "Dataset lain = alat, rumah sakit, dan negara berbeda. Bukti paling kuat untuk generalisasi."),
            ("Penilaian", "per rekaman & per pasien", "Per rekaman = yang dialami pengguna platform; per pasien = rata-rata f semua rekamannya."),
            ("IK 95%", "Wilson & bootstrap", "Dengan pasien positif sesedikit ini, ketidakpastian harus ditunjukkan."),
        ],
        "hitung": "TP 8, FN 3, FP 10, TN 90 → sensitivitas 8/11 = 73%, spesifisitas 90/100 = 90%, akurasi 98/111 = 88%.",
        "tanya": [
            ("Kalau KAUH dipakai melatih, lalu data testing-nya apa?",
             "Tidak perlu dataset terpisah. Dalam LOSO, setiap pasien menjadi data uji tepat sekali, dan saat itu ia tidak ikut "
             "melatih. Ditambah dua uji eksternal (ICBHI→KAUH dan KAUH→ICBHI) di mana seluruh dataset uji belum pernah dilihat. "
             "Menyisihkan test set tetap justru buruk di sini: dengan belasan pasien pneumonia, 3–4 pasien uji membuat angka sangat labil."),
            ("Kenapa satuan latih rekaman, bukan pasien?",
             "Platform menilai satu rekaman yang diunggah. Jika model dilatih dari ringkasan semua rekaman seorang pasien, ia "
             "tidak pernah belajar seperti apa satu rekaman saja, sehingga rekaman pneumonia tunggal sering dinilai 'bukan'. "
             "Pembagian uji tetap per pasien agar tidak bocor."),
            ("Kenapa hasil lintas dataset jauh lebih rendah?",
             "Alat, filter, rumah sakit, dan cara merekam berbeda. Model ikut mempelajari ciri alat. Cek bias dataset menunjukkan "
             "seberapa mudah asal dataset ditebak dari fitur yang sama. Ini keterbatasan utama yang harus dilaporkan."),
            ("Kenapa LOSO, bukan bagi acak 80/20?",
             "Siklus dari satu pasien sangat mirip satu sama lain. Jika dibagi acak, model 'mengenali suara pasien' bukan "
             "'mengenali pneumonia'. Uji kebocoran di bawah menunjukkan selisihnya."),
            ("Kenapa sensitivitas lebih penting untuk skrining?",
             "Skrining yang melewatkan pasien sakit (FN) berbahaya. Lebih baik ada alarm palsu (FP) yang lalu diperiksa lanjut."),
            ("Kenapa intervalnya sangat lebar?",
             "Pasien pneumonia sangat sedikit. Dengan 11 pasien, satu pasien salah tebak mengubah sensitivitas sekitar 9 poin persen."),
            ("Apa itu bias alat?",
             "Di ICBHI hampir semua rekaman pneumonia direkam dengan LittC2SE, sementara mayoritas non-pneumonia dengan AKGC417L. "
             "Model bisa belajar 'jenis stetoskop' alih-alih 'pneumonia'. Uji hanya-LittC2SE dan uji lintas dataset dipakai untuk memeriksanya."),
        ],
    },
]

# ---------------------------------------------------------------- fitur
FITUR = {
    "durasi": ("Durasi siklus", "detik", "Lama satu siklus. Napas cepat (takipnea) pada pneumonia → durasi pendek."),
    "rms": ("RMS", "z", "Kekuatan rata-rata suara dalam siklus."),
    "centroid": ("Centroid spektral", "Hz", "Titik berat frekuensi; makin tinggi, suara makin tajam."),
    "frek_puncak": ("Frekuensi puncak", "Hz", "Frekuensi dengan daya terbesar."),
    "entropi": ("Entropi spektral", "nat", "Seberapa merata daya tersebar di semua frekuensi."),
    "pita_50_150": ("Porsi 50–150 Hz", "0–1", "Bagian daya di nada rendah."),
    "pita_150_300": ("Porsi 150–300 Hz", "0–1", "Bagian daya di nada tengah."),
    "pita_300_500": ("Porsi 300–500 Hz", "0–1", "Bagian daya di nada tinggi."),
    "kurtosis": ("Kurtosis", "–", "Seberapa 'runcing' sinyal; lonjakan tajam menaikkan kurtosis."),
    "crackle_per_detik": ("Crackle per detik", "/s", "Jumlah dugaan crackle dibagi durasi siklus."),
}

# ---------------------------------------------------------------- bank tanya jawab tambahan
FAQ = {
    "Gambaran umum": [
        ("Apa tujuan platform ini?",
         "Menunjukkan, langkah demi langkah dan bisa dijelaskan, bagaimana suara napas diolah sampai menjadi skor kemiripan pneumonia."),
        ("Apa bedanya dengan alat diagnosis?",
         "Alat diagnosis harus divalidasi klinis pada banyak pasien dan memenuhi regulasi. Platform ini dilatih pada sangat sedikit pasien pneumonia, "
         "jadi hanya untuk belajar dan demonstrasi."),
        ("Siapa pengguna yang dibayangkan?",
         "Tenaga kesehatan di fasilitas dengan sumber daya terbatas yang punya stetoskop digital, sebagai penyaring sebelum rujukan atau rontgen."),
    ],
    "Sinyal & dataset": [
        ("Sinyal apa yang dipakai?",
         "Sinyal akustik paru (lung sound) satu kanal, direkam stetoskop digital di dinding dada atau trakea. Bentuknya deret amplitudo terhadap waktu."),
        ("Berapa banyak data pneumonia?",
         "Lihat kartu angka di atas: jumlah pasien pneumonia sangat sedikit dibanding non-pneumonia. Ini keterbatasan terbesar."),
        ("Apa arti kode lokasi Al, Ar, Tc, dst.?",
         "Tc = trakea; Al/Ar = anterior (depan) kiri/kanan; Pl/Pr = posterior (belakang) kiri/kanan; Ll/Lr = lateral (samping) kiri/kanan."),
        ("Apa itu sc dan mc pada nama file?",
         "sc = single channel (satu titik direkam bergantian), mc = multichannel (beberapa titik direkam bersamaan)."),
    ],
    "Keterbatasan & langkah lanjut": [
        ("Apa kelemahan terbesar?",
         "Pasien pneumonia sedikit, dan hampir semua direkam dengan satu jenis stetoskop. Interval kepercayaan sangat lebar."),
        ("Apa yang belum dibuat?",
         "Detektor fase inspirasi/ekspirasi, validasi detektor crackle terhadap anotasi ahli, penyetaraan antar alat (harmonisasi domain), "
         "dan tuning C/γ dengan validasi bersarang (nested CV)."),
        ("Bagaimana memperbaikinya?",
         "Tambah data pneumonia dengan alat yang seimbang, validasi crackle, uji pada dataset lain, dan kalibrasi skor."),
        ("Kenapa skor contoh ICBHI di tab uji bisa terlihat bagus?",
         "Rekaman contoh ikut dipakai melatih model aplikasi, jadi model sudah 'pernah melihat' pasien itu. Angka jujur ada di tahap Evaluasi (LOSO)."),
    ],
}

GLOSARIUM = [
    ("Siklus napas", "Satu inspirasi + satu ekspirasi."),
    ("Crackle", "Bunyi letupan singkat tidak kontinu, terkait cairan/sekret di saluran napas kecil dan alveolus."),
    ("Wheeze", "Bunyi siulan kontinu bernada, terkait penyempitan saluran napas."),
    ("Frekuensi sampling", "Jumlah sampel per detik (Hz)."),
    ("Nyquist", "Setengah frekuensi sampling; frekuensi tertinggi yang bisa diwakili."),
    ("Band-pass", "Filter yang hanya meloloskan rentang frekuensi tertentu."),
    ("Spektrum daya", "Sebaran energi sinyal terhadap frekuensi."),
    ("Z-score", "Nilai dikurangi rata-rata lalu dibagi simpangan baku."),
    ("IQR", "Rentang antarkuartil Q3 − Q1."),
    ("LOSO", "Leave-One-Subject-Out: uji satu pasien, latih dengan sisanya."),
    ("Sensitivitas", "Proporsi pasien sakit yang tertebak sakit."),
    ("Spesifisitas", "Proporsi pasien tidak sakit yang tertebak tidak sakit."),
    ("AUC", "Luas di bawah kurva ROC; 0,5 = menebak acak, 1 = sempurna."),
    ("SVM", "Support Vector Machine: pengklasifikasi yang mencari batas dengan margin terlebar."),
    ("Vektor pendukung", "Pasien latih di dekat batas; satu-satunya yang menentukan keputusan SVM."),
    ("Kernel RBF", "Ukuran kemiripan exp(−γ·jarak²); membuat batas SVM boleh melengkung."),
    ("Nilai keputusan f(x)", "Jarak bertanda ke batas SVM; ≥ 0 berarti sisi pneumonia."),
]

LOKASI = {"Tc": "Trakea", "Al": "Anterior kiri", "Ar": "Anterior kanan", "Pl": "Posterior kiri",
          "Pr": "Posterior kanan", "Ll": "Lateral kiri", "Lr": "Lateral kanan"}
MODE = {"sc": "satu kanal", "mc": "multi-kanal"}

# ---------------------------------------------------------------- fase alur (pengelompokan untuk pembaca awam)
FASE = [
    {"id": "A", "nama": "Siapkan data", "warna": "#4f46e5", "tahap": ["data"],
     "inti": "Rekaman dibaca dan dikenali asal-usulnya."},
    {"id": "B", "nama": "Bersihkan sinyal", "warna": "#0d9488", "tahap": ["resample", "bandpass", "zscore"],
     "inti": "Semua rekaman disetarakan dan derau dibuang."},
    {"id": "C", "nama": "Potong & periksa", "warna": "#d97706", "tahap": ["energi", "segmentasi", "crackle"],
     "inti": "Sinyal dipotong per napas, lalu dicari letupan crackle."},
    {"id": "D", "nama": "Ringkas & putuskan", "warna": "#e11d48", "tahap": ["fitur", "model"],
     "inti": "Setiap napas jadi angka, lalu SVM memberi keputusan."},
    {"id": "E", "nama": "Uji model", "warna": "#7c3aed", "tahap": ["evaluasi"],
     "inti": "Diukur pada pasien yang belum pernah dilihat model."},
]

# ---------------------------------------------------------------- lapisan untuk pembaca awam
# awam     : satu kalimat tanpa istilah teknis
# analogi  : perumpamaan sehari-hari
# masuk / keluar : apa yang diterima dan dihasilkan tahap ini
# perhatikan : petunjuk membaca grafik eksperimen
TAMBAHAN = {
    "data": {
        "awam": "Platform membaca file suara napas dan mencatat siapa pasiennya, alat apa yang merekam, dan di mana saja tiap napas dimulai.",
        "analogi": "Seperti petugas pendaftaran rumah sakit: sebelum diperiksa, pasien dicatat dulu identitas, asal rujukan, dan riwayatnya.",
        "masuk": "File .wav (+ .txt anotasi)", "keluar": "Deret angka amplitudo −1…1, sampling asli, daftar siklus",
        "perhatikan": ["Pita berwarna berselang = satu siklus napas menurut anotasi ahli.",
                       "Dengarkan rekamannya: napas terdengar sebagai desis yang naik-turun.",
                       "Ganti rekaman peraga (pneumonia vs sehat) di atas untuk membandingkan."],
    },
    "resample": {
        "awam": "Semua rekaman diubah agar 'kecepatan merekamnya' sama: 4000 titik per detik.",
        "analogi": "Seperti menyamakan semua video ke 30 fps sebelum diedit bersama: isinya sama, jumlah bingkai per detiknya disetarakan.",
        "masuk": "Sinyal 4 / 10 / 44,1 kHz", "keluar": "Sinyal 4 kHz (contoh: 882.000 → 80.000 sampel)",
        "perhatikan": ["Titik abu-abu = sampel asli yang rapat; titik berwarna = sampel baru yang lebih jarang tapi tetap mengikuti bentuk gelombang.",
                       "Coba turunkan ke 1000 Hz: Nyquist jadi 500 Hz, tepat di batas pita yang dipakai → terlalu mepet.",
                       "Garis merah putus-putus di spektrum = batas Nyquist; di atasnya informasi hilang."],
    },
    "bandpass": {
        "awam": "Nada yang terlalu rendah (dengung) dan terlalu tinggi (desis) dibuang; yang tersisa hanya rentang nada suara napas.",
        "analogi": "Seperti saringan kopi: ampas kasar dan serbuk terlalu halus tertahan, hanya air kopinya yang lolos.",
        "masuk": "Sinyal 4 kHz berisi derau", "keluar": "Sinyal 50–500 Hz yang bersih",
        "perhatikan": ["Area hijau = pita yang diloloskan. Kurva biru (sesudah) turun tajam di luar area itu.",
                       "Geser batas filter dan lihat berapa persen daya yang terbuang.",
                       "Dengarkan sebelum vs sesudah: sesudah filter, suara terdengar lebih 'redup' karena desis tinggi hilang."],
    },
    "zscore": {
        "awam": "Volume semua rekaman disetarakan, sehingga rekaman yang keras dan yang pelan bisa dibandingkan secara adil.",
        "analogi": "Seperti mengubah nilai ujian dari kelas berbeda menjadi 'berapa jauh dari rata-rata kelasnya', supaya adil dibandingkan.",
        "masuk": "Sinyal bersih, skala bebas", "keluar": "Sinyal z: rata-rata 0, simpangan baku 1",
        "perhatikan": ["Histogram kiri dan kanan berbentuk sama; hanya angka di sumbu yang berubah.",
                       "Geser slider untuk memilih satu sampel dan lihat perhitungan z-nya langkah demi langkah."],
    },
    "energi": {
        "awam": "Dihitung seberapa 'kuat' suara di setiap saat, sehingga terlihat kapan udara mengalir dan kapan jeda.",
        "analogi": "Seperti indikator volume (VU meter) di aplikasi musik: naik saat lagu keras, turun saat hening.",
        "masuk": "Sinyal z (80.000 angka untuk 20 s)", "keluar": "Garis energi (200 nilai per detik)",
        "perhatikan": ["Kotak kuning = satu jendela; angka di sebelahnya adalah varians dan log-nya.",
                       "Perbesar jendela: garis makin halus tetapi detail cepat hilang. Perkecil: garis makin bergerigi.",
                       "Puncak-puncak garis energi = saat udara mengalir (tarik atau buang napas)."],
    },
    "segmentasi": {
        "awam": "Rekaman panjang dipotong menjadi potongan-potongan; satu potongan = satu kali tarik dan buang napas.",
        "analogi": "Seperti memotong roti tawar per lembar sebelum diolesi: setiap lembar diperiksa sendiri-sendiri.",
        "masuk": "Sinyal z + garis energi (+ anotasi)", "keluar": "Daftar siklus (mulai, selesai) dan laju napas",
        "perhatikan": ["Baris atas = potongan dari anotasi ahli; baris bawah = tebakan otomatis dari garis energi.",
                       "Geser ambang untuk melihat bagaimana tebakan otomatis berubah.",
                       "Pilih satu siklus untuk memperbesar dan mendengarkannya saja."],
    },
    "crackle": {
        "awam": "Di setiap potongan napas dicari bunyi 'letupan' yang sangat singkat; bunyi ini sering muncul bila ada cairan di paru.",
        "analogi": "Seperti mencari bunyi 'kretek' saat membuka plastik berisi gelembung: singkat, tajam, dan jauh lebih keras dari sekitarnya.",
        "masuk": "Satu siklus sinyal z", "keluar": "Posisi dugaan crackle + crackle per detik",
        "perhatikan": ["Garis biru = energi pendek; garis jingga = batas (kali ambang × latar). Yang menembus batas = dugaan crackle.",
                       "Naikkan 'kali ambang': jumlah dugaan crackle berkurang (lebih ketat).",
                       "Bandingkan dengan kolom anotasi ahli: apakah siklus yang diberi tanda crackle oleh ahli juga ditemukan detektor?"],
    },
    "fitur": {
        "awam": "Setiap potongan napas diringkas menjadi 10 angka (seberapa lama, seberapa keras, nadanya di mana, seberapa banyak letupan), lalu semua napas diringkas jadi 20 angka.",
        "analogi": "Seperti rapor: puluhan ujian harian diringkas menjadi nilai tengah (median) dan seberapa naik-turun nilainya (IQR).",
        "masuk": "Semua siklus", "keluar": "Tabel 10 ciri × siklus → 20 angka ringkasan",
        "perhatikan": ["Pilih satu ciri: titik-titik = nilai tiap siklus, garis tebal = median, pita = IQR.",
                       "Inilah cara 'banyak siklus' menjadi 2 angka per ciri."],
    },
    "model": {
        "awam": "Ke-20 angka dibandingkan dengan pasien-pasien yang sudah diketahui diagnosisnya; hasilnya satu nilai: positif = lebih mirip pola pneumonia.",
        "analogi": "Seperti dokter berpengalaman yang membandingkan pasien baru dengan kasus-kasus lama yang paling mirip, tetapi kasus 'perbatasan' paling diperhatikan.",
        "masuk": "20 angka ringkasan", "keluar": "Nilai keputusan f(x) dan kelas",
        "perhatikan": ["Bintang = rekaman peraga; lingkaran = vektor pendukung (pasien perbatasan yang menentukan keputusan).",
                       "Geser jarak untuk melihat bagaimana kemiripan K turun saat dua pasien makin berbeda.",
                       "Neraca menunjukkan tarik-menarik: pasien pneumonia menarik ke atas, pasien bukan menarik ke bawah."],
    },
    "evaluasi": {
        "awam": "Model diuji pada pasien yang tidak dipakai saat belajar, lalu dihitung berapa pasien pneumonia yang tertangkap dan berapa alarm palsu.",
        "analogi": "Seperti ujian dengan soal yang belum pernah dilihat siswa: nilai dari soal latihan yang sama tidak jujur.",
        "masuk": "Nilai f(x) tiap pasien (LOSO)", "keluar": "Sensitivitas, spesifisitas, AUC + interval kepercayaan",
        "perhatikan": ["Geser ambang: sensitivitas dan spesifisitas saling tarik-menarik.",
                       "Titik pada kurva ROC = ambang yang sedang dipilih.",
                       "Perhatikan betapa lebarnya interval kepercayaan karena pasien pneumonia sangat sedikit.",
                       "Bandingkan lapis 1–2 (dataset lain) dengan lapis 3 (dataset sama): selisihnya menunjukkan seberapa besar model bergantung pada alat dan rumah sakit."],
    },
}

for _t in TAHAP:
    _t.update(TAMBAHAN[_t["id"]])
    _t["fase"] = next(f["id"] for f in FASE if _t["id"] in f["tahap"])

CARA_PAKAI = [
    ("1", "Klik satu kotak di diagram alur", "Detail proses itu langsung terbuka di bawah diagram."),
    ("2", "Baca 'Gambaran' dulu", "Penjelasan tanpa istilah teknis, analogi, serta masukan → keluaran."),
    ("3", "Buka 'Eksperimen'", "Geser slider dan lihat sinyal berubah. Ikuti petunjuk 'Perhatikan'."),
    ("4", "Lanjut ke detail teknis", "Rumus, parameter, hitung tangan, dan tanya-jawab untuk ujian."),
]
