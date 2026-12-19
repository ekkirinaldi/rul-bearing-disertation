---
pagetitle: "Dari Bidang Lain ke Bearing"
lang: id
---

# Bab 1. Peta Asal-Usul Algoritma

Hampir tidak ada algoritma di disertasi ini yang lahir untuk *bearing*. Sebagian besar dikembangkan untuk persoalan lain, misalnya mengenali gambar, menerjemahkan bahasa, meramal deret waktu, atau membaca rekam jantung. Setelah terbukti di bidang asalnya, peneliti mencobanya pada dataset *bearing* publik. Bila hasilnya baik, barulah algoritma itu layak dipertimbangkan untuk mesin di pabrik.

::: {.compact}
| Algoritma | Lahir di bidang | Dibawa ke *bearing* oleh | Peran di disertasi |
|------|---------|---------|--------|
| SVM dan LR | Statistik dan *pattern recognition* umum† | Santos dkk. (2024) | Pemilah cepat di *edge* |
| DT, RF, XGBoost | Aturan keputusan pada data tabular† | Ayvaz dan Alpay (2021); Alhams dkk. (2024) | Aturan yang dapat diaudit |
| CNN dan ResNet | Pengenalan citra (He dkk., 2016) | Guo dkk. (2016); Wen dkk. (2020) | Dasar WDCNN |
| WDCNN | Sejak awal dirancang untuk vibrasi | Zhang dkk. (2017) | Diagnosis dari *raw signal* |
| SHAP | Penjelasan model secara umum (Lundberg dan Lee, 2017) | Santos dkk. (2024) | Penjelasan setiap model diagnosis |
| *Saliency map*, Grad-CAM | Citra (Simonyan dkk., 2014; Selvaraju dkk., 2017); EKG (Strodthoff dkk., 2021) | Lin dan Jhang (2021); Jeon dkk. (2025) | Pembanding FSM |
| LSTM | Tugas *sequence* sintetis (Hochreiter dan Schmidhuber, 1997) | Luo dan Zhang (2022) | Leluhur xLSTM |
| Transformer | Penerjemahan mesin (Vaswani dkk., 2017) | Pembanding di *pre-screening* | Tidak dipilih |
| Mamba | Bahasa, DNA, dan audio (Gu dan Dao, 2023) | Zhang dkk. (2025); Liu dkk. (2025) | *Backbone* RUL |
| xLSTM | Bahasa dan audio (Beck dkk., 2024) | Masih sangat terbatas | *Backbone* RUL |
| N-BEATS | Peramalan deret waktu (Oreshkin dkk., 2020) | Disertasi ini | *Backbone* RUL |
| TCN | *Sequence modeling* umum (Bai dkk., 2018) | Disertasi ini, dengan *sparse gate* | *Backbone* RUL |
| Top-k SAE | Interpretabilitas model bahasa (Bricken dkk., 2023; Templeton dkk., 2024) | Disertasi ini | Membuka isi model RUL |

Tanda † menandai keterangan asal-usul yang tidak dituliskan di naskah V23. Bagian itu sebaiknya diucapkan sebagai pengetahuan umum, tanpa menyebut rujukan.
:::

Peminjaman ini punya alasan yang kuat. Sinyal vibrasi memiliki struktur yang mirip dengan data di bidang lain. Potongan *raw signal* adalah deretan angka satu dimensi, seperti rekaman suara atau EKG. Spektrumnya dapat diperlakukan seperti gambar, dan riwayat kesehatan *bearing* dari jam ke jam adalah deret waktu. Karena strukturnya mirip, alat yang berhasil di satu bidang berpeluang berhasil di bidang lain.

Meski begitu, meminjam tidak berarti memakai apa adanya. Setiap algoritma pinjaman di disertasi ini disesuaikan dengan sifat *bearing*, misalnya dengan lebar *kernel* yang cocok untuk impuls kerusakan atau dengan basis frekuensi karakteristik *bearing*. Pengetahuan fisika *bearing* juga dipakai sebagai kunci jawaban untuk memeriksa apakah model belajar hal yang benar. Bagian yang baru justru ada pada penyesuaian dan pemeriksaan ini.

## Mengapa Dataset Publik Menjadi Jembatan

Model AI butuh banyak contoh berlabel, sedangkan data berlabel dari mesin produksi biasanya sedikit (Huo dkk., 2024). Label kerusakan di pabrik juga ditetapkan dari pengamatan operasional, bukan dari kerusakan yang terkendali. Dataset publik mengisi kekosongan ini dengan kerusakan yang dibuat atau dipercepat di laboratorium.

Disertasi ini memakai tiga dataset publik. CWRU berisi rekaman *bearing* dengan *seeded fault*, yaitu kerusakan yang dibuat sengaja, dan telah menjadi *benchmark* diagnosis yang paling banyak dipakai (Smith dan Randall, 2015). PHM2012 berasal dari platform PRONOSTIA yang mempercepat degradasi *bearing* sampai rusak, dan dipakai pada kompetisi IEEE PHM 2012 (Nectoux dkk., 2012). XJTU-SY juga merekam *bearing* sampai rusak, pada tiga kondisi operasi (Wang dkk., 2020).

Dataset publik membuat hasil dapat dibandingkan dengan peneliti lain, tetapi kondisinya tidak sama dengan pabrik. Beban, geometri mesin, dan jenis kerusakannya berbeda. Karena itu, kedua jalur disertasi ditutup dengan uji pada data PT SKF Indonesia, tanpa pelatihan ulang.

::: {.jawab}
**Versi singkat.** Hampir semua algoritma di disertasi ini dipinjam dari bidang lain: citra, bahasa, peramalan, dan medis. Peminjaman masuk akal karena sinyal vibrasi berstruktur mirip dengan data di bidang-bidang itu. Dataset publik menjadi jembatan pengujian, lalu data PT SKF Indonesia menjadi uji terakhir. Kontribusi disertasi ada pada penyesuaian untuk *bearing* dan pada pemeriksaan dengan acuan fisika.
:::

# Bab 2. Diagnosis: Apa yang Rusak?

Sebelum ada AI, diagnosis *bearing* dikerjakan analis vibrasi. Analis membaca *envelope spectrum* dan mencari puncak pada frekuensi karakteristik *bearing*, yaitu BPFO untuk *outer race*, BPFI untuk *inner race*, dan BSF untuk *ball*. Frekuensi ini diturunkan dari model getaran *single point defect* (McFadden dan Smith, 1984) dan masih menjadi dasar analisis vibrasi di industri (Randall, 2011).

Cara manual ini andal, tetapi tidak dapat mengikuti jumlah data yang mengalir dari sensor. Satu unit akuisisi seperti SKF IMx-8 mengirim rekaman secara terus-menerus dari banyak titik ukur, sedangkan jumlah analis terbatas. Pabrik membutuhkan sistem yang memilah rekaman secara otomatis, lalu meneruskan hanya kasus yang perlu diperiksa manusia.

Jalur diagnosis disertasi ini memakai dataset CWRU dengan sepuluh kelas: Normal, serta kerusakan *inner race*, *outer race*, dan *ball* pada tiga tingkat keparahan. Tiga kelompok algoritma diuji berdampingan pada data yang sama, masing-masing dengan asal-usul dan peran yang berbeda.

## 2.1 SVM dan *Logistic Regression*: Pemilah Cepat

### Dari mana asalnya

*Support Vector Machine* (SVM) dan *Logistic Regression* (LR) adalah algoritma klasik dari statistik dan *pattern recognition*. Keduanya sudah puluhan tahun dipakai di banyak bidang, dari pengelompokan dokumen sampai penilaian risiko medis†. SVM mencari *decision boundary* dengan *margin* antarkelas yang paling lebar, sedangkan LR menghitung peluang setiap kelas dari kombinasi *feature*.

Gambar 1 memperlihatkan cara kerja SVM dengan *kernel* RBF. Pada *feature space* asli, rekaman normal dikelilingi rekaman rusak, sehingga keduanya tidak dapat dipisah dengan garis lurus. *Kernel* RBF menambahkan satu dimensi yang nilainya tinggi untuk rekaman yang mirip dengan kelompok normal. Di ruang baru itu, kedua kelompok cukup dipisah dengan bidang datar.

![Gambar 1 *Kernel* RBF mengangkat data ke dimensi tambahan sehingga dua kelompok yang melingkar dapat dipisah bidang datar (ilustrasi konseptual dengan data sintetis)](figures/svm_kernel.png)

LR bekerja dengan cara yang lebih sederhana. Gambar 2 memperlihatkan permukaan peluang LR yang berbentuk huruf S: rendah di daerah rekaman normal dan naik mendekati 1 di daerah rekaman rusak. Garis hijau menandai tempat peluang bernilai tepat 0,5, yaitu *decision boundary*-nya: rekaman di satu sisi garis digolongkan normal, di sisi lain rusak. Garis putus-putus di lantai adalah proyeksi garis yang sama ke bidang *feature*, dan kemiringan permukaan menunjukkan seberapa besar pengaruh setiap *feature*.

![Gambar 2 Permukaan peluang *Logistic Regression* terhadap dua *feature* (ilustrasi konseptual dengan data sintetis)](figures/lr_sigmoid.png)

### Bagaimana sampai ke *bearing*

Pada diagnosis mesin rotasi, model klasifikasi seperti ini dipakai bersama *feature* statistik domain waktu dan frekuensi yang dihitung dari sinyal; sebagian rumusan *feature* spektral di disertasi ini mengikuti Lei dkk. (2008). Santos dkk. (2024) kemudian memakai SVM dengan SHAP pada 9–15 *feature* statistik dataset CWRU untuk memilih *feature* yang paling berpengaruh. Disertasi ini mengikuti jalur yang sama dengan sembilan *feature* statistik (Suharto dkk., 2025).

### Apa gunanya di pabrik

SVM-RBF mencapai akurasi 96,4% dan LR 94,3%. Angka ini lebih rendah daripada model *deep learning*, tetapi kedua model sangat ringan karena hanya membaca sembilan angka per rekaman. Model seringan ini dapat dijalankan langsung di perangkat *edge* seperti IMx-8, dekat dengan sensor.

Peran yang cocok adalah pemilah pertama. Model memeriksa setiap rekaman dan memutuskan apakah ada anomali. Bila tidak ada, rekaman cukup disimpan; bila ada, rekaman diteruskan ke tingkat berikutnya. SHAP KernelExplainer menunjukkan *feature* mana yang mendorong keputusan itu, misalnya kurtosis yang naik, dalam bahasa yang sudah dikenal analis.

## 2.2 *Decision Tree*, *Random Forest*, dan XGBoost: Aturan yang Dapat Diaudit

### Dari mana asalnya

*Decision Tree* (DT) lahir dari kebutuhan membuat aturan keputusan yang dapat dibaca manusia, berupa rangkaian pertanyaan "jika nilai ini lebih besar dari ambang, ke cabang kiri". *Random Forest* (RF) dan XGBoost menggabungkan banyak *tree* agar lebih akurat, dan menjadi andalan pada data tabular di banyak industri, termasuk di kompetisi data†.

Gambar 3 membandingkan bentuk keputusan ketiganya pada data yang sama. DT menghasilkan anak tangga yang kasar karena setiap cabang memotong *feature space* secara tegak lurus. RF merata-ratakan banyak *tree* sehingga tangganya lebih halus. XGBoost menumpuk banyak *tree* kecil, dan setiap *tree* baru memperbaiki kesalahan *tree* sebelumnya.

![Gambar 3 Permukaan peluang rusak dari *Decision Tree*, *Random Forest*, dan *boosting*; XGBoost diwakili *gradient boosting* yang prinsipnya sama (ilustrasi konseptual dengan data sintetis)](figures/tree_models.png)

### Bagaimana sampai ke *bearing*

Ayvaz dan Alpay (2021) membandingkan sejumlah algoritma untuk deteksi dini kerusakan dengan data IoT dari *production line* manufaktur, dan *Random Forest* serta XGBoost memberi kinerja terbaik. Pada *bearing*, *tree ensemble* dipakai untuk diagnosis sekaligus analisis *feature importance* (Alhams dkk., 2024). Penjelasannya menjadi lebih cepat dan tepat setelah Lundberg dkk. (2020) mengembangkan TreeExplainer, varian SHAP yang menghitung kontribusi *feature* langsung dari struktur *tree*.

### Apa gunanya di pabrik

XGBoost mencapai akurasi 97,1% pada sembilan *feature* yang sama (Suharto dkk., 2025). Nilai lebihnya ada pada keterbacaan. Aturan *tree* dapat dicetak dan diperiksa oleh insinyur perawatan, misalnya untuk melihat ambang kurtosis yang dipakai model. Bagi pabrik yang harus mempertanggungjawabkan keputusan perawatan kepada auditor atau manajemen, aturan yang dapat diaudit sering lebih berharga daripada tambahan satu atau dua persen akurasi.

## 2.3 Dari Pengenalan Citra ke WDCNN

### Dari mana asalnya

*Convolutional neural network* (CNN) berkembang pesat di bidang pengenalan citra. He dkk. (2016) memperkenalkan *residual connection* (ResNet) yang memungkinkan jaringan sangat dalam dilatih tanpa kehilangan sinyal pembelajaran. Kekuatan CNN adalah kemampuannya mempelajari *feature* sendiri dari data mentah, sehingga tidak perlu lagi merancang *feature* secara manual.

### Bagaimana sampai ke *bearing*

Peminjaman ke *bearing* berlangsung dalam dua cara. Cara pertama adalah mengubah sinyal menjadi gambar. Wen dkk. (2020) mengonversi sinyal vibrasi menjadi citra dua dimensi agar dapat dibaca ResNet-50 yang awalnya dilatih untuk foto. Cara kedua adalah mengubah CNN menjadi satu dimensi agar langsung membaca *raw signal*. Guo dkk. (2016) menunjukkan bahwa CNN satu dimensi mampu mengklasifikasikan kondisi *bearing* CWRU dengan akurasi tinggi tanpa rekayasa *feature* manual.

WDCNN (Zhang dkk., 2017) adalah salah satu dari sedikit arsitektur yang sejak awal dirancang untuk sinyal vibrasi. Ciri utamanya adalah *kernel* pada *layer* pertama yang lebar, yaitu 64 titik, yang bekerja seperti filter untuk meredam *noise* sebelum *layer* berikutnya mencari pola. Judul makalahnya menekankan ketahanan terhadap *noise* dan kemampuan beradaptasi ke kondisi operasi lain, dua hal yang selalu muncul di lingkungan pabrik.

Gambar 4 menggambarkan alur kerja WDCNN. *Raw signal* sepanjang 2.048 titik dibaca oleh *kernel* lebar yang bergeser 16 titik setiap kali. Hasilnya diperas berulang kali oleh *convolution* dan *pooling* sehingga sinyal makin pendek tetapi makin kaya pola. *Layer* terakhir mengubah pola itu menjadi peluang untuk sepuluh kelas, dan kelas dengan peluang tertinggi menjadi diagnosis.

![Gambar 4 Alur WDCNN dari *raw signal* sampai sepuluh kelas; ukuran blok tidak berskala (gambaran skematis)](figures/wdcnn_blocks.png)

### Apa gunanya di pabrik

Pada disertasi ini, WDCNN mencapai akurasi 99,87%, yaitu 749 dari 750 segmen uji diklasifikasikan benar, dengan *macro F1* 0,997 (Suharto dkk., 2026). Model ini membaca potongan *raw signal* sepanjang 2.048 titik tanpa *feature* buatan manusia. Bagi pabrik, artinya jenis dan tingkat keparahan kerusakan dapat ditentukan dari rekaman yang sudah ada tanpa tahap rekayasa *feature* untuk setiap mesin.

Harga yang dibayar adalah keterbacaan. Puluhan ribu parameter WDCNN tidak dapat dibaca seperti aturan *tree*. Model ini membutuhkan komputasi lebih besar daripada SVM, sehingga lebih cocok ditempatkan di *gateway* pabrik daripada di sensor. Karena itu WDCNN tidak cukup berdiri sendiri; ia membutuhkan lapisan penjelas.

## 2.4 Penjelas yang Juga Dipinjam: SHAP, *Saliency*, dan Grad-CAM

### Dari mana asalnya

SHAP (Lundberg dan Lee, 2017) membagi sebuah prediksi menjadi sumbangan setiap *input*, dengan prinsip pembagian yang adil dari teori permainan. Kerangka ini bersifat umum, sehingga dapat dipakai pada model apa pun dengan varian yang sesuai. Metode lain lahir di bidang citra: *saliency map* (Simonyan dkk., 2014) dan Grad-CAM (Selvaraju dkk., 2017) menandai bagian gambar yang paling memengaruhi keputusan jaringan.

Bidang medis menjadi contoh terdekat untuk sinyal satu dimensi. Pada analisis EKG, peta *attribution* dipakai untuk memeriksa bagian denyut jantung yang menjadi dasar keputusan model (Strodthoff dkk., 2021). Situasinya mirip dengan pabrik: dokter tidak akan menerima diagnosis aritmia dari model yang tidak dapat menunjukkan alasannya, dan analis vibrasi pun demikian.

### Bagaimana sampai ke *bearing*

Pada *bearing*, SHAP sudah dipakai untuk memeringkat *feature* statistik (Santos dkk., 2024). Lin dan Jhang (2021) memakai Grad-CAM untuk menandai bagian sinyal yang diperhatikan jaringan, dan Jeon dkk. (2025) menjelaskan keputusan model pada spektrogram dengan bantuan pengetahuan fisika. Herwig dan Borghesani (2023) mengkaji penjelasan jaringan yang membaca sinyal diagnostik mentah.

Semua studi ini berhenti pada salah satu dari dua titik. Ada yang menjelaskan pada tingkat *feature* agregat, sehingga tidak tampak bagian sinyal mana yang dipakai. Ada juga yang menghasilkan peta per sinyal yang dibaca secara visual tanpa ukuran kuantitatif. *Gap* inilah yang diisi FSM.

## 2.5 *Fault Signature Maps*: Bagian yang Baru

*Fault Signature Maps* (FSM) bukan algoritma pinjaman. FSM adalah kerangka yang dikembangkan dalam disertasi ini di atas SHAP DeepExplainer (Suharto dkk., 2026). Gagasannya sederhana. Penjelasan SHAP untuk satu sinyal biasanya berisik dan sulit dibaca. FSM mengumpulkan penjelasan dari banyak sinyal pada kelas yang sama, lalu meratakannya menjadi satu *fingerprint* per jenis kerusakan sepanjang 2.048 titik.

Gambar 5 memperlihatkan proses ini. Garis abu-abu di belakang adalah penjelasan SHAP untuk tujuh sinyal uji (*test signal*) kelas *outer race*; setiap garis penuh puncak acak. Setelah dirata-ratakan, puncak acak saling meniadakan dan yang tersisa adalah pola yang konsisten muncul, yaitu FSM di bagian depan.

![Gambar 5 Penjelasan SHAP dari banyak sinyal dirata-ratakan menjadi satu *Fault Signature Map* per kelas (ilustrasi konseptual dengan data sintetis)](figures/fsm_waterfall.png)

*Fingerprint* ini kemudian diuji dengan tiga ukuran. Stabilitas memeriksa apakah *fingerprint* tetap sama bila data uji dibelah dua; nilainya 0,940, sangat stabil. *Discriminability* memeriksa seberapa berbeda *fingerprint* antarkelas; nilainya 0,216, masih rendah karena pola energi latar yang sama mendominasi semua kelas. Monotonisitas memeriksa berapa bagian sinyal yang *fingerprint*-nya menguat seiring tingkat keparahan; porsinya paling besar pada kerusakan *ball*, yaitu 17,6% dari 2.048 titik.

Gambar 6 menjelaskan mengapa *discriminability*-nya rendah. Setiap kelas memang punya puncak yang khas, tetapi semua kelas berbagi pola latar yang sama, digambarkan dengan garis putus-putus. Karena pola latar ini menempati sebagian besar dari 2.048 titik, *fingerprint* antarkelas tampak mirip bila dibandingkan secara keseluruhan.

![Gambar 6 *Fingerprint* empat kelompok kelas: puncak khas tiap kelas di atas pola latar yang sama (ilustrasi konseptual dengan data sintetis)](figures/fsm_classes.png)

Temuan yang paling berguna bagi industri adalah apa yang sebenarnya dibaca model. Puncak *fingerprint* tidak berulang pada jarak BPFO atau BPFI, tetapi mengikuti bentuk impuls kerusakan. Artinya WDCNN mengenali kerusakan dari bentuk benturan, bukan dari jarak antarbenturan seperti yang dilakukan analis. Temuan kedua, menghapus BatchNorm menaikkan *discriminability* dari 0,315 menjadi 0,735 dengan penurunan akurasi 3,60 poin persentase. Desain model ternyata memengaruhi seberapa mudah model dijelaskan, dan pilihan ini dapat dibuat sadar oleh perancang sistem.

Di pabrik, FSM berfungsi sebagai pemeriksa. Bila WDCNN menyatakan ada kerusakan *outer race*, FSM memeriksa apakah pola sinyal yang menjadi dasar keputusan sesuai dengan morfologi impuls kerusakan. Bila tidak sesuai, keputusan tidak langsung dipakai; analis memverifikasinya dengan *envelope spectrum*.

## 2.6 Uji di Mesin *Grinding* PT SKF Indonesia

Di Cikarang, PT SKF Indonesia menggerinda *outer ring* pada mesin *grinding* OR-1 dan OR-2, yang *spindle*-nya berputar di atas *bearing* dan dipantau sensor vibrasi melalui unit akuisisi SKF IMx-8. Model SVM-RBF yang dilatih pada CWRU diterapkan langsung pada rekaman *spindle* kedua mesin itu tanpa pelatihan ulang dan tanpa penyetelan ulang. Label yang dihasilkan konsisten dengan pengamatan tim *maintenance* PT SKF Indonesia, baik pada rekaman yang dikategorikan normal maupun pada rekaman dengan tanda keausan dini.

Hasil ini bersifat kualitatif, dan naskah menyebut tiga keterbatasannya. Beban dan geometri mesin OR-1 dan OR-2 berbeda dengan *test rig* CWRU. Label SKF ditetapkan dari pengamatan operasional, bukan dari *seeded fault*. Volume rekamannya juga terlalu kecil untuk inferensi statistik. Meski begitu, hasil ini mendukung penempatan model berbasis *kernel* di *edge*: model termurah ternyata paling mudah dipindahkan ke lingkungan produksi.

::: {.jawab}
**Versi singkat.** SVM dan LR berasal dari statistik, *tree* dari aturan keputusan pada data tabular, dan CNN dari pengenalan citra. Ketiganya sudah pernah dicoba pada *bearing* sebelum disertasi ini. Disertasi ini menempatkan masing-masing sesuai biayanya: SVM di *edge* sebagai pemilah, WDCNN di *gateway* sebagai penentu jenis kerusakan. Bagian yang baru adalah FSM, yang menunjukkan bahwa WDCNN membaca bentuk impuls, bukan periodisitas BPFx.
:::

# Bab 3. Prognosis: Kapan Harus Bertindak?

Mengetahui jenis kerusakan belum cukup untuk menjadwalkan perawatan. Pada sebuah *ball mill* pabrik semen, retakan pada *bull gear* baru diketahui setelah roda gigi itu gagal, dan *spare part*-nya baru tiba 26 minggu kemudian, sehingga kerugian produksi ditaksir mencapai 26 juta dolar AS (SKF Group, 2017). Bila pabrik tahu sebuah *bearing* masih punya sisa umur tiga minggu, *spare part* dapat dipesan dan penggantian dapat dimasukkan ke *planned shutdown*. Sisa umur inilah yang disebut *remaining useful life* (RUL).

## 3.1 Akar Prognosis: Pesawat, Ekonomi, dan Kedokteran

Prognosis bukan bidang yang lahir dari pabrik *bearing*. Komunitasnya banyak dibentuk oleh dunia penerbangan†. Salah satu dataset paling terkenal adalah simulasi degradasi mesin pesawat sampai rusak (Saxena dkk., 2008). Studi yang sama mencatat keterbatasan model fisika: model yang dikalibrasi untuk satu jenis komponen tidak dapat langsung dipakai pada komponen dengan geometri berbeda.

Pendekatan statistik datang dari bidang lain lagi. ARIMA (Box dan Jenkins, 1976) dikembangkan untuk peramalan deret waktu, dan dipakai luas untuk data ekonomi dan industri†. Model *proportional hazards* (Cox, 1972) lahir dari analisis tabel kehidupan, terutama di riset medis†. Keduanya meletakkan dasar statistik prognosis, tetapi mengasumsikan pola yang stabil dan proporsional. Asumsi ini sering tidak terpenuhi oleh sinyal degradasi *bearing* yang tidak linear.

Untuk *bearing*, jembatan datanya adalah kompetisi IEEE PHM 2012 (Nectoux dkk., 2012) dan dataset XJTU-SY (Wang dkk., 2020). Disertasi ini meringkas setiap rekaman menjadi *health indicator* 36 dimensi, lalu melatih model untuk memperkirakan fraksi RUL yang turun dari 1 (*bearing* baru) sampai 0 (*end-of-life*).

Gambar 7 memperlihatkan bentuk data yang dibaca model prognosis. Pada awal umur, ke-36 *feature* HI hampir datar. Menjelang kerusakan, *feature* satu per satu mulai naik pada waktu yang berbeda. Garis merah adalah target yang harus ditebak model, yaitu fraksi RUL yang turun dari 1 ke 0.

![Gambar 7 Ke-36 *feature* HI sepanjang umur *bearing* dan target fraksi RUL (ilustrasi konseptual dengan data sintetis)](figures/hi_surface.png)

## 3.2 Dari LSTM ke Transformer

LSTM (Hochreiter dan Schmidhuber, 1997) dikembangkan untuk persoalan *sequence* umum, dengan uji awal pada tugas *sequence* sintetis. Keunggulannya adalah *gate* yang mengatur informasi mana yang disimpan dan mana yang dilupakan. LSTM kemudian menjadi arsitektur rekuren yang dominan dalam prognosis *bearing*, termasuk dalam kombinasi dengan CNN dan *attention* (Luo dan Zhang, 2022).

Transformer (Vaswani dkk., 2017) lahir untuk penerjemahan mesin. Transformer dapat melihat seluruh konteks sekaligus, tetapi biayanya naik kuadratik terhadap *sequence length* (Tay dkk., 2021). Bagi pabrik yang memantau *bearing* selama berbulan-bulan, biaya ini menjadi hambatan. Varian berbasis Transformer ikut diuji dalam *pre-screening*, tetapi tidak dipilih sebagai *backbone* akhir.

## 3.3 Mamba: Dari Model Bahasa ke Sinyal Degradasi

Mamba (Gu dan Dao, 2023) dikembangkan untuk memodelkan *sequence* panjang pada bahasa, DNA, dan audio. Mamba menawarkan kinerja yang menyamai Transformer dengan biaya yang hanya naik linear terhadap *sequence length*. Mamba juga memilih informasi berdasarkan isi *input*, sehingga dapat mengabaikan bagian sinyal yang tidak relevan.

Gambar 8 memperlihatkan perbedaan biaya itu. Bila *sequence length* naik 16 kali, dari 64 menjadi 1.024 *time step*, biaya Transformer naik sekitar 256 kali, sedangkan biaya Mamba hanya naik 16 kali.

![Gambar 8 Kenaikan biaya komputasi Transformer dan Mamba terhadap *sequence length* (ilustrasi orde biaya, bukan hasil pengukuran)](figures/cost_transformer_mamba.png)

Belakangan ini, Mamba mulai dibawa ke prediksi RUL *bearing*. Zhang dkk. (2025) memakai modul Mamba untuk mengekstraksi pola dari sinyal *bearing*, dan Liu dkk. (2025) menambahkan *multi-head attention* pada Mamba. Studi-studi itu masih berfokus pada akurasi dan belum memeriksa apa yang disimpan model di dalamnya.

Bagi pabrik, efisiensi Mamba berarti riwayat panjang dapat diproses tanpa server yang mahal. Hal ini penting bila banyak *bearing* dipantau sekaligus.

## 3.4 xLSTM: LSTM yang Dihidupkan Kembali

xLSTM (Beck dkk., 2024) adalah upaya tim pencipta LSTM untuk menghidupkan kembali LSTM pada skala model bahasa modern. Dua perubahan utamanya adalah *exponential gating* yang tidak mudah jenuh dan *matrix memory* pada sel mLSTM yang kapasitasnya jauh lebih besar daripada memori LSTM klasik. Penerapan xLSTM pada prognosis *bearing* masih sangat terbatas ketika disertasi ini disusun.

Mamba dan xLSTM melengkapi satu sama lain. Mamba efisien, tetapi meringkas konteks ke dalam *state* yang padat. mLSTM menyimpan asosiasi dengan lebih presisi, tetapi lebih mahal. Gabungan keduanya menjadi *backbone* pertama.

## 3.5 Tiga *Backbone*, Tiga Sudut Pandang

Sebelum memilih, dua belas arsitektur diuji dalam *pre-screening*. Hasilnya tidak menunjukkan satu pemenang. N-BEATS-RUL terbaik di PHM2012, sedangkan Mamba-xLSTM-Net terbaik di XJTU-SY tetapi hanya peringkat kesepuluh di PHM2012. Karena itu, ketiga *backbone* dipilih berdasarkan cara berpikir arsitekturnya dan ukurannya, bukan berdasarkan peringkat RMSE.

**Mamba-xLSTM-Net** menggabungkan cabang Mamba dan cabang mLSTM. Sebuah *fusion gate* menimbang, pada setiap *time step*, berapa besar kepercayaan yang diberikan kepada masing-masing cabang. Cara ini mirip dua analis dengan keahlian berbeda yang pendapatnya ditimbang oleh seorang supervisor. Pada XJTU-SY, model ini mencapai RMSE 0,213 ± 0,056, dan model inilah yang diuji di PT SKF Indonesia.

Gambar 9 memperlihatkan cara *fusion gate* bekerja. Cabang Mamba menghasilkan kurva yang halus, cabang mLSTM menangkap detail yang lebih rapat. Pita berwarna menunjukkan nilai *gate* pada setiap *time step*: makin jingga, makin besar *weight* untuk cabang Mamba. Hasil fusi adalah campuran keduanya dengan *weight* yang berubah dari satu *time step* ke *time step* berikutnya.

![Gambar 9 *Gated fusion* pada Mamba-xLSTM-Net: dua cabang dicampur dengan *weight* yang berubah setiap *time step* (ilustrasi konseptual dengan data sintetis)](figures/gated_fusion.png)

**N-BEATS-xLSTM-RUL** meminjam N-BEATS (Oreshkin dkk., 2020), arsitektur peramalan deret waktu yang memecah ramalan menjadi komponen yang dapat dibaca, seperti tren dan musiman. Pada disertasi ini, komponen itu diganti dengan tiga komponen yang dikenal insinyur perawatan: tren keausan perlahan, keausan pada frekuensi karakteristik *bearing*, dan kejutan sesaat. Penjelasannya sudah tertanam dalam struktur model, bukan ditambahkan setelah model jadi.

Gambar 10 memperlihatkan hasilnya. Prediksi RUL adalah jumlah tiga komponen: tren yang turun perlahan, osilasi kecil yang mengikuti frekuensi karakteristik *bearing*, dan kejutan singkat. Insinyur dapat membaca setiap komponen secara terpisah, misalnya untuk melihat apakah penurunan RUL disebabkan oleh keausan bertahap atau oleh kejutan.

![Gambar 10 Prediksi N-BEATS-xLSTM-RUL sebagai jumlah komponen tren, keausan, dan kejutan (ilustrasi konseptual dengan data sintetis)](figures/nbeats_decomposition.png)

**SparseGate-TCN-RUL** meminjam *temporal convolutional network* (TCN) dari kajian *sequence modeling* umum (Bai dkk., 2018). Di depannya dipasang *sparse gate* yang memilih sedikit *feature* HI yang relevan, dan di belakangnya *quantile head* yang memberi *prediction interval*, bukan hanya satu angka. Model ini paling ringan, sekitar 249 ribu parameter, dan mencapai RMSE 0,226 ± 0,030 pada PHM2012. *Prediction interval* berguna bagi pabrik karena keputusan perawatan adalah keputusan tentang risiko.

Gambar 11 memperlihatkan kedua bagian itu. Pada dasar gambar, *sparse gate* hanya membuka beberapa baris *feature* HI. Di atasnya, empat *layer* TCN membaca waktu dengan jarak lompatan 1, 2, 4, dan 8 *time step*, sehingga satu *output* terakhir dapat melihat 16 *time step* ke belakang tanpa pernah melihat masa depan.

![Gambar 11 *Sparse gate* memilih sedikit *feature* HI, lalu TCN dengan *dilation* bertingkat membaca riwayatnya (gambaran skematis)](figures/tcn_dilation.png)

Gambar 12 memperlihatkan *output* dari *quantile head*. Pada awal umur, sebaran perkiraannya lebar karena masa depan masih tidak pasti. Menjelang kerusakan, sebaran menyempit. Pabrik dapat memakai batas bawah P5 untuk keputusan yang berhati-hati, misalnya memesan *spare part* lebih awal.

![Gambar 12 *Prediction interval* P5 sampai P95 dan median P50 dari *quantile head* yang menyempit menjelang kerusakan (ilustrasi konseptual dengan data sintetis)](figures/quantile_band.png)

Ketiganya tidak digabung menjadi satu *ensemble*. Ketiganya dipakai sebagai tiga saksi dengan cara berpikir berbeda. Bila temuan tentang frekuensi *bearing* muncul di ketiga arsitektur, temuan itu tidak bergantung pada satu desain.

Nilai R² ketiga *backbone* masih rendah, sekitar 0,08–0,36. Hal ini perlu diakui terus terang di sidang. Hasil *pre-screening* menunjukkan bahwa R² rendah juga dialami semua arsitektur di XJTU-SY, sehingga sumbernya lebih banyak pada sifat dataset dan skema label daripada pada satu arsitektur.

## 3.6 *Sparse Autoencoder*: Alat dari Riset Model Bahasa

### Dari mana asalnya

Model *deep learning* menyimpan banyak konsep dalam ruang yang sempit, sehingga satu neuron cenderung merespons banyak hal sekaligus (Elhage dkk., 2022). *Sparse Autoencoder* (SAE) dipakai untuk mengurai campuran ini. SAE memaksa hanya sedikit *feature* yang aktif pada satu waktu, sehingga setiap *feature* cenderung mewakili satu konsep (Makhzani dan Frey, 2014).

Teknik ini menjadi terkenal di riset interpretabilitas model bahasa. Bricken dkk. (2023) dan Cunningham dkk. (2023) menemukan *feature* yang dapat ditafsirkan di dalam model bahasa, dan Templeton dkk. (2024) mengekstrak jutaan *feature* dari model bahasa produksi skala besar. Oublal dkk. (2026) kemudian membawa SAE ke model deret waktu, tetapi tanpa konsep fisik yang ditetapkan lebih dulu.

### Bagaimana sampai ke *bearing*

Disertasi ini membawa SAE ke prognosis *bearing* untuk pertama kalinya. Keuntungannya dibandingkan riset model bahasa adalah adanya kunci jawaban dari fisika. Pada model bahasa, peneliti harus menebak konsep apa yang dicari. Pada *bearing*, konsep yang dicari sudah terdefinisi secara matematis, yaitu amplitudo BPFO, BPFI, BSF, dan FTF pada *envelope spectrum*.

SAE dipasang setelah model RUL selesai dilatih, sehingga model aslinya tidak berubah. *Hidden state* 128 dimensi diurai menjadi 1.024 *feature*, dan hanya 51 yang aktif pada satu waktu. Setiap *feature* lalu dikorelasikan dengan amplitudo BPFx.

Gambar 13 membandingkan keduanya. Di kiri, setiap dimensi *hidden state* aktif untuk setiap *sample*, sehingga sulit ditafsirkan. Di kanan, hanya sekitar 5% *feature* SAE yang aktif untuk setiap *sample*. *Feature* yang aktif berulang kali pada kondisi serupa, seperti batang jingga, adalah kandidat yang diuji terhadap BPFx.

![Gambar 13 *Hidden state* yang padat diurai SAE menjadi *feature* yang jarang aktif (ilustrasi konseptual dengan data sintetis)](figures/sae_sparse.png)

### Apa yang ditemukan

Porsinya kecil tetapi bukan kebetulan. Pada PHM2012, sekitar 2,3% *feature* berkorelasi dengan BPFI dan 2,0% dengan BPFO. Pada XJTU-SY, porsinya 1,5% untuk BPFI, 0,7% untuk BPFO, 1,6% untuk BSF, dan 0,2% untuk FTF. Semuanya signifikan dengan *p* < 0,001, sedangkan dua kontrol negatif memberi hasil nol atau mendekati nol. Kontrol pertama memakai model dengan *weights* acak Xavier yang tidak pernah dilatih, dan kontrol kedua mengganti *hidden state* dengan Gaussian *noise*.

Gambar 14 merangkum angka-angka tersebut. Batang biru dan hijau adalah model terlatih pada PHM2012 dan XJTU-SY, sedangkan dua baris kontrol tetap datar.

![Gambar 14 *Hit-rate* SAE-BPFx pada model terlatih dan dua kontrol negatif (sumber: hasil SAE-BPFx pada Bab V; kontrol digambar sebagai nol)](figures/sae_bpfx_hitrate.png){style="max-height:72mm"}

Klaim yang aman adalah bahwa *latent space* model *memuat* informasi frekuensi kerusakan *bearing*, bukan bahwa model *memahami* fisika. Sebagian besar kapasitas model menyimpan hal lain, misalnya tren umum degradasi.

### Apa gunanya di pabrik

Bagi pabrik, SAE-BPFx adalah alat audit. Sebelum model prognosis dipercaya untuk menjadwalkan penggantian, insinyur dapat memeriksa apakah di dalam model ada bagian yang mengikuti frekuensi kerusakan *bearing*. Bila model dilatih ulang atau dipindahkan ke mesin lain, audit yang sama dapat diulang untuk melihat apakah sifat itu bertahan.

## 3.7 Uji di Mesin OR-1

Mamba-xLSTM-Net yang dilatih pada PHM2012 diuji pada data PT SKF Indonesia periode 1 April sampai 31 Agustus 2023, tanpa pelatihan ulang. Ada dua *channel*, yaitu Channel 1-01 di *non-drive end* dan Channel 3-02 di *drive end*. Data ekspor SKF Observer hanya berisi nilai tren, sehingga setiap titik tren direkonstruksi menjadi *pseudo-waveform* sebelum diolah dengan *pipeline* yang sama.

Pada Channel 1-01, trajektori mencakup 158 akuisisi dan fraksi RUL terakhir adalah 10,3%. Perkiraan *end-of-life* jatuh pada 31 Agustus 2023 pukul 07.34, sekitar satu hari dari kerusakan lapangan di akhir Agustus 2023. Kedua *channel* berakhir pada status kritis dengan selisih sekitar satu hari dari kerusakan.

Bacaan yang jujur juga perlu disampaikan. Kedua *channel* sudah berada di zona peringatan atau kritis sejak prediksi pertama, dan pada *drive end* status kritis muncul sekitar 40 hari sebelum kerusakan. Peringatan sedini itu belum dapat dibedakan dari alarm yang terlalu cepat. Ambang 40% dan 20% yang diturunkan dari dataset publik perlu dikalibrasi dengan data kerusakan dari mesin sasaran sebelum dipakai untuk menjadwalkan tindakan.

Satu angka di naskah perlu disiapkan jawabannya. Subbab V.5.3 menyebut Channel 1-01 mencakup 158 akuisisi, tetapi paragraf berikutnya menyebut penurunan terbesar pada akuisisi ke-225 untuk *channel* yang sama. Sebelum sidang, angka ini perlu dicocokkan dengan log *inference engine*.

::: {.jawab}
**Versi singkat.** Prognosis berakar di penerbangan dan statistik, lalu masuk ke *bearing* melalui kompetisi PHM 2012. Tiga *backbone* meminjam Mamba dan xLSTM dari model bahasa, N-BEATS dari peramalan, dan TCN dari *sequence modeling* umum. SAE dipinjam dari riset interpretabilitas model bahasa dan dipakai pertama kali pada prognosis *bearing*, dengan BPFx sebagai kunci jawaban. Uji OR-1 menunjukkan perilaku yang masuk akal, tetapi masih kualitatif dan ambangnya perlu dikalibrasi.
:::

# Bab 4. Dari Dua Jawaban Menjadi Satu Keputusan

Diagnosis dan prognosis baru berguna bila dirangkai menjadi tindakan. Disertasi ini menempatkan setiap model di tingkat yang sesuai dengan biayanya, sehingga terbentuk kerangka tiga tier.

| Tier | Lokasi | Model | Pertanyaan yang dijawab |
|---|---|---|---|
| 1 | *Edge*, unit SKF IMx-8 | SVM atau LR dengan SHAP | Ada anomali atau tidak |
| 2 | *Gateway* pabrik | WDCNN dengan FSM | Apa yang rusak dan seberapa parah |
| 3 | *Cloud* | *Backbone* RUL dengan SAE-BPFx | Berapa sisa umurnya |

Pembagian ini mengikuti hasil *benchmark* dan arsitektur *edge* dan *cloud* yang dikaji Hafeez dkk. (2021). Model ringan ditempatkan dekat sensor yang sumber dayanya terbatas, sedangkan model berat ditempatkan di tempat yang komputasinya cukup. Setiap tier membawa cara menjelaskan dirinya sendiri, sehingga keputusan dapat ditelusuri sampai ke sinyal asalnya.

Gambar 15 menggambarkan susunan ketiga tier dan aliran keputusannya sampai ke *work order* di CMMS.

![Gambar 15 Kerangka tiga tier: sensor, *edge*, *gateway*, *cloud*, dan CMMS (gambaran skematis)](figures/three_tier.png){style="max-height:50mm"}

Aturan keputusannya ditulis eksplisit. Bila fraksi RUL di atas 40% dan diagnosis Normal, pemantauan berjalan rutin. Bila fraksi RUL 20–40% dan jenis kerusakan teridentifikasi, analis memverifikasi FSM dan *envelope spectrum*, *spare part* disiapkan, dan interval pemantauan diperpendek. Bila fraksi RUL di bawah 20%, penggantian *bearing* dijadwalkan melalui *work order* CMMS pada *planned shutdown* terdekat.

Aturan kuncinya menyangkut waktu: bila estimasi RUL lebih pendek daripada *lead time* *spare part* ditambah waktu menyiapkan *shutdown*, penggantian harus dijadwalkan sekarang. Bila diagnosis dan prognosis tidak sepakat, keputusan tidak diambil dari satu model saja, tetapi diteruskan kepada analis vibrasi.

Manfaat ekonominya belum diukur langsung di PT SKF Indonesia. Sebagai gambaran, panduan U.S. Department of Energy melaporkan bahwa program perawatan prediktif yang berjalan baik menurunkan *downtime* 35–45% (Sullivan dkk., 2010). Kajian Deloitte memberi kisaran yang lebih hati-hati, yaitu kenaikan ketersediaan peralatan 10–20% (Coleman dkk., 2017). Kedua angka ini berasal dari industri lain, sehingga di sidang perlu disebut sebagai estimasi indikatif.

::: {.jawab}
**Versi singkat.** Model ringan di *edge* memilah anomali, WDCNN di *gateway* menentukan jenis kerusakan, dan model RUL di *cloud* memperkirakan sisa umur. Keputusan diambil dengan membandingkan RUL dengan *lead time* *spare part* dan waktu menyiapkan *shutdown*. Bila dua jalur tidak sepakat, keputusan diserahkan kepada analis.
:::

# Epilog. Apa yang Dipinjam, Apa yang Baru

Penguji hampir pasti bertanya apa kontribusi disertasi bila sebagian besar algoritmanya dipinjam. Jawabannya ada pada pemisahan tiga lapis berikut.

| Lapis | Isi | Contoh |
|---|---|---|
| Dipinjam apa adanya | Algoritma yang dipakai sebagai *benchmark* | SVM, LR, DT, RF, XGBoost, SHAP |
| Dipinjam lalu disesuaikan | Arsitektur dari bidang lain yang diubah untuk *bearing* | WDCNN, Mamba-xLSTM-Net, N-BEATS dengan basis BPFx, SparseGate-TCN-RUL |
| Baru | Cara memeriksa apakah model belajar hal yang benar | FSM dengan tiga metrik, SAE-BPFx dengan kontrol negatif, kerangka tiga tier |

Pola ini lazim dalam rekayasa. Disertasi tidak harus menciptakan algoritma dari nol untuk memberi kontribusi. Yang dibutuhkan industri adalah bukti bahwa algoritma pinjaman bekerja pada *bearing*, ditempatkan dengan benar dalam sistem, dan dapat diperiksa alasannya. Ketiga hal itu yang dikerjakan disertasi ini.

## Limitasi

Beberapa keterbatasan sebaiknya disampaikan sebelum ditanya. Data diagnosis dan prognosis berasal dari laboratorium, dan kerusakannya dibuat atau dipercepat. Uji di PT SKF Indonesia hanya mencakup satu mesin untuk prognosis, dua *channel*, satu periode kerusakan, dan *pseudo-waveform* yang direkonstruksi dari nilai tren. Nilai R² prognosis masih rendah, terutama pada fase sehat. Ambang peringatan perlu dikalibrasi dengan data kerusakan dari mesin sasaran.

Arah lanjutannya juga jelas. Pemindahan model dari dataset publik ke mesin produksi membutuhkan *transfer learning* dengan sedikit data berlabel, seperti yang dikerjakan Huo dkk. (2024) pada diagnosis *bearing*. Pengumpulan data kerusakan dari mesin PT SKF Indonesia sendiri adalah langkah berikutnya untuk mengubah demonstrasi kualitatif menjadi validasi kuantitatif.

## Pertanyaan Penguji

**Mengapa memakai algoritma dari bidang lain, bukan merancang khusus untuk *bearing*?**
Algoritma dari bidang lain sudah teruji pada data yang jauh lebih besar dan beragam. Sinyal vibrasi berstruktur mirip dengan data di bidang asalnya, sehingga peminjaman beralasan. Penyesuaian untuk *bearing* tetap dilakukan, dan pemeriksaannya memakai acuan fisika *bearing*.

**Apa bukti bahwa algoritma pinjaman belajar tentang *bearing*, bukan pola kebetulan dataset?**
Dua lapis *explainable artificial intelligence* (XAI) dipakai untuk itu. FSM menunjukkan bahwa WDCNN membaca bentuk impuls kerusakan. SAE-BPFx menunjukkan bahwa *latent space* model RUL memuat informasi BPFx secara signifikan, sementara dua kontrol negatif memberi hasil mendekati nol.

**Mengapa tidak memakai satu model terbaik saja?**
Tidak ada satu model yang unggul di semua kondisi, dan setiap model punya biaya yang berbeda. Model ringan cocok di *edge*, model berat cocok di *gateway* atau *cloud*. Pada prognosis, *pre-screening* dua belas arsitektur juga tidak menghasilkan satu pemenang.

**Mengapa hasil dari CWRU dan PHM2012 dapat dipercaya untuk pabrik?**
Belum sepenuhnya, dan hal itu dinyatakan terbuka. Uji di PT SKF Indonesia tanpa pelatihan ulang memberi hasil yang konsisten dengan pengamatan tim *maintenance*, tetapi bersifat kualitatif. Validasi kuantitatif lintas mesin menjadi penelitian lanjutan.

**Mengapa SAE, yang berasal dari riset model bahasa, cocok untuk *bearing*?**
Masalah yang diatasi SAE sama di kedua bidang, yaitu banyak konsep yang tercampur di dalam sedikit neuron. Bedanya, *bearing* punya kunci jawaban fisika yang tidak dimiliki model bahasa. Hal ini membuat hasil SAE pada *bearing* dapat diuji secara statistik terhadap konsep yang sudah ditentukan sebelumnya.

# Lampiran. Kamus Bergambar

Istilah di lampiran ini muncul di slide sidang dan disusun mengikuti urutan slide. Setiap entri menjelaskan arti istilah, cara kerjanya, dan angka yang dipakai di disertasi. Gambar bertanda simulasi dibuat dari data sintetis untuk memperlihatkan cara kerja, bukan untuk melaporkan hasil penelitian.

## Perawatan dan Mesin

**Kurva P-F** menggambarkan kondisi komponen terhadap waktu operasi. Titik P (*potential failure*) adalah saat kerusakan mulai dapat dideteksi, misalnya dari perubahan pola vibrasi. Titik F (*functional failure*) adalah saat komponen tidak lagi menjalankan fungsinya. Rentang di antara keduanya disebut selang P-F, yaitu waktu yang tersedia untuk memesan *spare part* dan menjadwalkan penggantian (SKF Group, 2017).

![Gambar 16 Kurva P-F: makin dini titik P terdeteksi, makin panjang waktu untuk merencanakan perawatan (digambar ulang berdasarkan SKF Group, 2017)](figures/k_pf_curve.png){style="max-height:52mm"}

**MTTR** (*mean time to repair*) adalah rata-rata waktu perbaikan setelah mesin rusak, sedangkan **MTBF** (*mean time between failures*) adalah rata-rata waktu operasi di antara dua kerusakan. Keduanya muncul di slide latar belakang karena sama-sama memburuk bila intervensi dilakukan setelah titik F. Perbaikan yang tidak direncanakan berlangsung lebih lama, sehingga MTTR memanjang, dan mesin lebih sering berhenti, sehingga MTBF memendek.

***Bearing*** yang dipelajari disertasi ini adalah *rolling element bearing*. Komponennya terdiri atas *outer ring*, *inner ring*, *rolling element* berupa *ball*, dan *cage* yang menjaga jarak antar-*ball*. Setiap komponen dapat rusak, dan setiap kerusakan menghasilkan pola getaran yang berbeda. PT SKF Indonesia memproduksi *bearing* jenis ini, dan mesin OR-1 serta OR-2 mengerjakan tahap *grinding* pada *outer ring*.

![Gambar 17 Komponen *rolling element bearing* (kiri) dan tahapan *grinding* serta *honing* pada *outer ring* dan *inner ring* (kanan) (sumber: SKF Group, 2017)](figures/k_ctx_bearing.png){style="max-height:48mm"}

**CMMS** (*computerized maintenance management system*) adalah perangkat lunak yang menyimpan jadwal perawatan, riwayat mesin, dan *work order*. **ERP** (*enterprise resource planning*) mengelola sumber daya perusahaan, termasuk stok dan pengadaan *spare part*. Pada kerangka tiga tier di Bab 4, estimasi RUL diteruskan ke CMMS untuk menerbitkan *work order*. Integrasi otomatis dengan ERP dan CMMS melalui API masih menjadi rekomendasi penelitian lanjutan.

## Data dan Sinyal

**Akselerometer** adalah sensor yang mengubah percepatan getaran menjadi tegangan listrik, dengan satuan g (percepatan gravitasi). Sensor ini dibaca ribuan kali per detik, dan jumlah bacaan per detik disebut *sampling rate*. CWRU direkam pada 48 kHz, yaitu 48.000 titik per detik, sedangkan PHM2012 dan XJTU-SY direkam pada 25,6 kHz. Potongan 2.048 titik yang dibaca WDCNN pada 48 kHz setara dengan 42,67 milidetik getaran.

***Test rig*** adalah mesin uji laboratorium tempat *bearing* diputar dalam kondisi terkendali. CWRU memakai motor induksi 2 HP dengan cacat buatan berdiameter 0,007 sampai 0,021 inci, dibuat dengan EDM (*electrical discharge machining*), yaitu pengikisan logam dengan percikan listrik. Disertasi hanya memakai rekaman CWRU pada beban 1 HP dan 1.772 rpm. PRONOSTIA, sumber dataset PHM2012, memutar 17 *bearing* sambil memberi beban radial 4,0 sampai 5,0 kN melalui aktuator hidrolik (Nectoux dkk., 2012). XJTU-SY memutar 15 *bearing* pada tiga kondisi operasi dengan beban 10 sampai 12 kN (Wang dkk., 2020).

![Gambar 18 *Test rig* PRONOSTIA untuk dataset PHM2012 (kiri; Nectoux dkk., 2012) dan *test rig* XJTU-SY (kanan; Wang dkk., 2020)](figures/k_ctx_rigs.png){style="max-height:44mm"}

Pada data ***run-to-failure***, *bearing* dibiarkan berputar sampai rusak sehingga seluruh perjalanan degradasinya terekam. Titik akhirnya disebut *end-of-life* (EOL). Pada PHM2012, EOL ditetapkan saat RMS getaran mencapai 20 g. Rekaman PHM2012 berdurasi 0,1 detik dan diambil setiap 10 detik, sedangkan XJTU-SY merekam 1,28 detik setiap satu menit.

**RMS** (*root mean square*) mengukur energi rata-rata getaran; makin keras getaran, makin besar RMS. **Kurtosis** mengukur seberapa runcing sinyal, yaitu seberapa sering muncul lonjakan yang jauh lebih tinggi daripada rata-ratanya. Sinyal acak tanpa impuls memiliki kurtosis sekitar 3, sedangkan benturan berulang dari cacat menaikkannya. Pada rekaman CWRU, kelas Normal berkurtosis 2,65 dan kelas *outer race* 9,94.

Setiap kali *ball* melewati cacat, terjadi benturan kecil yang membuat struktur berdering pada frekuensi resonansinya, biasanya beberapa kilohertz. Informasi kerusakan tidak terletak pada dering itu, tetapi pada seberapa sering benturan terjadi. Transformasi Hilbert mengambil ***envelope*** dari dering tersebut, lalu spektrum frekuensi dari *envelope* itu, yaitu ***envelope spectrum***, memperlihatkan puncak pada laju benturan dan kelipatannya (Randall, 2011).

![Gambar 19 Sinyal Normal dan *outer race* beserta *envelope spectrum*-nya; puncak muncul pada BPFO dan kelipatannya (simulasi)](figures/k_signal_envelope.png){style="max-height:88mm"}

Laju benturan itu dapat dihitung dari geometri *bearing* dan kecepatan putar, tanpa model apa pun (McFadden dan Smith, 1984). **BPFO** (*ball pass frequency, outer race*) adalah laju *ball* melewati satu titik pada *outer ring*, dan **BPFI** (*ball pass frequency, inner race*) adalah padanannya pada *inner ring*. **BSF** (*ball spin frequency*) adalah laju putar *ball* pada porosnya sendiri, sedangkan **FTF** (*fundamental train frequency*) adalah laju putar *cage*. Untuk *bearing* CWRU pada 1.772 rpm, nilainya BPFO 105,9 Hz, BPFI 159,9 Hz, dan BSF 69,6 Hz.

**Z-score** menyeragamkan skala sinyal sebelum masuk ke model. Setiap titik dikurangi rata-rata potongannya, lalu dibagi simpangan bakunya, sehingga setiap potongan memiliki rata-rata 0 dan simpangan baku 1. Dengan demikian, WDCNN membandingkan bentuk sinyal, bukan besar kecilnya penguatan sensor.

**HI** (*health indicator*) adalah ringkasan kondisi *bearing* dalam bentuk angka. Setiap rekaman diringkas menjadi sembilan *feature* domain waktu, misalnya RMS dan kurtosis, serta sembilan *feature* domain frekuensi. Karena ada dua *channel* akselerometer, satu rekaman menjadi vektor 36 angka yang disebut HI 36-D. Ketiga *backbone* RUL membaca deretan vektor ini, bukan *raw signal*.

Model RUL tidak membaca satu rekaman saja, tetapi deretan rekaman terakhir di dalam ***sliding window***, yaitu 64 rekaman pada PHM2012 dan 32 rekaman pada XJTU-SY. *Window* digeser satu rekaman demi satu rekaman sepanjang umur *bearing*. Target setiap *window* adalah fraksi RUL pada rekaman terakhirnya, yang turun lurus dari 1,0 pada awal pengukuran sampai 0,0 pada EOL.

![Gambar 20 *Sliding window* bergerak sepanjang umur *bearing*; setiap *window* dipasangkan dengan fraksi RUL pada ujungnya (simulasi)](figures/k_sliding_window.png){style="max-height:56mm"}

Data selalu dibagi menjadi tiga kelompok. Data latih dipakai untuk mengubah *weight* model, data validasi untuk memilih model terbaik selama pelatihan, dan data uji hanya dipakai sekali di akhir untuk melaporkan hasil. Cara membaginya menentukan apakah angka akhir dapat dipercaya, karena model tidak boleh pernah melihat data uji selama belajar.

WDCNN memakai **pembagian temporal**: setiap rekaman CWRU dipotong menurut waktu, 54% awal untuk latih, 13% berikutnya untuk validasi, dan 33% akhir untuk uji, yaitu 1.240, 310, dan 750 potongan. Model berbasis *feature* memakai **pembagian acak berstrata**, yaitu potongan diacak tetapi proporsi setiap kelas dijaga sama. Pembagian acak cenderung lebih mudah karena potongan latih dan uji dapat berasal dari bagian rekaman yang berdekatan; karena itu, slide hasil menyebut bahwa kedua protokol tidak setara.

Pada prognosis, pembagiannya ***bearing-wise***. Satu *bearing* utuh masuk ke satu kelompok saja: tujuh latih, dua validasi, dan delapan uji pada PHM2012, serta sembilan, tiga, dan tiga pada XJTU-SY. Dengan cara ini, model selalu diuji pada *bearing* yang belum pernah dilihatnya.

![Gambar 21 Tiga cara membagi data latih, validasi, dan uji (skematis)](figures/k_data_split.png){style="max-height:58mm"}

Ekspor SKF Observer dari PT SKF Indonesia hanya memuat nilai tren A (*acceleration*), V (*velocity*), dan ENV (*envelope*), bukan bentuk gelombang lengkap. Bentuk gelombang lalu direkonstruksi dari nilai tren itu menjadi ***pseudo-waveform*** agar dapat diolah oleh *pipeline* HI yang sama. Data ini juga tidak memiliki ***ground truth*** independen, yaitu label kondisi yang ditetapkan terpisah dari model. Akibatnya, hasil uji di PT SKF Indonesia dinilai secara kualitatif.

## Bagian Jaringan

**Neuron** buatan menjumlahkan *input*-nya setelah masing-masing dikalikan ***weight***, menambahkan ***bias***, lalu meneruskan hasilnya ke *layer* berikutnya. *Weight* dan *bias* inilah yang disebut **parameter**, yaitu angka yang diubah selama pelatihan. WDCNN memiliki sekitar 60.710 parameter. *Backbone* RUL jauh lebih besar, dari 249 ribu parameter pada SparseGate-TCN-RUL sampai 898 ribu pada Mamba-xLSTM-Net.

**Conv1D** adalah *layer convolution* satu dimensi. ***Kernel*** berupa deretan pendek angka yang digeser sepanjang sinyal; pada setiap posisi, *kernel* dikalikan dengan potongan sinyal di bawahnya lalu hasilnya dijumlahkan. Nilai tinggi muncul ketika bentuk sinyal mirip dengan bentuk *kernel*, sehingga *kernel* bekerja seperti pendeteksi pola. Satu *layer* memiliki banyak *kernel* yang disebut ***filter***, misalnya 16 *filter* pada blok pertama WDCNN. ***Stride*** adalah jarak setiap pergeseran; *kernel* pertama WDCNN selebar 64 titik dengan *stride* 16.

***Receptive field*** adalah panjang potongan *input* yang memengaruhi satu nilai di dalam jaringan. Pada WDCNN, *receptive field*-nya sekitar 42,67 milidetik, cukup untuk memuat satu impuls cacat beserta *ringing*-nya. Karena itulah FSM menemukan bahwa WDCNN mengenali bentuk impuls, bukan jarak antarimpuls.

Setiap blok *convolution* WDCNN terdiri atas empat langkah, yaitu Conv1D, BatchNorm, ReLU, dan MaxPool, yang diperlihatkan berurutan pada Gambar 22. **BatchNorm** (*batch normalization*) menyeragamkan skala *output* setiap *filter* sehingga rata-ratanya mendekati 0 dan simpangan bakunya mendekati 1; pelatihan pun lebih stabil. **ReLU** meneruskan nilai positif dan mengubah nilai negatif menjadi nol. **MaxPool 2** mengambil nilai terbesar dari setiap dua titik bersebelahan, sehingga panjang sinyal menjadi separuh tetapi puncaknya tetap ada.

![Gambar 22 Satu blok *convolution* WDCNN langkah demi langkah pada potongan sinyal dengan tiga impuls (simulasi)](figures/k_conv_block.png){style="max-height:90mm"}

BatchNorm juga menjadi salah satu temuan disertasi (N2). Menghapus BatchNorm menaikkan *discriminability* FSM dari 0,315 menjadi 0,735, dengan harga akurasi turun 3,60 poin persentase pada subset ablasi 50 *epoch*. Artinya, BatchNorm membantu akurasi tetapi membuat peta atribusi antarkelas lebih mirip satu sama lain. Rekomendasi lanjutan menyebut *Normalizer-Free Networks*, yaitu jaringan yang dirancang tetap stabil tanpa BatchNorm.

Setelah blok *convolution*, *output* diratakan lalu masuk ke ***layer*** **FC** (*fully connected*), yaitu *layer* yang setiap neuronnya terhubung ke semua nilai sebelumnya; pada WDCNN jumlahnya 100 neuron. ***Dropout*** 0,5 mematikan separuh neuron FC secara acak pada setiap langkah pelatihan, sehingga model tidak bergantung pada segelintir neuron dan tidak menghafal data latih. Saat model dipakai, semua neuron aktif kembali. *Layer* terakhir, **Softmax**, mengubah sepuluh skor mentah menjadi peluang yang jumlahnya 100%, dan kelas dengan peluang terbesar menjadi keputusan model.

![Gambar 23 *Dropout* pada *layer* FC (kiri) dan Softmax yang mengubah skor sepuluh kelas menjadi peluang (kanan) (simulasi)](figures/k_dropout_softmax.png){style="max-height:56mm"}

***Hidden state*** adalah vektor yang merangkum apa yang sudah dibaca model sampai *time step* tertentu. Di awal, *linear projection* mengubah vektor HI 36 angka menjadi 128 angka, ukuran *hidden state* ketiga *backbone* (d = 128). Model lalu mengambil *hidden state* pada *time step* terakhir di dalam *window*, dan ***regression head***, yaitu *layer* kecil di ujung jaringan, mengubahnya menjadi satu angka fraksi RUL. *Hidden state* inilah yang kemudian diurai oleh SAE.

***Inductive bias*** (bias induktif) adalah asumsi bawaan sebuah arsitektur tentang bentuk data. Mamba-xLSTM-Net berasumsi konteks panjang penting, sehingga memakai *Selective* SSM dan *matrix memory*. N-BEATS-xLSTM-RUL berasumsi kurva degradasi tersusun dari tren, keausan, dan kejutan. SparseGate-TCN-RUL berasumsi pola lokal yang berurutan sudah cukup, sehingga memakai *dilated causal convolution*. Komponen-komponen ini dijelaskan di Bab 3.

## Proses Pelatihan

Pelatihan dimulai dengan menebak, lalu memperbaiki tebakan berulang kali. ***Loss*** adalah angka yang mengukur seberapa jauh tebakan model dari jawaban yang benar. WDCNN memakai *cross-entropy*, yang besar bila model memberi peluang kecil pada kelas yang benar. Model RUL memakai MSE (*mean squared error*), yaitu rata-rata kuadrat selisih antara RUL yang diperkirakan dan target.

Bayangkan *loss* sebagai permukaan lembah dan model sebagai orang yang menuruninya dalam kabut tebal. Orang itu tidak melihat dasar lembah; ia hanya merasakan kemiringan tanah di bawah kakinya. Kemiringan inilah ***gradient***, yang menunjukkan ke arah mana setiap *weight* harus digeser agar *loss* turun paling cepat. ***Gradient descent*** menggeser semua *weight* sedikit demi sedikit ke arah itu, berulang ribuan kali.

***Learning rate*** menentukan sebesar apa setiap langkah. Bila terlalu kecil, model butuh waktu lama untuk sampai ke dasar. Bila terlalu besar, langkahnya melompati dasar dan memantul dari lereng ke lereng, bahkan dapat makin menjauh. WDCNN memakai *learning rate* 0,001, sedangkan ketiga *backbone* RUL memakai 0,0008.

![Gambar 24 Pengaruh *learning rate* pada *gradient descent* di permukaan *loss* dengan dua *weight* (simulasi)](figures/k_lr_surface.png){style="max-height:52mm"}

**Adam** adalah *optimizer*, yaitu aturan menggeser *weight*, yang memperbaiki *gradient descent* biasa dengan dua cara. Cara pertama adalah *momentum*: Adam mengingat arah langkah-langkah sebelumnya, sehingga gerakannya tidak mudah berbelok karena satu langkah yang menyimpang. Cara kedua adalah besar langkah yang diatur untuk setiap *weight* secara terpisah. *Weight* yang *gradient*-nya selalu besar diberi langkah kecil, dan *weight* yang *gradient*-nya kecil diberi langkah yang relatif lebih besar.

Perbedaannya paling terlihat pada lembah yang curam di satu arah dan landai di arah lain. *Gradient descent* biasa ber-zig-zag di sisi curam dan merayap di sisi landai, sedangkan Adam bergerak lebih langsung ke dasar. WDCNN dilatih dengan Adam.

![Gambar 25 *Gradient descent* biasa dan Adam dari titik awal yang sama pada lembah yang curam di satu arah (simulasi)](figures/k_adam_vs_gd.png){style="max-height:56mm"}

**AdamW** adalah Adam dengan ***weight decay*** yang dipisahkan dari langkah *gradient* (Loshchilov dan Hutter, 2019). *Weight decay* menyusutkan setiap *weight* sedikit ke arah nol pada setiap langkah, sehingga model condong ke solusi dengan *weight* kecil yang biasanya bekerja lebih baik pada data baru. Ketiga *backbone* RUL memakai AdamW dengan *weight decay* 0,0003.

***Batch*** adalah sekelompok *sample* yang diproses bersama sebelum *weight* digeser satu kali. WDCNN memakai *batch* 64, sehingga 1.240 potongan latih habis dalam 20 langkah. Satu ***epoch*** berarti seluruh data latih sudah dilihat model satu kali. WDCNN dilatih paling lama 80 *epoch*, *pre-screening* dua belas arsitektur RUL memakai 30 *epoch*, dan pelatihan penuh ketiga *backbone* memakai 75 *epoch*.

***Overfitting*** terjadi ketika model mulai menghafal data latih. *Loss* data latih terus turun, tetapi *loss* validasi berhenti turun lalu naik. ***Early stopping*** mencegahnya dengan memantau kinerja pada data validasi: model terbaik disimpan, dan bila dalam 15 *epoch* berikutnya (*patience*) tidak ada perbaikan, pelatihan dihentikan. WDCNN memakai cara ini. Ketiga *backbone* RUL dijalankan penuh 75 *epoch*, lalu *checkpoint* dengan RMSE validasi terbaik yang dipakai.

***Learning rate*** juga tidak harus tetap. Pada ketiga *backbone* RUL, *learning rate* dinaikkan perlahan dari nol selama lima *epoch* pertama (***warmup***), lalu diturunkan mengikuti kurva kosinus sampai mendekati nol pada *epoch* ke-75 (***cosine annealing***). Langkah besar di awal mempercepat perjalanan ke daerah yang baik, sedangkan langkah kecil di akhir membuat model mengendap di dasar tanpa memantul.

![Gambar 26 *Early stopping* dengan *patience* 15 *epoch* (kiri) dan jadwal *learning rate* AdamW dengan *warmup* dan *cosine annealing* (kanan) (simulasi; angka jadwal mengikuti konfigurasi pelatihan)](figures/k_training_curves.png){style="max-height:56mm"}

***Seed*** adalah angka awal pembangkit bilangan acak yang menentukan *weight* awal dan urutan data. Ketiga *backbone* dilatih dengan tiga *seed* berbeda, lalu hasilnya dilaporkan sebagai rata-rata ± simpangan baku, misalnya RMSE 0,226 ± 0,030. Simpangan baku yang kecil menunjukkan bahwa hasil tidak bergantung pada keberuntungan satu kali pelatihan.

Presisi **bf16-*mixed*** menyimpan sebagian perhitungan dalam angka 16 bit, bukan 32 bit. Pelatihan menjadi lebih cepat dan hemat memori GPU, sementara bagian yang peka terhadap pembulatan tetap dihitung dengan 32 bit.

*Backbone* yang ***frozen*** (dibekukan) tidak lagi diubah *weight*-nya. Top-k SAE dilatih ***post-hoc***, yaitu setelah *backbone* selesai dilatih. Sebanyak 20.000 *hidden state* berdimensi 128 diambil dari *backbone* yang dibekukan, lalu SAE belajar mengurainya menjadi 1.024 *latent feature* dengan 51 yang aktif per *sample*. Karena *backbone* tidak berubah, SAE hanya membaca isi model dan tidak mengubah prediksinya.

## Metrik Hasil

**Akurasi** adalah persentase sinyal uji yang diklasifikasikan benar. WDCNN benar pada 749 dari 750 sinyal, atau 99,87%; satu-satunya kekeliruan adalah *ball* 0,014 inci yang terbaca sebagai *inner race* 0,014 inci. **F1** menggabungkan presisi, yaitu seberapa sering tebakan sebuah kelas benar, dan *recall*, yaitu seberapa banyak anggota kelas itu yang tertangkap. **Macro F1** adalah rata-rata F1 dari sepuluh kelas dengan porsi yang sama, sehingga kelas yang sampelnya sedikit ikut menentukan; nilainya 0,997.

**RMSE** (*root mean squared error*) mengukur besar rata-rata selisih antara RUL yang diperkirakan dan RUL sebenarnya, dalam satuan fraksi umur. RMSE 0,213 berarti estimasi rata-rata meleset sekitar seperlima umur *bearing*. **R²** mengukur seberapa besar naik-turunnya RUL yang dapat dijelaskan model. Nilai 1 berarti sempurna, sedangkan 0 berarti model tidak lebih baik daripada selalu menebak rata-rata.

**PHM Score** berasal dari kompetisi IEEE PHM 2012 dan memberi hukuman lebih berat pada estimasi yang terlambat, yaitu RUL yang terlalu besar (Nectoux dkk., 2012). Alasannya praktis: estimasi yang terlalu optimistis membuat *bearing* rusak sebelum diganti, sedangkan estimasi yang terlalu pesimistis hanya membuat penggantian sedikit terlalu cepat. Makin tinggi nilainya, makin baik; disertasi melaporkan 0,904 dan 0,938.

Gambar 27 menjelaskan mengapa R² ketiga *backbone* hanya 0,08 sampai 0,36. Pada fase sehat, sinyal getaran hampir tidak berubah, sehingga model tidak punya petunjuk untuk membedakan *bearing* yang masih berumur 90% dari yang tinggal 60%. Estimasinya cenderung datar dan baru turun ketika degradasi mulai terlihat. RMSE-nya masih dapat diterima, tetapi R²-nya rendah.

![Gambar 27 Dua pola estimasi RUL dengan RMSE dan R² yang berbeda (simulasi)](figures/k_rmse_r2.png){style="max-height:54mm"}

## Uji Statistik

**Korelasi Pearson** (r) mengukur seberapa kuat dua besaran naik-turun bersama, dengan nilai dari −1 sampai 1. Pada SAE-BPFx, aktivasi setiap *latent feature* dikorelasikan dengan amplitudo *envelope spectrum* di sekitar BPFO, BPFI, BSF, dan FTF. ***Hit-rate*** adalah persentase *latent feature* yang korelasinya melewati ambang yang ditetapkan. Pada PHM2012, misalnya, 2,3% *feature* berhubungan dengan BPFI, dan korelasi terkuatnya r = 0,447.

**Nilai p** adalah peluang munculnya korelasi sebesar itu secara kebetulan, seandainya sebenarnya tidak ada hubungan. ***Permutation test*** menghitungnya dengan simulasi. Pasangan data diacak sehingga hubungan aslinya hilang, korelasinya dihitung, dan langkah ini diulang B = 1.000 kali. Bila tidak satu pun hasil pengacakan menyamai korelasi data asli, p kurang dari 0,001.

***Bootstrap*** mengukur seberapa stabil sebuah angka. Data diambil ulang secara acak dengan pengembalian, sebanyak data aslinya, lalu korelasinya dihitung lagi; langkah ini juga diulang 1.000 kali. Rentang yang memuat 95% hasil di bagian tengah disebut ***confidence interval*** (CI) 95%. Bila rentang itu tidak menyentuh nol, hubungannya konsisten dan tidak bergantung pada beberapa titik data saja.

![Gambar 28 *Permutation test* (kiri) dan *bootstrap* (kanan) pada korelasi antara dua besaran (simulasi)](figures/k_permutation_bootstrap.png){style="max-height:54mm"}

Makin banyak uji dilakukan, makin besar peluang salah satunya tampak signifikan karena kebetulan. **Koreksi Bonferroni** mengatasinya dengan membagi ambang signifikansi dengan jumlah uji. Disertasi menjalankan enam uji primer, sehingga ambang 0,05 menjadi sekitar 0,008.

***Negative control*** adalah percobaan yang sengaja dirancang agar hasilnya nol. Prosedur SAE-BPFx yang sama dijalankan pada *backbone* yang *weight*-nya masih acak hasil inisialisasi Xavier dan belum dilatih, serta pada *hidden state* yang diganti *Gaussian noise*. Keduanya memberi *hit-rate* mendekati nol. Hasil ini menunjukkan bahwa *hit-rate* pada model terlatih berasal dari apa yang dipelajari model, bukan dari prosedur pengujiannya.

FSM dibuat dalam tiga varian. Varian *Signed* mempertahankan tanda atribusi, sehingga terlihat posisi yang mendukung dan yang melawan keputusan. Varian *Absolute* hanya melihat besarnya dan dipakai sebagai FSM utama. Varian *Variance* menunjukkan posisi yang atribusinya paling berubah-ubah antarsinyal.

Tiga metrik dipakai untuk menguji FSM. ***Split-half stability*** membelah data uji menjadi dua, membuat FSM dari setiap belahan, lalu mengukur kemiripannya; nilai 0,940 berarti kedua peta hampir sama sehingga penjelasannya dapat direproduksi. ***Discriminability index*** mengukur seberapa berbeda FSM antarkelas; nilainya 0,216, rendah karena pola energi latar yang sama mendominasi semua kelas. ***Severity monotonicity*** adalah fraksi posisi sinyal yang kontribusinya makin kuat seiring makin parahnya cacat, misalnya 17,6% pada kelas *ball*.

## Rekomendasi

Beberapa istilah di slide rekomendasi merujuk ke dataset dan metode lain. Paderborn dan MFPT adalah dua dataset *bearing* publik dengan variasi kecepatan dan beban yang lebih luas daripada CWRU, sehingga cocok untuk validasi lintas *test rig*. STFT (*short-time Fourier transform*) dan CWT (*continuous wavelet transform*) mengubah sinyal menjadi peta waktu-frekuensi, sehingga XAI dapat menunjukkan bukan hanya kapan, tetapi juga pada frekuensi berapa model memberi perhatian.

Rekomendasi tentang SAE menyebut **monosemantisitas** (*monosemanticity*), yaitu sifat satu *feature* yang hanya mewakili satu konsep. Pelatihan SAE *in-loop*, yaitu SAE dilatih bersama model RUL, bertujuan menghasilkan prediksi yang akurat sekaligus *feature* yang lebih monosemantik. Rekomendasi terakhir menyebut ***radial clearance***, yaitu celah radial di dalam *bearing* yang menjadi salah satu ukuran kualitas produk, untuk digabungkan dengan vibrasi dalam model multi-modal.

# Daftar Pustaka yang Dikutip

Semua entri di bawah ini tercantum di Daftar Pustaka naskah V23.

::: {.bib}
Alhams, A., Abdelhadi, A., Badri, Y., Sassi, S., dan Renno, J. (2024): Enhanced bearing fault diagnosis through trees ensemble method and feature importance analysis, *Journal of Vibration Engineering & Technologies*, **12**, 109–125.

Ayvaz, S., dan Alpay, K. (2021): Predictive maintenance system for production lines in manufacturing: A machine learning approach using IoT data in real-time, *Expert Systems with Applications*, **173**, 114598.

Bai, S., Kolter, J. Z., dan Koltun, V. (2018): An empirical evaluation of generic convolutional and recurrent networks for sequence modeling, arXiv:1803.01271.

Beck, M., Pöppel, K., Spanring, M., Auer, A., Prudnikova, O., Kopp, M., Klambauer, G., Brandstetter, J., dan Hochreiter, S. (2024): xLSTM: Extended long short-term memory, *Advances in Neural Information Processing Systems*, **37**.

Box, G. E. P., dan Jenkins, G. M. (1976): *Time series analysis: Forecasting and control* (edisi revisi), Holden-Day, San Francisco.

Bricken, T., Templeton, A., Batson, J., Chen, B., Jermyn, A., Conerly, T., Turner, N., Anil, C., Denison, C., Askell, A., dan lainnya (2023): Towards monosemanticity: Decomposing language models with dictionary learning, *Anthropic Transformer Circuits Thread*.

Coleman, C., Damodaran, S., Chandramouli, M., dan Deuel, E. (2017): *Making maintenance smarter: Predictive maintenance and the digital supply network*, Deloitte University Press.

Cox, D. R. (1972): Regression models and life-tables, *Journal of the Royal Statistical Society, Series B*, **34**, 187–220.

Cunningham, H., Ewart, A., Riggs, L., Huben, R., dan Sharkey, L. (2023): Sparse autoencoders find highly interpretable features in language models, arXiv:2309.08600.

Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., dan lainnya (2022): Toy models of superposition, *Anthropic Transformer Circuits Thread*.

Gu, A., dan Dao, T. (2023): Mamba: Linear-time sequence modeling with selective state spaces, arXiv:2312.00752.

Guo, X., Chen, L., dan Shen, C. (2016): Hierarchical adaptive deep convolution neural network and its application to bearing fault diagnosis, *Measurement*, **93**, 490–502.

Hafeez, T., Xu, L., dan McArdle, G. (2021): Edge intelligence for data handling and predictive maintenance in IIoT, *IEEE Access*, **9**, 49355–49371.

He, K., Zhang, X., Ren, S., dan Sun, J. (2016): Deep residual learning for image recognition, *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 770–778.

Herwig, N., dan Borghesani, P. (2023): Explaining deep neural networks processing raw diagnostic signals, *Mechanical Systems and Signal Processing*, 110584.

Hochreiter, S., dan Schmidhuber, J. (1997): Long short-term memory, *Neural Computation*, **9**, 1735–1780.

Huo, C., Xu, W., Jiang, Q., Shen, Y., Zhu, Q., dan Zhang, Q. (2024): An unsupervised transfer learning approach for rolling bearing fault diagnosis based on dual pseudo-label screening, *Structural Health Monitoring*, **23**, 2288–2309.

Jeon, Y., Yang, S., Oh, S., Kim, G., dan Lee, S. W. (2025): Explainable bearing fault diagnosis based on class activation mapping with physical domain knowledge, *Journal of Mechanical Science and Technology*, **39**, 7277–7282.

Lei, Y., He, Z., dan Zi, Y. (2008): A new approach to intelligent fault diagnosis of rotating machinery, *Expert Systems with Applications*, **35**, 1593–1600.

Lin, C.-J., dan Jhang, J.-Y. (2021): Bearing fault diagnosis using a Grad-CAM-based convolutional neuro-fuzzy network, *Mathematics*, **9**, 1502.

Liu, F., Liu, S., Chai, Y., dan Zhu, Y. (2025): Enhanced Mamba model with multi-head attention mechanism and learnable scaling parameters for remaining useful life prediction, *Scientific Reports*, **15**, 7178.

Loshchilov, I., dan Hutter, F. (2019): Decoupled weight decay regularization, *International Conference on Learning Representations*.

Lundberg, S. M., dan Lee, S.-I. (2017): A unified approach to interpreting model predictions, *Advances in Neural Information Processing Systems*, **30**.

Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., dan Lee, S.-I. (2020): From local explanations to global understanding with explainable AI for trees, *Nature Machine Intelligence*, **2**, 56–67.

Luo, J., dan Zhang, X. (2022): Convolutional neural network based on attention mechanism and Bi-LSTM for bearing remaining life prediction, *Applied Intelligence*, **52**, 1076–1091.

Makhzani, A., dan Frey, B. (2014): k-Sparse autoencoders, *International Conference on Learning Representations Workshop*, arXiv:1312.5663.

McFadden, P. D., dan Smith, J. D. (1984): Model for the vibration produced by a single point defect in a rolling element bearing, *Journal of Sound and Vibration*, **96**, 69–82.

Nectoux, P., Gouriveau, R., Medjaher, K., Ramasso, E., Chebel-Morello, B., Zerhouni, N., dan Varnier, C. (2012): PRONOSTIA: An experimental platform for bearings accelerated degradation tests, *IEEE International Conference on Prognostics and Health Management*, 1–8.

Oreshkin, B. N., Carpov, D., Chapados, N., dan Bengio, Y. (2020): N-BEATS: Neural basis expansion analysis for interpretable time series forecasting, *International Conference on Learning Representations*.

Oublal, K., Bouniot, Q., Gan, Q., Clémençon, S., dan Akata, Z. (2026): TimeSAE: Causal sparse decoding for faithful explanations of black-box time series models, arXiv:2601.09776.

Randall, R. B. (2011): *Vibration-based condition monitoring: Industrial, aerospace and automotive applications*, John Wiley & Sons, Chichester.

Santos, M. R., Guedes, A., dan Sanchez-Gendriz, I. (2024): SHapley Additive exPlanations (SHAP) for efficient feature selection in rolling bearing fault diagnosis, *Machine Learning and Knowledge Extraction*, **6**, 316–341.

Saxena, A., Goebel, K., Simon, D., dan Eklund, N. (2008): Damage propagation modeling for aircraft engine run-to-failure simulation, *2008 International Conference on Prognostics and Health Management*, 1–9.

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., dan Batra, D. (2017): Grad-CAM: Visual explanations from deep networks via gradient-based localization, *Proceedings of the IEEE International Conference on Computer Vision*, 618–626.

Simonyan, K., Vedaldi, A., dan Zisserman, A. (2014): Deep inside convolutional networks: Visualising image classification models and saliency maps, *International Conference on Learning Representations Workshop*, arXiv:1312.6034.

SKF Group (2017): *Bearing manufacturing and quality inspection technical reference*, dokumen teknis internal, SKF Group.

Smith, W. A., dan Randall, R. B. (2015): Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study, *Mechanical Systems and Signal Processing*, **64–65**, 100–131.

Strodthoff, N., Wagner, P., Schaeffter, T., dan Samek, W. (2021): Deep learning for ECG analysis: Benchmarks and insights from PTB-XL, *IEEE Journal of Biomedical and Health Informatics*, **25**, 1519–1528.

Suharto, T., Suryadi, K., Iskandar, B. P., Trilaksono, B. R., Cahya, D. E., Siadari, T. S., Rinaldi, E., dan Tjendra, A. (2025): Comprehensive SHAP-based explainability analysis for machine learning-based bearing fault detection, *2025 International Conference on Green Energy, Computing and Intelligent Technology (GEn-CITy 2025)*.

Suharto, T., Suryadi, K., Iskandar, B. P., Trilaksono, B. R., Cahya, D. E., Siadari, T. S., Rinaldi, E., dan Tjendra, A. (2026): Fault signature maps: A signal-level explainable artificial intelligence framework for bearing fault diagnosis, *Emerging Science Journal*.

Sullivan, G. P., Pugh, R., Melendez, A. P., dan Hunt, W. D. (2010): *Operations and maintenance best practices: A guide to achieving operational efficiency*, Release 3.0, PNNL-19634, Pacific Northwest National Laboratory untuk U.S. Department of Energy, Richland, WA.

Tay, Y., Dehghani, M., Abnar, S., Shen, Y., Bahri, D., Pham, P., Rao, J., Yang, L., Ruder, S., dan Metzler, D. (2021): Long range arena: A benchmark for efficient transformers, *International Conference on Learning Representations*.

Templeton, A., Conerly, T., Marcus, J., Lindsey, J., Bricken, T., Chen, B., Pearce, A., Citro, C., Ameisen, E., Jones, A., dan lainnya (2024): Scaling monosemanticity: Extracting interpretable features from Claude 3 Sonnet, *Anthropic Transformer Circuits Thread*.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., dan Polosukhin, I. (2017): Attention is all you need, *Advances in Neural Information Processing Systems*, **30**.

Wang, B., Lei, Y., Li, N., dan Li, N. (2020): A hybrid prognostics approach for estimating remaining useful life of rolling element bearings, *IEEE Transactions on Reliability*, **69**, 401–412.

Wen, L., Li, X., dan Gao, L. (2020): A transfer convolutional neural network for fault diagnosis based on ResNet-50, *Neural Computing and Applications*, **32**, 6111–6124.

Zhang, G., Lei, C., Zhou, J., Hao, D., Li, X., Li, M., dan Feng, R. (2025): Remaining useful life prediction method for rolling bearings based on Mamba-SDP, *Journal of Mechanical Science and Technology*, **39**, 7473–7488.

Zhang, W., Peng, G., Li, C., Chen, Y., dan Zhang, Z. (2017): A new deep learning model for fault diagnosis with good anti-noise and domain adaptation ability on raw vibration signals, *Sensors*, **17**, 425.
:::
