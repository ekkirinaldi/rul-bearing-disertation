---
pagetitle: "Dari Bidang Lain ke Bearing"
lang: id
---

# Bab 1. Empat Pertanyaan

Hampir tidak ada algoritma di disertasi ini yang lahir untuk *bearing*. Sebagian besar dikembangkan untuk persoalan lain, misalnya mengenali citra, menerjemahkan kalimat, atau meramal deret waktu. Karena itu, penguji wajar bertanya empat hal tentang setiap algoritma, dan booklet ini menjawab keempatnya dengan urutan yang sama di setiap subbab.

1. **Data asal.** Data apa yang semula dibaca algoritma ini?
2. **Alasan dipakai.** Mengapa algoritma ini dipilih untuk diagnosis atau prognosis?
3. **Alasan tetap bekerja.** Mengapa algoritma ini masih bekerja pada data *bearing*, dan apa yang membuatnya lebih baik daripada pilihan lain?
4. **Alasan digabung.** Mengapa algoritma ini dipasangkan dengan algoritma lain?

## Data Asal

Gambar 1 memperlihatkan delapan bentuk data yang menjadi tempat lahir algoritma di disertasi ini. Tidak satu pun berupa sinyal vibrasi. Model klasik lahir pada tabel angka, CNN pada citra, Transformer dan Mamba pada kalimat, N-BEATS pada deret waktu ekonomi, dan *Sparse Autoencoder* pada isi model bahasa.

![Gambar 1 Delapan bentuk data asal dan algoritma yang lahir darinya (ilustrasi dengan data sintetis)](figures/s_data_gallery.png){style="max-height:66mm"}

::: {.compact}
| Algoritma | Data asal | Peran di disertasi | Digabung dengan |
|------|---------|--------|--------|
| SVM dan LR | Tabel angka† | Diagnosis di *edge* | SHAP KernelExplainer |
| DT, RF, XGBoost | Tabel angka†; data IoT *production line* (Ayvaz dan Alpay, 2021) | Diagnosis di server lokal | SHAP TreeExplainer |
| CNN dan ResNet | Citra (He dkk., 2016) | Dasar WDCNN | |
| WDCNN | *Raw signal* vibrasi CWRU (Zhang dkk., 2017) | Diagnosis jenis dan keparahan | SHAP DeepExplainer, FSM |
| SHAP | Model apa pun (Lundberg dan Lee, 2017) | Penjelas model diagnosis | Semua model diagnosis |
| *Saliency map*, Grad-CAM | Citra (Simonyan dkk., 2014; Selvaraju dkk., 2017) | Pembanding FSM | |
| LSTM | *Sequence* sintetis (Hochreiter dan Schmidhuber, 1997) | Pendahulu xLSTM | |
| Transformer | Kalimat untuk penerjemahan (Vaswani dkk., 2017) | Pembanding di *pre-screening* | |
| Mamba | Bahasa, DNA, audio (Gu dan Dao, 2023) | Blok *backbone* RUL | mLSTM |
| xLSTM | Bahasa, audio, *sequence* panjang (Beck dkk., 2024) | Blok *backbone* RUL | Mamba; N-BEATS |
| N-BEATS | Deret waktu peramalan (Oreshkin dkk., 2020) | *Basis block* *backbone* RUL | xLSTM |
| TCN | *Sequence* sintetis, musik, teks† (Bai dkk., 2018) | *Backbone* RUL paling ringan | *Sparse feature gate*, *quantile head* |
| Top-k SAE | Aktivasi model bahasa (Bricken dkk., 2023) | Membuka isi model RUL | Ketiga *backbone* RUL |

Tanda † menandai keterangan asal-usul yang tidak dituliskan di naskah V23. Bagian itu sebaiknya diucapkan sebagai pengetahuan umum, tanpa menyebut rujukan.
:::

## Tiga Bentuk Data *Bearing*

Jawaban pertanyaan ketiga hampir selalu berpola sama. Sebuah algoritma tetap bekerja karena data *bearing* dapat dibentuk menyerupai data asalnya. Disertasi ini menyiapkan data vibrasi dalam tiga bentuk, dan setiap bentuk cocok dengan satu kelompok algoritma (Gambar 2).

![Gambar 2 Tiga bentuk data *bearing*: sembilan *feature* per segmen, *raw signal* 2.048 titik, dan *window* 64 rekaman berisi 36 *feature* HI pada PHM2012 (ilustrasi dengan data sintetis)](figures/s_three_forms.png){style="max-height:35mm"}

Bentuk pertama adalah sembilan *feature* statistik per segmen. Satu segmen menjadi satu baris angka, sama seperti satu baris pada tabel, sehingga SVM, LR, dan algoritma berbasis *tree* dapat langsung membacanya. Bentuk kedua adalah *raw signal* sepanjang 2.048 titik, yaitu deretan angka satu dimensi yang dapat dibaca CNN seperti citra berukuran satu baris. Bentuk ketiga adalah *window* berisi 64 rekaman berurutan pada PHM2012 atau 32 rekaman pada XJTU-SY, masing-masing diringkas menjadi 36 *feature* *health indicator* (HI). Urutan vektor ini berbentuk sama dengan urutan kata dalam kalimat, sehingga model *sequence* dapat membacanya.

Kemiripan bentuk belum cukup untuk menjamin hasil. Setiap algoritma juga disesuaikan dengan sifat *bearing*, misalnya dengan lebar *kernel* yang cocok untuk impuls kerusakan atau dengan basis frekuensi karakteristik *bearing*. Hasilnya lalu diperiksa dengan pengetahuan fisika *bearing* sebagai kunci jawaban. Penyesuaian dan pemeriksaan inilah yang menjadi bagian baru disertasi.

Ketiga bentuk itu disiapkan dari tiga dataset publik, karena data berlabel dari mesin produksi biasanya sedikit (Huo dkk., 2024). Kedua jalur disertasi lalu ditutup dengan uji pada data PT SKF Indonesia, tanpa pelatihan ulang. Bab 2 menjelaskan isi setiap dataset, cara membaginya, dan perjalanan data sampai menjadi penjelasan.

::: {.jawab}
**Versi singkat.** Setiap algoritma dijelaskan dengan empat pertanyaan: data asal, alasan dipakai, alasan tetap bekerja, dan alasan digabung. Algoritma pinjaman tetap bekerja karena data *bearing* dibentuk menyerupai data asalnya, yaitu tabel sembilan *feature*, *raw signal* 2.048 titik, dan *window* berisi vektor HI. Penyesuaian untuk *bearing* dan pemeriksaan dengan acuan fisika menjadi kontribusi disertasi.
:::

# Bab 2. Dataset dan Alur Data

Sebelum membahas algoritma, bab ini menjelaskan data yang dibacanya. Disertasi memakai tiga dataset publik untuk melatih dan menguji model, serta satu sumber data lapangan yang hanya dipakai untuk uji penerapan. Keempatnya tidak memakai *bearing* dan kondisi operasi yang sama, dan *weights* model tidak dipindahkan antar-dataset pada tahap pelatihan.

::: {.compact}
| | CWRU | PHM2012 | XJTU-SY | PT SKF OR-1 dan OR-2 |
|---|---|---|---|---|
| Peran | Diagnosis, latih dan uji | Prognosis, latih dan uji | Prognosis, latih dan uji | Uji penerapan saja |
| *Bearing* | SKF 6205-2RS JEM | NSK 6804 | LDK UER204 | *Bearing* *spindle* |
| Kecepatan | 1.772 rpm | 1.500–1.800 rpm | 2.100–2.400 rpm | 3.500–4.200 rpm |
| Beban | Motor 1 HP | Radial 4,0–5,0 kN | Radial 10–12 kN | Proses *grinding*, tidak diukur |
| Kerusakan | Buatan (EDM), 0,007–0,021 inci | Alami, dipercepat sampai rusak | Alami, dipercepat sampai rusak | Alami, satu peristiwa (Agustus 2023) |
| Data yang dibaca | *Raw signal* 48 kHz | *Raw signal* 25,6 kHz | *Raw signal* 25,6 kHz | Nilai tren A, V, ENV |
:::

Yang sama pada keempat sumber adalah mekanisme fisiknya. Kerusakan lokal pada *bearing* jenis apa pun menghasilkan impuls berulang pada frekuensi karakteristik yang dapat dihitung dari geometri dan kecepatan putar. Kesamaan inilah yang membuat BPFx dapat dipakai sebagai acuan pemeriksaan di semua dataset publik.

## 2.1 CWRU

### Cara kerja

CWRU (*Case Western Reserve University Bearing Data Center*) adalah dataset diagnosis *bearing* yang paling banyak diacu (Smith dan Randall, 2015). *Test rig*-nya berupa motor induksi 2 HP yang memutar poros dengan *bearing* uji. Cacat dibuat sengaja dengan EDM (*electrical discharge machining*) pada tiga komponen, yaitu *inner race*, *outer race*, dan *ball*, masing-masing dengan diameter 0,007, 0,014, dan 0,021 inci. Disertasi memakai sinyal akselerometer *drive-end* pada 48 kHz, dan hanya rekaman pada beban 1 HP dengan kecepatan 1.772 rpm.

Setiap rekaman berisi satu kondisi yang tidak berubah selama perekaman. *Bearing* yang cacatnya 0,007 inci tetap 0,007 inci dari awal sampai akhir rekaman. Karena itu CWRU cocok untuk diagnosis, yaitu membedakan kondisi, tetapi tidak dapat dipakai untuk prognosis.

### Bentuk data

Tiga lokasi kerusakan dengan tiga tingkat keparahan, ditambah kondisi Normal, menghasilkan sepuluh kelas. Gambar 3 memperlihatkan satu segmen dari setiap kelas. Sinyal Normal tampak rata. Kerusakan *inner race* dan *outer race* memunculkan impuls yang berulang, sedangkan kerusakan *ball* lebih tidak teratur karena *ball* berputar pada porosnya sendiri dan cacatnya tidak selalu mengenai lintasan†.

![Gambar 3 Sepuluh kelas CWRU: satu segmen 2.048 titik dari setiap rekaman pada beban 1 HP (digambar dari dataset CWRU)](figures/d_cwru_classes.png){style="max-height:84mm"}

Gambar itu juga memperlihatkan mengapa diagnosis tidak sederhana. Amplitudo tidak selalu naik seiring diameter cacat, dan kurtosis pun tidak mengikuti urutan keparahan: pada *ball*, cacat 0,014 inci memberi kurtosis 15,2, sedangkan cacat 0,021 inci hanya 2,5. Model harus membedakan sepuluh kelas dari pola, bukan dari satu angka.

### Pembagian data

Setiap rekaman dipotong menjadi segmen 2.048 titik tanpa tumpang-tindih, setara dengan 42,67 milidetik. Hasilnya 230 segmen per kelas, atau 2.300 segmen. Segmen ini dibagi dengan dua cara. WDCNN memakai pembagian temporal: 54% awal setiap rekaman untuk data latih, 13% berikutnya untuk validasi, dan 33% akhir untuk data uji, yaitu 1.240, 310, dan 750 segmen. Model klasik memakai pembagian acak berstrata, yaitu segmen diacak dengan proporsi kelas yang dijaga, menjadi 1.550 segmen latih dan 750 segmen uji.

Pembagian acak cenderung lebih mudah, karena segmen latih dan segmen uji dapat berasal dari bagian rekaman yang bersebelahan. Akibatnya, akurasi model klasik dan akurasi WDCNN tidak setara bila dibandingkan langsung. Naskah mengatasinya dengan melaporkan juga akurasi WDCNN pada pembagian acak yang sama.

## 2.2 PHM2012

### Cara kerja

PHM2012 berasal dari *test rig* PRONOSTIA di FEMTO-ST Institute dan dipakai pada kompetisi IEEE PHM 2012 (Nectoux dkk., 2012). Motor memutar *bearing* uji NSK 6804, dan aktuator memberi beban radial 4.000 sampai 5.000 N agar *bearing* aus lebih cepat. Ada tiga kondisi operasi dan 17 *bearing*. Setiap *bearing* dibiarkan berputar sampai rusak, sehingga seluruh perjalanan degradasinya terekam. Data seperti ini disebut *run-to-failure*.

Dua akselerometer, horizontal dan vertikal, merekam getaran pada 25,6 kHz. Perekaman tidak terus-menerus. Setiap 10 detik, sensor merekam selama 0,1 detik, sehingga satu rekaman berisi 2.560 titik per *channel*.

### Bentuk data

Gambar 4 kiri memperlihatkan *bearing* 1_1, yang berumur 2.803 rekaman. RMS getarannya hampir datar pada separuh pertama umur, naik perlahan, lalu melonjak pada rekaman-rekaman terakhir. Tiga rekaman di bawahnya memperlihatkan hal yang sama pada skala yang sama: rekaman awal dan tengah hampir tidak dapat dibedakan, sedangkan rekaman terakhir mencapai puluhan g.

![Gambar 4 Dua *bearing* *run-to-failure*: RMS setiap rekaman dan label fraksi RUL (atas), serta tiga rekaman pada awal, tengah, dan akhir umur (bawah) (digambar dari dataset PHM2012 dan XJTU-SY, *channel* horizontal)](figures/d_rtf_life.png){style="max-height:74mm"}

Label yang dipelajari model adalah fraksi RUL, yaitu garis putus-putus pada Gambar 4. Nilainya turun lurus dari 1,0 pada rekaman pertama sampai 0,0 pada *end-of-life*. Skema ini sederhana, tetapi membawa akibat. Label sudah turun sejak awal, sedangkan sinyal hampir tidak berubah pada sebagian besar umur. Model diminta membedakan fraksi RUL 0,9 dari 0,6 pada rekaman yang tampak sama, dan hal ini menjadi salah satu sebab nilai R² yang rendah pada Bab 4.

### Pembagian data

Pembagiannya *bearing-wise* dan mengikuti konvensi kompetisi: tujuh *bearing* untuk data latih, dua untuk validasi, dan delapan untuk data uji. Satu *bearing* utuh masuk ke satu kelompok saja. Dengan cara ini, model selalu diuji pada *bearing* yang belum pernah dilihatnya, dan hasilnya dapat dibandingkan dengan literatur yang memakai pembagian yang sama.

## 2.3 XJTU-SY

### Cara kerja

XJTU-SY dikembangkan Xi'an Jiaotong University bersama Sumyoung Technology (Wang dkk., 2020). Prinsipnya sama dengan PRONOSTIA, yaitu *bearing* diputar dengan beban berat sampai rusak (Gambar 5). *Bearing* ujinya LDK UER204, dengan tiga kondisi operasi: 2.100 rpm dengan 12 kN, 2.250 rpm dengan 11 kN, dan 2.400 rpm dengan 10 kN. Setiap kondisi berisi lima *bearing*, sehingga jumlahnya 15. Kerusakan yang dominan adalah *outer race*.

![Gambar 5 *Test rig* PRONOSTIA untuk dataset PHM2012 (kiri; Nectoux dkk., 2012) dan *test rig* XJTU-SY (kanan; Wang dkk., 2020)](figures/k_ctx_rigs.png){style="max-height:44mm"}

### Bentuk data

Rekamannya lebih panjang dan lebih jarang daripada PHM2012. Setiap satu menit, sensor merekam selama 1,28 detik pada 25,6 kHz, sehingga satu rekaman berisi 32.768 titik per *channel*. Gambar 4 kanan memperlihatkan *bearing* 1_1, yang hanya berumur 123 rekaman. Polanya serupa dengan PHM2012, yaitu fase datar yang panjang diikuti kenaikan, tetapi kenaikannya bertahap dalam dua tingkat.

Umur *bearing* di dataset ini sangat beragam, dari 42 sampai 2.538 rekaman (Gambar 6). Naskah mencatat bahwa selisih RMSE antararsitektur di dataset ini kecil dan R²-nya rendah untuk semua arsitektur, sehingga keduanya dibaca sebagai sifat dataset dan skema label.

### Pembagian data

Pembagiannya juga *bearing-wise*, di dalam setiap kondisi operasi: tiga *bearing* untuk data latih, satu untuk validasi, dan satu untuk data uji. *Bearing* uji dipilih agar mewakili umur yang berbeda, yaitu 1_5 yang pendek, 2_3 yang panjang, dan 3_3 yang menengah.

![Gambar 6 Pembagian data pada ketiga dataset; tinggi batang adalah jumlah rekaman setiap *bearing* (digambar dari jumlah berkas dataset; pembagian mengikuti Tabel III.3, III.5, dan III.7 naskah V23)](figures/d_split.png){style="max-height:92mm"}

## 2.4 Data PT SKF Indonesia

Data lapangan berasal dari mesin *grinding* OR-1 dan OR-2 di PT SKF Indonesia, yang dipantau unit akuisisi SKF IMx-8. Bentuknya berbeda dari ketiga dataset publik. Ekspor SKF Observer tidak memuat *raw signal*, tetapi nilai tren, yaitu satu angka per pengukuran untuk A (*acceleration*), V (*velocity*), dan ENV (*envelope*). Gambar 7 memperlihatkan ketiga tren itu untuk satu *channel* selama lima bulan sebelum kerusakan pada akhir Agustus 2023.

![Gambar 7 Nilai tren A, V, dan ENV dari ekspor SKF Observer, mesin OR-1 Channel 1-01, April sampai Agustus 2023 (digambar dari data PT SKF Indonesia)](figures/d_skf_trend.png){style="max-height:62mm"}

Tiga hal membedakan data ini. Geometri *bearing* *spindle* tidak tersedia, sehingga BPFx tidak dapat dihitung. Hanya ada satu peristiwa kerusakan. Label kondisinya juga berasal dari pengamatan tim *maintenance*, bukan dari percobaan terkendali. Karena itu data ini tidak dipakai untuk melatih model. Agar dapat dibaca *pipeline* yang sama, setiap titik tren direkonstruksi menjadi *pseudo-waveform*, dan hasil ujinya dinilai secara kualitatif.

## 2.5 Dari Data ke Penjelasan

Gambar 8 merangkum perjalanan data pada ketiga jalur. Urutannya selalu sama: data disiapkan, model dilatih, penjelas dipasang pada model yang sudah jadi, lalu penjelasan itu diperiksa. Dua aturan berlaku di semua jalur. Statistik untuk menyeragamkan skala hanya dihitung dari data latih, sehingga data uji tidak pernah ikut memengaruhi pengolahan. Penjelas juga tidak mengubah model; ia hanya membaca model yang sudah selesai dilatih.

![Gambar 8 Alur dari data sampai pemeriksaan penjelasan pada tiga jalur (gambaran skematis)](figures/d_pipeline.png){style="max-height:86mm"}

### Jalur model klasik

Setiap segmen CWRU diringkas menjadi sembilan *feature* statistik: nilai maksimum, minimum, rata-rata, simpangan baku, RMS, *skewness*, kurtosis, *crest factor*, dan *form factor*. SVM, LR, dan algoritma berbasis *tree* dilatih pada tabel sembilan kolom itu. SHAP kemudian membagi setiap prediksi menjadi sumbangan sembilan *feature*, sehingga penjelasannya berbunyi "kelas ini dipilih terutama karena kurtosisnya tinggi".

### Jalur WDCNN

Segmen yang sama dibaca WDCNN tanpa diringkas, setelah skalanya diseragamkan dengan Z-score. Untuk menjelaskannya, SHAP DeepExplainer membandingkan setiap segmen uji dengan 300 segmen *background* dari data latih, 30 per kelas. Penjelasan dihitung untuk 500 segmen uji, 50 per kelas. Setiap segmen menghasilkan sepuluh larik *attribution* sepanjang 2.048 titik, satu untuk setiap kelas, sehingga jumlahnya sekitar 10,24 juta nilai.

Nilai sebanyak itu tidak dapat dibaca satu per satu. FSM merata-ratakannya per kelas menjadi satu *fingerprint* sepanjang 2.048 titik, lalu mengukurnya dengan tiga metrik dan membandingkannya dengan garis BPFx teoretis.

### Jalur *backbone* RUL

Pada prognosis, setiap rekaman diringkas menjadi 18 *feature* per *channel*: sembilan *feature* domain waktu, misalnya RMS dan kurtosis, dan sembilan *feature* domain frekuensi, misalnya *spectral centroid* dan lima *band energy*. Dengan dua *channel*, satu rekaman menjadi vektor HI 36 dimensi. Setiap *feature* lalu dinormalisasi Min–Max dengan statistik data latih.

Model tidak membaca satu vektor, tetapi *sliding window* berisi 64 rekaman terakhir pada PHM2012 atau 32 pada XJTU-SY. *Window* digeser satu rekaman demi satu rekaman, dan target setiap *window* adalah fraksi RUL pada rekaman terakhirnya (Gambar 9).

![Gambar 9 *Sliding window* bergerak sepanjang umur *bearing*; setiap *window* dipasangkan dengan fraksi RUL pada ujungnya (simulasi)](figures/k_sliding_window.png){style="max-height:56mm"}

Setelah *backbone* selesai dilatih, *weights*-nya dibekukan. Sebanyak 20.000 *hidden state* 128 dimensi dari data latih dikumpulkan, dan Top-k SAE dilatih untuk menguraikannya menjadi 1.024 *feature* dengan 51 yang aktif pada satu waktu. Secara terpisah, *envelope spectrum* setiap rekaman dihitung dari *raw signal*, dan amplitudonya pada pita ±2 Hz di sekitar BPFO, BPFI, BSF, dan FTF dicatat. Setiap *feature* SAE lalu dikorelasikan dengan amplitudo itu. Sebuah *feature* dihitung sebagai *hit* bila |r| ≥ 0,30, dan porsi *hit* dari 1.024 *feature* disebut *hit-rate*.

Dua pengujian memastikan *hit-rate* itu bukan kebetulan. *Bootstrap* dengan 1.000 pengambilan ulang memberi rentang kepercayaan, dan *permutation test* dengan 1.000 pengacakan memberi nilai *p*. Dua kontrol negatif mengulang prosedur yang sama pada model yang tidak pernah dilatih dan pada Gaussian *noise*.

Satu hal mencegah pemeriksaan ini menjadi penalaran melingkar. Frekuensi BPFx tidak pernah diberikan kepada model sebagai *input*: lima *band energy* pada HI memakai pita yang lebarnya seragam, bukan pita di sekitar BPFx. Bila informasi BPFx ditemukan di dalam model, model memperolehnya sendiri dari data degradasi.

::: {.jawab}
**Versi singkat.** CWRU berisi sepuluh kondisi yang tetap dan dipakai untuk diagnosis, dengan pembagian temporal untuk WDCNN dan acak berstrata untuk model klasik. PHM2012 dan XJTU-SY merekam *bearing* sampai rusak dan dibagi per *bearing*, sehingga model diuji pada *bearing* yang belum pernah dilihat. Data PT SKF Indonesia hanya berupa nilai tren dan dipakai untuk uji penerapan. Di semua jalur, penjelas dipasang pada model yang sudah jadi dan hasilnya diperiksa dengan acuan fisika.
:::

# Bab 3. Diagnosis: Apa yang Rusak?

Sebelum ada AI, diagnosis *bearing* dikerjakan analis vibrasi. Analis membaca *envelope spectrum* dan mencari puncak pada frekuensi karakteristik *bearing*, yaitu BPFO untuk *outer race*, BPFI untuk *inner race*, dan BSF untuk *ball*. Frekuensi ini diturunkan dari model getaran *single point defect* (McFadden dan Smith, 1984) dan masih menjadi dasar analisis vibrasi di industri (Randall, 2011).

Cara manual ini andal, tetapi tidak dapat mengikuti jumlah data yang mengalir dari sensor. Satu unit akuisisi seperti SKF IMx-8 mengirim rekaman secara terus-menerus dari banyak titik ukur, sedangkan jumlah analis terbatas. Pabrik membutuhkan sistem yang memilah rekaman secara otomatis, lalu meneruskan hanya kasus yang perlu diperiksa manusia.

Jalur diagnosis disertasi ini memakai dataset CWRU dengan sepuluh kelas: Normal, serta kerusakan *inner race*, *outer race*, dan *ball* pada tiga tingkat keparahan. Tiga kelompok algoritma diuji pada data yang sama, dan setiap kelompok dipasangkan dengan penjelasnya.

## 3.1 SVM dan *Logistic Regression*

### Data asal

*Support Vector Machine* (SVM) dan *Logistic Regression* (LR) adalah algoritma klasik dari statistik dan *pattern recognition*. Data asalnya berbentuk tabel angka: satu baris untuk satu objek dan satu kolom untuk satu *feature*, misalnya tabel pasien dengan kolom usia dan hasil laboratorium†. Kedua algoritma tidak mengenal urutan waktu. Yang dibaca hanya posisi setiap baris di *feature space*.

SVM mencari *decision boundary* dengan *margin* antarkelas yang paling lebar. Gambar 10 memperlihatkan cara kerja SVM dengan *kernel* RBF. Pada *feature space* asli, rekaman normal dikelilingi rekaman rusak, sehingga keduanya tidak dapat dipisah dengan garis lurus. *Kernel* RBF menambahkan satu dimensi yang nilainya tinggi untuk rekaman yang mirip dengan kelompok normal, dan di ruang baru itu kedua kelompok cukup dipisah dengan bidang datar.

![Gambar 10 *Kernel* RBF mengangkat data ke dimensi tambahan sehingga dua kelompok yang melingkar dapat dipisah bidang datar (ilustrasi konseptual dengan data sintetis)](figures/svm_kernel.png){style="max-height:70mm"}

LR menghitung peluang setiap kelas dari kombinasi *feature*. Gambar 11 memperlihatkan permukaan peluang LR yang berbentuk huruf S: rendah di daerah rekaman normal dan naik mendekati 1 di daerah rekaman rusak. Garis hijau menandai tempat peluang bernilai tepat 0,5, yaitu *decision boundary*-nya. Kemiringan permukaan menunjukkan seberapa besar pengaruh setiap *feature*.

![Gambar 11 Permukaan peluang *Logistic Regression* terhadap dua *feature* (ilustrasi konseptual dengan data sintetis)](figures/lr_sigmoid.png){style="max-height:66mm"}

### Alasan dipakai

Diagnosis adalah persoalan klasifikasi: setiap rekaman harus diberi satu dari sepuluh label. Tugas itu sama dengan yang dikerjakan SVM dan LR pada tabel. Pada diagnosis mesin rotasi, model klasifikasi seperti ini dipakai bersama *feature* statistik yang dihitung dari sinyal; sebagian rumusan *feature* di disertasi ini mengikuti Lei dkk. (2008). Santos dkk. (2024) memakai SVM dengan SHAP pada 9–15 *feature* statistik dataset CWRU, dan disertasi ini mengikuti jalur yang sama dengan sembilan *feature* (Suharto dkk., 2025).

Alasan kedua adalah biaya. Kedua model hanya membaca sembilan angka per rekaman, sehingga dapat berjalan pada mikrokontroler dengan RAM di bawah 1 MB. Model seringan ini dapat ditempatkan di perangkat *edge* seperti IMx-8, dekat dengan sensor.

### Alasan tetap bekerja

Setelah diringkas menjadi sembilan *feature*, satu segmen vibrasi berbentuk sama dengan satu baris tabel. Ringkasan itu juga membawa informasi yang tepat. Kerusakan menghasilkan impuls, dan impuls menaikkan kurtosis serta RMS sinyal. Gambar 12 memperlihatkan akibatnya: segmen dari jenis kerusakan yang berbeda menempati daerah yang berbeda di *feature space*, sehingga model cukup menarik batas di antara daerah itu.

![Gambar 12 Empat jenis sinyal (kiri) menempati daerah yang berbeda setelah diringkas menjadi RMS dan kurtosis (kanan) (simulasi dengan data sintetis)](figures/s_feature_space.png){style="max-height:60mm"}

SVM-RBF mencapai akurasi 96,4% dan LR 94,3% pada 750 segmen uji, atau 27 dan 43 kesalahan. SVM-RBF unggul 2,1 poin persentase karena *kernel* RBF membentuk *decision boundary* yang melengkung, sedangkan LR terbatas pada batas yang lurus. Kesalahan kedua model terjadi di antara tingkat keparahan pada lokasi kerusakan yang sama, bukan antarlokasi kerusakan. Bagi pabrik, artinya lokasi kerusakan hampir selalu benar walaupun tingkat keparahannya kadang tertukar.

Akurasi ini lebih rendah daripada model *deep learning*. Keunggulan SVM dan LR ada pada biaya dan pada kemudahan dipindahkan ke mesin lain, yang diuji pada Subbab 3.5.

### Alasan digabung

SVM dan LR dipasangkan dengan SHAP KernelExplainer. Model memberi label, dan SHAP menunjukkan *feature* mana yang mendorong label itu, misalnya kurtosis yang naik, dalam bahasa yang sudah dikenal analis. Kedua model juga dipakai berdampingan karena kelebihannya berbeda: SVM-RBF lebih akurat, sedangkan LR memberi penjelasan linear yang lebih mudah dibaca.

Di dalam sistem, keduanya berperan sebagai pemilah pertama. Model memeriksa setiap rekaman dan memutuskan apakah ada anomali. Bila tidak ada, rekaman cukup disimpan; bila ada, rekaman diteruskan ke model yang lebih berat.

## 3.2 *Decision Tree*, *Random Forest*, dan XGBoost

### Data asal

*Decision Tree* (DT) lahir pada data tabular, dari kebutuhan membuat aturan keputusan yang dapat dibaca manusia: "jika nilai ini lebih besar dari ambang, ke cabang kiri"†. *Random Forest* (RF) dan XGBoost menggabungkan banyak *tree* agar lebih akurat dan menjadi andalan pada data tabular di banyak industri†. Di manufaktur, Ayvaz dan Alpay (2021) membandingkan sejumlah algoritma pada data IoT *real-time* dari *production line*, dan RF serta XGBoost memberi kinerja terbaik.

Gambar 13 membandingkan bentuk keputusan ketiganya pada data yang sama. DT menghasilkan anak tangga yang kasar karena setiap cabang memotong *feature space* secara tegak lurus. RF merata-ratakan banyak *tree* sehingga tangganya lebih halus. XGBoost menumpuk banyak *tree* kecil, dan setiap *tree* baru memperbaiki kesalahan *tree* sebelumnya.

![Gambar 13 Permukaan peluang rusak dari *Decision Tree*, *Random Forest*, dan *boosting*; XGBoost diwakili *gradient boosting* yang prinsipnya sama (ilustrasi konseptual dengan data sintetis)](figures/tree_models.png)

### Alasan dipakai

Aturan *tree* dapat dicetak dan diperiksa oleh insinyur perawatan, misalnya untuk melihat ambang kurtosis yang dipakai model. Pada *bearing*, *tree ensemble* sudah dipakai untuk diagnosis sekaligus analisis *feature importance* (Alhams dkk., 2024). Penjelasannya menjadi lebih cepat dan tepat setelah Lundberg dkk. (2020) mengembangkan TreeExplainer, varian SHAP yang menghitung kontribusi *feature* langsung dari struktur *tree*.

### Alasan tetap bekerja

Algoritma berbasis *tree* membaca tabel sembilan *feature* yang sama dengan SVM dan LR, sehingga bentuk datanya sudah sesuai. Cara kerjanya juga cocok dengan sifat *feature* itu. Kerusakan menggeser nilai *feature* melewati batas tertentu, dan *tree* bekerja dengan memotong *feature space* pada batas seperti itu.

DT mencapai akurasi 92,40%, RF 95,8%, dan XGBoost 97,1%. XGBoost menjadi model klasik terbaik karena *boosting* memusatkan setiap *tree* baru pada segmen yang masih salah diklasifikasikan. Di antara lima model yang diuji dengan protokol yang sama, urutannya adalah XGBoost, SVM-RBF, RF, LR, lalu DT.

### Alasan digabung

RF dan XGBoost sendiri adalah gabungan. Satu *tree* mudah dibaca tetapi kasar. Dengan menggabungkan banyak *tree*, akurasi naik 3,4 poin persentase pada RF dan 4,7 poin pada XGBoost dibandingkan satu DT. Harga yang dibayar adalah keterbacaan, karena ratusan *tree* tidak lagi dapat dibaca satu per satu.

Karena itu RF dan XGBoost dipasangkan dengan SHAP TreeExplainer, yang mengembalikan penjelasan per *feature* secara eksak dan cepat. Pasangan ini cocok untuk server lokal tanpa GPU. Bagi pabrik yang harus mempertanggungjawabkan keputusan perawatan kepada auditor, aturan yang dapat diaudit sering lebih berharga daripada tambahan satu atau dua persen akurasi.

## 3.3 CNN dan WDCNN

### Data asal

*Convolutional neural network* (CNN) berkembang pesat di bidang pengenalan citra. He dkk. (2016) memperkenalkan *residual connection* (ResNet) yang memungkinkan jaringan sangat dalam dilatih tanpa kehilangan sinyal pembelajaran. Data asalnya adalah citra, yaitu kisi piksel dua dimensi, dan *kernel* kecil digeser ke seluruh citra untuk mencari pola lokal seperti tepi objek.

Peminjaman ke *bearing* berlangsung dalam dua cara. Wen dkk. (2020) mengubah sinyal vibrasi menjadi citra dua dimensi agar dapat dibaca ResNet-50. Guo dkk. (2016) mengubah CNN menjadi satu dimensi agar langsung membaca *raw signal* CWRU. WDCNN (Zhang dkk., 2017) melanjutkan cara kedua dan termasuk sedikit arsitektur yang sejak awal dirancang untuk sinyal vibrasi, dengan CWRU sebagai data ujinya.

### Alasan dipakai

Model klasik bergantung pada sembilan *feature* yang dipilih manusia. Bila *feature* itu tidak menangkap suatu pola, model tidak dapat mempelajarinya. CNN mempelajari *feature* sendiri dari *raw signal*, sehingga tahap rekayasa *feature* untuk setiap mesin tidak diperlukan. Alasan kedua, *raw signal* menyimpan bentuk impuls kerusakan yang hilang ketika segmen diringkas menjadi sembilan angka.

### Alasan tetap bekerja

Impuls kerusakan adalah pola lokal, seperti tepi pada citra. Impuls dapat muncul di posisi mana pun di dalam segmen, bergantung pada saat perekaman dimulai. *Kernel* yang digeser sepanjang sinyal mengenali pola yang sama di posisi mana pun pola itu muncul (Gambar 14), dan sifat ini sama dengan yang membuat CNN berhasil pada citra.

![Gambar 14 *Kernel* 3 × 3 pada citra menemukan tepi objek; *kernel* 64 titik pada *raw signal* menemukan impuls (simulasi dengan data sintetis)](figures/s_kernel_image_signal.png){style="max-height:58mm"}

Penyesuaian utamanya ada pada lebar *kernel*. Pada citra, *kernel* berukuran 3 × 3 piksel sudah cukup. Pada vibrasi, *layer* pertama WDCNN memakai *kernel* selebar 64 titik yang bergeser 16 titik setiap kali, cukup lebar untuk mencakup satu impuls dan meredam *noise* sebelum *layer* berikutnya mencari pola. Ablasi di disertasi ini mendukung pilihan itu. Ketika *kernel* pertama dipersempit menjadi 3 titik, akurasi turun dari 99,73% menjadi 98,93% dan jumlah parameter naik dari 60.710 menjadi 443.734.

Gambar 15 menggambarkan alur kerja WDCNN. *Raw signal* sepanjang 2.048 titik dibaca oleh *kernel* lebar, lalu diperas berulang kali oleh *convolution* dan *pooling* sehingga sinyal makin pendek tetapi makin kaya pola. *Layer* terakhir mengubah pola itu menjadi peluang untuk sepuluh kelas.

![Gambar 15 Alur WDCNN dari *raw signal* sampai sepuluh kelas; ukuran blok tidak berskala (gambaran skematis)](figures/wdcnn_blocks.png){style="max-height:62mm"}

WDCNN mencapai akurasi 99,87%, yaitu 749 dari 750 segmen uji benar, dengan *macro F1* 0,997 (Suharto dkk., 2026). Angka ini diperoleh dengan pembagian data temporal. Pada pembagian acak yang sama dengan model klasik, WDCNN mencapai 99,7% ± 0,2% dari tiga *seed*, sehingga keunggulannya atas XGBoost (97,1%) tetap tampak pada protokol yang setara (Gambar 16).

![Gambar 16 Akurasi uji enam model diagnosis pada sepuluh kelas CWRU (sumber: Tabel IV.1, IV.2, dan IV.6 naskah V23)](figures/s_diag_accuracy.png){style="max-height:56mm"}

### Alasan digabung

Harga yang dibayar WDCNN adalah keterbacaan dan biaya. Sebanyak 60.710 parameternya tidak dapat dibaca seperti aturan *tree*, dan inferensinya memerlukan komputasi yang lebih besar daripada SVM. Karena itu WDCNN dipasangkan dengan dua hal. Di depannya, model ringan memilah rekaman sehingga WDCNN hanya memproses segmen yang dicurigai. Di belakangnya, lapisan penjelas memeriksa bagian sinyal yang menjadi dasar keputusan. Lapisan penjelas itu dibahas pada subbab berikutnya.

## 3.4 SHAP dan *Fault Signature Maps*

### Data asal

SHAP (Lundberg dan Lee, 2017) membagi sebuah prediksi menjadi sumbangan setiap *input*, dengan prinsip pembagian yang adil dari teori permainan. Kerangka ini bersifat umum dan dapat dipakai pada model apa pun dengan varian yang sesuai. Metode lain lahir di bidang citra: *saliency map* (Simonyan dkk., 2014) dan Grad-CAM (Selvaraju dkk., 2017) menandai piksel yang paling memengaruhi keputusan jaringan.

Bidang medis menjadi contoh terdekat untuk sinyal satu dimensi. Pada analisis EKG, *attribution map* dipakai untuk memeriksa bagian denyut jantung yang menjadi dasar keputusan model (Strodthoff dkk., 2021). Situasinya mirip dengan pabrik: dokter tidak akan menerima diagnosis aritmia dari model yang tidak dapat menunjukkan alasannya, dan analis vibrasi pun demikian.

### Alasan dipakai

Akurasi 99,87% belum menjawab apakah model membaca tanda kerusakan atau membaca hal lain yang kebetulan berbeda antarkelas, misalnya tingkat *noise* rekaman. Pada *bearing*, SHAP sudah dipakai untuk memeringkat *feature* statistik (Santos dkk., 2024), Grad-CAM untuk menandai bagian sinyal (Lin dan Jhang, 2021), dan CAM pada spektrogram dengan bantuan pengetahuan fisika (Jeon dkk., 2025). Herwig dan Borghesani (2023) mengkaji penjelasan jaringan yang membaca sinyal diagnostik mentah.

Semua studi itu berhenti pada salah satu dari dua titik. Ada yang menjelaskan pada tingkat *feature* agregat, sehingga tidak tampak bagian sinyal mana yang dipakai. Ada juga yang menghasilkan peta per sinyal yang dibaca secara visual tanpa ukuran kuantitatif. *Gap* ini diisi *Fault Signature Maps* (FSM), kerangka yang dikembangkan dalam disertasi ini di atas SHAP DeepExplainer (Suharto dkk., 2026).

### Alasan tetap bekerja

*Attribution* dihitung per titik *input*, apa pun bentuk *input*-nya. Pada citra, hasilnya adalah nilai per piksel. Pada *raw signal*, hasilnya adalah nilai per titik sinyal, sepanjang 2.048 titik (Gambar 17). Tidak ada bagian metode yang bergantung pada data berupa citra.

![Gambar 17 *Attribution* pada citra menandai piksel; pada *raw signal* menandai titik sinyal (ilustrasi dengan data sintetis)](figures/s_saliency_pair.png){style="max-height:42mm"}

Kelemahannya, penjelasan untuk satu sinyal berisik dan sulit dibaca. FSM mengatasinya dengan mengumpulkan penjelasan dari banyak sinyal pada kelas yang sama, lalu meratakannya menjadi satu *fingerprint* per jenis kerusakan. Pada Gambar 18, garis abu-abu adalah penjelasan SHAP untuk tujuh sinyal uji kelas *outer race*. Setelah dirata-ratakan, puncak acak saling meniadakan dan yang tersisa adalah pola yang konsisten.

![Gambar 18 Penjelasan SHAP dari banyak sinyal dirata-ratakan menjadi satu *Fault Signature Map* per kelas (ilustrasi konseptual dengan data sintetis)](figures/fsm_waterfall.png){style="max-height:58mm"}

Hal yang membuat FSM lebih baik daripada peta per sinyal adalah ukurannya. *Fingerprint* diuji dengan tiga metrik. Stabilitas memeriksa apakah *fingerprint* tetap sama bila data uji dibelah dua; nilainya 0,940. *Discriminability* memeriksa seberapa berbeda *fingerprint* antarkelas; nilainya 0,216, masih rendah. Monotonisitas memeriksa berapa bagian sinyal yang *fingerprint*-nya menguat seiring tingkat keparahan; porsinya paling besar pada kerusakan *ball*, yaitu 17,6% dari 2.048 titik.

Gambar 19 menjelaskan mengapa *discriminability*-nya rendah. Setiap kelas punya puncak yang khas, tetapi semua kelas berbagi pola latar yang sama, digambarkan dengan garis putus-putus. Karena pola latar ini menempati sebagian besar dari 2.048 titik, *fingerprint* antarkelas tampak mirip bila dibandingkan secara keseluruhan.

![Gambar 19 *Fingerprint* empat kelompok kelas: puncak khas tiap kelas di atas pola latar yang sama (ilustrasi konseptual dengan data sintetis)](figures/fsm_classes.png){style="max-height:54mm"}

### Alasan digabung

WDCNN menjawab apa yang rusak, dan FSM menjawab dari bagian sinyal mana jawaban itu diambil. Gabungan keduanya menghasilkan dua temuan yang tidak dapat diperoleh dari akurasi saja. Temuan pertama, puncak *fingerprint* tidak berulang pada jarak BPFO atau BPFI, tetapi mengikuti bentuk impuls kerusakan. WDCNN mengenali kerusakan dari bentuk benturan, bukan dari jarak antarbenturan seperti yang dilakukan analis.

Temuan kedua menyangkut desain model. Menghapus BatchNorm menaikkan *discriminability* dari 0,315 menjadi 0,735 dengan penurunan akurasi 3,60 poin persentase (Gambar 20). Desain model ternyata memengaruhi seberapa mudah model dijelaskan, dan pilihan ini dapat dibuat sadar oleh perancang sistem.

![Gambar 20 Tiga varian WDCNN: akurasi dan *discriminability* FSM bergerak berlawanan arah (sumber: Tabel IV.5 naskah V23)](figures/s_bn_tradeoff.png){style="max-height:34mm"}

Di pabrik, FSM berfungsi sebagai pemeriksa. Bila WDCNN menyatakan ada kerusakan *outer race*, FSM memeriksa apakah pola sinyal yang menjadi dasar keputusan sesuai dengan morfologi impuls kerusakan. Bila tidak sesuai, keputusan tidak langsung dipakai; analis memverifikasinya dengan *envelope spectrum*.

## 3.5 Uji di Mesin *Grinding* PT SKF Indonesia

Di Cikarang, PT SKF Indonesia menggerinda *outer ring* pada mesin *grinding* OR-1 dan OR-2, yang *spindle*-nya berputar di atas *bearing* dan dipantau sensor vibrasi melalui unit akuisisi SKF IMx-8. Model SVM-RBF yang dilatih pada CWRU diterapkan langsung pada rekaman *spindle* kedua mesin itu tanpa pelatihan ulang dan tanpa penyetelan ulang. Label yang dihasilkan konsisten dengan pengamatan tim *maintenance* PT SKF Indonesia, baik pada rekaman yang dikategorikan normal maupun pada rekaman dengan tanda keausan dini.

Hasil ini bersifat kualitatif, dan naskah menyebut tiga keterbatasannya. Beban dan geometri mesin OR-1 dan OR-2 berbeda dengan *test rig* CWRU. Label SKF ditetapkan dari pengamatan operasional, bukan dari *seeded fault*. Volume rekamannya juga terlalu kecil untuk inferensi statistik. Meski begitu, hasil ini mendukung penempatan model berbasis *kernel* di *edge*: model termurah ternyata paling mudah dipindahkan ke lingkungan *production*.

::: {.jawab}
**Versi singkat.** SVM, LR, dan algoritma berbasis *tree* lahir pada tabel angka, dan tetap bekerja karena setiap segmen vibrasi diringkas menjadi sembilan *feature*. CNN lahir pada citra, dan tetap bekerja karena impuls kerusakan adalah pola lokal seperti tepi objek. WDCNN paling akurat (99,87%), tetapi paling sulit dibaca, sehingga dipasangkan dengan SHAP dan FSM. FSM menunjukkan bahwa WDCNN membaca bentuk impuls, bukan periodisitas BPFx.
:::

# Bab 4. Prognosis: Kapan Harus Bertindak?

Mengetahui jenis kerusakan belum cukup untuk menjadwalkan perawatan. Pada sebuah *ball mill* pabrik semen, retakan pada *bull gear* baru diketahui setelah roda gigi itu gagal, dan *spare part*-nya baru tiba 26 minggu kemudian, sehingga kerugian produksi ditaksir mencapai 26 juta dolar AS (SKF Group, 2017). Bila pabrik tahu sebuah *bearing* masih punya sisa umur tiga minggu, *spare part* dapat dipesan dan penggantian dapat dimasukkan ke *planned shutdown*. Sisa umur inilah yang disebut *remaining useful life* (RUL).

## 4.1 Bentuk Data Prognosis

Prognosis bukan bidang yang lahir dari pabrik *bearing*. Komunitasnya banyak dibentuk oleh dunia penerbangan†, dengan dataset simulasi degradasi mesin pesawat sampai rusak (Saxena dkk., 2008). Pendekatan statistiknya datang dari bidang lain lagi. ARIMA (Box dan Jenkins, 1976) dikembangkan untuk peramalan deret waktu†, dan model *proportional hazards* (Cox, 1972) lahir dari analisis tabel kehidupan†. Keduanya mengasumsikan pola yang stabil dan proporsional, asumsi yang sering tidak terpenuhi oleh sinyal degradasi *bearing* yang tidak linear.

Untuk *bearing*, datanya berasal dari kompetisi IEEE PHM 2012 (Nectoux dkk., 2012) dan dataset XJTU-SY (Wang dkk., 2020). Disertasi ini meringkas setiap rekaman menjadi HI 36 dimensi, lalu melatih model untuk memperkirakan fraksi RUL yang turun dari 1 (*bearing* baru) sampai 0 (*end-of-life*). Gambar 21 memperlihatkan bentuk datanya. Pada awal umur, ke-36 *feature* HI hampir datar. Menjelang kerusakan, *feature* satu per satu mulai naik pada waktu yang berbeda.

![Gambar 21 Ke-36 *feature* HI sepanjang umur *bearing* dan target fraksi RUL (ilustrasi konseptual dengan data sintetis)](figures/hi_surface.png){style="max-height:66mm"}

Model prognosis tidak membaca satu rekaman saja, tetapi *window* berisi 64 atau 32 rekaman terakhir. Di sinilah letak kemiripan dengan bahasa (Gambar 22). Pada model bahasa, setiap kata diubah menjadi satu vektor, dan model membaca urutan vektor itu. Pada prognosis, setiap rekaman diubah menjadi satu vektor HI, dan model membaca urutan vektor itu. Bagi model, keduanya adalah *sequence* vektor. Kesamaan bentuk inilah yang membuat arsitektur dari riset bahasa dapat dipakai untuk riwayat *bearing*.

![Gambar 22 Kalimat dan riwayat *bearing* sama-sama dibaca model sebagai *sequence* vektor (gambaran skematis)](figures/s_sequence_pair.png){style="max-height:56mm"}

## 4.2 LSTM dan Transformer

### Data asal

LSTM (Hochreiter dan Schmidhuber, 1997) dikembangkan untuk persoalan *sequence* umum, dengan uji awal pada tugas *sequence* sintetis. Pada tugas seperti itu, model harus mengingat satu nilai di awal *sequence* untuk menjawab pertanyaan di akhir. Transformer (Vaswani dkk., 2017) lahir untuk penerjemahan mesin, dengan pasangan kalimat sebagai datanya.

### Alasan dipakai

Keunggulan LSTM adalah *gate* yang mengatur informasi mana yang disimpan dan mana yang dilupakan. Prognosis membutuhkan kemampuan itu karena tanda awal degradasi muncul jauh sebelum kerusakan. LSTM kemudian menjadi arsitektur rekuren yang dominan dalam prognosis *bearing*, termasuk dalam kombinasi dengan CNN dan *attention* (Luo dan Zhang, 2022). Transformer menawarkan hal lain, yaitu melihat seluruh konteks sekaligus.

### Alasan tidak dipakai sebagai *backbone*

Keduanya punya batas. Memori LSTM berupa vektor yang kapasitasnya terbatas, dan *gate* sigmoidnya mudah jenuh. Biaya Transformer naik kuadratik terhadap *sequence length* (Tay dkk., 2021), yang menjadi hambatan pada riwayat degradasi yang panjang. Mamba dan xLSTM mengatasi kedua batas itu dari sudut yang berbeda, sehingga keduanya dipilih sebagai blok *backbone*. Varian berbasis Transformer tetap ikut diuji dalam *pre-screening* sebagai pembanding.

## 4.3 Mamba

### Data asal

Mamba (Gu dan Dao, 2023) dikembangkan untuk memodelkan *sequence* panjang pada bahasa, DNA, dan audio. Ketiganya memiliki sifat yang sama: *sequence*-nya sangat panjang, dan hanya sebagian kecil isinya yang menentukan jawaban.

### Alasan dipakai

Riwayat *bearing* memiliki sifat yang sama. Sebagian besar umur *bearing* berada pada fase sehat dengan *feature* HI yang hampir datar, dan informasi tentang degradasi terkumpul pada sebagian kecil rekaman. Mamba mulai dibawa ke prediksi RUL *bearing* oleh Zhang dkk. (2025) dan Liu dkk. (2025). Kedua studi itu masih berfokus pada akurasi dan belum memeriksa apa yang disimpan model di dalamnya.

### Alasan tetap bekerja

Dua sifat Mamba cocok dengan data degradasi. Sifat pertama adalah seleksi. Parameter yang mengatur pembaruan *state* dihitung dari *input* pada setiap *time step*, sehingga model dapat memilih rekaman mana yang disimpan dan mana yang diabaikan. Gambar 23 memperlihatkan akibatnya. *State* tanpa seleksi ikut naik pada setiap lonjakan sesaat, sedangkan *state* selektif hampir tidak terpengaruh dan baru mengikuti *input* ketika degradasi dimulai.

![Gambar 23 *State* selektif mengabaikan lonjakan sesaat dan mengikuti degradasi; Δ adalah besar pembaruan *state* yang dihitung dari *input* (simulasi dengan data sintetis)](figures/s_selective_state.png){style="max-height:62mm"}

Sifat kedua adalah biaya. Biaya Mamba naik linear terhadap *sequence length*, sedangkan biaya Transformer naik kuadratik. Bila *sequence length* naik 16 kali, dari 64 menjadi 1.024 *time step*, biaya Transformer naik sekitar 256 kali dan biaya Mamba hanya 16 kali (Gambar 24). Bagi pabrik, artinya riwayat panjang dari banyak *bearing* dapat diproses tanpa server yang mahal.

![Gambar 24 Kenaikan biaya komputasi Transformer dan Mamba terhadap *sequence length* (ilustrasi orde biaya, bukan hasil pengukuran)](figures/cost_transformer_mamba.png){style="max-height:58mm"}

Pada *pre-screening*, model yang hanya berisi blok Mamba menempati peringkat kedua dari dua belas arsitektur di PHM2012 dengan RMSE 0,188. Di XJTU-SY, RMSE-nya 0,256, termasuk kelompok bawah. Mamba saja kuat pada satu dataset, tetapi tidak pada keduanya.

### Alasan digabung

Mamba meringkas seluruh riwayat ke dalam satu *state* yang padat. Ringkasan itu efisien, tetapi detail yang presisi dapat hilang. Kekurangan ini diisi oleh xLSTM, yang dibahas pada subbab berikutnya.

## 4.4 xLSTM

### Data asal

xLSTM (Beck dkk., 2024) adalah upaya tim pencipta LSTM untuk menghidupkan kembali LSTM pada skala model bahasa modern. Data asalnya adalah bahasa, audio, dan *sequence* panjang.

### Alasan dipakai

LSTM sudah terbukti pada prognosis *bearing*, dan xLSTM memperbaiki dua batas LSTM yang disebut pada Subbab 4.2. Penerapan xLSTM pada prognosis *bearing* masih sangat terbatas ketika disertasi ini disusun, sehingga pemakaiannya juga mengisi kekosongan di literatur.

### Alasan tetap bekerja

Perubahan pertama adalah *exponential gating*. *Gate* sigmoid pada LSTM berhenti di nilai 1, sehingga model sulit memberi penekanan lebih besar pada informasi baru yang penting. *Gate* eksponensial tidak berhenti di 1 (Gambar 25a). Pada data degradasi, kemampuan ini berguna ketika rekaman yang menandai awal kerusakan harus menimpa ringkasan fase sehat yang sudah lama tersimpan.

Perubahan kedua adalah *matrix memory* pada sel mLSTM. Memori LSTM berupa vektor berisi d nilai, sedangkan memori mLSTM berupa matriks berisi d × d nilai (Gambar 25b dan 25c). Kapasitas yang lebih besar ini memungkinkan model menyimpan hubungan antar-*feature* HI, bukan hanya nilai setiap *feature*.

![Gambar 25 Dua perubahan xLSTM terhadap LSTM: *gate* eksponensial yang tidak jenuh dan memori berbentuk matriks (gambaran skematis)](figures/s_xlstm_gate_memory.png){style="max-height:48mm"}

Pada *pre-screening*, model yang hanya berisi xLSTM mencapai RMSE 0,223 di PHM2012 dan 0,239 di XJTU-SY, terbaik kedua di XJTU-SY. Hasilnya lebih merata di kedua dataset daripada model yang hanya berisi Mamba.

### Alasan digabung

mLSTM menyimpan asosiasi dengan presisi, tetapi lebih mahal daripada Mamba. Kelebihan dan kekurangannya berkebalikan dengan Mamba. Karena itu xLSTM dipakai dalam dua gabungan: dengan Mamba pada *backbone* pertama, dan sebagai *front-end* N-BEATS pada *backbone* kedua.

## 4.5 Mamba-xLSTM-Net

### Susunan

Mamba-xLSTM-Net menyusun blok Mamba dan sel mLSTM dalam tiga pasang. Vektor HI 36 dimensi lebih dulu diubah ke dimensi model, lalu dibaca kedua jenis blok. *Output* keduanya disatukan oleh *gated fusion*, yaitu *weights* yang dipelajari model untuk menimbang kedua cabang. Model ini memiliki sekitar 898.000 parameter pada PHM2012 dan 811.000 pada XJTU-SY.

Gambar 26 memperlihatkan cara *gated fusion* bekerja. Cabang Mamba menghasilkan kurva yang halus, dan cabang mLSTM menangkap detail yang lebih rapat. Pita berwarna menunjukkan nilai *gate* pada setiap *time step*: makin jingga, makin besar *weights* untuk cabang Mamba. Cara ini mirip dua analis dengan keahlian berbeda yang pendapatnya ditimbang oleh seorang supervisor.

![Gambar 26 *Gated fusion* pada Mamba-xLSTM-Net: dua cabang dicampur dengan *weights* yang berubah setiap *time step* (ilustrasi konseptual dengan data sintetis)](figures/gated_fusion.png){style="max-height:62mm"}

### Alasan digabung

Kedua blok saling mengisi. Mamba menilai relevansi setiap rekaman secara dinamis, sehingga perubahan kecil yang terjadi jauh di awal degradasi tetap menyumbang pada prediksi. mLSTM menjaga memori yang presisi melalui *matrix memory*. Satu blok memberi efisiensi pada konteks panjang, dan blok lain memberi ketelitian.

### Hasil gabungan

Hasilnya perlu dibaca dengan jujur. Gambar 27 membandingkan gabungan dengan kedua bagiannya pada *pre-screening* 30 *epoch*. Di XJTU-SY, gabungan menjadi yang terbaik dari dua belas arsitektur dengan RMSE 0,231, lebih baik daripada Mamba saja (0,256) dan xLSTM saja (0,239). Di PHM2012, gabungan justru lebih buruk daripada kedua bagiannya, dengan RMSE 0,266.

![Gambar 27 RMSE gabungan Mamba dan xLSTM dibandingkan dengan masing-masing bagiannya pada *pre-screening* (sumber: Tabel V.7 naskah V23)](figures/s_combine_parts.png){style="max-height:52mm"}

*Pre-screening* hanya memakai 30 *epoch* dan satu *seed*, sehingga peringkatnya bersifat indikatif. Pada pelatihan penuh 75 *epoch* dengan tiga *seed*, *checkpoint* terbaik Mamba-xLSTM-Net di PHM2012 baru muncul pada *epoch* ke-71, 68, dan 69. Model gabungan ini memanfaatkan seluruh anggaran pelatihan, dan RMSE-nya di PHM2012 menjadi 0,242 ± 0,020. Di XJTU-SY, RMSE-nya 0,213 ± 0,056, terbaik di antara tiga *backbone* akhir tetapi dengan simpangan antar-*seed* terbesar.

Kesimpulan yang aman adalah bahwa gabungan Mamba dan xLSTM unggul di XJTU-SY, tetapi tidak otomatis lebih baik pada setiap dataset. Hal ini menjadi salah satu alasan disertasi memakai tiga *backbone*, bukan satu.

## 4.6 N-BEATS-xLSTM-RUL

### Data asal

N-BEATS (Oreshkin dkk., 2020) adalah arsitektur peramalan deret waktu. Model ini memecah ramalan menjadi komponen yang dapat dibaca, yaitu *trend* dan *seasonality*. Data asalnya adalah deret waktu seperti penjualan bulanan, yang naik perlahan dan berulang setiap tahun†.

### Alasan dipakai

Kurva RUL juga memiliki bentuk yang dapat diuraikan. RUL turun perlahan sepanjang umur *bearing*, turun lebih cepat menjelang kerusakan, dan sesekali terganggu oleh kejutan. Model yang sejak awal mengetahui bentuk seperti ini tidak perlu mempelajarinya dari nol. Penjelasannya juga sudah tertanam dalam struktur model, bukan ditambahkan setelah model jadi.

### Alasan tetap bekerja

Strukturnya dipertahankan, dan basisnya diganti (Gambar 28). Komponen *trend* tetap ada, kali ini dengan polinomial Bernstein yang menangkap penurunan RUL jangka panjang. Komponen *seasonality* diganti dengan dua komponen yang dikenal insinyur perawatan. *Wear* memakai basis frekuensi karakteristik *bearing* untuk menangkap percepatan degradasi menjelang akhir umur. *Shock* memakai *wavelet* Gabor untuk merespons kenaikan amplitudo yang mendadak.

![Gambar 28 N-BEATS asli mengurai deret menjadi *trend* dan *seasonality*; N-BEATS-xLSTM-RUL mengurai RUL menjadi *trend*, *wear*, dan *shock* (ilustrasi konseptual dengan data sintetis)](figures/s_basis_origin.png){style="max-height:62mm"}

Keunggulannya adalah stabilitas. Karena bentuk kurva sudah dibatasi oleh basis, ruang solusi yang harus dijelajahi saat pelatihan menjadi lebih sempit, dan hasilnya hampir tidak bergantung pada inisialisasi acak. Simpangan RMSE antar-*seed* model ini paling kecil, yaitu ±0,007 di PHM2012 dan ±0,010 di XJTU-SY. RMSE-nya sendiri bukan yang terbaik, yaitu 0,269 dan 0,256.

### Alasan digabung

Basis N-BEATS hanya mengetahui bentuk kurva, tidak mengetahui riwayat yang sudah dibaca. Karena itu dua blok xLSTM dipasang di depannya sebagai *front-end*. xLSTM merangkum konteks *sequence*, dan rangkuman itu ikut menentukan besar setiap komponen basis. Satu bagian membawa ingatan, dan bagian lain membawa bentuk. Model ini memiliki 459.000 parameter.

## 4.7 SparseGate-TCN-RUL

### Data asal

*Temporal convolutional network* (TCN) berasal dari kajian *sequence modeling* umum (Bai dkk., 2018), dengan uji pada tugas *sequence* sintetis, musik, dan teks†. Gagasannya adalah membaca *sequence* dengan *convolution*, bukan dengan rekurensi.

### Alasan dipakai

TCN adalah pilihan paling ringan. Tanpa rekurensi, semua *time step* dapat dihitung bersamaan, sehingga inferensinya cepat. Dengan sekitar 249.000 parameter, SparseGate-TCN-RUL adalah *backbone* terkecil dan menjadi kandidat untuk perangkat dengan sumber daya terbatas.

### Alasan tetap bekerja

TCN memakai *dilated causal convolution*. Empat *layer* membaca waktu dengan jarak lompatan 1, 2, 4, dan 8 *time step*, sehingga *receptive field* satu *output* terakhir mencakup seluruh *window* tanpa pernah melihat masa depan (Gambar 29). Sifat kausal ini sesuai dengan prognosis, karena perkiraan hanya boleh memakai rekaman yang sudah ada.

![Gambar 29 *Sparse gate* memilih sedikit *feature* HI, lalu TCN dengan *dilation* bertingkat membaca riwayatnya (gambaran skematis)](figures/tcn_dilation.png){style="max-height:66mm"}

Pada PHM2012, model ini mencatat RMSE terbaik di antara tiga *backbone* akhir, yaitu 0,226 ± 0,030, dengan R² 0,338. Di XJTU-SY, RMSE-nya 0,216 ± 0,011, hampir sama dengan Mamba-xLSTM-Net (0,213) dengan parameter kurang dari sepertiganya.

### Alasan digabung

TCN dipasangkan dengan dua bagian. Di depannya, *sparse feature gate* memberi *weights* antara 0 dan 1 untuk setiap *feature* HI dan mendorong sebagian besar *weights* itu mendekati nol. *Feature* yang kurang relevan praktis tidak diteruskan, sehingga model kecil tidak dibebani 36 *feature* sekaligus. Cabang *cross-feature attention* melengkapinya dengan hubungan antar-*feature*.

Di belakangnya, *quantile head* memberi *prediction interval*, bukan hanya satu angka. Pada Gambar 30, sebaran perkiraan lebar pada awal umur karena masa depan masih tidak pasti, lalu menyempit menjelang kerusakan. Pabrik dapat memakai batas bawah P5 untuk keputusan yang berhati-hati, misalnya memesan *spare part* lebih awal.

![Gambar 30 *Prediction interval* P5 sampai P95 dan median P50 dari *quantile head* yang menyempit menjelang kerusakan (ilustrasi konseptual dengan data sintetis)](figures/quantile_band.png){style="max-height:60mm"}

## 4.8 Tiga *Backbone*, Bukan Satu

Sebelum memilih, dua belas arsitektur diuji dalam *pre-screening* (Gambar 31). Hasilnya tidak menunjukkan satu pemenang. N-BEATS-RUL terbaik di PHM2012 dengan RMSE 0,180, sedangkan Mamba-xLSTM-Net terbaik di XJTU-SY tetapi hanya peringkat kesepuluh di PHM2012. Rentang RMSE di XJTU-SY juga jauh lebih sempit, yaitu 0,231–0,268, dibandingkan 0,180–0,280 di PHM2012.

![Gambar 31 RMSE dua belas arsitektur pada *pre-screening*; tiga *backbone* yang dipilih ditandai (sumber: Tabel V.7 naskah V23)](figures/s_prescreen.png){style="max-height:74mm"}

Karena itu, ketiga *backbone* tidak dipilih berdasarkan peringkat RMSE. Ketiganya dipilih untuk mewakili tiga *inductive bias* yang berbeda, yaitu gabungan *state space model* dan memori rekuren, *basis block* yang terstruktur, dan *convolution* dengan *gate*. Ketiganya juga mewakili tiga ukuran model, dari sekitar 249.000 sampai 898.000 parameter.

Gambar 32 merangkum hasil akhirnya setelah 75 *epoch* dan tiga *seed*. Setiap *backbone* unggul pada hal yang berbeda: SparseGate-TCN-RUL pada PHM2012 dan ukuran, Mamba-xLSTM-Net pada XJTU-SY, dan N-BEATS-xLSTM-RUL pada stabilitas.

![Gambar 32 RMSE tiga *backbone* akhir dengan simpangan antar-*seed* dan jumlah parameternya; titik putih adalah RMSE per *seed* di PHM2012 (sumber: Tabel V.1, V.3, V.4, dan V.5 naskah V23)](figures/s_final_backbones.png){style="max-height:54mm"}

Ketiganya tidak digabung menjadi satu *ensemble*. Ketiganya dipakai sebagai tiga saksi dengan cara berpikir yang berbeda. Tujuan utama Bab V naskah adalah menguji apakah informasi frekuensi *bearing* ditemukan di dalam model, dan temuan yang muncul di tiga arsitektur berbeda tidak bergantung pada satu desain.

Nilai R² ketiga *backbone* masih rendah, sekitar 0,08–0,36, dan hal ini perlu diakui terus terang di sidang. *Pre-screening* menunjukkan bahwa R² rendah dialami semua arsitektur di XJTU-SY, termasuk yang bernilai negatif. Sumbernya lebih banyak pada sifat dataset dan skema label yang turun lurus daripada pada satu arsitektur.

## 4.9 *Sparse Autoencoder*

### Data asal

Data asal *Sparse Autoencoder* (SAE) berbeda dari algoritma lain. SAE tidak membaca kalimat atau sinyal, tetapi membaca isi sebuah model, yaitu aktivasi di dalam jaringan. Model *deep learning* menyimpan banyak konsep dalam ruang yang sempit, sehingga satu neuron cenderung merespons banyak hal sekaligus (Elhage dkk., 2022). SAE mengurai campuran itu dengan memaksa hanya sedikit *feature* yang aktif pada satu waktu (Makhzani dan Frey, 2014).

Teknik ini menjadi terkenal di riset interpretabilitas model bahasa. Bricken dkk. (2023) dan Cunningham dkk. (2023) menemukan *feature* yang dapat ditafsirkan di dalam model bahasa, dan Templeton dkk. (2024) mengekstrak jutaan *feature* dari model bahasa berskala besar. Oublal dkk. (2026) kemudian membawa SAE ke model deret waktu, tetapi tanpa konsep fisik yang ditetapkan lebih dulu.

### Alasan dipakai

Model RUL memberi satu angka sisa umur, tetapi tidak menunjukkan dasar angka itu. SHAP dan FSM menjelaskan dari sisi *input*. Pada prognosis, *input*-nya adalah 36 *feature* HI yang sudah diringkas, sehingga penjelasan dari sisi *input* tidak menjawab apakah model menyimpan informasi tentang frekuensi kerusakan. Pertanyaan itu harus dijawab dari dalam model, dan SAE adalah alat untuk membaca isi model.

### Alasan tetap bekerja

Masalah yang diatasi SAE sama di kedua bidang, yaitu banyak konsep yang tercampur dalam sedikit neuron. *Hidden state* model RUL adalah vektor aktivasi, sama seperti aktivasi model bahasa, sehingga SAE dapat dipasang tanpa perubahan prinsip. SAE dipasang setelah model RUL selesai dilatih, dan model aslinya tidak berubah. *Hidden state* 128 dimensi diurai menjadi 1.024 *feature*, dan hanya 51 yang aktif pada satu waktu (Gambar 33).

![Gambar 33 *Hidden state* yang padat diurai SAE menjadi *feature* yang jarang aktif (ilustrasi konseptual dengan data sintetis)](figures/sae_sparse.png){style="max-height:60mm"}

Pada *bearing*, SAE bahkan bekerja lebih baik dalam satu hal, yaitu pengujian. Pada model bahasa, peneliti harus menebak konsep apa yang diwakili sebuah *feature*, misalnya dengan membaca kalimat tempat *feature* itu aktif. Pada *bearing*, konsep yang dicari sudah terdefinisi secara matematis, yaitu amplitudo BPFO, BPFI, BSF, dan FTF pada *envelope spectrum*. Setiap *feature* cukup dikorelasikan dengan amplitudo itu (Gambar 34).

![Gambar 34 Pada model bahasa, satu *feature* aktif pada satu konsep; pada model RUL, satu *feature* diuji terhadap satu besaran fisika (ilustrasi dengan data sintetis)](figures/s_sae_pair.png){style="max-height:62mm"}

Hasilnya kecil tetapi bukan kebetulan. Pada PHM2012, sekitar 2,3% *feature* berkorelasi dengan BPFI dan 2,0% dengan BPFO. Pada XJTU-SY, porsinya 1,5% untuk BPFI, 0,7% untuk BPFO, 1,6% untuk BSF, dan 0,2% untuk FTF. Semuanya signifikan dengan *p* < 0,001, sedangkan dua kontrol negatif memberi hasil nol atau mendekati nol (Gambar 35). Kontrol pertama memakai model dengan *weights* acak Xavier yang tidak pernah dilatih, dan kontrol kedua mengganti *hidden state* dengan Gaussian *noise*.

![Gambar 35 *Hit-rate* SAE-BPFx pada model terlatih dan dua kontrol negatif (sumber: hasil SAE-BPFx pada Bab V; kontrol digambar sebagai nol)](figures/sae_bpfx_hitrate.png){style="max-height:68mm"}

Klaim yang aman adalah bahwa *latent space* model *memuat* informasi frekuensi kerusakan *bearing*, bukan bahwa model *memahami* fisika. Sebagian besar kapasitas model menyimpan hal lain, misalnya tren umum degradasi.

### Alasan digabung

SAE dipasangkan dengan ketiga *backbone*, bukan dengan satu saja. Bila *feature* yang mengikuti BPFx hanya muncul pada satu arsitektur, temuan itu dapat berasal dari desain arsitektur tersebut. Karena muncul pada tiga arsitektur dengan *inductive bias* berbeda, temuan itu lebih mungkin berasal dari data degradasi sendiri.

Bagi pabrik, pasangan *backbone* dan SAE-BPFx adalah alat audit. Sebelum model prognosis dipercaya untuk menjadwalkan penggantian, insinyur dapat memeriksa apakah di dalam model ada bagian yang mengikuti frekuensi kerusakan *bearing*. Bila model dilatih ulang atau dipindahkan ke mesin lain, audit yang sama dapat diulang.

## 4.10 Uji di Mesin OR-1

Mamba-xLSTM-Net yang dilatih pada PHM2012 diuji pada data PT SKF Indonesia periode 1 April sampai 31 Agustus 2023, tanpa pelatihan ulang. Ada dua *channel*, yaitu Channel 1-01 di *non-drive end* dan Channel 3-02 di *drive end*. Data ekspor SKF Observer hanya berisi nilai tren, sehingga setiap titik tren direkonstruksi menjadi *pseudo-waveform* sebelum diolah dengan *pipeline* yang sama.

Pada Channel 1-01, trajektori mencakup 158 akuisisi dan fraksi RUL terakhir adalah 10,3%. Perkiraan *end-of-life* jatuh pada 31 Agustus 2023 pukul 07.34, sekitar satu hari dari kerusakan lapangan di akhir Agustus 2023. Kedua *channel* berakhir pada status kritis dengan selisih sekitar satu hari dari kerusakan.

Bacaan yang jujur juga perlu disampaikan. Kedua *channel* sudah berada di zona peringatan atau kritis sejak prediksi pertama, dan pada *drive end* status kritis muncul sekitar 40 hari sebelum kerusakan. Peringatan sedini itu belum dapat dibedakan dari alarm yang terlalu cepat. Ambang 40% dan 20% yang diturunkan dari dataset publik perlu dikalibrasi dengan data kerusakan dari mesin sasaran sebelum dipakai untuk menjadwalkan tindakan.

Satu angka di naskah perlu disiapkan jawabannya. Subbab V.5.3 menyebut Channel 1-01 mencakup 158 akuisisi, tetapi paragraf berikutnya menyebut penurunan terbesar pada akuisisi ke-225 untuk *channel* yang sama. Sebelum sidang, angka ini perlu dicocokkan dengan log *inference engine*.

::: {.jawab}
**Versi singkat.** Mamba, xLSTM, dan Transformer lahir pada bahasa, N-BEATS pada peramalan deret waktu, dan TCN pada *sequence modeling* umum. Semuanya tetap bekerja karena riwayat *bearing* dibentuk menjadi *sequence* vektor HI, sama seperti urutan kata. Tiga *backbone* masing-masing adalah gabungan: Mamba dengan mLSTM, xLSTM dengan N-BEATS, dan TCN dengan *sparse feature gate*. Tidak ada satu pemenang, sehingga ketiganya dipakai sebagai tiga saksi bagi SAE-BPFx.
:::

# Bab 5. Mengapa Digabung

Pertanyaan keempat muncul di setiap subbab sebelumnya, dan jawabannya berpola sama: setiap algoritma punya satu kelemahan yang ditutup oleh pasangannya. Disertasi ini menggabungkan algoritma pada empat tingkat, dari bagian dalam satu model sampai keputusan perawatan.

::: {.compact}
| Tingkat | Yang digabung | Kelemahan yang ditutup | Bukti |
|---|---|---|---|
| Blok di dalam satu model | Mamba dengan mLSTM; xLSTM dengan N-BEATS; TCN dengan *sparse feature gate* | Mamba efisien tetapi meringkas; mLSTM presisi tetapi mahal; N-BEATS tahu bentuk tetapi tidak tahu riwayat | RMSE terbaik di XJTU-SY (0,213); simpangan antar-*seed* terkecil (±0,007) |
| Model dengan penjelasnya | SVM dan LR dengan SHAP; WDCNN dengan FSM; *backbone* RUL dengan SAE-BPFx | Model akurat tetapi tidak menunjukkan alasannya | WDCNN membaca bentuk impuls; *latent space* memuat BPFx (*p* < 0,001) |
| Model ringan dengan model berat | SVM dan LR di *edge*, WDCNN di *gateway*, *backbone* RUL di *cloud* | Model akurat terlalu mahal untuk setiap rekaman | Akurasi 94,3–96,4% dengan sembilan angka; 99,87% dengan 60.710 parameter |
| Diagnosis dengan prognosis | Jenis kerusakan dengan sisa umur | Diagnosis tidak memberi waktu; prognosis tidak memberi jenis tindakan | Aturan keputusan pada Tabel V.11 naskah |
:::

## Blok di Dalam Satu Model

Ketiga *backbone* RUL adalah gabungan blok dari bidang yang berbeda. Polanya sudah dibahas pada Subbab 4.5 sampai 4.7: satu blok membawa kemampuan, dan blok lain menutup kelemahannya. Gabungan ini tidak selalu menang. Di PHM2012, gabungan Mamba dan xLSTM kalah dari SparseGate-TCN-RUL yang jauh lebih kecil. Karena itu naskah tidak menyatakan satu *backbone* terbaik, tetapi memetakan setiap *backbone* ke kebutuhan yang berbeda.

## Model dengan Penjelasnya

Gabungan ini adalah inti disertasi. Setiap model dipasangkan dengan penjelas yang sesuai dengan bentuk datanya. Model pada tabel *feature* dijelaskan per *feature* oleh SHAP. Model pada *raw signal* dijelaskan per titik sinyal oleh FSM. Model pada *sequence* HI dijelaskan dari dalam oleh SAE-BPFx, karena *input*-nya sudah berupa ringkasan.

Pasangan ini mengubah apa yang dapat dinyatakan di sidang. Tanpa penjelas, klaimnya hanya "model ini akurat". Dengan penjelas, klaimnya menjadi "model ini akurat, dan bagian yang dibacanya sesuai dengan fisika *bearing*", atau sebaliknya bila tidak sesuai. Temuan tentang BatchNorm pada Subbab 3.4 adalah contoh hal yang hanya terlihat ketika model dan penjelasnya diperiksa bersama.

## Model Ringan dengan Model Berat

Tidak ada satu model yang unggul pada semua kebutuhan. Model paling akurat membutuhkan komputasi paling besar, sedangkan sebagian besar rekaman di pabrik berasal dari mesin yang sehat. Disertasi ini menempatkan setiap model di tingkat yang sesuai dengan biayanya, sehingga terbentuk kerangka tiga tier (Gambar 36).

| Tier | Lokasi | Model | Pertanyaan yang dijawab |
|---|---|---|---|
| 1 | *Edge*, unit SKF IMx-8 | SVM atau LR dengan SHAP | Ada anomali atau tidak |
| 2 | *Gateway* pabrik | WDCNN dengan FSM | Apa yang rusak dan seberapa parah |
| 3 | *Cloud* | *Backbone* RUL dengan SAE-BPFx | Berapa sisa umurnya |

![Gambar 36 Kerangka tiga tier: sensor, *edge*, *gateway*, *cloud*, dan CMMS (gambaran skematis)](figures/three_tier.png){style="max-height:50mm"}

Tier 1 menyaring rekaman normal, sehingga Tier 2 hanya memproses segmen yang dicurigai. Hasil Tier 2 memberi konteks bagi Tier 3. Pembagian ini mengikuti arsitektur *edge* dan *cloud* yang dikaji Hafeez dkk. (2021). Setiap tier membawa cara menjelaskan dirinya sendiri, sehingga keputusan dapat ditelusuri sampai ke sinyal asalnya.

## Diagnosis dengan Prognosis

Diagnosis dan prognosis menjawab dua pertanyaan yang berbeda, dan keputusan perawatan membutuhkan keduanya. Diagnosis menentukan jenis tindakan, karena kerusakan *inner race*, *outer race*, dan *ball* memerlukan pemeriksaan yang berbeda. Prognosis menentukan kapan tindakan itu dilaksanakan. Jenis kerusakan tanpa sisa umur tidak dapat dijadwalkan, dan sisa umur tanpa jenis kerusakan tidak memberi tahu *spare part* apa yang harus dipesan.

Gambar 37 memperlihatkan cara kedua jawaban dirangkai. Ketika fraksi RUL turun ke 40% dan diagnosis sudah menyebut jenis kerusakan, analis memverifikasi FSM dan *envelope spectrum*, lalu *spare part* dipesan. Ketika fraksi RUL turun ke 20%, penggantian dijadwalkan melalui *work order* CMMS pada *planned shutdown* terdekat.

![Gambar 37 Diagnosis menentukan apa yang dikerjakan, prognosis menentukan kapan; ambang 40% dan 20% memicu keputusan (ilustrasi dengan data sintetis)](figures/s_what_when.png){style="max-height:72mm"}

Aturan keputusannya ditulis eksplisit. Bila fraksi RUL di atas 40% dan diagnosis Normal, pemantauan berjalan rutin. Bila fraksi RUL 20–40% dan jenis kerusakan teridentifikasi, *spare part* disiapkan dan interval pemantauan diperpendek. Bila fraksi RUL di bawah 20%, *bearing* diganti. Aturan kuncinya menyangkut waktu: bila estimasi RUL lebih pendek daripada *lead time* *spare part* ditambah waktu menyiapkan *shutdown*, penggantian harus dijadwalkan sekarang.

Gabungan ini juga berfungsi sebagai pemeriksaan silang. Bila diagnosis dan prognosis tidak sepakat, misalnya RUL sudah kritis tetapi diagnosis masih Normal, keputusan tidak diambil dari satu model saja dan diteruskan kepada analis vibrasi.

Manfaat ekonominya belum diukur langsung di PT SKF Indonesia. Sebagai gambaran, panduan U.S. Department of Energy melaporkan bahwa program perawatan prediktif yang berjalan baik menurunkan *downtime* 35–45% (Sullivan dkk., 2010). Kajian Deloitte memberi kisaran yang lebih hati-hati, yaitu kenaikan ketersediaan peralatan 10–20% (Coleman dkk., 2017). Kedua angka ini berasal dari industri lain, sehingga di sidang perlu disebut sebagai estimasi indikatif.

::: {.jawab}
**Versi singkat.** Penggabungan terjadi pada empat tingkat. Blok digabung di dalam satu model karena kelebihannya berkebalikan. Model digabung dengan penjelasnya karena akurasi tidak menunjukkan alasan. Model ringan digabung dengan model berat karena model akurat terlalu mahal untuk setiap rekaman. Diagnosis digabung dengan prognosis karena keputusan perawatan membutuhkan jenis kerusakan dan sisa umur sekaligus.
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

Beberapa keterbatasan sebaiknya disampaikan sebelum ditanya. Data diagnosis dan prognosis berasal dari laboratorium, dan kerusakannya dibuat atau dipercepat. Akurasi model klasik diperoleh dengan pembagian data acak, yang kemungkinan lebih optimistis daripada pembagian temporal. Peringkat *pre-screening* berasal dari satu *seed*, dan skor ujinya sudah terlihat sebelum *backbone* dipilih, sehingga bias seleksi tidak dapat disingkirkan sepenuhnya.

Uji di PT SKF Indonesia hanya mencakup satu mesin untuk prognosis, dua *channel*, satu periode kerusakan, dan *pseudo-waveform* yang direkonstruksi dari nilai tren. Nilai R² prognosis masih rendah, terutama pada fase sehat. Ambang peringatan perlu dikalibrasi dengan data kerusakan dari mesin sasaran.

Arah lanjutannya juga jelas. Pemindahan model dari dataset publik ke mesin produksi membutuhkan *transfer learning* dengan sedikit data berlabel, seperti yang dikerjakan Huo dkk. (2024) pada diagnosis *bearing*. Pengumpulan data kerusakan dari mesin PT SKF Indonesia sendiri adalah langkah berikutnya untuk mengubah demonstrasi kualitatif menjadi validasi kuantitatif.

## Pertanyaan Penguji

**Algoritma ini semula dibuat untuk data apa?**
Model klasik dibuat untuk tabel angka, CNN untuk citra, Transformer, Mamba, dan xLSTM untuk bahasa, N-BEATS untuk peramalan deret waktu, dan SAE untuk membaca isi model bahasa. Hanya WDCNN yang sejak awal dirancang untuk sinyal vibrasi.

**Mengapa algoritma dari bidang lain dipakai, bukan dirancang khusus untuk *bearing*?**
Algoritma dari bidang lain sudah teruji pada data yang jauh lebih besar dan beragam. Data *bearing* dapat dibentuk menyerupai data asalnya, yaitu tabel *feature*, *raw signal* satu dimensi, dan *sequence* vektor HI. Penyesuaian untuk *bearing* tetap dilakukan, misalnya *kernel* selebar 64 titik dan basis frekuensi karakteristik.

**Apa bukti bahwa algoritma pinjaman belajar tentang *bearing*, bukan pola kebetulan dataset?**
Dua lapis *explainable artificial intelligence* (XAI) dipakai untuk itu. FSM menunjukkan bahwa WDCNN membaca bentuk impuls kerusakan. SAE-BPFx menunjukkan bahwa *latent space* model RUL memuat informasi BPFx secara signifikan, sementara dua kontrol negatif memberi hasil mendekati nol.

**Apakah algoritma baru selalu lebih baik daripada yang lama?**
Tidak. WDCNN lebih akurat daripada XGBoost, yaitu 99,7% dibandingkan 97,1% pada protokol yang sama, tetapi lebih mahal dan lebih sulit dibaca. Pada prognosis, SparseGate-TCN-RUL yang paling kecil justru terbaik di PHM2012. Karena itu pemilihan model ditentukan oleh kebutuhan penerapan, bukan oleh peringkat akurasi saja.

**Mengapa Mamba digabung dengan xLSTM?**
Kelebihannya berkebalikan. Mamba efisien pada konteks panjang tetapi meringkas riwayat ke dalam satu *state*, sedangkan mLSTM menyimpan asosiasi dengan presisi tetapi lebih mahal. Gabungannya terbaik di XJTU-SY (RMSE 0,213), tetapi tidak di PHM2012, dan hal itu dilaporkan apa adanya.

**Mengapa tidak memakai satu model terbaik saja?**
Tidak ada satu model yang unggul di semua kondisi, dan setiap model punya biaya yang berbeda. Model ringan cocok di *edge*, model berat cocok di *gateway* atau *cloud*. Pada prognosis, *pre-screening* dua belas arsitektur juga tidak menghasilkan satu pemenang.

**Mengapa diagnosis dan prognosis digabung?**
Keduanya menjawab pertanyaan yang berbeda. Diagnosis menentukan jenis tindakan dan *spare part*, sedangkan prognosis menentukan waktu pelaksanaan. Bila keduanya tidak sepakat, keputusan diteruskan kepada analis vibrasi.

**Bagaimana memastikan model tidak pernah melihat data uji?**
Pada prognosis, pembagian dilakukan per *bearing*, sehingga satu *bearing* utuh hanya masuk ke satu kelompok. Pada WDCNN, setiap rekaman dipotong menurut waktu, dan 33% bagian akhirnya disisihkan untuk uji. Statistik normalisasi hanya dihitung dari data latih. Model klasik memakai pembagian acak yang lebih longgar, dan hal itu dinyatakan sebagai keterbatasan.

**Mengapa hasil dari CWRU dan PHM2012 dapat dipercaya untuk pabrik?**
Belum sepenuhnya, dan hal itu dinyatakan terbuka. Uji di PT SKF Indonesia tanpa pelatihan ulang memberi hasil yang konsisten dengan pengamatan tim *maintenance*, tetapi bersifat kualitatif. Validasi kuantitatif lintas mesin menjadi penelitian lanjutan.

**Mengapa SAE, yang berasal dari riset model bahasa, cocok untuk *bearing*?**
Masalah yang diatasi SAE sama di kedua bidang, yaitu banyak konsep yang tercampur di dalam sedikit neuron. Bedanya, *bearing* punya kunci jawaban fisika yang tidak dimiliki model bahasa. Hal ini membuat hasil SAE pada *bearing* dapat diuji secara statistik terhadap konsep yang sudah ditentukan sebelumnya.

# Lampiran. Kamus Bergambar

Istilah di lampiran ini muncul di slide sidang dan disusun mengikuti urutan slide. Setiap entri menjelaskan arti istilah, cara kerjanya, dan angka yang dipakai di disertasi. Gambar bertanda simulasi dibuat dari data sintetis untuk memperlihatkan cara kerja, bukan untuk melaporkan hasil penelitian.

## Perawatan dan Mesin

**Kurva P-F** menggambarkan kondisi komponen terhadap waktu operasi. Titik P (*potential failure*) adalah saat kerusakan mulai dapat dideteksi, misalnya dari perubahan pola vibrasi. Titik F (*functional failure*) adalah saat komponen tidak lagi menjalankan fungsinya. Rentang di antara keduanya disebut selang P-F, yaitu waktu yang tersedia untuk memesan *spare part* dan menjadwalkan penggantian (SKF Group, 2017).

![Gambar 38 Kurva P-F: makin dini titik P terdeteksi, makin panjang waktu untuk merencanakan perawatan (digambar ulang berdasarkan SKF Group, 2017)](figures/k_pf_curve.png){style="max-height:52mm"}

**MTTR** (*mean time to repair*) adalah rata-rata waktu perbaikan setelah mesin rusak, sedangkan **MTBF** (*mean time between failures*) adalah rata-rata waktu operasi di antara dua kerusakan. Keduanya muncul di slide latar belakang karena sama-sama memburuk bila intervensi dilakukan setelah titik F. Perbaikan yang tidak direncanakan berlangsung lebih lama, sehingga MTTR memanjang, dan mesin lebih sering berhenti, sehingga MTBF memendek.

***Bearing*** yang dipelajari disertasi ini adalah *rolling element bearing*. Komponennya terdiri atas *outer ring*, *inner ring*, *rolling element* berupa *ball*, dan *cage* yang menjaga jarak antar-*ball*. Setiap komponen dapat rusak, dan setiap kerusakan menghasilkan pola getaran yang berbeda. PT SKF Indonesia memproduksi *bearing* jenis ini, dan mesin OR-1 serta OR-2 mengerjakan tahap *grinding* pada *outer ring*.

![Gambar 39 Komponen *rolling element bearing* (kiri) dan tahapan *grinding* serta *honing* pada *outer ring* dan *inner ring* (kanan) (sumber: SKF Group, 2017)](figures/k_ctx_bearing.png){style="max-height:48mm"}

**CMMS** (*computerized maintenance management system*) adalah perangkat lunak yang menyimpan jadwal perawatan, riwayat mesin, dan *work order*. **ERP** (*enterprise resource planning*) mengelola sumber daya perusahaan, termasuk stok dan pengadaan *spare part*. Pada kerangka tiga tier di Bab 4, estimasi RUL diteruskan ke CMMS untuk menerbitkan *work order*. Integrasi otomatis dengan ERP dan CMMS melalui API masih menjadi rekomendasi penelitian lanjutan.

## Data dan Sinyal

**Akselerometer** adalah sensor yang mengubah percepatan getaran menjadi tegangan listrik, dengan satuan g (percepatan gravitasi). Sensor ini dibaca ribuan kali per detik, dan jumlah bacaan per detik disebut *sampling rate*. CWRU direkam pada 48 kHz, yaitu 48.000 titik per detik, sedangkan PHM2012 dan XJTU-SY direkam pada 25,6 kHz. Potongan 2.048 titik yang dibaca WDCNN pada 48 kHz setara dengan 42,67 milidetik getaran.

***Test rig*** adalah mesin uji laboratorium tempat *bearing* diputar dalam kondisi terkendali. Ketiga *test rig* yang dipakai disertasi dijelaskan pada Bab 2.

Pada data ***run-to-failure***, *bearing* dibiarkan berputar sampai rusak sehingga seluruh perjalanan degradasinya terekam. Titik akhirnya disebut *end-of-life* (EOL). Pada PHM2012, percobaan dihentikan saat getaran mencapai 20 g. Rekaman PHM2012 berdurasi 0,1 detik dan diambil setiap 10 detik, sedangkan XJTU-SY merekam 1,28 detik setiap satu menit.

**RMS** (*root mean square*) mengukur energi rata-rata getaran; makin keras getaran, makin besar RMS. **Kurtosis** mengukur seberapa runcing sinyal, yaitu seberapa sering muncul lonjakan yang jauh lebih tinggi daripada rata-ratanya. Sinyal acak tanpa impuls memiliki kurtosis sekitar 3, sedangkan benturan berulang dari cacat menaikkannya. Pada rekaman CWRU, kelas Normal berkurtosis 2,65 dan kelas *outer race* 9,94.

Setiap kali *ball* melewati cacat, terjadi benturan kecil yang membuat struktur berdering pada frekuensi resonansinya, biasanya beberapa kilohertz. Informasi kerusakan tidak terletak pada dering itu, tetapi pada seberapa sering benturan terjadi. Transformasi Hilbert mengambil ***envelope*** dari dering tersebut, lalu spektrum frekuensi dari *envelope* itu, yaitu ***envelope spectrum***, memperlihatkan puncak pada laju benturan dan kelipatannya (Randall, 2011).

![Gambar 40 Sinyal Normal dan *outer race* beserta *envelope spectrum*-nya; puncak muncul pada BPFO dan kelipatannya (simulasi)](figures/k_signal_envelope.png){style="max-height:88mm"}

Laju benturan itu dapat dihitung dari geometri *bearing* dan kecepatan putar, tanpa model apa pun (McFadden dan Smith, 1984). **BPFO** (*ball pass frequency, outer race*) adalah laju *ball* melewati satu titik pada *outer ring*, dan **BPFI** (*ball pass frequency, inner race*) adalah padanannya pada *inner ring*. **BSF** (*ball spin frequency*) adalah laju putar *ball* pada porosnya sendiri, sedangkan **FTF** (*fundamental train frequency*) adalah laju putar *cage*. Untuk *bearing* CWRU pada 1.772 rpm, nilainya BPFO 105,9 Hz, BPFI 159,9 Hz, dan BSF 69,6 Hz.

**Z-score** menyeragamkan skala sinyal sebelum masuk ke model. Setiap titik dikurangi rata-rata potongannya, lalu dibagi simpangan bakunya, sehingga setiap potongan memiliki rata-rata 0 dan simpangan baku 1. Dengan demikian, WDCNN membandingkan bentuk sinyal, bukan besar kecilnya penguatan sensor.

**HI** (*health indicator*) adalah ringkasan kondisi *bearing* dalam bentuk angka. Setiap rekaman diringkas menjadi sembilan *feature* domain waktu, misalnya RMS dan kurtosis, serta sembilan *feature* domain frekuensi. Karena ada dua *channel* akselerometer, satu rekaman menjadi vektor 36 angka yang disebut HI 36-D. Ketiga *backbone* RUL membaca deretan vektor ini, bukan *raw signal*.

Model RUL tidak membaca satu rekaman saja, tetapi deretan rekaman terakhir di dalam ***sliding window***, yaitu 64 rekaman pada PHM2012 dan 32 rekaman pada XJTU-SY. *Window* digeser satu rekaman demi satu rekaman sepanjang umur *bearing*. Target setiap *window* adalah fraksi RUL pada rekaman terakhirnya, yang turun lurus dari 1,0 pada awal pengukuran sampai 0,0 pada EOL (Gambar 9).

Data selalu dibagi menjadi tiga kelompok. Data latih dipakai untuk mengubah *weight* model, data validasi untuk memilih model terbaik selama pelatihan, dan data uji hanya dipakai sekali di akhir untuk melaporkan hasil. Cara membaginya menentukan apakah angka akhir dapat dipercaya, karena model tidak boleh pernah melihat data uji selama belajar.

Disertasi memakai tiga cara membagi: **pembagian temporal** untuk WDCNN, **pembagian acak berstrata** untuk model berbasis *feature*, dan pembagian ***bearing-wise*** untuk prognosis. Jumlah data pada setiap kelompok diperlihatkan pada Gambar 6.

Ekspor SKF Observer dari PT SKF Indonesia hanya memuat nilai tren A (*acceleration*), V (*velocity*), dan ENV (*envelope*), bukan bentuk gelombang lengkap. Bentuk gelombang lalu direkonstruksi dari nilai tren itu menjadi ***pseudo-waveform*** agar dapat diolah oleh *pipeline* HI yang sama. Data ini juga tidak memiliki ***ground truth*** independen, yaitu label kondisi yang ditetapkan terpisah dari model. Akibatnya, hasil uji di PT SKF Indonesia dinilai secara kualitatif.

## Bagian Jaringan

**Neuron** buatan menjumlahkan *input*-nya setelah masing-masing dikalikan ***weight***, menambahkan ***bias***, lalu meneruskan hasilnya ke *layer* berikutnya. *Weight* dan *bias* inilah yang disebut **parameter**, yaitu angka yang diubah selama pelatihan. WDCNN memiliki sekitar 60.710 parameter. *Backbone* RUL jauh lebih besar, dari 249 ribu parameter pada SparseGate-TCN-RUL sampai 898 ribu pada Mamba-xLSTM-Net.

**Conv1D** adalah *layer convolution* satu dimensi. ***Kernel*** berupa deretan pendek angka yang digeser sepanjang sinyal; pada setiap posisi, *kernel* dikalikan dengan potongan sinyal di bawahnya lalu hasilnya dijumlahkan. Nilai tinggi muncul ketika bentuk sinyal mirip dengan bentuk *kernel*, sehingga *kernel* bekerja seperti pendeteksi pola. Satu *layer* memiliki banyak *kernel* yang disebut ***filter***, misalnya 16 *filter* pada blok pertama WDCNN. ***Stride*** adalah jarak setiap pergeseran; *kernel* pertama WDCNN selebar 64 titik dengan *stride* 16.

***Receptive field*** adalah panjang potongan *input* yang memengaruhi satu nilai di dalam jaringan. Pada WDCNN, *receptive field*-nya sekitar 42,67 milidetik, cukup untuk memuat satu impuls cacat beserta *ringing*-nya. Karena itulah FSM menemukan bahwa WDCNN mengenali bentuk impuls, bukan jarak antarimpuls.

Setiap blok *convolution* WDCNN terdiri atas empat langkah, yaitu Conv1D, BatchNorm, ReLU, dan MaxPool, yang diperlihatkan berurutan pada Gambar 41. **BatchNorm** (*batch normalization*) menyeragamkan skala *output* setiap *filter* sehingga rata-ratanya mendekati 0 dan simpangan bakunya mendekati 1; pelatihan pun lebih stabil. **ReLU** meneruskan nilai positif dan mengubah nilai negatif menjadi nol. **MaxPool 2** mengambil nilai terbesar dari setiap dua titik bersebelahan, sehingga panjang sinyal menjadi separuh tetapi puncaknya tetap ada.

![Gambar 41 Satu blok *convolution* WDCNN langkah demi langkah pada potongan sinyal dengan tiga impuls (simulasi)](figures/k_conv_block.png){style="max-height:90mm"}

BatchNorm juga menjadi salah satu temuan disertasi (N2). Menghapus BatchNorm menaikkan *discriminability* FSM dari 0,315 menjadi 0,735, dengan harga akurasi turun 3,60 poin persentase pada subset ablasi 50 *epoch*. Artinya, BatchNorm membantu akurasi tetapi membuat peta atribusi antarkelas lebih mirip satu sama lain. Rekomendasi lanjutan menyebut *Normalizer-Free Networks*, yaitu jaringan yang dirancang tetap stabil tanpa BatchNorm.

Setelah blok *convolution*, *output* diratakan lalu masuk ke ***layer*** **FC** (*fully connected*), yaitu *layer* yang setiap neuronnya terhubung ke semua nilai sebelumnya; pada WDCNN jumlahnya 100 neuron. ***Dropout*** 0,5 mematikan separuh neuron FC secara acak pada setiap langkah pelatihan, sehingga model tidak bergantung pada segelintir neuron dan tidak menghafal data latih. Saat model dipakai, semua neuron aktif kembali. *Layer* terakhir, **Softmax**, mengubah sepuluh skor mentah menjadi peluang yang jumlahnya 100%, dan kelas dengan peluang terbesar menjadi keputusan model.

![Gambar 42 *Dropout* pada *layer* FC (kiri) dan Softmax yang mengubah skor sepuluh kelas menjadi peluang (kanan) (simulasi)](figures/k_dropout_softmax.png){style="max-height:56mm"}

***Hidden state*** adalah vektor yang merangkum apa yang sudah dibaca model sampai *time step* tertentu. Di awal, *linear projection* mengubah vektor HI 36 angka menjadi 128 angka, ukuran *hidden state* ketiga *backbone* (d = 128). Model lalu mengambil *hidden state* pada *time step* terakhir di dalam *window*, dan ***regression head***, yaitu *layer* kecil di ujung jaringan, mengubahnya menjadi satu angka fraksi RUL. *Hidden state* inilah yang kemudian diurai oleh SAE.

***Inductive bias*** (bias induktif) adalah asumsi bawaan sebuah arsitektur tentang bentuk data. Mamba-xLSTM-Net berasumsi konteks panjang penting, sehingga memakai *Selective* SSM dan *matrix memory*. N-BEATS-xLSTM-RUL berasumsi kurva degradasi tersusun dari tren, keausan, dan kejutan. SparseGate-TCN-RUL berasumsi pola lokal yang berurutan sudah cukup, sehingga memakai *dilated causal convolution*. Komponen-komponen ini dijelaskan di Bab 3.

## Proses Pelatihan

Pelatihan dimulai dengan menebak, lalu memperbaiki tebakan berulang kali. ***Loss*** adalah angka yang mengukur seberapa jauh tebakan model dari jawaban yang benar. WDCNN memakai *cross-entropy*, yang besar bila model memberi peluang kecil pada kelas yang benar. Model RUL memakai MSE (*mean squared error*), yaitu rata-rata kuadrat selisih antara RUL yang diperkirakan dan target.

Bayangkan *loss* sebagai permukaan lembah dan model sebagai orang yang menuruninya dalam kabut tebal. Orang itu tidak melihat dasar lembah; ia hanya merasakan kemiringan tanah di bawah kakinya. Kemiringan inilah ***gradient***, yang menunjukkan ke arah mana setiap *weight* harus digeser agar *loss* turun paling cepat. ***Gradient descent*** menggeser semua *weight* sedikit demi sedikit ke arah itu, berulang ribuan kali.

***Learning rate*** menentukan sebesar apa setiap langkah. Bila terlalu kecil, model butuh waktu lama untuk sampai ke dasar. Bila terlalu besar, langkahnya melompati dasar dan memantul dari lereng ke lereng, bahkan dapat makin menjauh. WDCNN memakai *learning rate* 0,001, sedangkan ketiga *backbone* RUL memakai 0,0008.

![Gambar 43 Pengaruh *learning rate* pada *gradient descent* di permukaan *loss* dengan dua *weight* (simulasi)](figures/k_lr_surface.png){style="max-height:52mm"}

**Adam** adalah *optimizer*, yaitu aturan menggeser *weight*, yang memperbaiki *gradient descent* biasa dengan dua cara. Cara pertama adalah *momentum*: Adam mengingat arah langkah-langkah sebelumnya, sehingga gerakannya tidak mudah berbelok karena satu langkah yang menyimpang. Cara kedua adalah besar langkah yang diatur untuk setiap *weight* secara terpisah. *Weight* yang *gradient*-nya selalu besar diberi langkah kecil, dan *weight* yang *gradient*-nya kecil diberi langkah yang relatif lebih besar.

Perbedaannya paling terlihat pada lembah yang curam di satu arah dan landai di arah lain. *Gradient descent* biasa ber-zig-zag di sisi curam dan merayap di sisi landai, sedangkan Adam bergerak lebih langsung ke dasar. WDCNN dilatih dengan Adam.

![Gambar 44 *Gradient descent* biasa dan Adam dari titik awal yang sama pada lembah yang curam di satu arah (simulasi)](figures/k_adam_vs_gd.png){style="max-height:56mm"}

**AdamW** adalah Adam dengan ***weight decay*** yang dipisahkan dari langkah *gradient* (Loshchilov dan Hutter, 2019). *Weight decay* menyusutkan setiap *weight* sedikit ke arah nol pada setiap langkah, sehingga model condong ke solusi dengan *weight* kecil yang biasanya bekerja lebih baik pada data baru. Ketiga *backbone* RUL memakai AdamW dengan *weight decay* 0,0003.

***Batch*** adalah sekelompok *sample* yang diproses bersama sebelum *weight* digeser satu kali. WDCNN memakai *batch* 64, sehingga 1.240 potongan latih habis dalam 20 langkah. Satu ***epoch*** berarti seluruh data latih sudah dilihat model satu kali. WDCNN dilatih paling lama 80 *epoch*, *pre-screening* dua belas arsitektur RUL memakai 30 *epoch*, dan pelatihan penuh ketiga *backbone* memakai 75 *epoch*.

***Overfitting*** terjadi ketika model mulai menghafal data latih. *Loss* data latih terus turun, tetapi *loss* validasi berhenti turun lalu naik. ***Early stopping*** mencegahnya dengan memantau kinerja pada data validasi: model terbaik disimpan, dan bila dalam 15 *epoch* berikutnya (*patience*) tidak ada perbaikan, pelatihan dihentikan. WDCNN memakai cara ini. Ketiga *backbone* RUL dijalankan penuh 75 *epoch*, lalu *checkpoint* dengan RMSE validasi terbaik yang dipakai.

***Learning rate*** juga tidak harus tetap. Pada ketiga *backbone* RUL, *learning rate* dinaikkan perlahan dari nol selama lima *epoch* pertama (***warmup***), lalu diturunkan mengikuti kurva kosinus sampai mendekati nol pada *epoch* ke-75 (***cosine annealing***). Langkah besar di awal mempercepat perjalanan ke daerah yang baik, sedangkan langkah kecil di akhir membuat model mengendap di dasar tanpa memantul.

![Gambar 45 *Early stopping* dengan *patience* 15 *epoch* (kiri) dan jadwal *learning rate* AdamW dengan *warmup* dan *cosine annealing* (kanan) (simulasi; angka jadwal mengikuti konfigurasi pelatihan)](figures/k_training_curves.png){style="max-height:56mm"}

***Seed*** adalah angka awal pembangkit bilangan acak yang menentukan *weight* awal dan urutan data. Ketiga *backbone* dilatih dengan tiga *seed* berbeda, lalu hasilnya dilaporkan sebagai rata-rata ± simpangan baku, misalnya RMSE 0,226 ± 0,030. Simpangan baku yang kecil menunjukkan bahwa hasil tidak bergantung pada keberuntungan satu kali pelatihan.

Presisi **bf16-*mixed*** menyimpan sebagian perhitungan dalam angka 16 bit, bukan 32 bit. Pelatihan menjadi lebih cepat dan hemat memori GPU, sementara bagian yang peka terhadap pembulatan tetap dihitung dengan 32 bit.

*Backbone* yang ***frozen*** (dibekukan) tidak lagi diubah *weight*-nya. Top-k SAE dilatih ***post-hoc***, yaitu setelah *backbone* selesai dilatih. Sebanyak 20.000 *hidden state* berdimensi 128 diambil dari *backbone* yang dibekukan, lalu SAE belajar mengurainya menjadi 1.024 *latent feature* dengan 51 yang aktif per *sample*. Karena *backbone* tidak berubah, SAE hanya membaca isi model dan tidak mengubah prediksinya.

## Metrik Hasil

**Akurasi** adalah persentase sinyal uji yang diklasifikasikan benar. WDCNN benar pada 749 dari 750 sinyal, atau 99,87%; satu-satunya kekeliruan adalah *ball* 0,014 inci yang terbaca sebagai *inner race* 0,014 inci. **F1** menggabungkan presisi, yaitu seberapa sering tebakan sebuah kelas benar, dan *recall*, yaitu seberapa banyak anggota kelas itu yang tertangkap. **Macro F1** adalah rata-rata F1 dari sepuluh kelas dengan porsi yang sama, sehingga kelas yang sampelnya sedikit ikut menentukan; nilainya 0,997.

**RMSE** (*root mean squared error*) mengukur besar rata-rata selisih antara RUL yang diperkirakan dan RUL sebenarnya, dalam satuan fraksi umur. RMSE 0,213 berarti estimasi rata-rata meleset sekitar seperlima umur *bearing*. **R²** mengukur seberapa besar naik-turunnya RUL yang dapat dijelaskan model. Nilai 1 berarti sempurna, sedangkan 0 berarti model tidak lebih baik daripada selalu menebak rata-rata.

**PHM Score** berasal dari kompetisi IEEE PHM 2012 dan memberi hukuman lebih berat pada estimasi yang terlambat, yaitu RUL yang terlalu besar (Nectoux dkk., 2012). Alasannya praktis: estimasi yang terlalu optimistis membuat *bearing* rusak sebelum diganti, sedangkan estimasi yang terlalu pesimistis hanya membuat penggantian sedikit terlalu cepat. Makin tinggi nilainya, makin baik; disertasi melaporkan 0,904 dan 0,938.

Gambar 46 menjelaskan mengapa R² ketiga *backbone* hanya 0,08 sampai 0,36. Pada fase sehat, sinyal getaran hampir tidak berubah, sehingga model tidak punya petunjuk untuk membedakan *bearing* yang masih berumur 90% dari yang tinggal 60%. Estimasinya cenderung datar dan baru turun ketika degradasi mulai terlihat. RMSE-nya masih dapat diterima, tetapi R²-nya rendah.

![Gambar 46 Dua pola estimasi RUL dengan RMSE dan R² yang berbeda (simulasi)](figures/k_rmse_r2.png){style="max-height:54mm"}

## Uji Statistik

**Korelasi Pearson** (r) mengukur seberapa kuat dua besaran naik-turun bersama, dengan nilai dari −1 sampai 1. Pada SAE-BPFx, aktivasi setiap *latent feature* dikorelasikan dengan amplitudo *envelope spectrum* di sekitar BPFO, BPFI, BSF, dan FTF. ***Hit-rate*** adalah persentase *latent feature* yang korelasinya melewati ambang yang ditetapkan. Pada PHM2012, misalnya, 2,3% *feature* berhubungan dengan BPFI, dan korelasi terkuatnya r = 0,447.

**Nilai p** adalah peluang munculnya korelasi sebesar itu secara kebetulan, seandainya sebenarnya tidak ada hubungan. ***Permutation test*** menghitungnya dengan simulasi. Pasangan data diacak sehingga hubungan aslinya hilang, korelasinya dihitung, dan langkah ini diulang B = 1.000 kali. Bila tidak satu pun hasil pengacakan menyamai korelasi data asli, p kurang dari 0,001.

***Bootstrap*** mengukur seberapa stabil sebuah angka. Data diambil ulang secara acak dengan pengembalian, sebanyak data aslinya, lalu korelasinya dihitung lagi; langkah ini juga diulang 1.000 kali. Rentang yang memuat 95% hasil di bagian tengah disebut ***confidence interval*** (CI) 95%. Bila rentang itu tidak menyentuh nol, hubungannya konsisten dan tidak bergantung pada beberapa titik data saja.

![Gambar 47 *Permutation test* (kiri) dan *bootstrap* (kanan) pada korelasi antara dua besaran (simulasi)](figures/k_permutation_bootstrap.png){style="max-height:54mm"}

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
