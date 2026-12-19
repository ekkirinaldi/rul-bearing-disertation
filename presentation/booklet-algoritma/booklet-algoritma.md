---
title: "Algoritma dalam Disertasi"
subtitle: "Buku saku persiapan sidang: alasan pemilihan, arti setiap variabel, dan alasan penggabungan"
author: "Toto Suharto · NIM 33420002"
date: "Desember 2026"
lang: id
---

# Cara Memakai Buku Ini

::: {.cover-note}
Acuan buku ini adalah naskah V23 (*261124 V23 PERAWATAN PREDIKTIF rev2*) dan *Slide Pak Toto Sidang V3*. Setiap rujukan yang dikutip tercantum di Daftar Pustaka V23. Rumus baku yang tidak dituliskan di naskah diberi tanda **[tidak di naskah]** agar tidak dikutip seolah berasal dari disertasi.
:::

Setiap algoritma dibahas dengan pola yang sama, mengikuti tiga pertanyaan yang paling mungkin diajukan penguji. Bagian *mengapa dipakai* menjelaskan alasan pemilihan dan untuk apa algoritma itu dipakai sebelum masuk ke disertasi ini. Bagian *variabel* menjelaskan setiap lambang dan nilai yang muncul di slide dan di naskah. Bagian *mengapa dikombinasikan* hanya muncul bila algoritma tersebut memang digabung dengan algoritma lain.

Kotak berwarna di akhir setiap bagian berisi jawaban singkat yang dapat diucapkan dalam waktu sekitar 30 detik. Bagian E mencatat bagian naskah V23 yang saling berbeda angka atau berbeda dengan kode, sehingga perlu disiapkan jawabannya sebelum sidang.

## Peta Algoritma

| Algoritma | Jalur | Peran | Slide | Naskah |
|---|---|---|---|---|
| BPFO, BPFI, BSF, FTF | Fisika | Acuan *ground truth* | 9, 15 | II.2.1 |
| *Envelope* Hilbert | Fisika | Mengukur amplitudo BPFx | 9, 15 | II.2.2, V.3 |
| *Feature* statistik dan HI 36-D | Keduanya | *Input* model klasik dan model RUL | 8, 10, 12 | III.3, Lampiran A |
| SVM-RBF dan LR | Diagnosis | *Benchmark* berbasis *kernel*, Tier 1 | 10, 13, 18 | IV.2 |
| DT, RF, XGBoost | Diagnosis | *Benchmark* berbasis *tree* | 10, 13 | IV.3 |
| WDCNN | Diagnosis | Model utama dari *raw signal* | 11, 13 | IV.4 |
| SHAP (Kernel, Tree, Deep) | Diagnosis | *Attribution* per kelompok model | 11, 14 | II.4, IV.5 |
| *Fault Signature Maps* | Diagnosis | Lapisan XAI tingkat sinyal | 14 | IV.6, IV.11 |
| Mamba-xLSTM-Net | Prognosis | *Backbone* RUL, konteks panjang | 12, 13 | V.1.1 |
| N-BEATS-xLSTM-RUL | Prognosis | *Backbone* RUL, *prior* bentuk kurva | 12 | V.1.2 |
| SparseGate-TCN-RUL | Prognosis | *Backbone* RUL paling ringan | 12, 13 | V.1.3 |
| Top-k SAE | Prognosis | Membedah *hidden state* | 12, 15 | V.2 |
| SAE-BPFx dan uji statistik | Prognosis | Bukti laten bersesuaian dengan fisika | 15 | V.3, V.4 |
| Kerangka tiga tier | Sistem | Menggabungkan semua lapisan | 18 | V.11 |

# Bagian A. Dasar Fisika dan Sinyal

Bagian ini dibaca lebih dulu karena variabelnya dipakai ulang oleh hampir semua algoritma. Frekuensi karakteristik bearing dan *envelope spectrum* bukan model AI; keduanya adalah acuan fisika yang dipakai untuk menguji apakah model AI belajar hal yang benar.

## A.1 Frekuensi Karakteristik Bearing (BPFx)

### Mengapa dipakai

Setiap cacat pada *bearing* menghasilkan impuls berulang dengan laju yang dapat dihitung dari geometri *bearing* dan kecepatan poros. Karena laju itu dapat dihitung tanpa data, frekuensi karakteristik menjadi *ground truth* fisika yang tidak bergantung pada model. Disertasi ini memakainya untuk dua hal: menafsirkan pola impuls pada FSM di jalur diagnosis, dan menguji representasi laten model RUL pada jalur prognosis (SAE-BPFx).

Rumus ini berasal dari model getaran cacat titik tunggal yang diturunkan McFadden dan Smith (1984) dan menjadi dasar analisis getaran *bearing* di industri (Randall, 2011). Sejak lama rumus ini dipakai insinyur perawatan untuk membaca spektrum getaran secara manual, jauh sebelum ada model AI.

### Variabel

$$f_{\text{BPFO}} = \frac{n}{2} f_r \left(1 - \frac{d_b}{d_p}\cos\alpha\right) \qquad \text{(II.1)}$$

$$f_{\text{BPFI}} = \frac{n}{2} f_r \left(1 + \frac{d_b}{d_p}\cos\alpha\right) \qquad \text{(II.2)}$$

$$f_{\text{BSF}} = \frac{d_p}{2 d_b} f_r \left[1 - \left(\frac{d_b}{d_p}\cos\alpha\right)^2\right] \qquad \text{(II.3)}$$

$$f_{\text{FTF}} = \frac{f_r}{2}\left(1 - \frac{d_b}{d_p}\cos\alpha\right) \qquad \text{(II.4)}$$

| Lambang | Arti | Nilai CWRU (SKF 6205) |
|---|---|---|
| $n$ | Jumlah *rolling element* | 9 *ball* |
| $d_b$ | Diameter *rolling element* | 0,3126 inci |
| $d_p$ | Diameter *pitch circle*, yaitu lingkaran yang dilalui pusat *ball* | 1,537 inci |
| $\alpha$ | Sudut kontak | 0° |
| $f_r$ | Frekuensi putar poros (rpm dibagi 60) | 1.772 rpm, yaitu 29,53 Hz |

Empat frekuensi yang dihasilkan masing-masing menandai lokasi cacat yang berbeda:

- **BPFO** (*Ball Pass Frequency Outer*): laju *ball* melewati cacat di *outer race*. *Outer race* umumnya diam, sehingga cacatnya selalu berada di zona beban dan impulsnya paling teratur.
- **BPFI** (*Ball Pass Frequency Inner*): laju *ball* melewati cacat di *inner race*. Nilainya selalu lebih tinggi dari BPFO karena *inner race* ikut berputar.
- **BSF** (*Ball Spin Frequency*): laju putar *ball* terhadap sumbunya sendiri; menandai cacat pada *ball*.
- **FTF** (*Fundamental Train Frequency*): laju putar *cage*; menandai cacat pada *cage*.

Pada 1.772 rpm (beban 1 HP, rekaman yang dipakai), hasilnya BPFO 105,9 Hz dan BPFI 159,9 Hz, sesuai slide 9. Dengan rumus yang sama, BSF sekitar 69,6 Hz dan FTF sekitar 11,8 Hz. Naskah Subbab II.2.1 menuliskan nilai pada 1.750 rpm (BPFO 104,6 Hz, BPFI 157,9 Hz, BSF 68,7 Hz, FTF 11,6 Hz), jadi perbedaannya hanya karena kecepatan acuan.

::: {.jawab}
**Jawaban singkat.** Frekuensi karakteristik dihitung dari geometri *bearing* dan kecepatan poros, bukan dari data, sehingga dapat dipakai sebagai kunci jawaban fisika. Disertasi ini tidak pernah memasukkan BPFx ke model; BPFx hanya dipakai di akhir untuk menguji apakah yang dipelajari model sesuai dengan fisika kerusakan.
:::

## A.2 *Envelope Spectrum* dengan Transformasi Hilbert

### Mengapa dipakai

Impuls dari cacat *bearing* sangat lemah dibandingkan getaran *unbalance*, *gear mesh*, atau struktur mesin, sehingga pada spektrum biasa impuls itu tenggelam. Setiap benturan membangkitkan *ringing* pada frekuensi natural struktur, dan sensor membaca gelombang termodulasi dengan laju benturan sama dengan BPFx (McFadden dan Smith, 1984). *Envelope analysis* mengangkat laju benturan itu dari gelombang pembawanya.

Di industri teknik ini dikenal sebagai *acceleration enveloping* dan tercatat sebagai nilai gE pada SKF Observer (SKF Group, 2017). Pemilihan pita *band-pass* secara otomatis biasanya memakai kurtogram spektral (Antoni, 2007). Pada disertasi ini *envelope* dihitung langsung dari *raw signal* tanpa pra-filter, dan hasilnya dipakai sebagai acuan amplitudo BPFx pada prosedur SAE-BPFx.

### Variabel

$$z(t) = x(t) + j\,\hat{x}(t), \qquad E_r(t) = |z(t)|, \qquad A_r(f) = \mathcal{F}\{E_r(t)\}$$

$$A_{r,\varphi} = \int_{\varphi-\Delta}^{\varphi+\Delta} A_r(f)\,df, \qquad \Delta = 2 \text{ Hz} \qquad \text{(V.3)}$$

| Lambang | Arti |
|---|---|
| $x(t)$ | *Raw signal* percepatan pada satu rekaman |
| $\hat{x}(t)$ | Transformasi Hilbert dari $x(t)$, yaitu sinyal yang digeser fase 90° |
| $z(t)$ | Sinyal analitik; $j$ adalah bilangan imajiner |
| $E_r(t)$ | *Envelope* rekaman ke-$r$, yaitu besar (modulus) sinyal analitik |
| $A_r(f)$ | *Envelope spectrum*, hasil FFT dari *envelope* |
| $\varphi$ | Salah satu frekuensi karakteristik: BPFO, BPFI, BSF, atau FTF |
| $\Delta$ | Setengah lebar pita di sekitar $\varphi$, yaitu 2 Hz |
| $A_{r,\varphi}$ | Amplitudo BPFx rekaman ke-$r$; di kode dihitung sebagai rata-rata *bin* pada pita yang sama |

Lebar pita ±2 Hz dipilih dari resolusi frekuensi rekaman, yaitu 0,1 detik pada PHM2012 dan 1,28 detik pada XJTU-SY. Rata-rata *bin* dan integral pada pita selebar tetap hanya berbeda faktor konstan, sehingga korelasi Pearson tidak berubah.

::: {.jawab}
**Jawaban singkat.** *Envelope* adalah cara klasik insinyur getaran untuk memunculkan BPFx yang tersembunyi. Disertasi ini memakai versi Hilbert langsung pada *raw signal* agar prosedurnya sama untuk semua rekaman, lalu mengambil amplitudo di pita ±2 Hz sekitar setiap BPFx.
:::

## A.3 Normalisasi dan *Sliding Window*

### Mengapa dipakai

*Feature* dengan rentang besar, misalnya *peak*, akan mendominasi *feature* dengan rentang kecil, misalnya *skewness*, bila tidak disamakan skalanya. Statistik normalisasi selalu dihitung dari data latih saja, lalu dipakai ulang pada validasi, uji, dan data PT SKF, agar tidak terjadi kebocoran informasi dari data uji.

### Variabel

$$x'_i = \frac{x_i - \mu_{\text{train}}}{\sigma_{\text{train}}} \qquad \text{(III.3, Z-score, jalur diagnosis)}$$

$$x'_i = \frac{x_i - \min_{\text{train}}}{\max_{\text{train}} - \min_{\text{train}}} \qquad \text{(Min–Max, jalur prognosis)}$$

Rumus Min–Max tidak dituliskan di naskah **[tidak di naskah]**; naskah hanya menyebut nama metodenya.

| Lambang | Arti |
|---|---|
| $\mu_{\text{train}}, \sigma_{\text{train}}$ | Rata-rata dan simpangan baku yang dihitung hanya dari data latih |
| $\min_{\text{train}}, \max_{\text{train}}$ | Nilai minimum dan maksimum per *feature* dari *bearing* latih |
| $\alpha_{\text{smooth}} = 0{,}10$ | Koefisien pemulusan eksponensial HI sepanjang waktu (Lampiran A.4) |
| $L_{\text{win}}$ | Panjang *window* prognosis: 64 rekaman (PHM2012) dan 32 rekaman (XJTU-SY) |
| 2.048 titik | Panjang segmen diagnosis CWRU, yaitu 42,67 ms pada 48 kHz |

Panjang 2.048 titik mengikuti konfigurasi Zhang dkk. (2017) dan memuat lebih dari empat periode BPFO serta enam periode BPFI pada 1.772 rpm. Segmen ini lebih pendek dari satu periode FTF (sekitar 84 ms), sehingga FTF tidak dapat muncul sebagai pola periodik di dalam satu segmen.

## A.4 *Feature* Statistik dan *Health Indicator* 36-D

### Mengapa dipakai

Model klasik seperti SVM dan *tree* tidak dapat membaca 2.048 titik mentah dengan baik; model ini membutuhkan ringkasan berdimensi tetap. *Feature* statistik domain waktu adalah himpunan baku pemantauan kondisi berbasis vibrasi (Caesarendra dan Tjahjowidodo, 2017; Sánchez dkk., 2024), dan *feature* spektral mengikuti rumusan Lei dkk. (2008). Jalur diagnosis memakai sembilan *feature* statistik sesuai makalah konferensi penulis (Suharto dkk., 2025). Jalur prognosis memakai HI 36-D agar model RUL membaca ringkasan kondisi per rekaman, bukan ratusan ribu titik.

### Variabel: sembilan *feature* jalur diagnosis

Nilai maksimum, minimum, rata-rata, simpangan baku, RMS, *skewness*, kurtosis, *crest factor*, dan *form factor*, dihitung dari setiap segmen 2.048 titik kanal *drive end*.

### Variabel: HI 36-D jalur prognosis

$$F = 2 \times (9 + 9) = 36 \qquad \text{(A.1)}$$

Dua kanal (horizontal dan vertikal) masing-masing menghasilkan sembilan *feature* domain waktu dan sembilan *feature* domain frekuensi. Dengan $x_1, \ldots, x_N$ *sample* satu kanal, $\mu$ rata-rata, dan $\sigma$ simpangan baku:

| *Feature* | Rumus | Arti fisik |
|---|---|---|
| RMS | $\sqrt{\tfrac{1}{N}\sum x_i^2}$ | Energi getaran keseluruhan |
| *Peak* | $\max \lvert x_i \rvert$ | Benturan terbesar |
| Kurtosis | $\mathbb{E}[(x_i-\mu)^4]/\sigma^4$ | Keimpulsifan; sinyal Gaussian bernilai sekitar 3,0 |
| *Skewness* | $\mathbb{E}[(x_i-\mu)^3]/\sigma^3$ | Ketidaksimetrisan distribusi amplitudo |
| *Crest factor* | *Peak*/RMS | Seberapa menonjol puncak terhadap energi rata-rata |
| *Shape factor* | RMS/rata-rata $\lvert x_i \rvert$ | Bentuk gelombang |
| *Impulse factor* | *Peak*/rata-rata $\lvert x_i \rvert$ | Kepekaan terhadap impuls tunggal |
| *Margin factor* | *Peak*/(rata-rata $\sqrt{\lvert x_i\rvert}$)$^2$ | Kepekaan dini terhadap cacat awal |
| Variansi | $\sigma^2$ | Sebaran amplitudo |
| Sentroid spektral | $\sum f_\ell \tilde{P}_\ell$ | Pusat massa spektrum |
| Entropi spektral | $-\sum \tilde{P}_\ell \ln \tilde{P}_\ell$ | Seberapa tersebar energi di spektrum |
| *Mean frequency* | $\sum f_\ell P_\ell / \sum P_\ell$ | Frekuensi rata-rata berbobot daya |
| *RMS frequency* | $\sqrt{\sum f_\ell^2 P_\ell / \sum P_\ell}$ | Sebaran frekuensi berbobot daya |
| *Band energy* $E_1$–$E_5$ | $\sum_{f_\ell \in \mathcal{B}_k} P_\ell$ | Energi pada lima pita seragam hingga Nyquist |

$P_\ell$ adalah *power spectral density* (PSD) metode Welch pada *bin* ke-$\ell$, dan $\tilde{P}_\ell = P_\ell / \sum P$ adalah PSD yang dinormalisasi sehingga berjumlah satu. Batas pita *band energy* sengaja dibuat seragam, bukan di sekitar BPFx, agar BPFx tidak bocor ke *input* model dan tetap murni sebagai acuan validasi.

::: {.jawab}
**Jawaban singkat.** HI 36-D adalah ringkasan kondisi *bearing* per rekaman: 18 *feature* per kanal, dua kanal. *Feature* ini baku di literatur pemantauan kondisi. BPFx sengaja tidak dipakai sebagai batas pita, karena BPFx disimpan untuk menguji model di Bab V.
:::

# Bagian B. Jalur Diagnosis

Jalur diagnosis menjawab pertanyaan *apa yang rusak*. Data yang dipakai adalah CWRU, sepuluh kelas kondisi: Normal, serta *inner race*, *outer race*, dan *ball* masing-masing pada tiga tingkat keparahan (0,007; 0,014; dan 0,021 inci). Tiga kelompok algoritma dijalankan berdampingan pada data yang sama: berbasis *kernel*, berbasis *tree*, dan *deep learning*.

## B.0 Mengapa Tiga Kelompok, Bukan Satu Model Gabungan

Ketiga kelompok algoritma tidak digabung menjadi satu prediktor (bukan *ensemble*). Ketiganya dijalankan terpisah sebagai *benchmark* untuk memetakan *trade-off* antara akurasi, biaya komputasi, kelayakan di *edge*, dan kedalaman interpretabilitas (Subbab II.3.4). Hasil pemetaan inilah yang kemudian menentukan model mana ditempatkan di tier mana pada kerangka PdM (slide 18).

Model *kernel* dan *tree* murah dijalankan di perangkat *edge* dan dijelaskan pada tingkat *feature*. WDCNN paling akurat dan dapat dijelaskan sampai tingkat titik sinyal, tetapi membutuhkan komputasi lebih besar. Perlu diingat bahwa model *kernel* dan *tree* memakai pembagian acak berstrata, sedangkan WDCNN memakai pembagian temporal, sehingga angka akurasinya tidak setara.

::: {.jawab}
**Jawaban singkat.** Tiga kelompok itu adalah pembanding, bukan *ensemble*. Tujuannya menunjukkan bahwa setiap kelompok punya tempat di sistem: model ringan untuk *triage* di *edge*, WDCNN untuk menentukan jenis kerusakan di *gateway*.
:::

## B.1 *Support Vector Machine* dengan *Kernel* RBF (SVM-RBF)

### Mengapa dipakai, dan riwayatnya

Sebelum era *deep learning*, pendekatan baku diagnosis *bearing* adalah menghitung *feature* domain waktu dan frekuensi secara manual lalu mengumpankannya ke pengklasifikasi seperti SVM (Lei, 2016). SVM dikenal kuat pada data berukuran sedang dengan *feature* berdimensi kecil, karena mencari batas keputusan dengan *margin* terlebar. Pada dataset CWRU, Santos dkk. (2024) melaporkan SVM-RBF dengan akurasi 95,1% dan memakai SHAP untuk *feature selection*, sehingga hasil disertasi ini dapat dibandingkan langsung.

Alasan dipilihnya SVM-RBF di disertasi ini ada tiga. Model ini ringan untuk tier *edge*, batas keputusannya non-linear berkat *kernel* RBF, dan menjadi pembanding standar di literatur. Pada uji coba PT SKF, label SVM-RBF terlatih CWRU juga yang dicocokkan dengan observasi tim perawatan (slide 18).

### Variabel

Rumus SVM tidak dituliskan di naskah; bentuk baku berikut membantu menjelaskan arti C dan $\gamma$ **[tidak di naskah]**.

$$K(\mathbf{x}, \mathbf{x}') = \exp\left(-\gamma \lVert \mathbf{x} - \mathbf{x}' \rVert^2\right), \qquad f(\mathbf{x}) = \sum_i \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b$$

| Lambang | Arti | Nilai di naskah |
|---|---|---|
| $\mathbf{x}$ | Vektor sembilan *feature* statistik satu segmen (sudah Z-score) | 9 dimensi |
| $K$ | *Kernel* RBF: ukuran kemiripan dua *sample*, bernilai 1 bila identik dan mendekati 0 bila jauh | – |
| $\gamma$ | Lebar *kernel*; $\gamma$ besar berarti setiap *support vector* hanya memengaruhi tetangga dekatnya | 0,05 (IV.2) |
| C | Hukuman salah klasifikasi; C besar membuat *margin* sempit dan model lebih kaku mengikuti data latih | 55 (IV.2) |
| $\alpha_i$, $\mathbf{x}_i$ | *Weights* dan *sample* latih yang menjadi *support vector* | dipelajari |
| $b$ | *Bias* batas keputusan | dipelajari |

Klasifikasi sepuluh kelas memakai skema *one-vs-rest*. Estimasi probabilitas diaktifkan agar *output* SVM dapat dijelaskan dengan SHAP KernelExplainer. Hasilnya 96,4% pada pembagian acak berstrata, dengan kesalahan terbanyak pada Ball_007 yang secara statistik mirip kelas Normal.

::: {.jawab}
**Jawaban singkat.** SVM-RBF adalah pengklasifikasi baku diagnosis *bearing* berbasis *feature* sebelum *deep learning*, dan pembanding yang dipakai Santos dkk. (2024) pada CWRU. Di disertasi ini SVM menjadi model Tier 1 karena ringan dan cukup akurat, 96,4%, untuk memutuskan apakah ada anomali.
:::

## B.2 *Logistic Regression* (LR)

### Mengapa dipakai

LR diposisikan sebagai *baseline* linear yang paling mudah dijelaskan, bukan sebagai model yang dioptimalkan (Subbab IV.2.3). Setiap koefisien LR langsung menunjukkan arah pengaruh *feature* terhadap kelas, sehingga hasil SHAP pada SVM dapat diperiksa silang dengan koefisien LR. Lampiran D.4 mencatat bahwa koefisien LR searah dengan kontribusi SHAP pada SVM.

### Variabel

$$p(y = k \mid \mathbf{x}) = \frac{\exp(\mathbf{w}_k^\top \mathbf{x} + b_k)}{\sum_{j=1}^{10} \exp(\mathbf{w}_j^\top \mathbf{x} + b_j)} \qquad \text{[tidak di naskah]}$$

| Lambang | Arti | Nilai |
|---|---|---|
| $\mathbf{w}_k$, $b_k$ | Koefisien dan *bias* untuk kelas ke-$k$ | dipelajari |
| C | Kebalikan kekuatan regularisasi | 1,0 (bawaan) |
| *Solver* lbfgs | Metode optimasi kuasi-Newton | batas 1.000 iterasi (IV.2) |

Akurasi LR 94,3%, sekitar 2,1 poin di bawah SVM-RBF, konsisten dengan keunggulan batas keputusan non-linear.

## B.3 *Decision Tree* (DT)

### Mengapa dipakai

DT dipilih bukan karena akurasinya, melainkan karena interpretabilitas strukturalnya paling tinggi: setiap keputusan dapat ditelusuri sebagai aturan *if-then* (Subbab IV.3.1). Perannya di *benchmark* adalah menetapkan batas bawah akurasi yang dapat dijelaskan sepenuhnya tanpa modul SHAP.

### Variabel

| Lambang | Arti | Nilai (Lampiran E) |
|---|---|---|
| *criterion* | Ukuran ketidakmurnian simpul; Gini $= 1 - \sum_k p_k^2$ dengan $p_k$ proporsi kelas $k$ di simpul **[rumus tidak di naskah]** | gini |
| *max_depth* | Kedalaman maksimum *tree*; membatasi *overfitting* | 20 |
| *min_samples_leaf* | Jumlah minimum *sample* di satu daun | 1 |

## B.4 *Random Forest* (RF)

### Mengapa dipakai

RF mewakili agregasi *bagging*: banyak *tree* dilatih pada *bootstrap sample* yang berbeda, lalu hasilnya diambil suara terbanyak. Cara ini menurunkan variansi prediksi dibanding satu DT, dengan harga komputasi lebih besar (Subbab IV.3.2). Pada diagnosis *bearing*, *tree ensemble* telah dipakai untuk diagnosis sekaligus analisis *feature importance* (Alhams dkk., 2024).

### Variabel

| Lambang | Arti | Nilai |
|---|---|---|
| *n_estimators* | Jumlah *tree* | 100 |
| *max_depth* | Kedalaman maksimum tiap *tree* | 20 (IV.3) |
| *max_features* | Jumlah *feature* acak yang ditimbang di setiap percabangan | 'sqrt' |
| *bootstrap* | Setiap *tree* dilatih pada *sample* acak dengan pengembalian | True |

Dengan sembilan *feature*, 'sqrt' berarti sekitar tiga *feature* per percabangan. Naskah IV.3.2 menulis $\sqrt{36} \approx 6$; lihat Bagian E.

## B.5 XGBoost

### Mengapa dipakai

XGBoost mewakili *gradient boosting* dengan regularisasi: setiap *tree* baru dilatih untuk memperbaiki *error* gabungan *tree* sebelumnya. Dalam kelompok berbasis *tree*, XGBoost memberi akurasi tertinggi, 97,1% (Tabel II.2), sedikit di atas pembanding eksternal 96,8% pada CWRU.

### Variabel

Fungsi objektif baku XGBoost **[tidak di naskah]**:

$$\mathcal{L} = \sum_i \ell(y_i, \hat{y}_i) + \sum_t \left(\gamma T_t + \tfrac{1}{2}\lambda \lVert \mathbf{w}_t \rVert^2\right)$$

| Lambang | Arti | Nilai |
|---|---|---|
| $\ell$ | *Loss* klasifikasi multikelas (*mlogloss*) | – |
| $T_t$, $\mathbf{w}_t$ | Jumlah daun dan nilai daun *tree* ke-$t$ | dipelajari |
| $\lambda$ (*reg_lambda*) | Regularisasi L2 pada nilai daun | 1,0 |
| *learning_rate* $\eta$ | Besar langkah koreksi setiap *tree* baru | 0,05 |
| *n_estimators* | Jumlah *tree* | 150 |
| *max_depth* | Kedalaman maksimum | 6 |

Label kelas harus diubah ke bilangan bulat 0–9 sebelum pelatihan, karena XGBoost tidak menerima label teks (Lampiran E.2).

::: {.jawab}
**Jawaban singkat untuk B.3–B.5.** DT, RF, dan XGBoost mewakili tiga tingkat kompleksitas: satu *tree*, *bagging*, dan *boosting*. DT paling mudah dibaca, XGBoost paling akurat. Ketiganya dijelaskan dengan SHAP TreeExplainer yang menghitung nilai Shapley secara eksak.
:::

## B.6 WDCNN (*Wide First-layer Kernels*)

### Mengapa dipakai, dan riwayatnya

WDCNN dirancang khusus oleh Zhang dkk. (2017) untuk klasifikasi kerusakan *bearing* langsung dari *raw signal*, dengan ketahanan terhadap *noise* dan kemampuan *domain adaptation*. Sebelumnya Guo dkk. (2016) menunjukkan CNN satu dimensi dapat mengklasifikasi CWRU tanpa *feature engineering*, dan Wen dkk. (2020) mengubah sinyal menjadi citra untuk ResNet-50. WDCNN dipilih karena membaca sinyal satu dimensi apa adanya, sehingga *attribution* SHAP dapat dipetakan ke setiap titik waktu. Tujuan ini tidak dapat dicapai bila sinyal lebih dulu diubah menjadi citra atau spektrogram.

Ciri utamanya adalah *kernel* pertama yang lebar, 64 titik dengan *stride* 16, yang bekerja seperti bank filter frekuensi yang dipelajari dari data. Blok berikutnya memakai *kernel* kecil, 3 titik, untuk menggabungkan pola lokal menjadi pola yang lebih abstrak.

### Variabel

$$y_c(t) = \sum_k \sum_{j=0}^{K-1} w_{c,k}(j)\, x_k(st + j) + b_c, \qquad \text{ReLU}(y) = \max(0, y)$$

$$p_c = \frac{\exp(z_c)}{\sum_{j=1}^{10} \exp(z_j)}, \qquad \mathcal{L}_{\text{CE}} = -\log p_y$$

| Lambang | Arti | Nilai |
|---|---|---|
| $x_k(\cdot)$ | *Input* kanal ke-$k$; di layer pertama berupa *raw signal* Z-score | 1 × 2.048 |
| $K$ | Lebar *kernel* (jumlah titik yang dilihat satu filter) | 64 di Conv 1; 3 di Conv 2–5 |
| $s$ | *Stride*, yaitu langkah pergeseran filter | 16 di Conv 1; 1 di Conv 2–5 |
| $w_{c,k}(j)$, $b_c$ | *Weights* dan *bias* filter ke-$c$ | dipelajari |
| Jumlah filter | Banyaknya pola yang dipelajari tiap blok | 16, 32, 64, 64, 64 |
| BatchNorm | Menormalkan aktivasi setiap *batch* agar pelatihan stabil | di semua blok (Varian A) |
| MaxPool 2 | Mengambil nilai terbesar dari setiap dua titik; panjang peta *feature* menjadi separuh | 128 → 4 titik |
| FC | *Fully connected layer* setelah *flatten* 64 × 4 = 256 elemen | 100 neuron |
| *Dropout* | Peluang neuron dimatikan saat pelatihan | 0,5 |
| $z_c$, $p_c$ | Skor (*logit*) dan probabilitas kelas ke-$c$ | 10 kelas |
| $\mathcal{L}_{\text{CE}}$ | *Cross-entropy loss* untuk kelas benar $y$ | – |

*Softmax* dipilih karena kelas CWRU saling eksklusif. Pasangan *softmax* dan *cross-entropy* menghasilkan gradien sederhana, yaitu selisih probabilitas prediksi dan label, sehingga pelatihan stabil. Pelatihan memakai Adam, *learning rate* 0,001, *batch* 64, paling lama 80 epoch dengan *early stopping*, total sekitar 60.710 parameter.

### Tiga varian ablasi

- **Varian A**: WDCNN penuh, *kernel* 64, BatchNorm aktif. Akurasi 99,87% (749 dari 750), *macro* F1 0,997.
- **Varian B**: *kernel* pertama diperkecil menjadi 3 dengan *stride* 1. Parameter naik 7,3 kali (443.734) karena reduksi dimensi oleh *stride* lebar hilang.
- **Varian C**: BatchNorm dihapus. Varian ini dipakai untuk menguji novelti N2.

### Hati-hati dengan angka 42,67 ms

Slide 10 dan 14 menyebut *receptive field* sekitar 42,67 ms. Angka 42,67 ms adalah panjang seluruh segmen (2.048 titik pada 48 kHz). *Kernel* pertama sendiri hanya mencakup 64 titik, yaitu 1,33 ms. Bila dihitung lapis demi lapis, satu unit pada blok konvolusi kelima melihat sekitar 1.520 titik (sekitar 31,7 ms), dan *layer* FC melihat seluruh 2.048 titik. Bila penguji menanyakan, jawaban yang aman: "Seluruh segmen 42,67 ms dibaca model; *kernel* pertama 1,33 ms berperan sebagai bank filter."

::: {.jawab}
**Jawaban singkat.** WDCNN dari Zhang dkk. (2017) dirancang untuk *raw signal bearing*. *Kernel* lebar di *layer* pertama berfungsi sebagai filter frekuensi yang dipelajari sendiri, jadi tidak perlu *feature engineering*. Karena *input*-nya sinyal mentah satu dimensi, setiap titik waktu dapat diberi nilai SHAP, dan itulah yang memungkinkan FSM.
:::

## B.7 SHAP: KernelExplainer, TreeExplainer, dan DeepExplainer

### Mengapa dipakai, dan riwayatnya

SHAP (Lundberg dan Lee, 2017) membagi prediksi model menjadi kontribusi setiap *feature* memakai nilai Shapley dari teori permainan kooperatif. Di antara metode XAI, SHAP paling luas dipakai pada diagnosis *bearing* karena jaminan aksiomatiknya dan dukungan untuk banyak jenis model (Santos dkk., 2024). Metode lain ditinjau di Subbab II.4.1: *saliency map* (Simonyan dkk., 2014) dan Grad-CAM (Selvaraju dkk., 2017) peka terhadap *noise*; Integrated Gradients (Sundararajan dkk., 2017) memerlukan *baseline*; LIME (Ribeiro dkk., 2016) hanya mendekati model secara lokal.

SHAP dipilih karena satu kerangka yang sama dapat dipakai untuk ketiga kelompok algoritma, dengan varian yang disesuaikan struktur modelnya. Hal ini membuat penjelasan antarkelompok dapat dibandingkan setidaknya secara kualitatif.

### Variabel

$$f(\mathbf{x}) = \phi_0 + \sum_{i=1}^{M} \phi_i \qquad \text{(sifat local accuracy, Gambar II.5)}$$

$$\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!} \left[f(S \cup \{i\}) - f(S)\right] \qquad \text{[tidak di naskah]}$$

| Lambang | Arti |
|---|---|
| $\phi_i$ | Nilai SHAP *feature* ke-$i$: kontribusi rata-rata *feature* itu di semua kemungkinan urutan masuknya *feature* |
| $\phi_0$ | *Base value*, yaitu rata-rata *output* model pada *background dataset*, $\mathbb{E}[f(z)]$ |
| $F$, $S$ | Himpunan semua *feature* dan himpunan bagian *feature* tanpa *feature* $i$ |
| $M$ | Jumlah *feature*: 9 untuk model *kernel* dan *tree*; 2.048 posisi untuk WDCNN |
| *Background* | *Sample* acuan yang mewakili "tidak ada informasi" |

### Tiga varian dan alasan pemilihannya

| Varian | Model | Cara kerja | Mengapa varian ini |
|---|---|---|---|
| KernelExplainer | SVM, LR | Mengestimasi nilai Shapley dengan regresi linear berbobot ala LIME dan *sampling* Monte Carlo | SVM tidak punya struktur *tree* maupun gradien; hanya varian model-agnostik yang dapat dipakai |
| TreeExplainer | DT, RF, XGBoost | Algoritma TreeSHAP menelusuri cabang *tree* secara eksak (Lundberg dkk., 2020), kompleksitas $O(TLD^2)$ | Eksak dan cepat; 750 *sample* uji selesai sekitar 30 detik di CPU |
| DeepExplainer | WDCNN | Mengadaptasi DeepLIFT (Shrikumar dkk., 2017): selisih aktivasi terhadap *background* dipropagasikan mundur | Satu-satunya yang praktis untuk 2.048 dimensi *input* |

Pada TreeExplainer, $T$ adalah jumlah *tree*, $L$ jumlah daun, dan $D$ kedalaman maksimum. DeepExplainer memakai *background* 300 *sample* (30 per kelas) dan menjelaskan 500 *sample* uji (50 per kelas), sehingga menghasilkan 500 × 10 × 2.048 = 10,24 juta nilai SHAP. Nilai SHAP antara kelompok *kernel* dan *tree* tidak dapat dibandingkan secara kuantitatif, karena KernelExplainer memakai distribusi marginal sedangkan TreeExplainer memakai distribusi kondisional; perbandingan dibatasi pada urutan *feature* teratas.

### Mengapa model digabung dengan *explainer*

Model diagnosis yang akurat belum cukup untuk dipakai di pabrik. Kelas rusak jauh lebih jarang daripada kelas sehat, alarm palsu menghentikan produksi, dan alarm yang terlewat berujung *functional failure* (Subbab II.4.1). Penjelasan SHAP memungkinkan insinyur memeriksa apakah model melihat impuls cacat atau artefak sebelum bertindak. Batasnya juga perlu disampaikan: SHAP menunjukkan bagian *input* yang memengaruhi keputusan, bukan membuktikan penyebab kerusakan.

::: {.jawab}
**Jawaban singkat.** SHAP dipakai karena satu kerangka berlaku untuk semua model, dengan varian yang sesuai strukturnya: Kernel untuk SVM dan LR, Tree untuk model *tree*, Deep untuk WDCNN. Yang dihasilkan adalah *attribution*, yaitu bagian *input* mana yang dipakai model, bukan bukti sebab-akibat.
:::

## B.8 *Fault Signature Maps* (FSM)

### Mengapa dipakai

Nilai SHAP per *sample* bersifat lokal dan berisik: dua sinyal dari kelas yang sama dapat memberi peta yang berbeda. FSM meringkas ribuan nilai SHAP DeepExplainer menjadi satu peta per kelas kerusakan pada resolusi penuh 2.048 titik, sehingga perilaku model dapat dibandingkan antarkelas. FSM adalah kontribusi disertasi ini (novelti N1; Suharto dkk., 2026).

Studi terdekat berbeda di salah satu sisi. Jeon dkk. (2025) memakai *class activation mapping* pada spektrogram STFT; Lin dan Jhang (2021) memakai Grad-CAM pada *raw signal* tanpa metrik kuantitatif; Mey dan Neufeld (2022) membandingkan Grad-CAM, LRP, dan LIME pada spektrum; Chen dkk. (2025) memindahkan SHAP ke domain *cyclic-spectral*. FSM menambahkan tiga hal sekaligus: *attribution* di setiap titik *raw signal*, agregasi per kelas, dan validasi dengan tiga metrik kuantitatif.

### Variabel: tiga varian peta

$$\text{FSM}^{\text{signed}}_c[p] = \frac{1}{|\mathcal{D}_c|} \sum_{\mathbf{x} \in \mathcal{D}_c} \phi^{(c)}(\mathbf{x})[p] \qquad \text{(IV.1)}$$

$$\text{FSM}^{\text{abs}}_c[p] = \frac{1}{|\mathcal{D}_c|} \sum_{\mathbf{x} \in \mathcal{D}_c} \left|\phi^{(c)}(\mathbf{x})[p]\right| \qquad \text{(IV.2)}$$

$$\text{FSM}^{\text{var}}_c[p] = \frac{1}{|\mathcal{D}_c|} \sum_{\mathbf{x} \in \mathcal{D}_c} \left(\phi^{(c)}(\mathbf{x})[p] - \text{FSM}^{\text{signed}}_c[p]\right)^2 \qquad \text{(IV.3)}$$

| Lambang | Arti |
|---|---|
| $c$ | Kelas kerusakan (sepuluh kelas) |
| $p$ | Posisi titik dalam segmen, 1 sampai 2.048 |
| $\phi^{(c)}(\mathbf{x})[p]$ | Nilai SHAP kelas $c$ pada posisi $p$ untuk *sample* $\mathbf{x}$ |
| $\mathcal{D}_c$ | Himpunan *sample* uji kelas $c$; $\lvert\mathcal{D}_c\rvert = 50$ |
| *Signed* | Arah kontribusi: positif mendorong ke kelas $c$, negatif menjauhkan |
| *Absolute* | Besar kontribusi tanpa arah; dipakai sebagai FSM utama |
| *Variance* | Konsistensi antar*sample*; variansi rendah berarti pola dapat diandalkan sebagai *fingerprint* |

Pembagi $\lvert\mathcal{D}_c\rvert$, bukan $\lvert\mathcal{D}_c\rvert - 1$, dipakai karena variansi di sini mendeskripsikan sebaran pada himpunan yang dianalisis, bukan menduga variansi populasi.

### Variabel: tiga metrik validasi

$$\rho = \frac{1}{C} \sum_{c=1}^{C} \frac{\text{FSM}^{\text{abs}}_c|_{\text{subset}_1} \cdot \text{FSM}^{\text{abs}}_c|_{\text{subset}_2}}{\lVert \text{FSM}^{\text{abs}}_c|_{\text{subset}_1} \rVert_2\, \lVert \text{FSM}^{\text{abs}}_c|_{\text{subset}_2} \rVert_2} \qquad \text{(III.8)}$$

$$D = \frac{\bar{\rho}_{\text{inter}}}{\bar{\rho}_{\text{intra}}} \qquad \text{(III.6)}$$

$$M_c = \frac{\left|\{p : \text{FSM}_c[p]_{0,007} < \text{FSM}_c[p]_{0,014} < \text{FSM}_c[p]_{0,021}\}\right|}{P} \qquad \text{(III.7)}$$

| Metrik | Arti | Hasil |
|---|---|---|
| $\rho$, *split-half stability* | Data uji dibelah dua secara acak, FSM dibuat di tiap belahan, lalu dibandingkan dengan kemiripan kosinus. Nilai ≥ 0,90 berarti sangat stabil | 0,940 |
| $D$, *discriminability index* | Rasio kemiripan kosinus antarkelas terhadap dalam kelas, memakai 20 pasang *sample* acak per kelas | 0,216 |
| $M_c$, *severity monotonicity* | Fraksi posisi yang *attribution*-nya naik terus dari 0,007 ke 0,014 ke 0,021 inci; $P = 2.048$ | Ball 17,6%, IR 13,8%, OR 8,6% |

Arah $D$ perlu dihafal dengan benar. Naskah menulis $D > 1$ berarti FSM lebih mudah dibedakan antarkelas. Nilai 0,216 yang jauh di bawah 1 dijelaskan sebagai dominasi pola energi latar yang sama di seluruh 2.048 posisi, yang menutupi pola khas kelas.

### Temuan yang perlu dikuasai

1. **Morfologi impuls, bukan periodisitas BPFx.** Puncak FSM tidak menumpuk pada kelipatan periode BPFO, BPFI, atau BSF. WDCNN mengenali kerusakan dari bentuk impuls transien. Hal ini sejalan dengan lebar *kernel* dan menjadi alasan FSM berpotensi dipindahkan ke geometri *bearing* lain tanpa kalibrasi BPFx.
2. **Trade-off BatchNorm (novelti N2).** Menghapus BatchNorm menaikkan $D$ dari 0,315 ke 0,735 (sekitar +133%) dengan penurunan akurasi 3,60 poin persentase pada subset ablasi 50 epoch. BatchNorm menormalkan aktivasi antar*sample*, sehingga perbedaan amplitudo khas kelas ikut tertekan di peta *attribution*.

::: {.jawab}
**Jawaban singkat.** FSM mengubah nilai SHAP per sinyal menjadi satu sidik jari per kelas di 2.048 titik, lalu mengujinya dengan tiga metrik. Peta itu stabil (0,940), tetapi daya bedanya rendah (0,216) karena pola energi latar dominan, dan naik menjadi 0,735 bila BatchNorm dihapus. Model ternyata membaca bentuk impuls, bukan jarak antarimpuls.
:::

# Bagian C. Jalur Prognosis

Jalur prognosis menjawab pertanyaan *kapan harus bertindak*. *Input*-nya sekuens HI 36-D dari dataset PHM2012 dan XJTU-SY, dan *output*-nya fraksi RUL yang turun linear dari 1,0 (*bearing* baru) ke 0,0 (*end-of-life*). Pada PHM2012, *end-of-life* ditetapkan saat amplitudo RMS vibrasi melampaui 20 g (Nectoux dkk., 2012).

## C.0 Mengapa Tiga *Backbone*

Ketiga *backbone* tidak digabung menjadi *ensemble*. Ketiganya sengaja dipilih dengan bias induktif yang berbeda, yaitu cara arsitektur "mengasumsikan" bentuk data, agar uji SAE-BPFx tidak bergantung pada satu paradigma arsitektur (Subbab V.1). Bila pola dominansi BPFx muncul di ketiga arsitektur, pola itu bukan artefak satu desain (novelti N4).

Pemilihan didahului praskrining dua belas arsitektur selama 30 epoch dengan satu *seed* (Tabel V.7). Hasilnya tidak ada arsitektur yang dominan: N-BEATS-RUL terbaik di PHM2012, sedangkan Mamba-xLSTM-Net terbaik di XJTU-SY tetapi peringkat kesepuluh di PHM2012. Ketiga *backbone* akhir dipilih berdasarkan bias induktif dan ukuran model, bukan peringkat RMSE. Ukurannya juga bertingkat, sekitar 249 ribu sampai 898 ribu parameter, sehingga sesuai untuk tier yang berbeda.

Dua alternatif yang tidak dipilih juga perlu dikuasai alasannya. LSTM klasik (Hochreiter dan Schmidhuber, 1997) dominan dalam prognosis *bearing*, tetapi memorinya berupa vektor dan *gating* sigmoidnya mudah jenuh. Transformer (Vaswani dkk., 2017) menangkap konteks global, tetapi kompleksitasnya kuadratik $O(L^2)$ terhadap panjang sekuens (Tay dkk., 2021). Mamba dan xLSTM mengatasi kedua keterbatasan itu dari sudut yang berbeda.

::: {.jawab}
**Jawaban singkat.** Tiga *backbone* dipakai sebagai tiga "saksi" yang cara berpikirnya berbeda: model *state-space* dengan memori matriks, model dengan *prior* bentuk kurva, dan model konvolusi ringan. Bila ketiganya menyimpan informasi BPFx dengan urutan yang sama, temuan itu tidak bergantung pada satu arsitektur.
:::

## C.1 Mamba (*Selective State Space Model*)

### Mengapa dipakai, dan riwayatnya

Mamba (Gu dan Dao, 2023) awalnya dikembangkan untuk pemodelan sekuens panjang, terutama bahasa, sebagai alternatif Transformer dengan kompleksitas linear $O(L)$. Sejak 2024 Mamba mulai dipakai untuk prediksi RUL *bearing*: Zhang dkk. (2025) memakai modul Mamba untuk data multisensor, dan Liu dkk. (2025) menambahkan *multi-head attention* pada Mamba. Studi-studi itu masih berfokus pada akurasi, belum memeriksa isi ruang latennya.

Mamba dipilih karena mekanisme selektifnya menilai relevansi setiap rekaman secara dinamis. Perubahan kecil pada spektrum getaran di awal trajektori degradasi tetap dapat memengaruhi estimasi RUL tanpa harus dilacak secara eksplisit. Implementasi disertasi ini memakai varian Mamba-3 (Lahoti dkk., 2026).

### Variabel

$$h_t = \bar{A}_t\, h_{t-1} + \bar{B}_t\, x_t, \qquad y_t = C_t\, h_t$$

| Lambang | Arti |
|---|---|
| $x_t$ | *Input* pada langkah waktu $t$, yaitu vektor HI yang sudah diproyeksikan ke $d_{\text{model}}$ |
| $h_t$ | *State* tersembunyi: ringkasan seluruh rekaman sebelumnya |
| $\bar{A}_t$ | Seberapa banyak *state* lama dipertahankan (lupa atau ingat) |
| $\bar{B}_t$ | Seberapa banyak *input* baru dimasukkan ke *state* |
| $C_t$ | Cara membaca *state* menjadi *output* |
| $\Delta_t$ | Langkah diskretisasi; $\Delta_t$ besar berarti *input* saat ini lebih diperhatikan |
| $y_t$ | *Output* blok Mamba pada langkah $t$ |

Kata *selective* berarti $\Delta_t$, $B_t$, dan $C_t$ dihitung dari *input* $x_t$ melalui *linear projection*, sehingga berubah sesuai isi sinyal. Pada Mamba asli, $A$ adalah parameter yang dipelajari; Mamba-3 juga membuat $A$ bergantung pada *input*. Yang diperbarui oleh *backpropagation* adalah *weights* pada *projection*, *bias* B dan C, dan parameter normalisasi; $\Delta_t$, $A_t$, $B_t$, $C_t$ dihitung ulang setiap rekaman. Di kode, blok Mamba berjalan dua arah (*bidirectional*) dengan $d_{\text{state}} = 128$ dan *expand* 2.

## C.2 xLSTM dan Sel mLSTM

### Mengapa dipakai, dan riwayatnya

xLSTM (Beck dkk., 2024) merevitalisasi LSTM untuk pemodelan bahasa skala besar. Dua perubahannya penting untuk RUL: *exponential gating* menggantikan sigmoid yang mudah jenuh, dan *matrix memory* pada sel mLSTM menyimpan asosiasi *key-value* dengan kapasitas jauh lebih besar dari memori vektor LSTM klasik. Komponen mLSTM dipakai untuk menjaga memori rekuren yang presisi, melengkapi Mamba yang efisien tetapi meringkas konteks.

### Variabel

Persamaan mLSTM menurut Beck dkk. (2024) **[tidak dituliskan sebagai rumus di naskah; naskah memakai Gambar II.11]**:

$$C_t = f_t\, C_{t-1} + i_t\, \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{n}_t = f_t\, \mathbf{n}_{t-1} + i_t\, \mathbf{k}_t$$

$$\mathbf{h}_t = \mathbf{o}_t \odot \frac{C_t\, \mathbf{q}_t}{\max\{|\mathbf{n}_t^\top \mathbf{q}_t|,\, 1\}}, \qquad i_t = \exp(\tilde{i}_t)$$

| Lambang | Arti |
|---|---|
| $C_t \in \mathbb{R}^{d \times d}$ | *Matrix memory*, sesuai notasi naskah V.1.1 |
| $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t$ | *Query*, *key*, dan *value*: *linear projection* dari *input* |
| $i_t$ | *Input gate* eksponensial: seberapa kuat pasangan *key-value* baru disimpan |
| $f_t$ | *Forget gate*: seberapa banyak memori lama dipertahankan |
| $\mathbf{o}_t$ | *Output gate* |
| $\mathbf{n}_t$ | Vektor normalisasi agar *output* tidak meledak akibat *gate* eksponensial |
| $\odot$ | Perkalian elemen demi elemen |

## C.3 Mamba-xLSTM-Net dan *Gated Fusion*

### Mengapa Mamba dan mLSTM dikombinasikan

Mamba dan mLSTM menutup kelemahan satu sama lain. Mamba efisien dan selektif untuk konteks panjang, tetapi meringkas sejarah ke dalam *state* berukuran tetap. mLSTM menyimpan detail dalam *matrix memory*, tetapi lebih mahal. Gabungan keduanya menargetkan pemodelan konteks panjang dengan presisi tinggi (Tabel V.1). Kedua cabang diproses berdampingan, lalu *gated fusion* menentukan per dimensi dan per langkah waktu cabang mana yang lebih dipercaya.

### Variabel

Bentuk *gated fusion* di kode (`fusion.py`); naskah menyebutnya "proyeksi linier berbobot yang dapat dilatih":

$$\mathbf{g} = \sigma\!\left(W\,[\mathbf{h}_A; \mathbf{h}_B] + \mathbf{b}\right), \qquad \mathbf{h} = \mathbf{g} \odot \mathbf{h}_A + (1 - \mathbf{g}) \odot \mathbf{h}_B$$

| Lambang | Arti | Nilai |
|---|---|---|
| HI 36-D | *Input* per rekaman | 36 *feature* |
| $L_{\text{win}}$ | Panjang *window* | 64 (PHM2012), 32 (XJTU-SY) |
| $d_{\text{model}}$ | Dimensi model setelah *projection* 36 → $d$ | 128 (PHM2012), 112 (XJTU-SY) |
| $\mathbf{h}_A$, $\mathbf{h}_B$ | *Output* cabang xLSTM dan cabang Mamba | dimensi $d_{\text{model}}$ |
| $[\,;\,]$ | Penggabungan (*concatenation*) dua vektor | – |
| $\mathbf{g}$ | *Gate* fusi bernilai 0 sampai 1 per dimensi; $g$ mendekati 1 berarti cabang xLSTM lebih dipakai | dipelajari |
| $\mathbf{h}$ | Representasi laten *hidden state* yang disadap untuk SAE | $d = 128$ |
| *Regression head* | LayerNorm → Linear → GELU → Dropout → Linear → Sigmoid; Sigmoid membatasi RUL di [0, 1] | *hidden* 64, *dropout* 0,1 |
| Parameter total | – | sekitar 898 ribu (PHM2012), 811 ribu (XJTU-SY) |

Di kode, cabang xLSTM berisi tiga blok (dua mLSTM dan satu sLSTM) dan cabang Mamba berisi dua blok dua arah. Slide 12 menulis "tiga pasang", yang merupakan penyederhanaan; lihat Bagian E.

::: {.jawab}
**Jawaban singkat.** Mamba membaca sekuens panjang dengan efisien dan selektif, sedangkan mLSTM menyimpan detail dalam memori berbentuk matriks. *Gated fusion* adalah sakelar yang dipelajari: untuk setiap dimensi ia memutuskan berapa persen informasi diambil dari masing-masing cabang. Model ini menang di XJTU-SY dengan RMSE 0,213.
:::

## C.4 N-BEATS-xLSTM-RUL

### Mengapa dipakai, dan riwayatnya

N-BEATS (Oreshkin dkk., 2020) awalnya dirancang untuk peramalan deret waktu yang dapat diinterpretasi, dengan dekomposisi eksplisit menjadi komponen *trend* dan *seasonality* tanpa metode XAI *post-hoc*. Disertasi ini mengganti basis *seasonality* dengan basis yang bermakna fisik untuk degradasi *bearing*, sehingga model membawa *prior* tentang bentuk kurva degradasi. Keunggulan utamanya adalah stabilitas lintas *seed*: karena bentuk kurva sudah "diketahui", ruang solusi yang dijelajahi *optimizer* lebih sempit.

### Mengapa xLSTM dan N-BEATS dikombinasikan

N-BEATS murni melihat *window* sebagai deretan angka tanpa memori jangka panjang. *Front-end* xLSTM dua blok ditempatkan di depan *stack* basis-blok agar konteks sekuens yang sudah terakumulasi ikut memodulasi koefisien basis sebelum dekomposisi berlangsung.

### Variabel

Prinsip *doubly residual stacking* (Gambar V.2) **[rumus tidak di naskah]**:

$$\mathbf{x}_{\ell+1} = \mathbf{x}_\ell - \hat{\mathbf{x}}_\ell, \qquad \hat{y} = \text{clamp}_{[0,1]}\Big(\sum_\ell \hat{y}_\ell\Big)$$

| Lambang | Arti |
|---|---|
| $\mathbf{x}_\ell$ | *Input* ke blok ke-$\ell$ |
| $\hat{\mathbf{x}}_\ell$ | *Backcast*: bagian *input* yang sudah dijelaskan blok ke-$\ell$, dikurangkan sebelum masuk blok berikutnya |
| $\hat{y}_\ell$ | *Forecast*: sumbangan blok ke-$\ell$ terhadap estimasi RUL |
| *Trend* | Basis polinomial Bernstein derajat 4: penurunan RUL jangka panjang yang linear atau kuadratik |
| *Wear* | Basis sinus dan kosinus pada BPFO, BPFI, BSF, FTF, 2×BPFO, dan 2×BPFI pada waktu akuisisi: percepatan degradasi menjelang akhir umur |
| *Shock* | Basis *wavelet* Gabor (impuls lokal) yang ditimbang kurtosis *window*: lonjakan mendadak saat masuk fase degradasi akseleratif |
| *Clamp* | Membatasi hasil penjumlahan ke rentang [0, 1] |
| Parameter | sekitar 459 ribu |

Polinomial Bernstein derajat $n$ berbentuk $b_{k,n}(\tau) = \binom{n}{k} \tau^k (1-\tau)^{n-k}$ dengan $\tau$ waktu ternormalisasi di dalam *window* **[tidak di naskah]**. Basis ini dipilih karena koefisiennya dapat dibatasi agar kurva *trend* monoton.

Perlu dicatat, basis *wear* memakai frekuensi BPFx pada skala waktu akuisisi rekaman, bukan pada skala *raw signal*. BPFx di sini adalah bentuk basis, bukan *input* data, sehingga tidak bertentangan dengan pernyataan bahwa BPFx tidak pernah menjadi *input* model. Pertanyaan ini cukup mungkin diajukan.

::: {.jawab}
**Jawaban singkat.** N-BEATS memecah estimasi RUL menjadi tiga komponen yang bermakna: *trend* jangka panjang, *wear* yang makin cepat, dan *shock* yang mendadak. xLSTM di depannya memberi konteks sekuens. Hasilnya model yang paling stabil lintas *seed*.
:::

## C.5 SparseGate-TCN-RUL

### Mengapa dipakai, dan riwayatnya

TCN (*Temporal Convolutional Network*) diusulkan Bai dkk. (2018) sebagai pembanding umum untuk pemodelan sekuens, dan terbukti setara atau lebih baik dari jaringan rekuren pada banyak tugas, dengan pemrosesan paralel. TCN dipakai dalam prognosis *bearing* karena konvolusi kausal berlapis memperluas jangkauan temporal tanpa rekurensi. Dengan sekitar 249 ribu parameter, model ini paling ringan dan menjadi kandidat untuk Edge Server. Model ini juga menang di PHM2012 dengan RMSE 0,226.

### Mengapa *sparse gate*, *attention*, dan TCN dikombinasikan

Tiga komponen ini menjawab tiga pertanyaan berbeda. *Sparse feature gate* menjawab *feature* HI mana yang relevan pada setiap langkah waktu. *Cross-feature attention* menjawab *feature* mana yang perlu dibaca bersama, misalnya RMS dengan kurtosis. Stack TCN menjawab bagaimana pola itu berkembang sepanjang *window*. Dengan *gate* di depan, *feature* yang kurang relevan praktis tidak diteruskan, sehingga biaya inferensi turun.

### Variabel

*Dilated causal convolution* **[rumus tidak di naskah]**:

$$y(t) = \sum_{j=0}^{K-1} w(j)\, x(t - d \cdot j)$$

| Lambang | Arti | Nilai |
|---|---|---|
| $K$ | Lebar *kernel* | 3 |
| $d$ | Laju dilatasi: jarak antartitik yang dibaca | 1, 2, 4, 8 pada empat blok |
| Kausal | Hanya membaca masa lalu ($t - d \cdot j$), tidak membocorkan masa depan | – |
| Kanal TCN | Lebar tiap blok | 64, 64, 128, 128 |
| *Receptive field* | Panjang sejarah yang dilihat satu *output*: $1 + 2(K-1)\sum d = 61$ rekaman (dua konvolusi per blok) | 61 |
| $\mathbf{g}_t \in [0,1]^{36}$ | *Sparse feature gate*: nilai sigmoid per *feature* per langkah waktu, dihitung dari konteks lokal lima langkah | *hidden* 32 |
| $\lambda_{\text{sparse}}$ | Penalti L1 yang mendorong sebagian besar *gate* ke nol | 0,001 |
| $\lambda_{\text{entropy}}$ | Penalti entropi untuk keragaman *gate* | 0,001 |
| *Cross-feature attention* | *Multi-head attention* antar*feature* | 4 *head*, dimensi 32 |
| *Quantile head* | Mengeluarkan P5, P50, P95; P50 dilaporkan sebagai RUL | – |

*Quantile head* di kode menjamin urutan kuantil secara matematis: $P_{50} = \sigma(z_{50})$, $P_5 = P_{50} - \text{softplus}(z_{\text{lo}})$, dan $P_{95} = P_{50} + \text{softplus}(z_{\text{hi}})$. Pelatihannya memakai *pinball loss*. Hanya median yang dilaporkan, sehingga disertasi tidak mengklaim kuantifikasi ketidakpastian RUL.

### Dua makna *sparse* yang berbeda

Istilah *sparse* pada model ini berbeda dari *sparse* pada Top-k SAE (Subbab V.1.3). *Sparse gate* bekerja lunak pada *input feature* model prediksi dan sparsitasnya didorong oleh penalti L1. Top-k SAE bekerja tegas pada representasi laten: dari 1.024 aktivasi, hanya 51 terbesar yang dipertahankan. Kedua mekanisme sama-sama mengabaikan nilai kecil, tetapi tujuannya berbeda: yang pertama untuk efisiensi prediksi, yang kedua untuk interpretasi.

::: {.jawab}
**Jawaban singkat.** SparseGate-TCN memilih *feature* yang relevan dengan *gate*, membaca interaksi antar*feature* dengan *attention*, lalu membaca pola waktu dengan *dilated causal convolution*. Model ini paling ringan, sehingga cocok untuk Edge Server, dan menang di PHM2012.
:::

## C.6 Protokol Pelatihan dan Metrik Prognosis

### Mengapa protokol disamakan

Ketiga *backbone* dilatih dengan jumlah epoch, *optimizer*, jadwal *learning rate*, presisi, dan *seed* yang sama, agar perbedaan hasil berasal dari arsitektur, bukan dari cara pelatihan. Pelatihan berlangsung 75 epoch penuh tanpa *early stopping* dengan tiga *seed* (42, 43, 44). *Optimizer*-nya AdamW (Loshchilov dan Hutter, 2019) dengan *cosine annealing*, presisi bf16-mixed, dan *checkpoint* RMSE validasi terbaik.

### Variabel metrik

$$\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (r_i - \hat{r}_i)^2} \qquad \text{(III.9)}$$

$$E_i = 100 \cdot \frac{r_i - \hat{r}_i}{r_i}, \qquad A_i = \begin{cases} \exp\!\left(-\ln 0{,}5 \cdot E_i / 5\right), & E_i \le 0 \\ \exp\!\left(+\ln 0{,}5 \cdot E_i / 20\right), & E_i > 0 \end{cases} \qquad \text{(III.11–III.12)}$$

$$\text{PHM Score} = \frac{1}{N}\sum_{i=1}^{N} A_i \in [0, 1] \qquad \text{(III.13)}$$

| Lambang | Arti |
|---|---|
| $r_i$, $\hat{r}_i$ | RUL sebenarnya dan RUL prediksi untuk *sample* ke-$i$ |
| $N$ | Jumlah *sample* uji |
| $E_i$ | *Error* persentase; negatif berarti prediksi terlambat (RUL ditaksir terlalu besar) |
| $A_i$ | Skor satu prediksi, 1 bila sempurna |
| Konstanta 5 dan 20 | Prediksi terlambat dihukum lebih berat (pembagi 5) daripada prediksi terlalu cepat (pembagi 20) |

Asimetri PHM Score berasal dari kompetisi IEEE PHM 2012 (Nectoux dkk., 2012) dan mencerminkan konsekuensi operasional: terlambat mengganti *bearing* lebih mahal daripada mengganti terlalu cepat. Karena XJTU-SY tidak punya konvensi PHM Score resmi, RMSE dipakai sebagai satu-satunya metrik yang adil lintas dataset.

Bentuk eksponen pada naskah sulit dibaca dari PDF; bentuk di atas mengikuti konvensi PHM 2012. Periksa kembali Persamaan III.12 di Word sebelum sidang.

### Hasil yang perlu dihafal

| Dataset | Pemenang | RMSE (rerata ± simpangan baku, tiga *seed*) | PHM Score |
|---|---|---|---|
| PHM2012 | SparseGate-TCN-RUL | 0,226 ± 0,030 | 0,904 |
| XJTU-SY | Mamba-xLSTM-Net | 0,213 ± 0,056 | 0,938 |

Nilai R² ketiga *backbone* hanya 0,08 sampai 0,36. Sebagian besar variasi RUL di fase sehat belum dapat dijelaskan dari sinyal, karena pada fase itu *bearing* belum menunjukkan gejala sementara label RUL tetap turun linear. Akui keterbatasan ini secara terbuka; praskrining menunjukkan R² rendah juga terjadi pada semua arsitektur di XJTU-SY.

## C.7 Top-k *Sparse Autoencoder* (SAE)

### Mengapa dipakai, dan riwayatnya

Elhage dkk. (2022) merumuskan hipotesis superposisi: *neural network* menyimpan lebih banyak konsep daripada jumlah neuronnya, sehingga satu neuron merespons campuran beberapa konsep (*polysemantic*). Akibatnya, membaca neuron satu per satu tidak dapat menjawab apakah model "tahu" BPFO. *Sparse autoencoder* (Makhzani dan Frey, 2014) mengurai aktivasi menjadi kamus *feature* yang lebih banyak tetapi jarang aktif, sehingga setiap *feature* cenderung mewakili satu konsep (*monosemantic*).

Sebelum disertasi ini, SAE dipakai untuk interpretabilitas mekanistik model bahasa: Bricken dkk. (2023) dan Cunningham dkk. (2023) menemukan *feature* yang dapat ditafsirkan pada model bahasa, dan Templeton dkk. (2024) mengekstrak jutaan *feature* dari model produksi skala besar. Oublal dkk. (2026) memakai SAE pada model deret waktu (TimeSAE), tetapi tanpa konsep fisik yang ditetapkan sebelumnya. Disertasi ini membawa SAE ke prognosis *bearing* untuk pertama kalinya (novelti N3), dengan keuntungan bahwa konsep yang dicari, yaitu BPFx, terdefinisi secara matematis.

Tabel II.5 merangkum alasan pemilihan Top-k SAE dengan empat syarat. Metode harus bekerja pada representasi laten, bukan pada *input*; harus menghasilkan *feature* satu konsep; harus memberi kendali sparsitas dengan pelatihan stabil; dan sebaiknya terbukti pada skala besar. Membaca neuron langsung gagal pada syarat kedua; SHAP, Integrated Gradients, dan *attention rollout* gagal pada syarat pertama. Hanya Top-k SAE yang memenuhi keempatnya.

### Variabel

$$\mathbf{z} = \text{TopK}\big(\text{ReLU}(W_{\text{enc}}(\mathbf{h} - \mathbf{b}_{\text{pre}})),\, k\big) \qquad \text{(V.1)}$$

$$\hat{\mathbf{h}} = W_{\text{dec}}\, \mathbf{z} + \mathbf{b}_{\text{pre}} \qquad \text{(V.2)}$$

| Lambang | Arti | Nilai |
|---|---|---|
| $\mathbf{h} \in \mathbb{R}^d$ | *Hidden state backbone* yang sudah dibekukan (*output* langkah waktu terakhir) | $d = 128$ |
| $\mathbf{b}_{\text{pre}} \in \mathbb{R}^d$ | *Bias* pra-*encoder*: memusatkan $\mathbf{h}$ sebelum di-*encode*, lalu ditambahkan kembali setelah *decode* | dipelajari |
| $W_{\text{enc}} \in \mathbb{R}^{d_{\text{lat}} \times d}$ | Matriks *encoder* linear | dipelajari |
| $W_{\text{dec}} \in \mathbb{R}^{d \times d_{\text{lat}}}$ | Matriks *decoder* linear; setiap kolomnya adalah satu "kata" dalam kamus *feature* | dipelajari |
| $d_{\text{lat}}$ | Ukuran kamus laten, delapan kali $d$ (Cunningham dkk., 2023) | 1.024 |
| ReLU | Membuang nilai negatif | – |
| TopK$(\cdot, k)$ | Mempertahankan $k$ nilai terbesar, sisanya dijadikan nol | $k = 51$, sekitar 5% |
| $\mathbf{z} \in \mathbb{R}^{d_{\text{lat}}}$ | Kode laten *sparse*: hanya 51 dari 1.024 entri yang tidak nol | – |
| $\hat{\mathbf{h}}$ | *Reconstruction hidden state* | MSE < 0,001 |

SAE dilatih *post-hoc*: *weights backbone* dibekukan setelah pelatihan prognosis selesai, lalu 20.000 *hidden state* dikumpulkan dari *checkpoint* terbaik. Pelatihan memakai AdamW dan *loss* MSE *reconstruction* selama 50 epoch. Karena SAE tidak mengubah *backbone*, akurasi RUL tidak terpengaruh sama sekali oleh analisis ini.

### Mengapa Top-k, bukan penalti L1

SAE dengan penalti L1 mengalami *shrinkage*: penalti menekan besar aktivasi secara artifisial, termasuk *feature* yang benar-benar aktif. Mekanisme Top-k menjamin tepat $k$ *feature* aktif per *sample* tanpa mengecilkan besaran aktivasi secara sistematis (Makhzani dan Frey, 2014), dan memberi kendali langsung atas tingkat sparsitas.

::: {.jawab}
**Jawaban singkat.** Neuron biasa mencampur banyak konsep, jadi tidak bisa dibaca satu per satu. Top-k SAE menguraikan *hidden state* 128 dimensi menjadi 1.024 *feature*, dan hanya 51 yang aktif per *sample*, sehingga setiap *feature* cenderung mewakili satu konsep. Metode ini terbukti di model bahasa; disertasi ini yang pertama membawanya ke prognosis *bearing*.
:::

## C.8 Pemetaan SAE-BPFx dan Uji Statistik

### Mengapa dipakai

Top-k SAE menghasilkan *feature*, tetapi belum memberi tahu arti fisik *feature* itu. SAE-BPFx menghubungkan setiap *feature* SAE dengan amplitudo *envelope spectrum* di sekitar BPFO, BPFI, BSF, dan FTF, lalu menguji apakah hubungan itu lebih dari kebetulan. Inilah jawaban RM-3, dan alasan ketiga komponen digabung: SAE memberi *feature* yang dapat ditafsirkan, BPFx memberi kunci jawaban fisika, dan uji statistik menyingkirkan kemungkinan kebetulan.

### Variabel: korelasi dan *hit-rate*

$$r_{i,\varphi} = \frac{\sum_r (z_{r,i} - \bar{z}_i)(A_{r,\varphi} - \bar{A}_\varphi)}{\sqrt{\sum_r (z_{r,i} - \bar{z}_i)^2 \cdot \sum_r (A_{r,\varphi} - \bar{A}_\varphi)^2}} \qquad \text{(V.4)}$$

$$H_\varphi = \frac{\left|\{i : |r_{i,\varphi}| \ge 0{,}30\}\right|}{d_{\text{lat}}} \qquad \text{(III.14)}$$

| Lambang | Arti |
|---|---|
| $r$ | Indeks rekaman pada data latih |
| $z_{r,i}$ | Aktivasi *feature* SAE ke-$i$ pada rekaman $r$ |
| $A_{r,\varphi}$ | Amplitudo *envelope spectrum* di pita ±2 Hz sekitar $\varphi$ pada rekaman $r$ (Bagian A.2) |
| $\bar{z}_i$, $\bar{A}_\varphi$ | Rata-rata keduanya atas semua rekaman |
| $r_{i,\varphi}$ | Korelasi Pearson *feature* $i$ dengan BPFx $\varphi$ |
| 0,30 | Ambang korelasi moderat; *feature* dengan $\lvert r\rvert \ge 0{,}30$ disebut *hit* |
| $H_\varphi$ | *Hit-rate*: proporsi *feature* SAE yang menjadi *hit* untuk $\varphi$ |
| $d_{\text{lat}}$ | 1.024 *feature* |

Sebagai gambaran, *hit-rate* BPFI 2,3% pada PHM2012 berarti sekitar 24 dari 1.024 *latent feature* berkorelasi moderat dengan amplitudo BPFI.

### Variabel: uji statistik

$$\text{CI}_{95} = \left[H_\varphi^{(2{,}5\%)},\; H_\varphi^{(97{,}5\%)}\right] \qquad \text{(III.15)}$$

$$p = \frac{\left|\{b : |H_\varphi^{(b)}| \ge |H_\varphi^{\text{obs}}|\}\right| + 1}{B + 1} \qquad \text{(III.16)}$$

| Lambang | Arti | Nilai |
|---|---|---|
| $B$ | Jumlah *resample bootstrap* dan jumlah permutasi | 1.000 |
| $H_\varphi^{(2{,}5\%)}$, $H_\varphi^{(97{,}5\%)}$ | Persentil distribusi *hit-rate* dari *resample* rekaman dengan pengembalian | – |
| $H_\varphi^{(b)}$ | *Hit-rate* pada permutasi ke-$b$, saat amplitudo BPFx diacak terhadap indeks rekaman sehingga hubungan aslinya putus | – |
| $H_\varphi^{\text{obs}}$ | *Hit-rate* yang teramati pada data asli | – |
| "+1" | Koreksi agar $p$ tidak pernah nol; dengan 1.000 permutasi, nilai terkecil sekitar 0,001 | – |
| Ambang Bonferroni | Enam uji primer (2 dataset × 3 arsitektur), $0{,}05 / 6 \approx 0{,}008$ | $p < 0{,}008$ |

Satu BPFx dominan per pasangan (dataset, arsitektur) ditetapkan sebagai uji primer untuk mengendalikan *multiple testing*. BPFx lain dilaporkan sebagai eksploratif.

### Dua *negative control*

1. **Inisialisasi Xavier**: prosedur SAE dijalankan pada *backbone* dengan *weights* acak yang tidak pernah dilatih. Kontrol ini menyingkirkan kemungkinan bahwa korespondensi muncul dari arsitektur saja.
2. **Gaussian *noise***: *hidden state* diganti vektor acak Gaussian dengan rata-rata dan variansi yang sama. Kontrol ini menyingkirkan kemungkinan bahwa prosedur SAE sendiri menciptakan korespondensi semu.

Kedua kontrol menghasilkan *hit-rate* nol atau mendekati nol, sedangkan model terlatih tidak. Analisis *sparsity sweep* dengan $k \in \{10, 51, 102, 205\}$ (1%, 5%, 10%, dan 20%) menunjukkan *hit-rate* non-nol naik monoton terhadap $k$; $k = 51$ dipilih sebagai titik operasi yang representatif, bukan sebagai puncak.

### Hasil yang perlu dihafal (slide 15)

| | BPFI | BPFO | BSF | FTF | Signifikansi |
|---|---|---|---|---|---|
| PHM2012 | 2,3% | 2,0% | 0 | 0 | $p < 0{,}001$; $r$ maksimum 0,447 |
| XJTU-SY | 1,5% | 0,7% | 1,6% | 0,2% | $p < 0{,}001$; $r$ maksimum 0,468 |
| Kontrol Xavier | 0 | 0 | 0 | 0 | mendekati nol |
| Kontrol Gaussian *noise* | 0 | 0 | 0 | 0 | mendekati nol |

Pola ini konsisten dengan mode kerusakan dataset. PHM2012 didominasi *spalling* campuran *inner* dan *outer race*, sehingga BPFI dan BPFO dominan. XJTU-SY tersebar di tiga kondisi beban, mencerminkan keragaman *failure mode*. Porsinya kecil, tetapi bukan kebetulan; klaim yang aman adalah "representasi laten *memuat* informasi BPFx", bukan "model *memahami* fisika".

::: {.jawab}
**Jawaban singkat.** Setiap *feature* SAE dikorelasikan dengan amplitudo BPFx dari *envelope spectrum*. Sekitar 2% *feature* berkorelasi moderat dengan BPFI dan BPFO pada PHM2012, $p < 0{,}001$, sementara dua kontrol negatif memberi nol. Jadi porsinya kecil tetapi signifikan secara statistik, dan urutan dominansinya sama di ketiga *backbone*.
:::

# Bagian D. Mengapa Algoritma-Algoritma Ini Disatukan

## D.1 Dua Lapis XAI dengan Horizon Berbeda

FSM dan SAE-BPFx tampak memberi kesimpulan berbeda, padahal keduanya saling melengkapi. FSM bekerja pada satu segmen 42,67 ms dan tidak menemukan periodisitas BPFx; model diagnosis membaca bentuk impuls. SAE bekerja pada horizon ratusan akuisisi dan menemukan informasi BPFx di ruang laten model prognosis. Periodisitas BPFx memang lebih mudah muncul pada horizon panjang dan melalui *envelope*, bukan pada satu potongan pendek *raw signal*.

| | FSM (diagnosis) | SAE-BPFx (prognosis) |
|---|---|---|
| Yang dijelaskan | Titik *input* mana yang dipakai | Konsep apa yang disimpan di ruang laten |
| Jenis XAI | *Input attribution* | Interpretabilitas mekanistik |
| Horizon | Satu segmen, 42,67 ms | *Window* 32–64 rekaman, ratusan akuisisi |
| Kesesuaian fisik | Morfologi impuls transien | Amplitudo BPFx pada *envelope spectrum* |
| Cara diuji | Stabilitas, diskriminabilitas, monotonisitas | *Bootstrap*, permutasi, dua *negative control* |

## D.2 Diagnosis dan Prognosis Menjadi Satu Keputusan

Diagnosis menentukan *apa* yang rusak, prognosis menentukan *kapan* bertindak. Keduanya dirangkai dalam kerangka tiga tier (slide 18, Subbab V.11):

| Tier | Lokasi | Model | Lapisan XAI | *Output* |
|---|---|---|---|---|
| 1 | *Edge* IoT, SKF IMx-8 | SVM atau LR | SHAP KernelExplainer | *Triage* anomali, ya atau tidak |
| 2 | *Gateway* pabrik | WDCNN | SHAP DeepExplainer dan FSM | Jenis dan keparahan kerusakan |
| 3 | *Cloud* atau GPU | *Backbone* RUL | SAE-BPFx, *bootstrap* CI | Estimasi RUL dan audit laten |

Pembagian ini mengikuti hasil *benchmark*: model ringan di tempat yang sumber dayanya terbatas, model berat di tempat yang komputasinya cukup. Aturan keputusannya sederhana: bila estimasi RUL lebih pendek daripada waktu pengadaan suku cadang ditambah waktu perencanaan henti, penggantian dijadwalkan pada jendela henti terencana berikutnya melalui CMMS.

## D.3 Ringkasan Semua Kombinasi

| Kombinasi | Jenis | Alasan |
|---|---|---|
| Kernel, *tree*, *deep* di diagnosis | *Benchmark*, tidak digabung | Memetakan *trade-off* akurasi, biaya, dan interpretabilitas untuk penempatan tier |
| Tiap model dengan varian SHAP-nya | Model + *explainer* | Varian SHAP harus cocok dengan struktur model |
| SHAP DeepExplainer + agregasi | Membentuk FSM | Mengubah penjelasan lokal yang berisik menjadi sidik jari per kelas |
| Mamba + mLSTM | Satu arsitektur, *gated fusion* | Efisiensi konteks panjang ditambah memori presisi |
| xLSTM + N-BEATS | Satu arsitektur, *front-end* + basis | Konteks sekuens ditambah *prior* bentuk kurva |
| *Sparse gate* + *attention* + TCN | Satu arsitektur | *Feature selection*, interaksi *feature*, dan pola waktu dalam model ringan |
| Tiga *backbone* RUL | Uji lintas arsitektur, tidak digabung | Membuktikan temuan BPFx bukan artefak satu arsitektur |
| *Backbone* + Top-k SAE + BPFx + statistik | SAE-BPFx | *Feature* yang dapat ditafsirkan, kunci jawaban fisika, dan penyingkiran kebetulan |
| Diagnosis + prognosis | Kerangka tiga tier | Apa yang rusak dan kapan bertindak |

# Bagian E. Titik Rawan pada Naskah V23

Bagian ini mencatat angka atau pernyataan V23 yang saling berbeda antarbagian, atau berbeda dengan kode di `research/Mamba-xLSTM`. Penguji yang membaca teliti dapat menemukannya. Sebaiknya diputuskan dulu angka mana yang dipegang, dan bila memungkinkan naskah diperbaiki sebelum versi akhir dicetak.

| No. | Topik | Yang tertulis | Catatan dan jawaban yang disarankan |
|--|-----|------------|----------|
| 1 | *Receptive field* WDCNN | Slide 10, 14 dan Lampiran F.1: *kernel* 64 memberi 42,67 ms | 64 titik pada 48 kHz = 1,33 ms. 42,67 ms adalah panjang segmen 2.048 titik. Unit konvolusi terakhir melihat sekitar 1.520 titik (31,7 ms). |
| 2 | Arsitektur WDCNN | IV.4 dan slide: satu FC 100, *flatten* 256 (64 × 4), 60.710 parameter. Tabel F.1: dua FC, *flatten* 448, *output* Conv 1 sebanyak 124 | Hitungan 60.710 parameter hanya cocok dengan satu FC pada 256 elemen. Tabel F.1 perlu disesuaikan. |
| 3 | *Hyperparameter* SVM | IV.2.2: C = 55, $\gamma$ = 0,05, validasi silang 10-*fold*, 1.550 latih. Lampiran D.1: C = 10, $\gamma$ = *scale*, 5-*fold*, 1.240 latih | Periksa *notebook* Conference1 dan pilih satu. |
| 4 | Skema LR | IV.2.3: *multinomial*. Lampiran D.1: *one-vs-rest* | Periksa *notebook* Conference1. |
| 5 | Jumlah *feature* model klasik | IV.2 dan IV.3: sembilan *feature* statistik. Lampiran E.1: HI 18-D. IV.3.2 dan IV.5: $\sqrt{36}$ dan $N_{\text{test}} \times 36$ | Dengan sembilan *feature*, 'sqrt' berarti sekitar tiga *feature* dan matriks SHAP berukuran $N_{\text{test}} \times 9$. |
| 6 | Akurasi model *tree* | Tabel II.2 dan slide 13: RF 95,8%, XGBoost 97,1%. Gambar E.1–E.3: DT 94,0%, RF 94,9%, XGBoost 95,3% | Pegang angka Tabel II.2 bila itu yang sesuai makalah konferensi; samakan keterangan gambar. |
| 7 | Akurasi Varian C | Tabel II.2: 96,13%. Lampiran F.6: 92,0%. Slide 14: turun 3,60 poin pada subset ablasi | Bedakan analisis utama dan subset ablasi 50 epoch saat menjawab. |
| 8 | *Learning rate* RUL | Tabel V.2: 3 × 10⁻⁴, *weight decay* 10⁻², tanpa *warm restart*. Tabel B.5 dan kode: 8 × 10⁻⁴, *weight decay* 3 × 10⁻⁴, pemanasan lima epoch | Kode (`cloud_full_75.yaml` dan konfigurasi *run*) sesuai Tabel B.5. Tabel V.2 perlu diperbaiki. |
| 9 | Panjang *window* RUL | V.1: $L_{\text{win}} = 32$ untuk semua. Tabel V.2, slide 8, dan kode: 64 (PHM2012), 32 (XJTU-SY) | Pegang 64 dan 32. Konsekuensinya, *receptive field* TCN (61) hampir menutup *window* PHM2012, tidak persis. |
| 10 | Jumlah blok Mamba-xLSTM-Net | V.1 dan slide 12: tiga pasang Mamba dan mLSTM. Lampiran B.1: empat blok BiMamba. Kode: dua blok Mamba dua arah dan tiga blok xLSTM (dua mLSTM, satu sLSTM) | Jelaskan sebagai dua cabang paralel yang difusikan. |
| 11 | Basis *wear* N-BEATS | V.1.2: berbasis frekuensi karakteristik. Tabel B.3: basis keausan eksponensial | Kode memakai basis frekuensi karakteristik (`CharacteristicFrequencyWearBlock`). |
| 12 | Nilai BPFx CWRU | II.2.1: pada 1.750 rpm. Slide 9: pada 1.772 rpm | Keduanya benar untuk kecepatannya masing-masing; rekaman yang dipakai adalah 1.772 rpm. |
| 13 | Penjelasan BatchNorm | Belum ada mekanisme yang dirumuskan di naskah | Siapkan penjelasan: BatchNorm menormalkan aktivasi antar*sample* sehingga perbedaan amplitudo khas kelas ikut tertekan. |
| 14 | Arah tanda PHM Score | III.4.2 menulis prediksi lebih awal sebagai $E_i < 0$. Menurut rumus III.11, $E_i < 0$ berarti $\hat{r}_i > r_i$, yaitu RUL ditaksir terlalu besar (terlambat) | Kalimat penjelas Gambar III.15 terbalik tanda; isi rumusnya benar. Prediksi terlambat ($E_i < 0$) dihukum lebih berat. |
| 15 | Epoch WDCNN | IV.4.3 dan slide 11: paling lama 80 epoch, *early stopping* pada *loss* validasi. Tabel F.2: 100 epoch, *early stopping* pada akurasi validasi, terbaik di epoch 54 | Periksa *notebook* Journal1 dan samakan. |
| 16 | Rujukan algoritma klasik | SVM, LR, DT, RF, XGBoost, Adam, BatchNorm, *dropout*, dan Xavier tidak punya rujukan asal di Daftar Pustaka | Bila ditanya asal-usulnya, jawab secara umum; rujukan yang ada di naskah adalah Lei (2016), Santos dkk. (2024), Alhams dkk. (2024), dan Suharto dkk. (2025). |

# Daftar Lambang

| Lambang | Arti | Bagian |
|---|---|---|
| $A_{r,\varphi}$ | Amplitudo *envelope spectrum* di sekitar $\varphi$ pada rekaman $r$ | A.2, C.8 |
| $B$ | Jumlah *resample bootstrap* dan permutasi, 1.000 | C.8 |
| C | Parameter regularisasi SVM dan LR | B.1, B.2 |
| $C_t$ | *Matrix memory* mLSTM; juga matriks pembaca *state* Mamba | C.1, C.2 |
| $D$ | *Discriminability index* FSM | B.8 |
| $d$ | Dimensi *hidden state backbone*, 128 | C.3, C.7 |
| $d_b$, $d_p$ | Diameter *rolling element* dan diameter *pitch circle* | A.1 |
| $d_{\text{lat}}$ | Ukuran kamus SAE, 1.024 | C.7 |
| $E_i$, $A_i$ | *Error* persentase dan skor satu prediksi pada PHM Score | C.6 |
| $f_r$ | Frekuensi putar poros | A.1 |
| $H_\varphi$ | *Hit-rate* BPFx | C.8 |
| $\mathbf{h}$ | *Hidden state* (representasi laten) | C.3, C.7 |
| $K$ | Lebar *kernel* konvolusi | B.6, C.5 |
| $k$ | Jumlah *feature* SAE yang aktif, 51 | C.7 |
| $L_{\text{win}}$ | Panjang *window* prognosis | A.3, C.3 |
| $M_c$ | Fraksi monotonisitas keparahan | B.8 |
| $n$ | Jumlah *rolling element* | A.1 |
| $\mathbf{z}$ | Kode laten SAE | C.7 |
| $\alpha$ | Sudut kontak *bearing* | A.1 |
| $\gamma$ | Lebar *kernel* RBF | B.1 |
| $\Delta$ | Setengah lebar pita BPFx, 2 Hz; juga $\Delta_t$, langkah diskretisasi Mamba | A.2, C.1 |
| $\rho$ | Koefisien stabilitas *split-half* | B.8 |
| $\sigma(\cdot)$ | Fungsi sigmoid | C.3, C.5 |
| $\varphi$ | Salah satu dari BPFO, BPFI, BSF, FTF | A.2, C.8 |
| $\phi_i$, $\phi_0$ | Nilai SHAP *feature* $i$ dan *base value* | B.7 |

# Daftar Pustaka yang Dikutip

Semua entri di bawah ini tercantum di Daftar Pustaka naskah V23.

::: {.bib}
Alhams, A., Abdelhadi, A., Badri, Y., Sassi, S., dan Renno, J. (2024): Enhanced bearing fault diagnosis through trees ensemble method and feature importance analysis, *Journal of Vibration Engineering & Technologies*, **12**, 109–125.

Antoni, J. (2007): Fast computation of the kurtogram for the detection of transient faults, *Mechanical Systems and Signal Processing*, **21**, 108–124.

Bai, S., Kolter, J. Z., dan Koltun, V. (2018): An empirical evaluation of generic convolutional and recurrent networks for sequence modeling, arXiv:1803.01271.

Beck, M., Pöppel, K., Spanring, M., Auer, A., Prudnikova, O., Kopp, M., Klambauer, G., Brandstetter, J., dan Hochreiter, S. (2024): xLSTM: Extended long short-term memory, *Advances in Neural Information Processing Systems*, **37**.

Bricken, T., Templeton, A., Batson, J., Chen, B., Jermyn, A., Conerly, T., Turner, N., Anil, C., Denison, C., Askell, A., dan lainnya (2023): Towards monosemanticity: Decomposing language models with dictionary learning, *Anthropic Transformer Circuits Thread*.

Caesarendra, W., dan Tjahjowidodo, T. (2017): A review of feature extraction methods in vibration-based condition monitoring and its application for degradation trend estimation of low-speed slew bearing, *Machines*, **5**, 21.

Chen, Q., Dong, X., Hu, K., Chen, K., Peng, Z., dan Meng, G. (2025): CS-SHAP: Extending SHAP to cyclic-spectral domain for better interpretability of intelligent fault diagnosis, arXiv:2502.06424.

Cunningham, H., Ewart, A., Riggs, L., Huben, R., dan Sharkey, L. (2023): Sparse autoencoders find highly interpretable features in language models, arXiv:2309.08600.

Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., dan lainnya (2022): Toy models of superposition, *Anthropic Transformer Circuits Thread*.

Gu, A., dan Dao, T. (2023): Mamba: Linear-time sequence modeling with selective state spaces, arXiv:2312.00752.

Guo, X., Chen, L., dan Shen, C. (2016): Hierarchical adaptive deep convolution neural network and its application to bearing fault diagnosis, *Measurement*, **93**, 490–502.

Hochreiter, S., dan Schmidhuber, J. (1997): Long short-term memory, *Neural Computation*, **9**, 1735–1780.

Jeon, Y., Yang, S., Oh, S., Kim, G., dan Lee, S. W. (2025): Explainable bearing fault diagnosis based on class activation mapping with physical domain knowledge, *Journal of Mechanical Science and Technology*, **39**, 7277–7282.

Lahoti, A., Li, K. Y., Chen, B., Wang, C., Bick, A., Kolter, J. Z., Dao, T., dan Gu, A. (2026): Mamba-3: Improved sequence modeling using state space principles, arXiv:2603.15569.

Lei, Y. (2016): *Intelligent fault diagnosis and remaining useful life prediction of rotating machinery*, Butterworth-Heinemann/Elsevier.

Lei, Y., He, Z., dan Zi, Y. (2008): A new approach to intelligent fault diagnosis of rotating machinery, *Expert Systems with Applications*, **35**, 1593–1600.

Lin, C.-J., dan Jhang, J.-Y. (2021): Bearing fault diagnosis using a Grad-CAM-based convolutional neuro-fuzzy network, *Mathematics*, **9**, 1502.

Liu, F., Liu, S., Chai, Y., dan Zhu, Y. (2025): Enhanced Mamba model with multi-head attention mechanism and learnable scaling parameters for remaining useful life prediction, *Scientific Reports*, **15**, 7178.

Loshchilov, I., dan Hutter, F. (2019): Decoupled weight decay regularization, *International Conference on Learning Representations*.

Lundberg, S. M., dan Lee, S.-I. (2017): A unified approach to interpreting model predictions, *Advances in Neural Information Processing Systems*, **30**.

Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., dan Lee, S.-I. (2020): From local explanations to global understanding with explainable AI for trees, *Nature Machine Intelligence*, **2**, 56–67.

Makhzani, A., dan Frey, B. (2014): k-Sparse autoencoders, *International Conference on Learning Representations Workshop*, arXiv:1312.5663.

McFadden, P. D., dan Smith, J. D. (1984): Model for the vibration produced by a single point defect in a rolling element bearing, *Journal of Sound and Vibration*, **96**, 69–82.

Mey, O., dan Neufeld, D. (2022): Explainable AI algorithms for vibration data-based fault detection: Use case-adapted methods and critical evaluation, *Sensors*, **22**, 9037.

Nectoux, P., Gouriveau, R., Medjaher, K., Ramasso, E., Chebel-Morello, B., Zerhouni, N., dan Varnier, C. (2012): PRONOSTIA: An experimental platform for bearings accelerated degradation tests, *IEEE International Conference on Prognostics and Health Management*, 1–8.

Oreshkin, B. N., Carpov, D., Chapados, N., dan Bengio, Y. (2020): N-BEATS: Neural basis expansion analysis for interpretable time series forecasting, *International Conference on Learning Representations*.

Oublal, K., Bouniot, Q., Gan, Q., Clémençon, S., dan Akata, Z. (2026): TimeSAE: Causal sparse decoding for faithful explanations of black-box time series models, arXiv:2601.09776.

Randall, R. B. (2011): *Vibration-based condition monitoring: Industrial, aerospace and automotive applications*, John Wiley & Sons, Chichester.

Ribeiro, M. T., Singh, S., dan Guestrin, C. (2016): "Why should I trust you?": Explaining the predictions of any classifier, *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1135–1144.

Sánchez, R.-V., Macancela, J. C., Ortega, L.-R., Cabrera, D., García Márquez, F. P., dan Cerrada, M. (2024): Evaluation of hand-crafted feature extraction for fault diagnosis in rotating machinery: A survey, *Sensors*, **24**, 5400.

Santos, M. R., Guedes, A., dan Sanchez-Gendriz, I. (2024): SHapley Additive exPlanations (SHAP) for efficient feature selection in rolling bearing fault diagnosis, *Machine Learning and Knowledge Extraction*, **6**, 316–341.

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., dan Batra, D. (2017): Grad-CAM: Visual explanations from deep networks via gradient-based localization, *Proceedings of the IEEE International Conference on Computer Vision*, 618–626.

Shrikumar, A., Greenside, P., dan Kundaje, A. (2017): Learning important features through propagating activation differences, *Proceedings of the 34th International Conference on Machine Learning*, **70**, 3145–3153.

Simonyan, K., Vedaldi, A., dan Zisserman, A. (2014): Deep inside convolutional networks: Visualising image classification models and saliency maps, *International Conference on Learning Representations Workshop*, arXiv:1312.6034.

SKF Group (2017): *Bearing manufacturing and quality inspection technical reference*, dokumen teknis internal, SKF Group.

Suharto, T., Suryadi, K., Iskandar, B. P., Trilaksono, B. R., Cahya, D. E., Siadari, T. S., Rinaldi, E., dan Tjendra, A. (2025): Comprehensive SHAP-based explainability analysis for machine learning-based bearing fault detection, *2025 International Conference on Green Energy, Computing and Intelligent Technology (GEn-CITy 2025)*.

Suharto, T., Suryadi, K., Iskandar, B. P., Trilaksono, B. R., Cahya, D. E., Siadari, T. S., Rinaldi, E., dan Tjendra, A. (2026): Fault signature maps: A signal-level explainable artificial intelligence framework for bearing fault diagnosis, *Emerging Science Journal*.

Sundararajan, M., Taly, A., dan Yan, Q. (2017): Axiomatic attribution for deep networks, *Proceedings of the 34th International Conference on Machine Learning*, **70**, 3319–3328.

Tay, Y., Dehghani, M., Abnar, S., Shen, Y., Bahri, D., Pham, P., Rao, J., Yang, L., Ruder, S., dan Metzler, D. (2021): Long range arena: A benchmark for efficient transformers, *International Conference on Learning Representations*.

Templeton, A., Conerly, T., Marcus, J., Lindsey, J., Bricken, T., Chen, B., Pearce, A., Citro, C., Ameisen, E., Jones, A., dan lainnya (2024): Scaling monosemanticity: Extracting interpretable features from Claude 3 Sonnet, *Anthropic Transformer Circuits Thread*.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., dan Polosukhin, I. (2017): Attention is all you need, *Advances in Neural Information Processing Systems*, **30**.

Wen, L., Li, X., dan Gao, L. (2020): A transfer convolutional neural network for fault diagnosis based on ResNet-50, *Neural Computing and Applications*, **32**, 6111–6124.

Zhang, G., Lei, C., Zhou, J., Hao, D., Li, X., Li, M., dan Feng, R. (2025): Remaining useful life prediction method for rolling bearings based on Mamba-SDP, *Journal of Mechanical Science and Technology*, **39**, 7473–7488.

Zhang, W., Peng, G., Li, C., Chen, Y., dan Zhang, Z. (2017): A new deep learning model for fault diagnosis with good anti-noise and domain adaptation ability on raw vibration signals, *Sensors*, **17**, 425.
:::
