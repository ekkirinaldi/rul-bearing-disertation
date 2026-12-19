# Storyboard animasi low-poly sidang

Setiap adegan berdurasi 12 sampai 16 detik, 1920×1080, 30 fps, dan menjelaskan satu gambar pada deck V4. Gaya mengikuti /low-poly: render 640×360 yang diperbesar 3×, vertex snapping, dither, caption kuning kecil. Angka diambil dari kode dan hasil run, bukan dari slide.

| No | Adegan | Slide V4 | Gambar asal | Isi |
|---|---|---|---|---|
| 01 | kurva-pf | 2 Latar belakang | k_pf_curve | Mesin produksi berjalan; kurva P-F tergambar di atasnya; titik P (cacat terlihat pada vibrasi) dan F (gagal fungsi); selang P-F menjadi waktu merencanakan perawatan. |
| 02 | impuls-bearing | 9 Bentuk sinyal | k_ctx_bearing, k_signal_envelope | Bola menghantam cacat outer race, setiap hantaman menjadi impuls, jarak 9,44 ms = 1/BPFO (105,9 Hz), satu window 2.048 titik memuat ±4,5 impuls. **Selesai (pilot).** |
| 03 | pembagian-data | 8 Dataset | k_ctx_rigs, k_data_split | Tiga test rig (CWRU, PRONOSTIA, XJTU-SY); pembagian temporal 54/13/33 dan bearing-wise 7/2/8; mengapa bearing uji tidak boleh bocor ke data latih. |
| 04 | wdcnn | 11 Arsitektur WDCNN | wdcnn_blocks, k_conv_block, k_dropout_softmax | Kernel 64 titik bergeser dengan stride 16 di atas raw signal, lima blok convolution menyusut, FC 100, softmax sepuluh kelas memilih satu kondisi. |
| 05 | fault-signature-map | 14, 26, 27 FSM | fsm_waterfall, fsm_classes | SHAP menyalakan titik-titik sinyal satu sampel; banyak sampel ditumpuk dan dirata-ratakan menjadi peta per kelas; split-half 0,940. |
| 06 | health-indicator | 12 Prognosis (bagian 1) | k_sliding_window, hi_surface | Bearing PRONOSTIA berjalan sampai gagal; 36 feature HI naik; window 32 rekaman bergeser; target RUL turun dari 1 ke 0. |
| 07 | tiga-backbone | 12 Prognosis (bagian 2) | gated_fusion, nbeats_decomposition, tcn_dilation | Window yang sama masuk ke tiga menara: Mamba-xLSTM (gated fusion), N-BEATS (trend, wear, shock dijumlahkan), SparseGate-TCN (dilation 1, 2, 4, 8). |
| 08 | sae-bpfx | 15, 28 SAE-BPFx | sae_sparse, sae_bpfx_hitrate | Hidden state 128 diurai menjadi 1.024 latent feature, hanya 51 menyala; feature 443 berdenyut mengikuti amplitudo BPFI (r = 0,447); kontrol acak bernilai nol. |
| 09 | uji-skf-or1 | 18 Uji coba PT SKF | three_tier | Mesin grinding OR-1 mengirim akuisisi; RUL turun ke Critical pada dua channel; tier edge, gateway, cloud. |
| 10 | dua-jalur | 16 Kerangka | three_tier | Dua jalur bertemu: "apa yang rusak" dan "kapan bertindak" menjadi satu work order. |

## Keluaran

- Video: `presentation/animations/out/lowpoly/<adegan>.mp4` (mutu render) dan `<adegan>.web.mp4` (terkompresi untuk deck dan web).
- Deck: setiap video disisipkan pada slide yang tercantum, dengan gambar statis tetap tersedia sebagai cadangan.
- Web: `presentation/web/` untuk toto.vektor.international, berisi deck dan video yang sama.
