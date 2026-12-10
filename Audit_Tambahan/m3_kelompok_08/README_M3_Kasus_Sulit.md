# M3 — Uji Kasus Sulit dan Atribusi (Kelompok 08)

**Mata kuliah:** IF25-40304 Pembelajaran Mesin Multimodal (Ganjil 2026/2027), Institut Teknologi Sumatera
**Dosen pengampu:** I Wayan Wiprayoga Wisesa
**Arsip:** `m3_kelompok_08.zip`

## 1. Ringkasan

Folder ini berisi uji kasus sulit untuk sistem terbaik M2, yaitu **V3**: adapter linear residual 512×512 dengan guru EN, *seed* 0, yang dikunci pada 19 November 2026. Uji dilakukan pada lima gambar dari bagian dev train. Setiap gambar memiliki satu *query* bahasa Indonesia yang benar dan dua pengecoh yang kata-katanya hampir sama tetapi berbeda atribut, penanda budaya, relasi, atau negasi. Dengan demikian, uji ini mengukur apakah sistem sungguh memahami komposisi kalimat atau hanya mencocokkan kata.

## 2. Struktur Folder

```
m3_kelompok_08/
├── m3_kasus_sulit.ipynb              # notebook uji kasus sulit
├── m3_pipeline.py                    # fungsi pakai-ulang untuk sistem V3 (hanya membaca hasil M2)
├── kasus_sulit.csv                   # rancangan 5 gambar × 3 query (dibekukan sebelum run)
├── hasil_kasus_sulit_lengkap.csv     # 45 baris: 3 jalur × 15 query
├── tabel_hasil_v3_id.csv             # 10 pasangan benar-vs-pengecoh untuk V3 (ID)
├── m3_laporan_kelompok_08.docx       # laporan M3
├── Pernyataan Etika.docx             # pernyataan etika dan limitasi
├── .ipynb_checkpoints/               # cadangan otomatis Jupyter (dapat diabaikan)
└── __pycache__/                      # cache Python (dapat diabaikan)
```

## 3. Rancangan Uji

Rancangan dibekukan dengan md5 pada 26 November 2026, sebelum sistem dijalankan. Tiga jalur dibandingkan dengan aturan yang sama.

- **V3 + query Indonesia:** sistem yang diuji.
- **Baseline M1 + query Indonesia:** pembanding tanpa adapter.
- **CLIP + query Inggris:** pembanding berupa terjemahan Inggris lewat encoder teks CLIP.

Arah pengujian adalah gambar→teks. Probabilitas dihitung sebagai P = softmax(20·kosinus) atas tiga kandidat satu gambar, dengan skala 20 = 1/τ (τ = 0,05, suhu pelatihan V3) yang ditetapkan sebelum *query* ditulis. Sebuah pengecoh dinyatakan **lolos** bila kosinus *query* benar lebih besar daripada kosinus pengecoh (seri dihitung gagal). Selisih kosinus di bawah 0,01 ditandai "nyaris seri".

## 4. Hasil Utama

Angka berikut dapat dihitung ulang dari `tabel_hasil_v3_id.csv` dan sejalan dengan laporan.

| Kelompok pengecoh | V3 lolos |
| --- | --- |
| Objek tunggal | 2 dari 5 |
| Struktur | 4 dari 5 |
| **Total** | **6 dari 10** |

Menurut jenis kasus, V3 lolos pada atribut 2/3, negasi 2/2, relasi 2/3, dan penanda budaya 0/2. Pembanding menunjukkan baseline M1 lolos 7/10 dan CLIP EN lolos 7/10. Kegagalan terbesar terjadi pada penanda budaya: "ondel-ondel Bali" memperoleh P = 0,659, sedangkan *query* benar ("Betawi") hanya 0,202.

Dengan n = 5 gambar dan 10 pengecoh, temuan ini bersifat deskriptif dan tidak dapat digeneralisasi.

## 5. Deskripsi Berkas Data

| Berkas | Kolom penting |
| --- | --- |
| `kasus_sulit.csv` | `no`, `image_id`, `kategori`, `peran` (benar / pengecoh_1 / pengecoh_2), `kelompok`, `jenis_kasus`, `query_id`, `query_en` |
| `hasil_kasus_sulit_lengkap.csv` | `jalur`, `seed`, `peran`, `teks`, `kosinus`, `P`, `peringkat_t2g`, `skala` |
| `tabel_hasil_v3_id.csv` | `P_benar`, `P_pengecoh`, `delta_kos`, `lolos`, `nyaris_seri` |

## 6. Cara Menjalankan Ulang

Notebook dan `m3_pipeline.py` bergantung pada berkas yang **tidak ada dalam arsip ini**. Berkas tersebut berasal dari tahap sebelumnya.

- Modul `m1_pipeline` (fungsi muat data, encoder, dan cache embedding M1).
- Folder `hasil_m2/` yang memuat `adapter/V3_seed0.pt` (md5 dikunci `400188592b9c5acc71cfbaeaa30fc4f4`), `v3_konfigurasi_terpilih.json`, `dev_split.csv`, dan `v3_pencarian_hiperparameter.csv`.
- Folder `cache_m1/` dan `bundle-mahasiswa/`.

Setelah semua tersedia, langkahnya sebagai berikut.

1. Pasang `torch`, `sentence-transformers`, `numpy`, `pandas`, dan `matplotlib`.
2. Letakkan `m3_pipeline.py` sejajar dengan `m1_pipeline.py`.
3. Jalankan `m3_kasus_sulit.ipynb` dari atas ke bawah. Notebook memverifikasi bahwa skor dev dan md5 bobot sama dengan acuan M2 sebelum menjalankan uji.

Fungsi yang dapat dipakai ulang pada `m3_pipeline.py` antara lain `encode_query`, `cari`, `skor_kandidat`, `peringkat_target`, dan `softmax_skala`. Modul ini hanya membaca hasil M2 dan tidak pernah melatih.

## 7. Keterbatasan

- Hanya V3 *seed* 0 yang diuji, tanpa pelatihan atau pemilihan ulang.
- Gambar dev tidak dipakai untuk gradien adapter, tetapi dipakai untuk *early stopping* di M2.
- P bersifat relatif terhadap tiga kandidat dan bukan keyakinan terkalibrasi.
- Val dan test tidak disentuh pada tahap ini.

## 8. Atribusi Data

SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), diturunkan dari SEACrowd/sea-vl_crowdsourcing, lisensi **CC BY-SA 4.0**. Cahyawijaya et al. (2025), *Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia*, ACL 2025. Model encoder: `sentence-transformers/clip-ViT-B-32` dan `clip-ViT-B-32-multilingual-v1` (beku).
