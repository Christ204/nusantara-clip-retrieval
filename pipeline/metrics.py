"""Skor, peringkat, dan metrik retrieval (R@K, mAP@K) dengan seri pesimis."""
import numpy as np 
import pandas as pd 
from .config import SEED, KS, K_MAP

# membuat metriknya menggunakan R@K dan mAP@K
def metrik(S, rel, ks=KS, k_map=K_MAP):
    """Catatan:> S: skor (n_query, n_kandidat). rel: boolean, True bila kandidat dianggap benar.
    Skor seri diputus pesimis: kandidat salah dengan skor sama ditaruh di atas kandidat benar."""
    urut = np.lexsort((rel.astype(np.int8), -S), axis=-1)  # kunci utama: skor menurun, seri -> yang salah dulu
    rel_urut = np.take_along_axis(rel, urut, axis=1) # urutkan boolean berdasarkan index
    hasil = {f"R@{k}": float(rel_urut[:, :k].any(axis=1).mean()) for k in ks}
    atas = rel_urut[:, :k_map].astype(float) # mengambil urutan 10 teratas 
    presisi = np.cumsum(atas, axis=1) / np.arange(1, k_map + 1) # menghitung nilai presisi
    n_benar = np.minimum(rel.sum(axis=1), k_map)
    hasil[f"mAP@{k_map}"] = float(((presisi * atas).sum(axis=1) / n_benar).mean())
    peringkat = rel_urut.argmax(axis=1) + 1  # peringkat kandidat benar pertama (1 = teratas)
    return hasil, peringkat

# evaluasi model,
# harus punya kolom cap_id_n dan cap_en_n (caption ternormalisasi)
def evaluasi(E, Ti, Te, d):
    n = len(d)
    ketat = np.eye(n, dtype=bool) # hanya pasangan aslinya yang benar
    g_id = pd.factorize(d["cap_id_n"])[0] # memberikan kode angka utk setiap nilai unik
    g_en = pd.factorize(d["cap_en_n"])[0]
    longgar_id = g_id[:, None] == g_id[None, :] # caption identik juga dianggap benar
    longgar_en = g_en[:, None] == g_en[None, :] 
    arah = {
        "gambar→teks ID": (E @ Ti.T, longgar_id),
        "gambar→teks EN": (E @ Te.T, longgar_en),
        "teks ID→gambar": (Ti @ E.T, longgar_id),
        "teks EN→gambar": (Te @ E.T, longgar_en),
    }
    tabel = []
    peringkat = {}
    for nama, (S, longgar) in arah.items():
        for mode, rel in (("ketat", ketat), ("longgar", longgar)):
            m, r = metrik(S, rel)
            tabel.append({"split" : "val",
                          "seed" : SEED,
                          "arah" : nama,
                          "mode": mode,
                          **m})
            peringkat[(nama, mode)] = r
    return pd.DataFrame(tabel), peringkat