"""Sistem terbaik M2 sebagai fungsi pakai-ulang: uji kasus sulit M3, pipeline M4, demo P15-16.

Sistem: V3 = adapter linear residual + guru EN, seed 0, bobot hasil_m2/adapter/V3_seed0.pt (dikunci 19 Nov 2026).
Encoder beku: gambar + teks EN `sentence-transformers/clip-ViT-B-32`; teks ID `sentence-transformers/clip-ViT-B-32-multilingual-v1`.
Adapter hanya di sisi teks Indonesia; gambar dan teks EN tidak berubah. Modul ini hanya MEMBACA hasil_m2/.

Atribusi data: SEA-VL Indonesian subset (KORIKA-AI/SEACrowd; Cahyawijaya et al., ACL 2025), CC BY-SA 4.0.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import m1_pipeline as m1

_KANDIDAT_HASIL_M2 = (
    m1.ROOT / "notebooks" / "hasil_m2",
    m1.ROOT / "M2_T08" / "notebooks" / "hasil_m2",
)
HASIL_M2 = next(
    (p for p in _KANDIDAT_HASIL_M2 if (p / "v3_konfigurasi_terpilih.json").is_file()),
    _KANDIDAT_HASIL_M2[0],
)
BOBOT_V3 = HASIL_M2 / "adapter" / "V3_seed0.pt"
KONFIG_V3 = HASIL_M2 / "v3_konfigurasi_terpilih.json"
MD5_BOBOT_DIKUNCI = "400188592b9c5acc71cfbaeaa30fc4f4"   # md5 berkas saat sistem dikunci (19 Nov 2026)

KONFIG = json.loads(KONFIG_V3.read_text())["V3"]
TAU_V3 = float(KONFIG["tau"])          # 0,05 = suhu InfoNCE saat V3 dilatih
SKALA = 1.0 / TAU_V3                   # 20; ditetapkan 26 Nov 2026 SEBELUM query kasus sulit ditulis; tidak disetel
ALASAN_SKALA = ("s = 1/tau = 20, tau = 0,05 adalah suhu InfoNCE yang dipakai melatih V3 (v3_konfigurasi_terpilih.json), "
                "jadi softmax(s*cos) adalah skala yang dioptimalkan sistem ini. Skala CLIP 100 tidak dipakai karena jalur ID "
                "(encoder distilasi + adapter) tidak dilatih dengan skala itu. Ditetapkan sebelum query kasus sulit ditulis; "
                "tidak disetel di val maupun di kasus sulit. Status lolos (argmax) tidak bergantung pada skala.")
SISTEM = ("V3", "baseline")


class AdapterLinear(nn.Module):        # salinan persis dari m2_v3_guru.ipynb (sel 5)
    def __init__(self, d: int = 512):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(d, d))

    def forward(self, t):
        return F.normalize(t + t @ self.W.T, dim=-1)


def md5_berkas(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def muat_adapter_v3() -> AdapterLinear:
    assert BOBOT_V3.exists(), f"bobot tidak ditemukan: {BOBOT_V3}"
    sd = torch.load(BOBOT_V3, map_location="cpu", weights_only=True)
    assert set(sd) == {"W"} and tuple(sd["W"].shape) == (512, 512), \
        f"isi bobot tak terduga: {[(k, tuple(v.shape)) for k, v in sd.items()]}"
    model = AdapterLinear()
    model.load_state_dict(sd)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)        # beku: modul ini tidak pernah melatih
    return model


def sidik_bobot() -> dict:
    """md5 berkas berubah bila .pt disimpan ulang (serialization_id acak); sha256 isi tensor tidak."""
    W = muat_adapter_v3().W.detach().contiguous().numpy()
    md5 = md5_berkas(BOBOT_V3)
    return {"berkas": str(BOBOT_V3.relative_to(m1.ROOT)), "md5_berkas": md5,
            "md5_sama_dengan_dikunci": md5 == MD5_BOBOT_DIKUNCI,
            "sha256_tensor_W": hashlib.sha256(W.tobytes()).hexdigest(),
            "norma_frobenius_W": float(np.linalg.norm(W))}


@torch.no_grad()
def terapkan_adapter(T: np.ndarray) -> np.ndarray:
    T = np.ascontiguousarray(T, dtype=np.float32)
    return muat_adapter_v3()(torch.from_numpy(T)).numpy()


def encode_query(teks, bahasa: str = "id", sistem: str = "V3") -> np.ndarray:
    """teks (str atau list) -> vektor ternormalisasi (n, 512).
    bahasa 'id': encoder multibahasa, lalu adapter V3 bila sistem='V3' (sistem='baseline' = M1 tanpa adapter).
    bahasa 'en': encoder teks CLIP; adapter tidak pernah dipakai (sama dengan M2)."""
    teks = [teks] if isinstance(teks, str) else list(teks)
    assert bahasa in ("id", "en") and sistem in SISTEM, (bahasa, sistem)
    if bahasa == "en":
        return m1.encode_teks(m1.get_model(m1.MODEL_TEKS_EN), teks).astype(np.float32)
    T = m1.encode_teks(m1.get_model(m1.MODEL_TEKS_ID), teks).astype(np.float32)
    return terapkan_adapter(T) if sistem == "V3" else T


def encode_gambar_baru(paths) -> np.ndarray:
    """Untuk demo dengan gambar di luar cache. Path absolut atau relatif terhadap folder kerja."""
    from PIL import Image
    model = m1.get_model(m1.MODEL_GAMBAR)
    imgs = [Image.open(p).convert("RGB") for p in paths]
    try:
        X = model.encode(imgs, batch_size=m1.BATCH_GAMBAR, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False)
    finally:
        for im in imgs:
            im.close()
    return X.astype(np.float32)


def cari(teks: str, E: np.ndarray, df: pd.DataFrame, bahasa: str = "id", sistem: str = "V3", k: int = 5) -> pd.DataFrame:
    """Teks -> peringkat gambar di galeri E (baris sejajar dengan df). Selama M3, galeri = train saja."""
    q = encode_query(teks, bahasa, sistem)[0]
    s = E @ q
    idx = np.argsort(-s, kind="stable")[:k]
    return pd.DataFrame({"peringkat": np.arange(1, len(idx) + 1), "image_id": df["image_id"].values[idx],
                         "kosinus": s[idx].round(4), "caption_id": df["caption_id"].values[idx]})


def peringkat_target(s: np.ndarray, i_target: int) -> int:
    """Peringkat gambar target dengan aturan seri PESIMIS (sama dengan M1): seri dihitung di depan target."""
    return int(1 + (s > s[i_target]).sum() + ((s == s[i_target]).sum() - 1))


def softmax_skala(cos, skala: float = SKALA) -> np.ndarray:
    cos = np.asarray(cos, dtype=np.float64)
    z = skala * (cos - cos.max(axis=-1, keepdims=True))
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def skor_kandidat(v_gambar: np.ndarray, teks, bahasa: str = "id", sistem: str = "V3", skala: float = SKALA) -> pd.DataFrame:
    """Satu gambar, beberapa teks kandidat -> kosinus dan P = softmax(skala * kosinus) atas kandidat itu saja."""
    teks = [teks] if isinstance(teks, str) else list(teks)
    cos = encode_query(teks, bahasa, sistem) @ np.asarray(v_gambar, dtype=np.float32).reshape(-1)
    return pd.DataFrame({"teks": teks, "kosinus": cos, "P": softmax_skala(cos, skala)})
