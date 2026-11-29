import pandas as pd
from .config import DATA

# huruf kecil dan spasi dirapikan
def norm(s) -> str:
    return " ".join(str(s).lower().split())

def muat_data(cek_gambar: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    for nama, d in (("train", train), ("val", val)):
        if cek_gambar:
            missing = [f for f in d["file"] if not (DATA / f).exists()]
            assert not missing, f"{nama}: {len(missing)} gambar hilang, mis {missing[:3]}"
        assert d["image_id"].is_unique, f"{nama}: image_id tidak unik"
    assert not set(train["image_id"]) & set(val["image_id"]), "image_id sama di train dan val"
    return train, val