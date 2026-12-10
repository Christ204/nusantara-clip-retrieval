import hashlib
import numpy as np
import pandas as pd
from .config import DEV_PERSEN

def hash_mod100(c):
    return int(hashlib.md5(c.encode("utf-8")).hexdigest()[:8], 16) % 100

# dev splitnya 
def buat_dev_split(train, p_split, dev_persen=DEV_PERSEN):
    """Mengembalikan (split, idx_latih, idx_dev, tumpang).
    p_split ditulis sekali lalu dikunci: run berikutnya hanya mencocokkan dengan aturan."""
    split = pd.DataFrame({
        "image_id": train["image_id"],
        "hash_mod_100": train["cap_id_n"].map(hash_mod100),
    })
    split["bagian"] = np.where(split["hash_mod_100"] < dev_persen, "dev", "latih")

    if p_split.exists():
        lama = pd.read_csv(p_split)
        assert lama[["image_id", "bagian"]].equals(split[["image_id", "bagian"]]), "dev_split.csv berbeda dari aturan"
        print("dev_split.csv cocok dengan aturan")
    else:
        split.to_csv(p_split, index=False)
        print("dev_split.csv ditulis")

    is_dev = (split["bagian"] == "dev").values
    idx_latih, idx_dev = np.where(~is_dev)[0], np.where(is_dev)[0]

    tumpang = set(train["cap_id_n"].values[idx_latih]) & set(train["cap_id_n"].values[idx_dev])
    assert not tumpang, "ada caption ID identik di latih dan dev"
    return split, idx_latih, idx_dev, tumpang