"""Xác định các tham số lượng tử hóa từ tập mẫu hiệu chuẩn."""

import json
from pathlib import Path

import numpy as np

from .mo_hinh import MoHinhFP32
from .quant_int8 import MienINT8, hieu_chuan_int8

def hieu_chuan_theo_lop(
    model: MoHinhFP32, du_lieu: dict, id_anh, config: dict
) -> dict[str,MienINT8]:
    "Hieu chuan mot lan rut. id_anh la ID goc tu idx_cal"
    ids = np.asarray(id_anh)

    if ids.ndim != 1 or ids.size == 0:
        raise ValueError(f"Danh sach ID anh khong hop le")

    #kiem tra ID co phai so nguyen khong, "i" la so nguyen, "u" la so nguyen duong 
    if ids.dtype.kind not in ("i", "u"):
        raise ValueError(f"ID anh phai la so nguyen")

    if np.unique(ids).size != ids.size:
        raise ValueError(f"ID anh bi trung")

    #tra cuu tren tap hieu chuan ma chuan_bi_du_lieu da tach rieng
    kho_anh = np.asarray(du_lieu["idx_cal"])
    x_cal = np.asarray(du_lieu["X_cal"])

    #kiem tra tinh hop le cua kho anh
    if (
        kho_anh.ndim != 1 or kho_anh.dtype.kind not in ("i", "u")
                          or np.unique(kho_anh).size != kho_anh.size
                          or x_cal.shape != (kho_anh.size, 64)
    ):
        raise ValueError(f"Du lieu hieu chuan khong hop le")

    vi_tri = {}
    for i, ma in enumerate(kho_anh):
        vi_tri[int(ma)] = i

    #kiem tra anh co thuoc tap hieu chuan
    if any(int(ma) not in vi_tri for ma in ids):
        raise ValueError(f"Anh co ma {ma} ngoai tap hieu chuan")

    #lay cac anh
    x = x_cal[[vi_tri[int(ma)] for ma in ids]]
    kich_hoat = model.kich_hoat(x)

    #tinh mien hieu chuan
    mien_hieu_chuan = {}
    for ten in config["quantization"]["quantize_layers"]:
        mien_hieu_chuan[ten] = hieu_chuan_int8(kich_hoat[ten], config)

    return mien_hieu_chuan

def luu_lan_hieu_chuan(tep, mien, id_anh, lan_rut, chien_luoc):
    """Luu mot lan rut vao tep JSON."""
    thong_tin = {
        "chien_luoc": chien_luoc,
        "lan_rut": int(lan_rut),
        "so_anh": len(id_anh),
        "id_anh": [int(i) for i in id_anh],
        "cac_lop": {
            ten: {"min": m.nho_nhat, "max": m.lon_nhat, "scale": m.scale,
                  "zero_point": 0, "suy_bien": m.suy_bien}
            for ten, m in mien.items()
        },
    }
    tep = Path(tep)
    tep.parent.mkdir(parents=True, exist_ok=True)
    tep.write_text(json.dumps(thong_tin, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")    
    return tep
