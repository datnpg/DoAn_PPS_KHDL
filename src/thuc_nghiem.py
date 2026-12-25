"""Điều phối các thí nghiệm đánh giá ảnh hưởng của số lượng mẫu hiệu chuẩn."""
import numpy as np

from .mo_hinh import MoHinhFP32
from .quant_int8 import LopINT8, MienINT8
from .luong_tu_hoa.int8_doi_xung import suy_luan_int8
from .fp_reference import danh_gia_logits
from .do_sai_so import tach_sai_so_luong_tu_hoa

def danh_gia_int8(model : MoHinhFP32, x_test : np.ndarray,
                  y_test : np.ndarray, cac_lop : tuple[LopINT8, ...],
                  mien : dict[str, MienINT8]) -> dict:
    """Danh gia do chinh xac va sai so cua phuong an INT8 so voi mo hinh FP32
    Tham so:
        model : MoHinhFP32. mo hinh FP32 da huan luyen
        x_test : np.ndarray. Du lieu anh kiem thu
        y_test : np.ndarraym. Nhan thuc te cua anh kiem thu
        cac_lop : tuple[LopINT8, ...]. Cac lop da luong tu hoa INT8
        mien : dict[str, MienINT8]. Mien hieu chuan cua tung lop
        
    Tra ve:
        dict : ket qua danh gia do chinh xac va sai so
    """
    trung_gian = {}
    #lay logits cua mo hinh fp32
    logits_fp32 = model.logits(x_test)
    logits_int8 = suy_luan_int8(x_test, cac_lop, mien, trung_gian)

    ket_qua = danh_gia_logits(logits_int8, logits_fp32, y_test)

    sai_so_tung_lop = {}
    for ten, (truoc, sau) in trung_gian.items():
        bien = mien[ten].bien
        sai_so_tung_lop[ten] = tach_sai_so_luong_tu_hoa(truoc, sau, -bien, bien)
    ket_qua["sai_so_tung_lop"] = sai_so_tung_lop
    
    return ket_qua

