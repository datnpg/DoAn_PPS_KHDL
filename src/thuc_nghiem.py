"""Điều phối các thí nghiệm đánh giá ảnh hưởng của số lượng mẫu hiệu chuẩn."""
import numpy as np

from .mo_hinh import MoHinhFP32
from .quant_int8 import LopINT8, MienINT8
from .luong_tu_hoa.int8_doi_xung import suy_luan_int8
from .fp_reference import danh_gia_logits
from .do_sai_so import tach_sai_so_luong_tu_hoa


def do_sai_so_int8(x_test: np.ndarray, cac_lop: tuple[LopINT8, ...],
                   mien: dict[str, MienINT8], *, logits_da_do=None) -> tuple[np.ndarray, dict]:
    """Đo ngoài lượt tính thời gian và đối chiếu từng logit với lượt đó."""
    trung_gian = {}
    logits = suy_luan_int8(x_test, cac_lop, mien, trung_gian)
    if logits_da_do is not None and not np.array_equal(logits, logits_da_do):
        raise ValueError("Logits INT8 khác khi đo sai số.")
    sai_so = {}
    for ten in ("input", "hidden_relu", "output_logits"):
        truoc, sau = trung_gian[ten]
        bien = mien[ten].bien
        sai_so[ten] = tach_sai_so_luong_tu_hoa(truoc, sau, -bien, bien)
    return logits, sai_so


def danh_gia_int8(model: MoHinhFP32, x_test: np.ndarray, y_test: np.ndarray,
                  cac_lop: tuple[LopINT8, ...], mien: dict[str, MienINT8]) -> dict:
    """Đánh giá độc lập TD05 khi chưa có logits đối chứng của quy trình chung."""
    logits, sai_so = do_sai_so_int8(x_test, cac_lop, mien)
    ket_qua = danh_gia_logits(logits, model.logits(x_test), y_test)
    ket_qua["sai_so_tung_lop"] = sai_so
    return ket_qua
