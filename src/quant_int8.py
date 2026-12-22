"""TD01 – Quy tắc INT8 đối xứng của nhóm 07.

Dùng riêng một scale cho mỗi ma trận trọng số FP32 và mỗi vị trí
trong quantize_layers (input, hidden_relu, output_logits). Chỉ hiệu
chuẩn kích hoạt bằng ảnh hiệu chuẩn FP32. Dùng lại miền khi đánh giá.
Mô phỏng bằng giải lượng tử về FP32 trước phép nhân, cộng dồn và
cộng bias FP32. So sánh logits đã giải lượng tử với logits chuẩn.
Tính scale và sai số ở float64 để hạn chế sai số đo.
"""

from dataclasses import dataclass

import numpy as np


def _mang(x):
    """Chấp nhận tensor thực hữu hạn, có ít nhất một phần tử."""
    a = np.asarray(x)
    if a.dtype.kind not in "iuf" or not a.size:
        raise ValueError("Cần mảng số thực không rỗng.")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("Dữ liệu chứa NaN hoặc vô cực.")
    return a


@dataclass(frozen=True)
class MienINT8:
    """Miền MinMax của một tensor. Zero point luôn bằng 0."""

    nho_nhat: float
    lon_nhat: float
    qmin: int
    qmax: int

    def __post_init__(self):
        if (self.qmin, self.qmax) != (-127, 127):
            raise ValueError("INT8 đối xứng của nhóm dùng [-127, 127].")
        if not np.isfinite([self.nho_nhat, self.lon_nhat]).all() or self.nho_nhat > self.lon_nhat:
            raise ValueError("Miền hiệu chuẩn không hợp lệ.")
        if self.bien > 0 and self.scale == 0:
            raise ValueError("Scale quá nhỏ để biểu diễn.")

    @property
    def bien(self) -> float:
        return max(abs(self.nho_nhat), abs(self.lon_nhat))

    @property
    def scale(self) -> float:
        return self.bien / self.qmax

    @property
    def suy_bien(self) -> bool:
        return self.bien == 0


def hieu_chuan_int8(x, config: dict) -> MienINT8:
    """Nhận toàn bộ config từ doc_cau_hinh và một tensor FP32."""
    a = _mang(x)
    q = config["quantization"]
    return MienINT8(float(a.min()), float(a.max()), q["int8_qmin"], q["int8_qmax"])


def luong_tu_int8(x, mien: MienINT8) -> np.ndarray:
    """Cắt trước khi ép kiểu. Khi đúng nửa bước, chọn mã chẵn gần nhất."""
    a = _mang(x)
    if mien.suy_bien:
        return np.zeros(a.shape, dtype=np.int8)
    cat = np.clip(a, -mien.bien, mien.bien)
    return np.rint(cat / mien.scale).astype(np.int8)


def giai_luong_tu_int8(ma, mien: MienINT8) -> np.ndarray:
    """Khôi phục giá trị để đo sai số. Dùng .astype(np.float32) khi suy luận."""
    q = np.asarray(ma)
    if (not q.size or q.dtype.kind not in "iu" or
            np.any(q < mien.qmin) or np.any(q > mien.qmax)):
        raise ValueError("Mã phải là số nguyên thuộc miền INT8 đối xứng.")
    if mien.suy_bien and np.any(q):
        raise ValueError("Miền toàn 0 chỉ nhận mã 0.")
    return q.astype(np.float64) * mien.scale


def tach_sai_so(x, mien: MienINT8) -> dict:
    """Tách độ lệch tuyệt đối từng phần tử và tính tỷ lệ vượt miền."""
    a = _mang(x)
    cat = np.clip(a, -mien.bien, mien.bien)
    khoi_phuc = giai_luong_tu_int8(luong_tu_int8(a, mien), mien)
    return {
        "cat_bien": np.abs(a - cat),
        "lam_tron": np.abs(cat - khoi_phuc),
        "tong": np.abs(a - khoi_phuc),
        "ty_le_vuot_mien": float(np.mean(np.abs(a) > mien.bien)),
    }
