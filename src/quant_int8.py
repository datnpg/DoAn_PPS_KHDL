"""TD01 và TD02 – Quy tắc INT8 đối xứng của nhóm 07.

Dùng riêng một scale cho mỗi ma trận trọng số FP32 và mỗi vị trí
trong quantize_layers (input, hidden_relu, output_logits). Chỉ hiệu
chuẩn kích hoạt bằng ảnh hiệu chuẩn FP32. Dùng lại miền khi đánh giá.
Mô phỏng bằng giải lượng tử về FP32 trước phép nhân, cộng dồn và
cộng bias FP32. So sánh logits đã giải lượng tử với logits chuẩn.
Tính scale và sai số ở float64 để hạn chế sai số đo.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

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


@dataclass(frozen=True)
class LopINT8:
    """Ma trận (số đầu vào, số đầu ra) và bias dùng chung cho INT8 và UINT8."""

    ma: np.ndarray
    scale: float
    bias: np.ndarray

    def giai_luong_tu(self) -> np.ndarray:
        """Khôi phục trọng số FP32 để mô phỏng suy luận."""
        return (self.ma.astype(np.float64) * self.scale).astype(np.float32)


def _kiem_tra_lop(lop, dau_vao):
    w, b = lop.ma, lop.bias
    if w.dtype != np.int8 or w.ndim != 2 or not w.size or np.any(w == -128):
        raise ValueError("Ma trận phải dùng mã INT8 trong [-127, 127].")
    if dau_vao is not None and w.shape[0] != dau_vao:
        raise ValueError("Kích thước hai lớp liên tiếp không khớp.")
    if b.dtype != np.float32 or b.shape != (w.shape[1],) or not np.isfinite(b).all():
        raise ValueError("Bias phải là vector FP32 hữu hạn khớp số đầu ra.")
    if not np.isfinite(lop.scale) or lop.scale < 0:
        raise ValueError("Scale không hợp lệ.")
    # MinMax từng ma trận luôn có ít nhất một mã đạt biên nếu khác 0.
    if int(np.max(np.abs(w))) != (127 if lop.scale else 0):
        raise ValueError("Mã trọng số không khớp scale MinMax.")
    if lop.scale > float(np.finfo(np.float32).max) / 127:
        raise ValueError("Trọng số vượt miền FP32.")


def luong_tu_trong_so(trong_so, biases, config: dict) -> tuple[LopINT8, ...]:
    """Nhận coefs_ và intercepts_ FP32 theo thứ tự lớp của MLPClassifier."""
    cac_lop = []
    for w, b in zip(trong_so, biases, strict=True):
        w = np.asarray(w)
        if w.dtype != np.float32 or w.ndim != 2:
            raise ValueError("Trọng số phải là ma trận FP32.")
        mien = hieu_chuan_int8(w, config)
        lop = LopINT8(luong_tu_int8(w, mien), mien.scale, np.array(b, copy=True))
        _kiem_tra_lop(lop, cac_lop[-1].bias.size if cac_lop else None)
        cac_lop.append(lop)
    if not cac_lop:
        raise ValueError("Mô hình cần ít nhất một lớp.")
    return tuple(cac_lop)


def ma_bam_trong_so(cac_lop) -> str:
    """SHA-256 trên kích thước, mã, scale và bias theo thứ tự lớp, độc lập tệp ZIP."""
    if not cac_lop:
        raise ValueError("Thiếu trọng số.")
    h = sha256()
    dau_vao = None
    for lop in cac_lop:
        _kiem_tra_lop(lop, dau_vao)
        dau_vao = lop.bias.size
        h.update(np.asarray(lop.ma.shape, dtype="<i8").tobytes())
        h.update(lop.ma.tobytes())
        h.update(np.asarray(lop.scale, dtype="<f8").tobytes())
        h.update(lop.bias.astype("<f4", copy=False).tobytes())
    return h.hexdigest()


def luu_trong_so_int8(tep, cac_lop) -> str:
    """Lưu NPZ qua tệp tạm trong thư mục đích. Trả mã băm để đối chiếu."""
    tep = Path(tep)
    chu_ky = ma_bam_trong_so(cac_lop)
    du_lieu = {"sha256": chu_ky}
    for i, lop in enumerate(cac_lop):
        du_lieu[f"w_{i}"] = lop.ma
        du_lieu[f"s_{i}"] = np.float64(lop.scale)
        du_lieu[f"b_{i}"] = lop.bias
    tep.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=tep.parent, delete=False) as f:
        tam = Path(f.name)
    try:
        with tam.open("wb") as f:
            np.savez(f, **du_lieu)
        tam.replace(tep)
    finally:
        tam.unlink(missing_ok=True)
    return chu_ky


def doc_trong_so_int8(tep, ma_bam_mong_doi=None) -> tuple[LopINT8, ...]:
    """Đọc NPZ không dùng pickle và kiểm tra đúng bộ trọng số đã bàn giao."""
    with np.load(tep, allow_pickle=False) as data:
        n = (len(data.files) - 1) // 3
        keys = {f"{k}_{i}" for i in range(n) for k in ("w", "s", "b")}
        if n < 1 or set(data.files) != keys | {"sha256"} or len(data.files) != 3*n + 1:
            raise ValueError("Cấu trúc tệp trọng số không hợp lệ.")
        cac_lop = []
        for i in range(n):
            s = data[f"s_{i}"]
            if s.shape != () or s.dtype != np.float64:
                raise ValueError("Scale phải là một số FP64.")
            cac_lop.append(LopINT8(data[f"w_{i}"], float(s), data[f"b_{i}"]))
        thuc_te = ma_bam_trong_so(cac_lop)
        if data["sha256"].item() != thuc_te:
            raise ValueError("Nội dung trọng số đã thay đổi.")
        if ma_bam_mong_doi is not None and ma_bam_mong_doi != thuc_te:
            raise ValueError("Không đúng bộ trọng số dùng chung.")
    return tuple(cac_lop)
