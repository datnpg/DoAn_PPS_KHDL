"""Lượng tử hóa affine UINT8 cho activation, dùng MinMax theo tensor."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType

import numpy as np

from ..do_sai_so import tach_sai_so_luong_tu_hoa, tinh_sai_so_l2
from ..quant_int8 import LopINT8, _kiem_tra_lop


_MA_MAX = 255


def _so_huu_han(gia_tri: float, ten: str) -> float:
    if isinstance(gia_tri, (bool, np.timedelta64)) or not isinstance(
        gia_tri, Real
    ):
        raise ValueError(f"{ten} phải là số thực hữu hạn.")
    try:
        so = float(gia_tri)
    except OverflowError as loi:
        raise ValueError(f"{ten} vượt miền float64.") from loi
    if not isfinite(so):
        raise ValueError(f"{ten} phải hữu hạn trong float64.")
    if so == 0 and gia_tri != 0:
        raise ValueError(f"{ten} quá nhỏ để biểu diễn trong float64.")
    return so


def _scale_duong(scale: float) -> float:
    scale = _so_huu_han(scale, "scale")
    if scale <= 0:
        raise ValueError("scale phải lớn hơn 0.")
    return scale


def _ma_khong(zero_point: int) -> int:
    if isinstance(zero_point, (bool, np.timedelta64)) or not isinstance(
        zero_point, Integral
    ):
        raise ValueError("zero_point phải là số nguyên.")
    if not 0 <= zero_point <= _MA_MAX:
        raise ValueError("zero_point phải thuộc [0, 255].")
    return int(zero_point)


def _tensor_so(tensor: np.ndarray) -> np.ndarray:
    if not isinstance(tensor, np.ndarray) or np.ma.isMaskedArray(tensor):
        raise ValueError("Đầu vào phải là mảng NumPy không có mặt nạ.")
    tensor = np.asarray(tensor)
    if tensor.size == 0 or tensor.dtype.kind not in "iuf":
        raise ValueError("Tensor phải chứa ít nhất một số nguyên hoặc thực.")
    if not np.isfinite(tensor).all():
        raise ValueError("Tensor chứa NaN hoặc Inf.")
    return tensor


def tinh_scale(gia_tri_min: float, gia_tri_max: float) -> float:
    """Tính (b - a)/255 sau khi mở rộng miền quan sát để chứa 0.

    Miền toàn số 0 dùng scale 1. Các miền còn lại cần scale float64 dương.
    """
    nho = _so_huu_han(gia_tri_min, "gia_tri_min")
    lon = _so_huu_han(gia_tri_max, "gia_tri_max")
    if gia_tri_min > gia_tri_max:
        raise ValueError("gia_tri_min phải nhỏ hơn hoặc bằng gia_tri_max.")
    a, b = min(0.0, nho), max(0.0, lon)
    if a == b:
        return 1.0
    do_rong = b - a
    # Khi hiệu tràn float64, chia hai đầu mút trước khi lấy hiệu.
    if isfinite(do_rong):
        scale = do_rong / _MA_MAX
    else:
        scale = b / _MA_MAX - a / _MA_MAX
    if scale == 0:
        raise ValueError("Miền quá nhỏ để scale dương trong float64.")
    return scale


def tinh_zero_point(gia_tri_min: float, scale: float) -> int:
    """Trả về clip(rint(-min(0, gia_tri_min)/scale), 0, 255)."""
    a = min(0.0, _so_huu_han(gia_tri_min, "gia_tri_min"))
    scale = _scale_duong(scale)
    if isinstance(gia_tri_min, Integral) and int(gia_tri_min) < 0:
        ma = round(-int(gia_tri_min) / Fraction(scale))
        return min(ma, _MA_MAX)
    return int(np.clip(np.rint(-a / scale), 0, _MA_MAX))


def tinh_tham_so_uint8(tensor_hieu_chuan: np.ndarray) -> tuple[float, int]:
    """Lấy cực trị toàn tensor hiệu chuẩn và trả về (scale, zero_point)."""
    tensor = _tensor_so(tensor_hieu_chuan)
    nho = tensor.min()
    scale = tinh_scale(nho, tensor.max())
    return scale, tinh_zero_point(nho, scale)


def luong_tu_hoa_uint8(
    tensor: np.ndarray, scale: float, zero_point: int
) -> np.ndarray:
    """Mã hóa thành UINT8 cùng shape bằng clip(rint(x/scale) + z, 0, 255).

    rint làm tròn về số nguyên gần nhất, chọn số chẵn khi cách đều.
    """
    tensor = _tensor_so(tensor)
    scale = _scale_duong(scale)
    z = _ma_khong(zero_point)
    kieu_thuc = np.result_type(tensor.dtype, np.float64)
    # Thương tràn có dấu xác định và luôn bão hòa ở biên UINT8.
    with np.errstate(over="ignore", under="ignore"):
        thuong = tensor.astype(kieu_thuc, copy=False) / scale
        lam_tron = np.asarray(np.rint(thuong))
    if tensor.dtype.kind in "iu":
        # Chỉ xét lại các thương có thể bị làm tròn thành nửa bước.
        nua_buoc = (np.abs(thuong) <= _MA_MAX) & (
            np.abs(np.modf(thuong)[0]) == 0.5
        )
        if np.any(nua_buoc):
            buoc = Fraction(scale)
            lam_tron[nua_buoc] = [
                round(int(v) / buoc) for v in tensor[nua_buoc]
            ]
    ma = lam_tron + z
    return np.asarray(np.clip(ma, 0, _MA_MAX), dtype=np.uint8)


def giai_luong_tu_hoa_uint8(
    tensor_uint8: np.ndarray, scale: float, zero_point: int
) -> np.ndarray:
    """Giải mã giá trị nguyên 0..255 thành tensor float64 bằng scale*(q-z).

    Miền biểu diễn là [-z*scale, (255-z)*scale]. Trong miền này, sai số
    làm tròn tối đa là nửa bước lượng tử (với dung sai dấu phẩy động).
    Ngoài miền, giá trị khôi phục nằm ở biên gần nhất.
    """
    ma = _tensor_so(tensor_uint8)
    scale = _scale_duong(scale)
    z = _ma_khong(zero_point)
    if np.any(ma < 0) or np.any(ma > _MA_MAX):
        raise ValueError("Mã lượng tử phải thuộc [0, 255].")
    if ma.dtype.kind == "f" and np.any(ma != np.trunc(ma)):
        raise ValueError("Mã lượng tử phải có giá trị nguyên.")
    try:
        with np.errstate(over="raise"):
            khoi_phuc = (ma.astype(np.float64, copy=False) - z) * scale
    except FloatingPointError as loi:
        raise ValueError("Giá trị giải lượng tử vượt miền float64.") from loi
    return np.asarray(khoi_phuc)


_VI_TRI = ("input", "hidden_relu", "output_logits")


@dataclass(frozen=True)
class MienUINT8:
    """Cực trị quan sát và lưới affine cố định, cùng đơn vị với kích hoạt."""

    nho_nhat: float
    lon_nhat: float
    scale: float
    zero_point: int
    can_duoi: float
    can_tren: float
    so_cot: int


def hieu_chuan_uint8(
    kich_hoat: Mapping[str, np.ndarray], config: dict, *,
    kich_thuoc: tuple[int, int, int] = (64, 64, 10),
) -> Mapping[str, MienUINT8]:
    """Khóa MinMax theo tensor thực (N, d) của một lần rút, scale float64.

    Mặc định dùng ba chiều của GD03. Báo ValueError nếu sai khóa, shape,
    giá trị không hữu hạn, ReLU âm hoặc cận biểu diễn tràn.
    """
    ten_lop = config["quantization"]["quantize_layers"]
    if (tuple(ten_lop) != _VI_TRI or not isinstance(kich_hoat, Mapping)
            or set(kich_hoat) != set(ten_lop)):
        raise ValueError("Cần đúng ba tensor của quantize_layers.")
    mien = {}
    so_hang = None
    for ten, d in zip(ten_lop, kich_thuoc, strict=True):
        x = _tensor_so(kich_hoat[ten])
        if x.ndim != 2 or x.shape[1] != d or so_hang not in (None, len(x)):
            raise ValueError(f"Sai kích thước tensor {ten}.")
        so_hang = len(x)
        a, b = float(x.min()), float(x.max())
        if ten == "hidden_relu" and a < 0:
            raise ValueError("Kích hoạt sau ReLU phải không âm.")
        s, z = tinh_tham_so_uint8(x)
        duoi, tren = -z * s, (_MA_MAX - z) * s
        if not isfinite(duoi) or not isfinite(tren):
            raise ValueError("Cận biểu diễn vượt miền float64.")
        mien[ten] = MienUINT8(a, b, s, z, duoi, tren, d)
    return MappingProxyType(mien)


def _tich_luy(qx: np.ndarray, z: int, qw: np.ndarray) -> np.ndarray:
    # Tính cận bằng int Python. Với K=64, |A_ij| <= 2 072 640.
    can = int(qx.shape[1]) * 255 * 127
    if can > np.iinfo(np.int64).max:
        raise ValueError("Tích lũy có thể vượt int64.")
    kieu = np.int32 if can <= np.iinfo(np.int32).max else np.int64
    return (qx.astype(kieu) - z) @ qw.astype(kieu)


def tinh_lop_uint8(
    qx: np.ndarray, scale: float, zero_point: int, lop: LopINT8, *,
    backend: str = "integer",
) -> np.ndarray:
    """Tính (n,K) UINT8 nhân (K,d) INT8 và cộng bias, trả FP32 (n,d).

    integer dùng bộ tích lũy có dấu. qdq_fp32 giải mã trước khi nhân như
    TD02. Báo ValueError khi sai miền, kích thước, dtype hoặc tràn FP32.
    """
    qx = _tensor_so(qx)
    if qx.dtype != np.uint8 or qx.ndim != 2 or not isinstance(lop, LopINT8):
        raise ValueError("Cần ma trận UINT8 và LopINT8 dùng chung.")
    s, z = _scale_duong(scale), _ma_khong(zero_point)
    _tensor_so(lop.ma)
    _tensor_so(lop.bias)
    sw = _so_huu_han(lop.scale, "scale trọng số")
    _kiem_tra_lop(lop, qx.shape[1])
    try:
        with np.errstate(over="raise", invalid="raise"):
            if backend == "integer":
                a = _tich_luy(qx, z, lop.ma)
                y = (a.astype(np.float64) * s * sw + lop.bias).astype(np.float32)
            elif backend == "qdq_fp32":
                x = giai_luong_tu_hoa_uint8(qx, s, z).astype(np.float32)
                y = x @ lop.giai_luong_tu() + lop.bias
            else:
                raise ValueError("Backend phải là integer hoặc qdq_fp32.")
    except FloatingPointError as loi:
        raise ValueError("Kết quả lớp vượt miền FP32.") from loi
    return _tensor_so(y)


def suy_luan_uint8(
    x: np.ndarray, cac_lop: tuple[LopINT8, ...], mien: Mapping[str, MienUINT8],
    *, backend: str = "integer", so_do: dict | None = None,
    logits_fp32: np.ndarray | None = None,
) -> np.ndarray:
    """Từ FP32 (n,d) trả logits FP32 (n,c) đã Q/DQ, không hiệu chuẩn lại.

    Truyền dict so_do để nhận số vô hướng (tỷ lệ, MAE, MSE, lưới, backend)
    và thêm logits chuẩn để đo L2 toàn ma trận. Sai shape/dtype, giá trị
    không hữu hạn hoặc thiếu miền gây ValueError.
    """
    x = _tensor_so(x)
    if x.ndim != 2 or x.dtype != np.float32 or len(cac_lop) != 2 or set(mien) != set(_VI_TRI):
        raise ValueError("Cần đầu vào FP32, hai lớp và ba miền đã khóa.")
    do = {"backend": backend}
    for i, ten in enumerate(_VI_TRI):
        m = mien[ten]
        if not isinstance(m, MienUINT8) or x.shape[1] != m.so_cot:
            raise ValueError(f"Miền không khớp kích thước {ten}.")
        q = luong_tu_hoa_uint8(x, m.scale, m.zero_point)
        if so_do is not None or ten == "output_logits":
            dq = giai_luong_tu_hoa_uint8(q, m.scale, m.zero_point)
        if so_do is not None:
            loi = tach_sai_so_luong_tu_hoa(x, dq, m.can_duoi, m.can_tren)
            for k in ("nho_nhat", "lon_nhat", "scale", "zero_point", "can_duoi", "can_tren"):
                do[f"{ten}_{k}"] = getattr(m, k)
            for k in ("ty_le_cat_bien", "mae_cat_bien", "mae_lam_tron",
                      "mse_cat_bien", "mse_lam_tron"):
                do[f"{ten}_{k}"] = loi[k]
        if ten == "output_logits":
            break
        x = tinh_lop_uint8(q, m.scale, m.zero_point, cac_lop[i], backend=backend)
        if i == 0:
            x = np.maximum(x, 0)
    if np.max(np.abs(dq)) > np.finfo(np.float32).max:
        raise ValueError("Logits vượt miền FP32.")
    ket_qua = dq.astype(np.float32)
    if logits_fp32 is not None:
        if so_do is None or _tensor_so(logits_fp32).dtype != np.float32:
            raise ValueError("Đo L2 cần dict so_do và logits chuẩn FP32.")
        do["sai_so"] = tinh_sai_so_l2(logits_fp32, ket_qua)
    if so_do is not None:
        so_do.update(do)
    return ket_qua
