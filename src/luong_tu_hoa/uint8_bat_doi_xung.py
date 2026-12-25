"""Lượng tử hóa affine UINT8 cho activation, dùng MinMax theo tensor."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from math import isfinite
from numbers import Integral, Real

import numpy as np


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
