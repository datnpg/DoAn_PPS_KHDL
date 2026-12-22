"""Đo trên toàn bộ tensor đối chứng x và tensor đã khôi phục x_hat."""

from fractions import Fraction
from math import frexp, fsum, isfinite, ldexp, sqrt
from numbers import Integral, Real

import numpy as np


def _tensor(x: np.ndarray) -> np.ndarray:
    if not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x):
        raise ValueError("Tensor phải là mảng NumPy không có mặt nạ.")
    x = np.asarray(x)
    if not x.size or x.dtype.kind not in "iuf":
        raise ValueError("Tensor phải chứa ít nhất một số nguyên hoặc thực.")
    if not np.isfinite(x).all():
        raise ValueError("Tensor chứa NaN hoặc Inf.")
    # Hai số nguyên kề nhau ngoài 2**53 có thể trùng sau khi ép float64.
    if x.dtype.kind in "iu" and x.dtype.itemsize >= 8:
        if int(x.max()) > 2**53 or int(x.min()) < -(2**53):
            return x.astype(object)
    with np.errstate(over="ignore", under="ignore"):
        thuc = x.astype(np.float64, copy=False)
    if not np.isfinite(thuc).all() or np.any((thuc == 0) & (x != 0)):
        raise ValueError("Giá trị tensor ngoài miền float64.")
    return thuc


def _phan_so(x: np.ndarray) -> np.ndarray:
    return np.asarray(np.frompyfunc(Fraction, 1, 1)(x))


def _cap(x: np.ndarray, x_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, x_hat = _tensor(x), _tensor(x_hat)
    if x.shape != x_hat.shape:
        raise ValueError("Hai tensor phải cùng shape.")
    if x.dtype == object or x_hat.dtype == object:
        # Nhánh hiếm: giữ phép trừ chính xác cả khi trộn int64 với float.
        return _phan_so(x), _phan_so(x_hat)
    return x, x_hat


def _so_thuc(so: float, ten: str) -> float:
    if isinstance(so, (bool, np.timedelta64)) or not isinstance(so, Real):
        raise ValueError(f"{ten} phải là số thực hữu hạn.")
    try:
        ket_qua = float(so)
    except OverflowError as loi:
        raise ValueError(f"{ten} ngoài miền float64.") from loi
    if not isfinite(ket_qua) or (ket_qua == 0 and so != 0):
        raise ValueError(f"{ten} phải hữu hạn trong miền float64.")
    return ket_qua


def _can(so: float) -> float | Fraction:
    thuc = _so_thuc(so, "Cận biểu diễn")
    if isinstance(so, Fraction) and so != thuc:
        return so
    if isinstance(so, Integral) and int(so) != thuc:
        return Fraction(int(so))
    return thuc


def _mien(
    can_duoi: float, can_tren: float
) -> tuple[float | Fraction, float | Fraction]:
    duoi, tren = _can(can_duoi), _can(can_tren)
    if duoi > tren:
        raise ValueError("Cận dưới phải nhỏ hơn hoặc bằng cận trên.")
    return duoi, tren


def _hieu(x: np.ndarray, x_hat: np.ndarray) -> tuple[np.ndarray, int]:
    """Trả về e và k sao cho hiệu thực là e * 2**k."""
    with np.errstate(over="ignore", under="ignore"):
        e = np.asarray(x_hat - x, dtype=np.float64)
        if np.isfinite(e).all():
            return e, 0
        # MAE, RMSE hay tỷ số vẫn có thể hữu hạn dù một phần tử bị tràn.
        return np.asarray(x_hat * 0.5 - x * 0.5, dtype=np.float64), 1


def _chuan_hoa(e: np.ndarray) -> tuple[np.ndarray, int]:
    """Đưa trị tuyệt đối lớn nhất về [0.5, 1) bằng lũy thừa của 2."""
    _, mu = frexp(float(np.max(np.abs(e))))
    with np.errstate(under="ignore"):
        return np.ldexp(e, -mu), mu


def _khoi_phuc(phan_tri: float, mu: int) -> float:
    try:
        ket_qua = ldexp(phan_tri, mu)
    except OverflowError as loi:
        raise ValueError("Kết quả vượt miền float64.") from loi
    if ket_qua == 0 and phan_tri != 0:
        raise ValueError("Kết quả quá nhỏ để biểu diễn trong float64.")
    return ket_qua


def _mae(e: np.ndarray, mu: int = 0) -> float:
    gia_tri, k = _chuan_hoa(e)
    return _khoi_phuc(float(np.mean(np.abs(gia_tri))), mu + k)


def _binh_phuong(e: np.ndarray, trung_binh: bool) -> tuple[float, int]:
    gia_tri, k = _chuan_hoa(e)
    with np.errstate(under="ignore"):
        binh_phuong = np.square(gia_tri)
        tong = np.mean(binh_phuong) if trung_binh else np.sum(binh_phuong)
    return float(tong), k


def _mse(e: np.ndarray, mu: int = 0) -> float:
    trung_binh, k = _binh_phuong(e, True)
    return _khoi_phuc(trung_binh, 2 * (mu + k))


def tinh_mae(x: np.ndarray, x_hat: np.ndarray) -> float:
    """Sai số tuyệt đối trung bình, cùng đơn vị với x."""
    return _mae(*_hieu(*_cap(x, x_hat)))


def tinh_mse(x: np.ndarray, x_hat: np.ndarray) -> float:
    """Trung bình bình phương sai số, theo bình phương đơn vị của x."""
    return _mse(*_hieu(*_cap(x, x_hat)))


def tinh_rmse(x: np.ndarray, x_hat: np.ndarray) -> float:
    """Căn trung bình bình phương sai số, cùng đơn vị với x."""
    e, mu = _hieu(*_cap(x, x_hat))
    trung_binh, k = _binh_phuong(e, True)
    return _khoi_phuc(sqrt(trung_binh), mu + k)


def tinh_sai_so_tuyet_doi_lon_nhat(x: np.ndarray, x_hat: np.ndarray) -> float:
    """Sai số tuyệt đối lớn nhất trên mọi phần tử, cùng đơn vị với x."""
    e, mu = _hieu(*_cap(x, x_hat))
    return _khoi_phuc(float(np.max(np.abs(e))), mu)


def tinh_sai_so_l2(x: np.ndarray, x_hat: np.ndarray) -> float:
    """Chuẩn L2 toàn tensor sai số (Frobenius cho ma trận), cùng đơn vị x."""
    e, mu = _hieu(*_cap(x, x_hat))
    tong, k = _binh_phuong(e, False)
    return _khoi_phuc(sqrt(tong), mu + k)


def tinh_sai_so_tuong_doi(x: np.ndarray, x_hat: np.ndarray) -> float:
    """Tỷ số L2(e)/L2(x), quy ước 0/0 bằng 0 cho hai tensor toàn số 0."""
    x, x_hat = _cap(x, x_hat)
    e, mu = _hieu(x, x_hat)
    tu, k_tu = _binh_phuong(e, False)
    mau, k_mau = _binh_phuong(np.asarray(x, dtype=np.float64), False)
    if mau == 0:
        if tu == 0:
            return 0.0
        raise ValueError("Sai số tương đối không xác định khi chuẩn x bằng 0.")
    return _khoi_phuc(sqrt(tu / mau), mu + k_tu - k_mau)


def _ty_le_cat(
    x: np.ndarray, duoi: float | Fraction, tren: float | Fraction
) -> float:
    return np.count_nonzero((x < duoi) | (x > tren)) / x.size


def tinh_ty_le_cat_bien(
    x: np.ndarray, can_duoi: float, can_tren: float
) -> float:
    """Tỷ lệ [0, 1] nằm ngoài miền đóng do bên gọi cung cấp, cùng đơn vị x."""
    return _ty_le_cat(_tensor(x), *_mien(can_duoi, can_tren))


def _tuong_tac(ec: np.ndarray, er: np.ndarray) -> float:
    """Tính 2 * mean(ec * er), kể cả khi tích hoặc tổng trung gian tràn."""
    with np.errstate(over="ignore", under="ignore"):
        tich = ec * er
    if np.isfinite(tich).all() and not np.any(
        (np.abs(tich) < np.finfo(float).tiny) & (ec != 0) & (er != 0)
    ):
        try:
            tong = Fraction(fsum(tich.flat))
            return _so_thuc(2 * tong / ec.size, "Số hạng tương tác")
        except OverflowError:
            pass
    # Chỉ dùng phân số khi phép nhân/cộng trung gian vượt miền float64.
    tong = sum(Fraction(float(a)) * Fraction(float(b))
               for a, b in zip(ec.flat, er.flat))
    return _so_thuc(2 * tong / ec.size, "Số hạng tương tác")


def _gia_tri_cat_bien(xc: np.ndarray, kieu_goc: np.dtype) -> np.ndarray:
    """Chọn kiểu đầu ra giữ nguyên từng giá trị đã clip."""
    xc = np.asarray(xc)
    thuc = np.asarray(xc, dtype=np.float64)
    if xc.dtype != object or np.array_equal(xc, thuc.astype(object)):
        return thuc
    if kieu_goc.kind in "iu":
        mien = np.iinfo(kieu_goc)
        if all(v.denominator == 1 and mien.min <= v <= mien.max
               for v in xc.flat):
            return xc.astype(kieu_goc)
    return xc


def tach_sai_so_luong_tu_hoa(
    x: np.ndarray, x_hat: np.ndarray, can_duoi: float, can_tren: float
) -> dict:
    """Tách hiệu x_hat - x tại một tensor thành sai số cắt biên và phần dư.

    Phần dư là sai số làm tròn khi x_hat là kết quả Q/DQ đúng miền.
    Cận INT8 là [-127*s, 127*s], cận UINT8 là [-z*s, (255-z)*s].
    Các hiệu và MAE cùng đơn vị x, MSE và số hạng tương tác có đơn vị
    bình phương. Tỷ lệ cắt biên thuộc [0, 1]. Giá trị đã clip dùng
    float64 nếu chính xác, sau đó ưu tiên kiểu nguyên gốc. Trường hợp
    cần giữ cả phần lẻ và số nguyên lớn dùng mảng object chứa Fraction.
    """
    x_goc = x
    x, x_hat = _cap(x, x_hat)
    duoi, tren = _mien(can_duoi, can_tren)
    if isinstance(duoi, Fraction) or isinstance(tren, Fraction):
        x, x_hat = _phan_so(x), _phan_so(x_hat)
    if x.dtype == object:
        xc = np.clip(x, Fraction(duoi), Fraction(tren))
    else:
        xc = np.clip(x, duoi, tren)
    ket_qua = {
        "gia_tri_cat_bien": _gia_tri_cat_bien(xc, x_goc.dtype),
        "ty_le_cat_bien": _ty_le_cat(x, duoi, tren),
    }
    for ten, goc, dich in (
        ("cat_bien", x, xc), ("lam_tron", xc, x_hat), ("tong", x, x_hat)
    ):
        e, mu = _hieu(goc, dich)
        if mu:
            raise ValueError("Tensor sai số vượt miền float64.")
        ket_qua[f"sai_so_{ten}"] = e
        ket_qua[f"mae_{ten}"] = _mae(e)
        ket_qua[f"mse_{ten}"] = _mse(e)
    ket_qua["hang_tuong_tac_mse"] = _tuong_tac(
        ket_qua["sai_so_cat_bien"], ket_qua["sai_so_lam_tron"]
    )
    return ket_qua


def tinh_do_giam_accuracy(
    accuracy_fp32: float, accuracy_phuong_an: float, *, don_vi: str = "ty_le"
) -> float:
    """Lấy Accuracy FP32 trừ Accuracy phương án, trả về điểm phần trăm.

    Hai đầu vào cùng là tỷ lệ [0, 1] hoặc cùng là phần trăm [0, 100].
    """
    if not isinstance(don_vi, str) or don_vi not in ("ty_le", "phan_tram"):
        raise ValueError("Đơn vị Accuracy phải là 'ty_le' hoặc 'phan_tram'.")
    gioi_han = 1 if don_vi == "ty_le" else 100
    for so in (accuracy_fp32, accuracy_phuong_an):
        _so_thuc(so, "Accuracy")
        if not 0 <= so <= gioi_han:
            raise ValueError(f"Accuracy phải thuộc [0, {gioi_han}].")
    # Giữ dạng thập phân của cả scalar NumPy khi xét ngưỡng nghiêm ngặt.
    hieu = Fraction(str(accuracy_fp32)) - Fraction(str(accuracy_phuong_an))
    return float(hieu * (100 if don_vi == "ty_le" else 1))
