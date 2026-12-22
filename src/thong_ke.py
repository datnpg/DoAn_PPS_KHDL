"""Thống kê các lần hiệu chuẩn và định lượng bất định của tỷ lệ đạt."""

from collections.abc import Mapping, Sequence
from math import isfinite, pi, sqrt
from numbers import Integral, Real
from random import Random
from statistics import NormalDist, mean, pstdev, stdev


def _so_thuc(gia_tri: float, ten: str) -> float:
    """Đọc một số thực hữu hạn biểu diễn được bằng float."""
    if isinstance(gia_tri, bool) or not isinstance(gia_tri, Real):
        raise ValueError(f"{ten} phải là số thực hữu hạn.")
    try:
        so = float(gia_tri)
    except OverflowError as loi:
        raise ValueError(f"{ten} vượt phạm vi float.") from loi
    if not isfinite(so):
        raise ValueError(f"{ten} phải là số thực hữu hạn.")
    return so


def _so_nguyen(gia_tri: int, ten: str) -> int:
    if isinstance(gia_tri, bool) or not isinstance(gia_tri, Integral):
        raise ValueError(f"{ten} phải là số nguyên.")
    return int(gia_tri)


def _so_nguyen_duong(gia_tri: int, ten: str) -> int:
    so = _so_nguyen(gia_tri, ten)
    if so <= 0:
        raise ValueError(f"{ten} phải lớn hơn 0.")
    return so


def _day_so(gia_tri: Sequence[float]) -> list[float]:
    """Sao chép dãy hoặc mảng một chiều thành danh sách số thực hữu hạn."""
    so_chieu = getattr(gia_tri, "ndim", None)
    if isinstance(gia_tri, (str, bytes, bytearray)) or not (
        so_chieu == 1 or (so_chieu is None and isinstance(gia_tri, Sequence))
    ):
        raise ValueError("gia_tri phải là dãy hoặc mảng số thực một chiều.")
    if len(gia_tri) == 0:
        raise ValueError("gia_tri phải có ít nhất một quan sát.")
    return [_so_thuc(so, "Phần tử của gia_tri") for so in gia_tri]


def _xac_suat(gia_tri: float, ten: str) -> float:
    so = _so_thuc(gia_tri, ten)
    if not 0 <= so <= 1:
        raise ValueError(f"{ten} phải thuộc [0, 1].")
    return so


def tinh_trung_binh(gia_tri: Sequence[float]) -> float:
    """Trả về tổng chia số quan sát của dãy hữu hạn, cùng đơn vị đầu vào."""
    return mean(_day_so(gia_tri))


def _do_lech_chuan(day: list[float], ddof: int) -> float:
    ddof = _so_nguyen(ddof, "ddof")
    if not 0 <= ddof < len(day):
        raise ValueError("ddof phải không âm và nhỏ hơn số quan sát.")
    try:
        if ddof == 0:
            return pstdev(day)
        ket_qua = stdev(day)
        if ddof > 1:
            ket_qua *= sqrt((len(day) - 1) / (len(day) - ddof))
    except OverflowError as loi:
        raise ValueError("Độ lệch chuẩn vượt miền float.") from loi
    if not isfinite(ket_qua):
        raise ValueError("Độ lệch chuẩn vượt miền float.")
    return ket_qua


def tinh_do_lech_chuan(gia_tri: Sequence[float], ddof: int = 1) -> float:
    """Trả về căn của tổng bình phương độ lệch chia cho n - ddof.

    ddof là bậc tự do bị trừ. Dùng 1 cho mẫu (ít nhất hai quan sát)
    hoặc 0 cho tổng thể. Kết quả cùng đơn vị với các quan sát.
    """
    return _do_lech_chuan(_day_so(gia_tri), ddof)


def _dem_lan_dat(day: list[float], nguong_pp: float) -> int:
    nguong = _so_thuc(nguong_pp, "nguong_pp")
    return sum(muc_giam < nguong for muc_giam in day)


def tinh_ty_le_dat(
    muc_giam_accuracy_pp: Sequence[float], nguong_pp: float
) -> float:
    """Trả về k/R với k là số mức giảm nhỏ hơn ngưỡng (điểm phần trăm).

    R là số lần hiệu chuẩn. Tỷ lệ đạt thuộc [0, 1].
    """
    day = _day_so(muc_giam_accuracy_pp)
    return _dem_lan_dat(day, nguong_pp) / len(day)


def _phan_vi_hai_phia(muc_tin_cay: float) -> float:
    c = _so_thuc(muc_tin_cay, "muc_tin_cay")
    if not 0 < c < 1:
        raise ValueError("muc_tin_cay phải thuộc (0, 1).")
    # Gần 0, khai triển z = c * sqrt(pi/2) + O(c**3) tránh mất chữ số.
    if c < 1e-8:
        return c * sqrt(pi / 2)
    # Dùng đuôi trái để tránh làm tròn xác suất thành 1 khi c gần 1.
    return -NormalDist().inv_cdf((1 - c) / 2)


def _wilson(k: int, n: int, z: float) -> tuple[float, float]:
    ty_le = k / n
    nghich_dao_n = 1 / n
    hieu_chinh = z * z * nghich_dao_n
    mau = 1 + hieu_chinh
    tam = ty_le + hieu_chinh / 2
    phuong_sai = ty_le * ((n - k) / n) + hieu_chinh / 4
    lech = z * sqrt(phuong_sai) * sqrt(nghich_dao_n)
    duoi = 0.0 if k == 0 else max(0.0, (tam - lech) / mau)
    tren = 1.0 if k == n else min(1.0, (tam + lech) / mau)
    return duoi, tren


def khoang_tin_cay_wilson(
    so_lan_dat: int, tong_so_lan: int, muc_tin_cay: float = 0.95
) -> tuple[float, float]:
    """Trả về hai cận Wilson cho k lần đạt trong n lần thử nhị thức.

    Với z là phân vị chuẩn hai phía ở mức tin cậy đã chọn, khoảng gồm
    các xác suất p thỏa n * (k/n - p)**2 <= z**2 * p * (1 - p).
    Hai cận là tỷ lệ trong [0, 1].
    """
    n = _so_nguyen_duong(tong_so_lan, "tong_so_lan")
    k = _so_nguyen(so_lan_dat, "so_lan_dat")
    if not 0 <= k <= n:
        raise ValueError("so_lan_dat phải từ 0 đến tong_so_lan.")
    return _wilson(k, n, _phan_vi_hai_phia(muc_tin_cay))


def tong_hop_thong_ke(
    muc_giam_accuracy_pp: Sequence[float],
    nguong_pp: float,
    muc_tin_cay: float = 0.95,
) -> dict[str, int | float]:
    """Tổng hợp ít nhất hai lần hiệu chuẩn để tính độ lệch chuẩn mẫu.

    Trung bình và độ lệch chuẩn đo bằng điểm phần trăm. Số lần giảm
    dưới ngưỡng k trên tổng n cho tỷ lệ k/n và hai cận Wilson.
    """
    day = _day_so(muc_giam_accuracy_pp)
    n = len(day)
    if n < 2:
        raise ValueError("Tổng hợp cần ít nhất hai quan sát.")
    k = _dem_lan_dat(day, nguong_pp)
    duoi, tren = khoang_tin_cay_wilson(k, n, muc_tin_cay)
    return {
        "tong_so_lan": n,
        "so_lan_dat": k,
        "trung_binh": mean(day),
        "do_lech_chuan": _do_lech_chuan(day, 1),
        "ty_le_dat": k / n,
        "ci_lower": duoi,
        "ci_upper": tren,
    }


def tim_co_mau_toi_thieu(
    ket_qua_theo_co_mau: Mapping[int, Mapping[str, float]],
    ty_le_muc_tieu: float,
) -> int | None:
    """Lấy cỡ mẫu nhỏ nhất có ci_lower >= mục tiêu, hoặc None nếu thiếu.

    Đầu vào ánh xạ từng cỡ mẫu nguyên dương sang kết quả tổng hợp
    chứa ci_lower (cận dưới Wilson, theo tỷ lệ). Tiêu chuẩn áp dụng
    riêng từng cấu hình, không bảo đảm độ tin cậy đồng thời.
    """
    muc_tieu = _xac_suat(ty_le_muc_tieu, "ty_le_muc_tieu")
    if not isinstance(ket_qua_theo_co_mau, Mapping):
        raise ValueError("ket_qua_theo_co_mau phải là ánh xạ theo cỡ mẫu.")
    co_mau_dat = []
    for co_mau, ket_qua in ket_qua_theo_co_mau.items():
        n = _so_nguyen_duong(co_mau, "co_mau")
        if not isinstance(ket_qua, Mapping) or "ci_lower" not in ket_qua:
            raise ValueError(f"Kết quả ở cỡ mẫu {n} cần có ci_lower.")
        if _xac_suat(ket_qua["ci_lower"], "ci_lower") >= muc_tieu:
            co_mau_dat.append(n)
    return min(co_mau_dat, default=None)


def mo_phong_do_bao_phu_wilson(
    xac_suat_that: float,
    tong_so_lan: int,
    so_lan_mo_phong: int,
    muc_tin_cay: float,
    seed: int,
) -> float:
    """Ước lượng xác suất khoảng Wilson chứa xác suất thật p.

    Mỗi thí nghiệm gồm tong_so_lan phép thử Bernoulli(p) độc lập.
    Trả về số khoảng chứa p chia cho so_lan_mo_phong. Bộ sinh dùng
    seed cục bộ. Độ bao phủ chịu ảnh hưởng của tính rời rạc và sai số
    Monte Carlo.
    """
    p = _xac_suat(xac_suat_that, "xac_suat_that")
    n = _so_nguyen_duong(tong_so_lan, "tong_so_lan")
    so_thi_nghiem = _so_nguyen_duong(so_lan_mo_phong, "so_lan_mo_phong")
    z = _phan_vi_hai_phia(muc_tin_cay)
    bo_sinh = Random(_so_nguyen(seed, "seed"))
    so_khoang_chua_p = 0
    for _ in range(so_thi_nghiem):
        k = sum(bo_sinh.random() < p for _ in range(n))
        duoi, tren = _wilson(k, n, z)
        if duoi <= p <= tren:
            so_khoang_chua_p += 1
    return so_khoang_chua_p / so_thi_nghiem
