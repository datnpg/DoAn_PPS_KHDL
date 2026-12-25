"""Thống kê các lần hiệu chuẩn và định lượng bất định của tỷ lệ đạt."""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from math import isfinite, pi, sqrt
from numbers import Integral, Real
from random import Random
from statistics import NormalDist, mean, pstdev, stdev

from .do_sai_so import tinh_do_giam_accuracy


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


PHUONG_AN_8_BIT = ("INT8_sym", "UINT8_asym")
DIEU_KIEN = ("experiment_type", "scenario", "sampling_strategy", "backend")
KHOA_NHOM = (*DIEU_KIEN, "calibration_size", "phuong_an")


def _doc_so(x, ten, *, nguyen=False):
    # DictReader trả chuỗi. Không ép số thực thành số nguyên bằng cắt cụt.
    if isinstance(x, str):
        x = int(x) if nguyen else float(x)
    return _so_nguyen(x, ten) if nguyen else _so_thuc(x, ten)


def chuan_hoa_luot(dong: Mapping) -> dict:
    """Sao chép một lượt 8 bit, kể cả từ CSV, chuẩn hóa N, repeat_id và pp.

    Accuracy là tỷ lệ. Cần acc_drop_pp hoặc cặp accuracy_fp32, accuracy.
    Báo ValueError khi sai đơn vị, khóa nhóm hay số đo không hữu hạn.
    """
    d = dict(dong)
    d.setdefault("experiment_type", "main")
    d.setdefault("scenario", "normal")
    d.setdefault("backend", "unspecified")
    if d.get("phuong_an") not in PHUONG_AN_8_BIT or d["experiment_type"] not in ("main", "counter"):
        raise ValueError("Sai phương án 8 bit hoặc loại thí nghiệm.")
    for k in DIEU_KIEN:
        if not isinstance(d.get(k), str) or not d[k].strip():
            raise ValueError(f"Thiếu {k}.")
    n = _doc_so(d.get("calibration_size"), "calibration_size", nguyen=True)
    r = _doc_so(d.get("repeat_id"), "repeat_id", nguyen=True)
    if n <= 0 or r < 0 or (d.get("kich_co") not in (None, "")
                          and _doc_so(d["kich_co"], "kich_co", nguyen=True) != n):
        raise ValueError("N hoặc repeat_id không hợp lệ.")
    d.update(kich_co=n, calibration_size=n, repeat_id=r)
    for k in ("accuracy", "accuracy_fp32", "acc_drop_pp", "sai_so"):
        if d.get(k) not in (None, ""):
            gia_tri = _doc_so(d[k], k)
            # Giữ cách viết thập phân của scalar NumPy như DH03 và CSV.
            d[k] = float(str(d[k])) if k.startswith("accuracy") else gia_tri
            if k.startswith("accuracy"):
                _xac_suat(d[k], k)
    if d.get("accuracy_fp32") not in (None, "") and d.get("accuracy") not in (None, ""):
        pp = tinh_do_giam_accuracy(d["accuracy_fp32"], d["accuracy"])
        if d.get("acc_drop_pp") not in (None, "", pp):
            raise ValueError("acc_drop_pp không khớp cặp accuracy.")
        d["acc_drop_pp"] = pp
    if d.get("acc_drop_pp") in (None, "") or abs(d["acc_drop_pp"]) > 100:
        raise ValueError("Cần acc_drop_pp trong [-100, 100] điểm phần trăm.")
    if d.get("sai_so") not in (None, "") and d["sai_so"] < 0:
        raise ValueError("L2 không được âm.")
    return d


def tong_hop_theo_n(cac_luot: Iterable[Mapping], config: dict) -> list[dict]:
    """Tổng hợp từng cấu hình 8 bit trên mô hình và tập dữ liệu cố định.

    Wilson hai phía cho tỷ lệ đạt của từng cấu hình, không đồng thời.
    Trung bình và độ lệch chuẩn mẫu theo pp, L2 theo đơn vị logits.
    Thiếu lượt trả thieu_du_lieu, trùng ID hoặc thừa lượt gây ValueError.
    """
    e = config["experiment"]
    muc_tieu = _xac_suat(e["target_pass_rate"], "target_pass_rate")
    nguong = e["acc_drop_threshold_pp"]
    c = config["uncertainty"]["confidence_level"]
    nhom = defaultdict(dict)
    for dong in cac_luot:
        # GD06: timing thuần không phải lượt rút mẫu, không tham gia Wilson.
        if (dong.get("phuong_an") in ("FP32", "FP16")
                or dong.get("experiment_type") == "benchmark"):
            continue
        d = chuan_hoa_luot(dong)
        luot = nhom[tuple(d[k] for k in KHOA_NHOM)]
        if d["repeat_id"] in luot:
            raise ValueError("Trùng repeat_id trong cùng nhóm.")
        luot[d["repeat_id"]] = d

    bang = []
    for khoa, luot in sorted(nhom.items()):
        dong = dict(zip(KHOA_NHOM, khoa))
        cfg = e if dong["experiment_type"] == "main" else config["counter_experiment"]
        can = _so_nguyen_duong(cfg["n_repeats"], "n_repeats")
        # Chấp nhận đánh số từ 0 hoặc 1, không trộn cả hai.
        if max(luot) > can or (0 in luot and can in luot):
            raise ValueError("repeat_id vượt số lượt kỳ vọng.")
        day = [d["acc_drop_pp"] for d in luot.values()]
        if len(day) >= 2:
            tk = tong_hop_thong_ke(day, nguong, c)
        else:
            k = _dem_lan_dat(day, nguong)
            duoi, tren = khoang_tin_cay_wilson(k, 1, c)
            tk = dict(tong_so_lan=1, so_lan_dat=k, trung_binh=day[0], do_lech_chuan=None,
                      ty_le_dat=float(k), ci_lower=duoi, ci_upper=tren)
        if len(day) < can:
            trang_thai = "thieu_du_lieu"
        elif tk["ci_lower"] >= muc_tieu:
            trang_thai = "dat"
        else:
            trang_thai = "khong_dat"
        l2 = [d.get("sai_so") for d in luot.values()]
        dong.update(tk, so_lan_can=can, trang_thai=trang_thai,
                    acc_drop_threshold_pp=nguong, target_pass_rate=muc_tieu,
                    confidence_level=c, l2_trung_binh=None if any(
                        x in (None, "") for x in l2) else mean(l2))
        for k in ("source_model_sha256", "weights_sha256", "test_sha256"):
            gia_tri = {d.get(k, "") for d in luot.values()}
            if len(gia_tri) > 1:
                raise ValueError(f"Khác {k} trong cùng cấu hình.")
            dong[k] = gia_tri.pop()
        bang.append(dong)
    return bang


def bang_quyet_dinh(thong_ke: Iterable[Mapping]) -> list[dict]:
    """Mỗi dòng giữ N (ảnh), lựa chọn đủ bằng chứng và khóa nhóm DH06.

    Chỉ xét chung các dòng cùng điều kiện và dữ liệu. Giữ mọi phương án
    đạt, không xếp hạng theo L2. Khóa phương án trùng gây ValueError.
    """
    nhom = defaultdict(dict)
    for d in thong_ke:
        khoa = tuple(d[k] for k in (*DIEU_KIEN, "calibration_size", "source_model_sha256",
                                     "weights_sha256", "test_sha256", "confidence_level",
                                     "target_pass_rate", "acc_drop_threshold_pp"))
        if d["phuong_an"] in nhom[khoa]:
            raise ValueError("Trùng phương án trong bảng quyết định.")
        nhom[khoa][d["phuong_an"]] = d
    bang = []
    for _, cac_pa in sorted(nhom.items()):
        dat = [pa for pa in sorted(cac_pa) if cac_pa[pa]["trang_thai"] == "dat"]
        thieu = [pa for pa in PHUONG_AN_8_BIT if pa not in cac_pa
                 or cac_pa[pa]["trang_thai"] == "thieu_du_lieu"]
        for pa, d in sorted(cac_pa.items()):
            bang.append({"dac_tinh": f"N={d['calibration_size']} ảnh",
                         "lua_chon": pa if pa in dat else "",
                         "dong_hang": pa in dat and len(dat) > 1,
                         "thieu_phuong_an": ", ".join(thieu), **d})
    return bang
