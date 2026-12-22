"""Kiểm thử thống kê hiệu chuẩn bằng đáp số và tiêu chuẩn score độc lập."""

import random
import sys
from array import array
from math import inf, nan, nextafter, pi, sqrt

import pytest

from src.thong_ke import (
    khoang_tin_cay_wilson,
    mo_phong_do_bao_phu_wilson,
    tim_co_mau_toi_thieu,
    tinh_do_lech_chuan,
    tinh_trung_binh,
    tinh_ty_le_dat,
    tong_hop_thong_ke,
)


@pytest.mark.parametrize(("day", "ddof"), [
    ([1e308, -1e308, 1e308, -1e308], 3),
    ([sys.float_info.max, -sys.float_info.max], 1),
])
def test_do_lech_chuan_vuot_mien_float(day: list[float], ddof: int) -> None:
    with pytest.raises(ValueError, match="vượt miền"):
        tinh_do_lech_chuan(day, ddof)


@pytest.mark.parametrize(("day", "dap_so"), [
    ([1, 2, 3, 4, 5], 3), ([-4, -1, 2], -1), ([8], 8),
    ([1e16, 1, -1e16], 1 / 3), ([1e308, 1e308], 1e308),
])
def test_trung_binh(day: list[float], dap_so: float) -> None:
    assert tinh_trung_binh(day) == pytest.approx(dap_so)


@pytest.mark.parametrize("day", [
    [], [nan], [inf], [-inf], [[1], [2]], ["2"], [True], "12", {1: 2},
])
def test_cac_ham_tu_choi_day_khong_hop_le(day) -> None:
    for ham, tham_so in [
        (tinh_trung_binh, ()), (tinh_do_lech_chuan, (0,)),
        (tinh_ty_le_dat, (0.5,)), (tong_hop_thong_ke, (0.5,)),
    ]:
        with pytest.raises(ValueError):
            ham(day, *tham_so)


def test_do_lech_chuan() -> None:
    day = [1, 2, 3, 4, 5]
    assert tinh_do_lech_chuan(day) == pytest.approx(sqrt(2.5))
    assert tinh_do_lech_chuan(day, 0) == pytest.approx(sqrt(2))
    assert tinh_do_lech_chuan(day, 2) == pytest.approx(sqrt(10 / 3))
    assert tinh_do_lech_chuan([1e308] * 3) == 0
    assert tinh_do_lech_chuan([2], 0) == 0


@pytest.mark.parametrize("ddof", [-1, 3, 0.5, 1.0, False])
def test_ddof_khong_hop_le(ddof) -> None:
    with pytest.raises(ValueError, match="ddof"):
        tinh_do_lech_chuan([1, 2, 3], ddof)


def test_thieu_quan_sat_cho_do_lech_chuan_mau() -> None:
    with pytest.raises(ValueError):
        tinh_do_lech_chuan([2])
    with pytest.raises(ValueError, match="hai quan sát"):
        tong_hop_thong_ke([2], 0.5)


@pytest.mark.parametrize(("day", "nguong", "ty_le"), [
    ([0.1, 0.3, 0.5, 0.7, -0.2], 0.5, 0.6),
    ([-0.2, 0.1], 0.2, 1), ([0.2, 0.3], 0.2, 0), ([0.5], 0.5, 0),
    ([-0.2, -0.1, 0], -0.1, 1 / 3),
])
def test_ty_le_dat(day: list[float], nguong: float, ty_le: float) -> None:
    assert tinh_ty_le_dat(day, nguong) == pytest.approx(ty_le)


@pytest.mark.parametrize("nguong", [nan, inf, "0.5", True])
def test_nguong_khong_hop_le(nguong) -> None:
    with pytest.raises(ValueError, match="nguong_pp"):
        tinh_ty_le_dat([0, 1], nguong)
    with pytest.raises(ValueError, match="nguong_pp"):
        tong_hop_thong_ke([0, 1], nguong)


def test_wilson_dap_so_tham_chieu() -> None:
    assert khoang_tin_cay_wilson(50, 100) == pytest.approx(
        (0.4038, 0.5962), abs=0.00005
    )
    # Khi k = 0 hoặc n, nghiệm khác biên rút gọn nhờ z chuẩn 97,5%.
    z2 = 1.959963984540054 ** 2
    assert khoang_tin_cay_wilson(0, 17) == pytest.approx((0, z2 / (17 + z2)))
    assert khoang_tin_cay_wilson(17, 17) == pytest.approx((17 / (17 + z2), 1))


def test_wilson_nghiem_phuong_trinh_score() -> None:
    # Ở mức 90%, hai cận phải có score lần lượt bằng -z và +z.
    duoi, tren = khoang_tin_cay_wilson(7, 23, 0.90)
    for p, z in [(duoi, -1.6448536269514722), (tren, 1.6448536269514722)]:
        assert (23 * p - 7) / sqrt(23 * p * (1 - p)) == pytest.approx(z)
    rong_hon = khoang_tin_cay_wilson(7, 23, 0.99)
    assert 0 < rong_hon[0] < duoi < tren < rong_hon[1] < 1


def test_muc_tin_cay_sat_bien() -> None:
    duoi, tren = khoang_tin_cay_wilson(1, 3, nextafter(1.0, 0.0))
    assert 0 < duoi < 1 / 3 < tren < 1
    _, tren = khoang_tin_cay_wilson(0, 1, 1e-18)
    assert tren == pytest.approx(pi / 2 * 1e-36, abs=1e-50)


@pytest.mark.parametrize(("k", "n"), [
    (3, 2), (-1, 2), (0, 0), (0, -1), (True, 3), (1, True),
    (1.0, 3), (1, 3.0), (0.5, 2),
])
def test_wilson_so_dem_sai(k, n) -> None:
    with pytest.raises(ValueError):
        khoang_tin_cay_wilson(k, n)


@pytest.mark.parametrize("c", [0, 1, -0.1, 1.1, nan, inf, True])
def test_wilson_muc_tin_cay_sai(c) -> None:
    with pytest.raises(ValueError, match="muc_tin_cay"):
        khoang_tin_cay_wilson(1, 2, c)


def test_tong_hop_mang_mot_chieu() -> None:
    day = array("d", [-1, 0, 1, 2])
    ban_dau = day.tolist()
    duoi, tren = khoang_tin_cay_wilson(2, 4, 0.9)
    assert tong_hop_thong_ke(day, 1, 0.9) == pytest.approx({
        "tong_so_lan": 4, "so_lan_dat": 2, "trung_binh": 0.5,
        "do_lech_chuan": sqrt(5 / 3), "ty_le_dat": 0.5,
        "ci_lower": duoi, "ci_upper": tren,
    })
    assert day.tolist() == ban_dau


def test_chon_co_mau_theo_can_duoi() -> None:
    ngan = tong_hop_thong_ke([0.1] * 10, 0.5)
    dai = tong_hop_thong_ke([0.1] * 200, 0.5)
    assert ngan["ty_le_dat"] == 1
    assert ngan["ci_lower"] < 0.95 <= dai["ci_lower"]
    assert tim_co_mau_toi_thieu({4: ngan, 8: dai}, 0.95) == 8
    assert tim_co_mau_toi_thieu({4: ngan}, 0.95) is None
    assert tim_co_mau_toi_thieu({}, 0.95) is None


def test_nhieu_co_mau_khong_don_dieu_va_khong_sap_xep() -> None:
    ket_qua = {64: {"ci_lower": 0.97}, 32: {"ci_lower": 0.90},
               16: {"ci_lower": 0.95}, 4: {"ci_lower": 0.92}}
    assert tim_co_mau_toi_thieu(ket_qua, 0.95) == 16


@pytest.mark.parametrize("ket_qua", [
    [], {0: {"ci_lower": 0}}, {-2: {"ci_lower": 1}},
    {True: {"ci_lower": 1}}, {4.0: {"ci_lower": 1}}, {4: 0.96},
    {4: {"ty_le_dat": 1}}, {4: {"ci_lower": nan}}, {4: {"ci_lower": -0.1}},
    {4: {"ci_lower": 1}, 8: {"ci_lower": 1.1}},
])
def test_du_lieu_co_mau_sai(ket_qua) -> None:
    with pytest.raises(ValueError):
        tim_co_mau_toi_thieu(ket_qua, 0.95)


@pytest.mark.parametrize("muc_tieu", [-0.01, 1.01, nan, False])
def test_ty_le_muc_tieu_sai(muc_tieu) -> None:
    with pytest.raises(ValueError, match="ty_le_muc_tieu"):
        tim_co_mau_toi_thieu({}, muc_tieu)


def test_do_bao_phu_nhi_thuc_va_seed_cuc_bo() -> None:
    trang_thai = random.getstate()
    bao_phu = mo_phong_do_bao_phu_wilson(0.5, 10, 10000, 0.95, 2027)
    assert mo_phong_do_bao_phu_wilson(0.5, 10, 10000, 0.95, 2027) == bao_phu
    assert random.getstate() == trang_thai
    # Score ở p=1/2 chấp nhận k=2..8. Hai đuôi có 2*(1+10) kết cục.
    chinh_xac = 1 - 22 / 1024
    sai_so_chuan = sqrt(chinh_xac * (1 - chinh_xac) / 10000)
    assert 0 <= bao_phu <= 1
    assert bao_phu == pytest.approx(chinh_xac, abs=5 * sai_so_chuan)


@pytest.mark.parametrize("p", [0, 1])
def test_bao_phu_tai_bien(p: int) -> None:
    assert mo_phong_do_bao_phu_wilson(p, 200, 50, 0.95, 42) == 1


@pytest.mark.parametrize(("p", "n", "so_lan", "c", "seed"), [
    (-0.1, 2, 3, 0.95, 1), (1.1, 2, 3, 0.95, 1),
    (nan, 2, 3, 0.95, 1), (0.9, 0, 3, 0.95, 1),
    (0.9, 2, 0, 0.95, 1), (0.9, 2, 3.0, 0.95, 1),
    (0.9, 2, 3, 1, 1), (0.9, 2, 3, 0.95, True),
])
def test_tham_so_mo_phong_sai(p, n, so_lan, c, seed) -> None:
    with pytest.raises(ValueError):
        mo_phong_do_bao_phu_wilson(p, n, so_lan, c, seed)
