"""Kiểm chứng DH03 trên tensor giả lập và các giao diện DH01, DH02."""

from fractions import Fraction
from math import sqrt
from typing import Any

import numpy as np
import pytest

from src.do_sai_so import (
    tach_sai_so_luong_tu_hoa,
    tinh_do_giam_accuracy,
    tinh_mae,
    tinh_mse,
    tinh_rmse,
    tinh_sai_so_l2,
    tinh_sai_so_tuong_doi,
    tinh_sai_so_tuyet_doi_lon_nhat,
    tinh_ty_le_cat_bien,
)
from src.luong_tu_hoa.uint8_bat_doi_xung import (
    giai_luong_tu_hoa_uint8,
    luong_tu_hoa_uint8,
    tinh_tham_so_uint8,
)
from src.thong_ke import tinh_ty_le_dat


def test_can_phan_so_sat_float64() -> None:
    can = Fraction(1, 3)
    x = np.array([float(can)])
    assert tinh_ty_le_cat_bien(x, can, 1) == 1
    kq = tach_sai_so_luong_tu_hoa(x, x, can, 1)
    assert kq["gia_tri_cat_bien"].tolist() == [can]
    assert kq["sai_so_cat_bien"][0] == float(can - Fraction(x.item()))


PHEP_DO = (tinh_mae, tinh_mse, tinh_rmse, tinh_sai_so_tuyet_doi_lon_nhat,
           tinh_sai_so_l2, tinh_sai_so_tuong_doi)


@pytest.mark.parametrize("x", [np.arange(12).reshape(2, 3, 2), np.zeros(4)])
def test_tensor_giong_nhau(x: np.ndarray) -> None:
    assert [ham(x, x.copy()) for ham in PHEP_DO] == [0.0] * 6


def test_sau_phep_do_tinh_tay() -> None:
    x, y = np.array([1, 2, 3]), np.array([2, 0, 3])
    assert [ham(x, y) for ham in PHEP_DO] == pytest.approx(
        [1, 5 / 3, sqrt(5 / 3), 2, sqrt(5), sqrt(5 / 14)]
    )


@pytest.mark.parametrize(("kieu", "a", "b"), [
    (np.uint8, 0, 255), (np.int8, -128, 127),
    (np.int16, -32768, 32767), (np.float16, -60000, 60000),
    (np.int64, 2**62, 2**62 + 1), (np.uint64, 2**64 - 2, 2**64 - 1),
])
def test_hieu_va_binh_phuong_tren_dtype_hep(
    kieu: type, a: int, b: int
) -> None:
    x = np.array([a, b], dtype=kieu)
    d = b - a
    assert [ham(x, x[::-1]) for ham in PHEP_DO[:5]] == pytest.approx(
        [d, d**2, d, d, sqrt(2) * d]
    )


@pytest.mark.parametrize(("x", "y", "xc", "ec", "er", "mae", "mse", "ty_le"), [
    ([-1.25, 1.5], [-1, 2], [-1.25, 1.5], [0, 0], [0.25, 0.5],
     [0, 0.375, 0.375], [0, 0.15625, 0.15625], 0),
    ([-4, -1, 0, 1, 5], [-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2],
     [2, 0, 0, 0, -3], [0] * 5, [1, 0, 1], [2.6, 0, 2.6], 2 / 5),
    ([-3, 0.5, 4], [-2, 0, 2], [-2, 0.5, 2], [1, 0, -2], [0, -0.5, 0],
     [1, 1 / 6, 3.5 / 3], [5 / 3, 0.25 / 3, 1.75], 2 / 3),
])
def test_tach_sai_so_tinh_tay(
    x: list, y: list, xc: list, ec: list, er: list,
    mae: list, mse: list, ty_le: float
) -> None:
    kq = tach_sai_so_luong_tu_hoa(np.array(x), np.array(y), -2, 2)
    np.testing.assert_array_equal(kq["gia_tri_cat_bien"], xc)
    np.testing.assert_array_equal(kq["sai_so_cat_bien"], ec)
    np.testing.assert_array_equal(kq["sai_so_lam_tron"], er)
    np.testing.assert_array_equal(kq["sai_so_tong"], np.subtract(y, x))
    np.testing.assert_array_equal(kq["sai_so_tong"], np.add(ec, er))
    ten = ["cat_bien", "lam_tron", "tong"]
    assert [kq[f"mae_{t}"] for t in ten] == pytest.approx(mae)
    assert [kq[f"mse_{t}"] for t in ten] == pytest.approx(mse)
    assert kq["hang_tuong_tac_mse"] == 0
    assert kq["ty_le_cat_bien"] == ty_le


@pytest.mark.parametrize(("y", "tong", "tuong_tac"), [(1, 9, 4), (-1, 1, -4)])
def test_tuong_tac_khac_khong(y: int, tong: int, tuong_tac: int) -> None:
    """Đầu ra giả lập để kiểm chứng đại số, kể cả tương tác âm."""
    kq = tach_sai_so_luong_tu_hoa(np.array([-2.0]), np.array([y]), 0, 2)
    assert kq["mse_cat_bien"] == 4
    assert kq["mse_lam_tron"] == 1
    assert kq["hang_tuong_tac_mse"] == tuong_tac
    assert kq["mse_tong"] == tong
    assert tong == pytest.approx(
        kq["mse_cat_bien"] + kq["mse_lam_tron"] + kq["hang_tuong_tac_mse"]
    )


@pytest.mark.parametrize(("duoi", "tren", "ty_le"), [
    (-2, 2, 0), (3, 4, 1), (-1, 1, 2 / 5), (0, 0, 4 / 5)
])
def test_ty_le_cat_bien(duoi: float, tren: float, ty_le: float) -> None:
    assert tinh_ty_le_cat_bien(np.arange(-2, 3), duoi, tren) == ty_le


def test_mien_uint8_tu_dh02() -> None:
    hieu_chuan = np.array([-1.25, 253.75])
    s, z = tinh_tham_so_uint8(hieu_chuan)
    duoi, tren = -z * s, (255 - z) * s
    assert (duoi, tren) == (-1, 254)
    x = np.array([-2, -1.25, -1, 0.5, 253.75, 254, 256])
    y = giai_luong_tu_hoa_uint8(luong_tu_hoa_uint8(x, s, z), s, z)
    kq = tach_sai_so_luong_tu_hoa(x, y, duoi, tren)
    np.testing.assert_array_equal(
        kq["sai_so_cat_bien"], [1, .25, 0, 0, 0, 0, -2]
    )
    er = kq["sai_so_lam_tron"]
    np.testing.assert_array_equal(er, [0, 0, 0, -.5, .25, 0, 0])
    assert np.all(np.abs(er[(x >= duoi) & (x <= tren)]) <= s / 2 + 1e-14)
    assert kq["ty_le_cat_bien"] == 3 / 7
    np.testing.assert_array_equal(kq["sai_so_tong"], y - x)
    assert kq["hang_tuong_tac_mse"] == pytest.approx(0, abs=1e-14)


def test_mien_int8_doi_xung() -> None:
    s = 0.5
    x = np.array([-64, -63.5, 0.25, 63.5, 64])
    y = s * np.clip(np.rint(x / s), -127, 127)
    kq = tach_sai_so_luong_tu_hoa(x, y, -127 * s, 127 * s)
    assert kq["ty_le_cat_bien"] == 2 / 5
    assert kq["mse_tong"] == pytest.approx(0.5625 / 5)
    np.testing.assert_array_equal(kq["sai_so_lam_tron"], [0, 0, -.25, 0, 0])


def test_fp16_khong_can_mien_affine() -> None:
    d = 2**-12
    x = np.array([1 + d, -1 - d], dtype=np.float32)
    assert [ham(x, x.astype(np.float16)) for ham in PHEP_DO] == pytest.approx(
        [d, d**2, d, d, sqrt(2) * d, d / (1 + d)]
    )


def test_logits_do_tren_ca_ma_tran() -> None:
    x = np.ones((3, 10), dtype=np.float32)
    y = x.copy()
    y[0, 1], y[2, 8] = 4, -3
    assert [ham(x, y) for ham in PHEP_DO] == pytest.approx(
        [7 / 30, 25 / 30, 5 / sqrt(30), 4, 5, 5 / sqrt(30)]
    )


@pytest.mark.parametrize("shape", [(30,), (1, 10)])
def test_shape_khac_nhau(shape: tuple[int, ...]) -> None:
    x, y = np.ones((3, 10)), np.ones(shape)
    for ham in PHEP_DO:
        with pytest.raises(ValueError, match="shape"):
            ham(x, y)
    with pytest.raises(ValueError, match="shape"):
        tach_sai_so_luong_tu_hoa(x, y, 0, 1)


def test_chuan_tuong_doi_tai_bien() -> None:
    with pytest.raises(ValueError, match="không xác định"):
        tinh_sai_so_tuong_doi(np.zeros(2), np.ones(2))
    for bien in (np.nextafter(0.0, 1.0), np.finfo(float).max):
        x = np.full(4, bien)
        assert tinh_sai_so_tuong_doi(x, -x) == 2


def test_phan_biet_ket_qua_va_gia_tri_trung_gian_tran() -> None:
    lon = float(np.finfo(float).max)
    x = np.array([lon, 0, 0, 0])
    with np.errstate(all="raise"):
        assert tinh_mae(x, -x) == lon / 2
        assert tinh_rmse(x, -x) == lon
        for ham in (tinh_mse, tinh_sai_so_l2, tinh_sai_so_tuyet_doi_lon_nhat):
            with pytest.raises(ValueError, match="float64"):
                ham(x, -x)
        with pytest.raises(ValueError, match="float64"):
            tach_sai_so_luong_tu_hoa(x, -x, -lon, lon)
        x[0] = 2e154
        assert tinh_mse(x, np.zeros(4)) == pytest.approx(1e308)
        x[0] = 1e-300
        assert tinh_rmse(x, np.zeros(4)) == pytest.approx(5e-301, abs=0)
        with pytest.raises(ValueError, match="float64"):
            tinh_mse(x, np.zeros(4))


def test_tuong_tac_khi_tich_trung_gian_tran() -> None:
    x = np.array([-1.5e154] + [0.0] * 7)
    kq = tach_sai_so_luong_tu_hoa(x, -x, 0, 1)
    assert kq["hang_tuong_tac_mse"] == pytest.approx(5.625e307)
    assert kq["mse_tong"] == pytest.approx(1.125e308)


@pytest.mark.parametrize(("a", "b", "don_vi", "giam"), [
    (0.98, 0.975, "ty_le", 0.5), (98.0, 97.5, "phan_tram", 0.5),
    (np.float32(.98), np.float32(.975), "ty_le", 0.5),
    (1, 1, "ty_le", 0), (.975, .98, "ty_le", -.5),
    (0.98, 0.975, "phan_tram", .005),
])
def test_don_vi_va_dau_accuracy(
    a: float, b: float, don_vi: str, giam: float
) -> None:
    assert tinh_do_giam_accuracy(a, b, don_vi=don_vi) == giam


def test_nguong_nghiem_ngat_cua_dh01() -> None:
    giam = [tinh_do_giam_accuracy(.98, b) for b in
            (.975000000000001, .975, .974999999999999)]
    assert giam[0] < giam[1] == 0.5 < giam[2]
    assert tinh_ty_le_dat(giam, 0.5) == 1 / 3


@pytest.mark.parametrize(("a", "b", "don_vi"), [
    (-.1, 0, "ty_le"), (.98, 97.5, "ty_le"), (101, 0, "phan_tram"),
    (True, 0, "ty_le"), (1, "1", "ty_le"), (np.nan, 0, "ty_le"),
    (0, np.inf, "phan_tram"), (1, 1, "auto"), (1, 1, None),
])
def test_accuracy_khong_hop_le(a: Any, b: Any, don_vi: Any) -> None:
    with pytest.raises(ValueError):
        tinh_do_giam_accuracy(a, b, don_vi=don_vi)


@pytest.mark.parametrize("x", [
    [], np.array([]), np.array([np.nan]), np.array([np.inf]),
    np.array([-np.inf]),
    np.array([1 + 0j]), np.array([True]), np.array([1], dtype=object),
    np.array(["1"]), np.array([1], dtype="m8[s]"),
    np.ma.array([1], mask=False),
])
def test_tensor_khong_hop_le(x: Any) -> None:
    y = np.zeros(1)
    for a, b in [(x, y), (y, x)]:
        for ham in PHEP_DO:
            with pytest.raises(ValueError):
                ham(a, b)
        with pytest.raises(ValueError):
            tach_sai_so_luong_tu_hoa(a, b, 0, 1)
    with pytest.raises(ValueError):
        tinh_ty_le_cat_bien(x, 0, 1)


@pytest.mark.parametrize(("duoi", "tren"), [
    (1, 0), (np.nan, 1), (0, np.inf), (-np.inf, 0), (False, 1), (0, "1"),
    (0, 1j), (0, np.array([1])), (2**53 + 1, 2**53),
])
def test_can_khong_hop_le(duoi: Any, tren: Any) -> None:
    x = np.arange(3)
    with pytest.raises(ValueError):
        tinh_ty_le_cat_bien(x, duoi, tren)
    with pytest.raises(ValueError):
        tach_sai_so_luong_tu_hoa(x, x, duoi, tren)


@pytest.mark.parametrize("shape", [(), (24,), (3, 8), (2, 3, 4)])
def test_bat_bien_voi_tensor_chi_doc(shape: tuple[int, ...]) -> None:
    n = int(np.prod(shape))
    x = np.arange(n, dtype=np.int16)[::-1].reshape(shape)
    y = np.asarray(x * 0.5, dtype=np.float16)
    x_goc, y_goc = x.copy(), y.copy()
    x.flags.writeable = y.flags.writeable = False
    with np.errstate(all="raise"):
        trang_thai = np.geterr()
        for ham in PHEP_DO:
            ham(x, y)
        tinh_ty_le_cat_bien(x, 0, 10)
        kq = tach_sai_so_luong_tu_hoa(x, y, 0, 10)
        assert np.geterr() == trang_thai
    for ten in ("gia_tri_cat_bien", "sai_so_cat_bien",
                "sai_so_lam_tron", "sai_so_tong"):
        assert kq[ten].shape == shape
        assert kq[ten].dtype == np.float64
    np.testing.assert_array_equal(x, x_goc, strict=True)
    np.testing.assert_array_equal(y, y_goc, strict=True)


def test_cat_sat_bien_so_nguyen_lon() -> None:
    duoi = 2**53 + 1
    x = np.array([duoi - 1, duoi, duoi + 1], dtype=np.uint64)
    assert tinh_ty_le_cat_bien(x, duoi, duoi) == 2 / 3
    kq = tach_sai_so_luong_tu_hoa(x, x, duoi, duoi)
    assert kq["gia_tri_cat_bien"].tolist() == [duoi] * 3
    np.testing.assert_array_equal(kq["sai_so_cat_bien"], [1, 0, -1])
    np.testing.assert_array_equal(kq["sai_so_lam_tron"], [-1, 0, 1])
    assert kq["mse_tong"] == 0


@pytest.mark.parametrize(("x", "duoi", "tren", "dap_so"), [
    ([-2**63, -2**63 + 1], -2**63, 0, [-2**63, -2**63 + 1]),
    ([0, 2**64 - 1], 0, 2**64 - 1, [0, 2**64 - 1]),
    ([0, 2**53 + 1], 0.5, 2**54, [0.5, 2**53 + 1]),
])
def test_gia_tri_cat_bien_chinh_xac(
    x: list[int], duoi: float, tren: float, dap_so: list
) -> None:
    tensor = np.array(x, dtype=np.int64 if min(x) < 0 else np.uint64)
    kq = tach_sai_so_luong_tu_hoa(tensor, tensor, duoi, tren)
    # So sánh các scalar Python để NumPy không ép đáp số sang float64.
    assert kq["gia_tri_cat_bien"].tolist() == dap_so
