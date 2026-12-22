"""Kiểm chứng các phép toán affine UINT8 ở cấp tensor."""

from typing import Any

import numpy as np
import pytest

from src.luong_tu_hoa.uint8_bat_doi_xung import (
    giai_luong_tu_hoa_uint8,
    luong_tu_hoa_uint8,
    tinh_scale,
    tinh_tham_so_uint8,
    tinh_zero_point,
)


def test_so_nguyen_hai_phia_nua_buoc() -> None:
    nua = 2**53
    x = np.array([nua - 1, nua, nua + 1], dtype=np.int64)
    for dau in (1, -1):
        ma = luong_tu_hoa_uint8(dau * x, 2 * nua, 128)
        np.testing.assert_array_equal(ma, [128, 128, 128 + dau])
    assert tinh_zero_point(-nua - 1, 2 * nua) == 1


@pytest.mark.parametrize(("nho", "lon", "scale", "z"), [
    (0, 255, 1, 0), (0, 4, 4 / 255, 0), (-128, 127, 1, 128),
    (-255, 0, 1, 255), (2, 8, 8 / 255, 0), (-9, -3, 9 / 255, 255),
    (0, 0, 1, 0), (6, 6, 6 / 255, 0), (-7, -7, 7 / 255, 255),
])
def test_tham_so_va_bieu_dien_so_khong(
    nho: float, lon: float, scale: float, z: int
) -> None:
    assert tinh_scale(nho, lon) == pytest.approx(scale)
    assert tinh_zero_point(nho, scale) == z
    s, ma_khong = tinh_tham_so_uint8(np.array([[nho, lon], [lon, nho]]))
    assert s == pytest.approx(scale)
    assert isinstance(ma_khong, int) and ma_khong == z
    ma = luong_tu_hoa_uint8(np.array([0.0]), s, ma_khong)
    np.testing.assert_array_equal(ma, [z])
    np.testing.assert_array_equal(giai_luong_tu_hoa_uint8(ma, s, z), [0.0])


@pytest.mark.parametrize(("nho", "lon"), [
    (2, 1), (np.nan, 2), (0, np.inf), (-np.inf, 2),
    (2**53 + 1, 2**53),
    (True, 1), (0, "255"), (0, np.nextafter(0.0, 1.0)),
])
def test_mien_sai_hoac_scale_qua_nho(nho: Any, lon: Any) -> None:
    with pytest.raises(ValueError):
        tinh_scale(nho, lon)


def test_do_rong_tran_nhung_scale_van_bieu_dien_duoc() -> None:
    bien = float(np.finfo(np.float64).max)
    assert tinh_scale(-bien, bien) == pytest.approx(bien / 127.5)


@pytest.mark.parametrize(("nho", "z"), [
    (-2.5, 2), (-3.5, 4), (-300, 255), (8, 0),
])
def test_zero_point_lam_tron_va_cat_bien(nho: float, z: int) -> None:
    assert tinh_zero_point(nho, 1.0) == z


@pytest.mark.parametrize(("day", "z", "dap_so"), [
    ([-129, -128, -1, 0, 1, 127, 128], 128, [0, 0, 127, 128, 129, 255, 255]),
    ([0.5, 1.5, 2.5, 3.5], 0, [0, 2, 2, 4]),
    ([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], 3, [1, 1, 3, 3, 5, 5]),
    ([-1000, -1, 0, 255, 256, 1000], 0, [0, 0, 0, 255, 255, 255]),
])
def test_ma_uint8_tinh_tay(
    day: list[float], z: int, dap_so: list[int]
) -> None:
    ma = luong_tu_hoa_uint8(np.array(day), 1, z)
    np.testing.assert_array_equal(ma, np.array(dap_so, np.uint8), strict=True)


def test_thuong_vuot_float64_van_cat_dung_bien() -> None:
    bien = float(np.finfo(np.float64).max)
    scale = np.nextafter(0.0, 1.0)
    with np.errstate(all="raise"):
        assert tinh_zero_point(-bien, scale) == 255
        ma = luong_tu_hoa_uint8(np.array([-bien, 0, bien]), scale, 127)
    np.testing.assert_array_equal(ma, [0, 127, 255])


@pytest.mark.parametrize("kieu", [np.uint8, np.int16, np.float64])
def test_giai_ma_khong_tran_unsigned(kieu: type) -> None:
    ma = np.array([0, 127, 128, 129, 255], dtype=kieu)
    dap_so = np.array([-128, -1, 0, 1, 127], dtype=np.float64)
    np.testing.assert_array_equal(
        giai_luong_tu_hoa_uint8(ma, 1, np.uint8(128)), dap_so, strict=True
    )


@pytest.mark.parametrize("kieu", [np.float32, np.float64, np.int32])
@pytest.mark.parametrize("shape", [(), (24,), (3, 8), (2, 3, 4)])
def test_shape_dtype_va_du_lieu_goc(
    kieu: type, shape: tuple[int, ...]
) -> None:
    n = int(np.prod(shape))
    x = np.arange(n, dtype=kieu)[::-1].reshape(shape)
    ban_dau = x.copy()
    x.flags.writeable = False
    s, z = tinh_tham_so_uint8(x)
    ma = luong_tu_hoa_uint8(x, s, z)
    ma_ban_dau = ma.copy()
    ma.flags.writeable = False
    khoi_phuc = giai_luong_tu_hoa_uint8(ma, s, z)
    assert isinstance(ma, np.ndarray) and isinstance(khoi_phuc, np.ndarray)
    assert ma.shape == khoi_phuc.shape == x.shape
    assert ma.dtype == np.uint8 and khoi_phuc.dtype == np.float64
    np.testing.assert_array_equal(x, ban_dau, strict=True)
    np.testing.assert_array_equal(ma, ma_ban_dau, strict=True)


def test_mien_quan_sat_khac_mien_bieu_dien() -> None:
    # MinMax [-1.25, 253.75] cho s=1, z=1 và miền thực tế [-1, 254].
    s, z = tinh_tham_so_uint8(np.array([-1.25, 253.75]))
    assert (s, z) == (1, 1)
    x = np.array([-9, -1.25, -1, 0, 253.75, 254, 260])
    ma = luong_tu_hoa_uint8(x, s, z)
    y = giai_luong_tu_hoa_uint8(ma, s, z)
    np.testing.assert_array_equal(y, [-1, -1, -1, 0, 254, 254, 254])
    np.testing.assert_array_equal(np.abs(x - y), [8, 0.25, 0, 0, 0.25, 0, 6])


@pytest.mark.parametrize("phan_phoi", ["deu", "chuan", "duong", "am"])
def test_toan_quy_trinh_va_can_sai_so(phan_phoi: str) -> None:
    rng = np.random.default_rng(24110084)
    if phan_phoi == "deu":
        x = rng.uniform(-3, 7, (40, 50))
    elif phan_phoi == "chuan":
        x = rng.normal(-1, 2, (40, 50))
    else:
        x = rng.exponential(2, (40, 50))
        if phan_phoi == "am":
            x = -x
    s, z = tinh_tham_so_uint8(x)
    duoi, tren = -z * s, (255 - z) * s
    y = giai_luong_tu_hoa_uint8(luong_tu_hoa_uint8(x, s, z), s, z)
    trong_mien = (x >= duoi) & (x <= tren)
    dung_sai = 4 * np.finfo(np.float64).eps * max(abs(duoi), abs(tren))
    assert trong_mien.any()
    assert np.all(np.abs(y[trong_mien] - x[trong_mien]) <= s / 2 + dung_sai)
    assert np.all(y[x < duoi] == duoi)
    assert np.all(y[x > tren] == tren)


@pytest.mark.parametrize("tensor", [
    [], np.array([]), np.array([np.nan]), np.array([np.inf]),
    np.array([-np.inf]), np.array(["1"]), np.array([1 + 0j]),
    np.array([True]), np.array([1], dtype=object),
    np.array([1], dtype="m8[s]"),
])
def test_tensor_khong_hop_le(tensor: Any) -> None:
    with pytest.raises(ValueError):
        tinh_tham_so_uint8(tensor)
    with pytest.raises(ValueError):
        luong_tu_hoa_uint8(tensor, 1, 0)
    with pytest.raises(ValueError):
        giai_luong_tu_hoa_uint8(tensor, 1, 0)


@pytest.mark.parametrize("scale", [0, -1, np.nan, np.inf, True, "1"])
def test_scale_khong_hop_le(scale: Any) -> None:
    tensor = np.array([1])
    with pytest.raises(ValueError, match="scale"):
        tinh_zero_point(-1, scale)
    with pytest.raises(ValueError, match="scale"):
        luong_tu_hoa_uint8(tensor, scale, 1)
    with pytest.raises(ValueError, match="scale"):
        giai_luong_tu_hoa_uint8(tensor, scale, 1)


@pytest.mark.parametrize("z", [-1, 256, 1.2, True, np.bool_(False)])
def test_zero_point_khong_hop_le(z: Any) -> None:
    tensor = np.array([1])
    with pytest.raises(ValueError, match="zero_point"):
        luong_tu_hoa_uint8(tensor, 1, z)
    with pytest.raises(ValueError, match="zero_point"):
        giai_luong_tu_hoa_uint8(tensor, 1, z)


@pytest.mark.parametrize("ma", [
    np.array([-1, 1]), np.array([256], np.uint16), np.array([0.5]),
])
def test_ma_giai_luong_tu_sai(ma: np.ndarray) -> None:
    with pytest.raises(ValueError, match="Mã lượng tử"):
        giai_luong_tu_hoa_uint8(ma, 1, 0)


def test_giai_luong_tu_vuot_float64() -> None:
    with pytest.raises(ValueError, match="float64"):
        giai_luong_tu_hoa_uint8(np.array([0], np.uint8), np.finfo("d").max, 2)
