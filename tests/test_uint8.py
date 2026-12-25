"""Kiểm chứng các phép toán affine UINT8 ở cấp tensor."""

from typing import Any

import numpy as np
import pytest

from src.cau_hinh import doc_cau_hinh
from src.quant_int8 import LopINT8, luong_tu_trong_so, ma_bam_trong_so
from src.luong_tu_hoa.uint8_bat_doi_xung import (
    _tich_luy,
    hieu_chuan_uint8,
    suy_luan_uint8,
    tinh_lop_uint8,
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


def test_hieu_chuan_rieng_va_khoa_mien():
    cfg = doc_cau_hinh()
    x = {"input": np.array([[-1], [0], [2]]),
         "hidden_relu": np.array([[0], [1], [2]]),
         "output_logits": np.array([[-1.25], [8], [253.75]])}
    goc = {k: v.copy() for k, v in x.items()}
    mien = hieu_chuan_uint8(x, cfg, kich_thuoc=(1, 1, 1))
    assert mien == hieu_chuan_uint8(x, cfg, kich_thuoc=(1, 1, 1))
    a, h, y = mien.values()
    assert (a.scale, a.zero_point) == (3 / 255, 85)
    assert (h.scale, h.zero_point) == (2 / 255, 0)
    assert (y.nho_nhat, y.lon_nhat) == (-1.25, 253.75)
    assert (y.can_duoi, y.can_tren) == (-1, 254)
    for ten, m in mien.items():
        np.testing.assert_array_equal(x[ten], goc[ten])
        moi = np.array([-500., 0, 0.123, 500.])
        q = luong_tu_hoa_uint8(moi, m.scale, m.zero_point)
        dq = giai_luong_tu_hoa_uint8(q, m.scale, m.zero_point)
        np.testing.assert_array_equal(dq[[0, 1, 3]], [m.can_duoi, 0, m.can_tren])
        assert abs(dq[2] - moi[2]) <= m.scale / 2 + np.finfo(float).eps
    with pytest.raises(TypeError):
        mien["input"] = h
    with pytest.raises(AttributeError):
        y.scale = 1.


def test_hieu_chuan_hang_so():
    x = {"input": np.zeros((2, 64)), "hidden_relu": np.full((2, 64), 3),
         "output_logits": np.full((2, 10), -4)}
    a, h, y = hieu_chuan_uint8(x, doc_cau_hinh()).values()
    assert (a.nho_nhat, a.lon_nhat, a.scale, a.zero_point) == (0, 0, 1, 0)
    assert (a.can_duoi, a.can_tren) == (0, 255)
    assert (h.scale, h.zero_point) == (3 / 255, 0)
    assert (y.scale, y.zero_point) == (4 / 255, 255)


@pytest.mark.parametrize("loi", [
    np.ones((1, 64)), np.ones((2, 63)), np.ones(64), np.empty((0, 64)),
    np.full((2, 64), -1), np.full((2, 64), np.nan), np.full((2, 64), np.inf),
    np.ones((2, 64), complex), None, "thua",
])
def test_hieu_chuan_tu_choi_du_lieu_sai(loi):
    x = {"input": np.ones((2, 64)), "output_logits": np.ones((2, 10))}
    if isinstance(loi, str):
        x.update(hidden_relu=x["input"], thua=x["input"])
    elif loi is not None:
        x["hidden_relu"] = loi
    with pytest.raises(ValueError):
        hieu_chuan_uint8(x, doc_cau_hinh())


def _lop_dau(bias=3.):
    return LopINT8(np.array([[127, -127], [3, -4], [-5, 6]], np.int8),
                   0.5, np.array([0.5, bias], np.float32))


def test_lop_don_tinh_tay():
    lop = _lop_dau()
    q = np.array([[128, 130, 126]], np.uint8)
    np.testing.assert_array_equal(q.astype(int) - 128, [[0, 2, -2]])
    np.testing.assert_array_equal(_tich_luy(q, 128, lop.ma), [[16, -20]])
    np.testing.assert_array_equal(tinh_lop_uint8(q, .25, 128, lop), [[2.5, .5]])


@pytest.mark.parametrize("backend", ["integer", "qdq_fp32"])
def test_mlp_mien_co_dinh_va_nua_buoc(backend):
    a = _lop_dau(1.5)
    b = LopINT8(np.array([[-2, 3], [127, -127]], np.int8),
                .25, np.array([.25, -.125], np.float32))
    cal = {"input": np.array([[-32, 0, 31.75]]),
           "hidden_relu": np.array([[0, 127.5]]),
           "output_logits": np.array([[-1.5, 126.]])}
    mien = hieu_chuan_uint8(cal, doc_cau_hinh(), kich_thuoc=(3, 2, 2))
    x = np.array([[0, .5, -.5]], np.float32)
    x.flags.writeable = False
    sha = ma_bam_trong_so((a, b))
    q = luong_tu_hoa_uint8(x, .25, 128)
    h = tinh_lop_uint8(q, .25, 128, a, backend=backend)
    np.testing.assert_array_equal(h, [[2.5, -1]])
    np.testing.assert_array_equal(np.maximum(h, 0), [[2.5, 0]])
    qh = luong_tu_hoa_uint8(np.maximum(h, 0), .5, 0)
    np.testing.assert_array_equal(qh, [[5, 0]])
    y = tinh_lop_uint8(qh, .5, 0, b, backend=backend)
    np.testing.assert_array_equal(y, [[-1, 1.75]])
    np.testing.assert_array_equal(luong_tu_hoa_uint8(y, .5, 3), [[1, 7]])
    do = {}
    z = suy_luan_uint8(x, (a, b), mien, backend=backend, so_do=do, logits_fp32=y)
    np.testing.assert_array_equal(z, np.array([[-1, 2]], np.float32), strict=True)
    assert sha == ma_bam_trong_so((a, b))
    assert do["backend"] == backend and do["sai_so"] == .25
    assert do["output_logits_mae_lam_tron"] == .125
    assert do["hidden_relu_mae_lam_tron"] == 0
    assert all(np.isscalar(v) for v in do.values())
    suy_luan_uint8(x * 100, (a, b), mien, so_do=do)
    assert do["input_ty_le_cat_bien"] == 2 / 3
    np.testing.assert_array_equal(suy_luan_uint8(x, (a, b), mien), z)


@pytest.mark.parametrize("z", [0, 128, 255])
def test_tich_luy_so_nguyen_python_va_doi_chung_fp32(z):
    rng = np.random.default_rng(2026)
    w = [rng.standard_normal((64, 7), dtype=np.float32),
         rng.standard_normal((7, 10), dtype=np.float32)]
    b = [rng.random(m.shape[1], dtype=np.float32) for m in w]
    lop = luong_tu_trong_so(w, b, doc_cau_hinh())
    sha = ma_bam_trong_so(lop)
    q = rng.integers(0, 256, (5, 64), dtype=np.uint8)
    for i, l in enumerate(lop):
        q.flags.writeable = False
        dap_so = [[sum((int(v) - z) * int(t) for v, t in zip(row, col))
                   for col in l.ma.T] for row in q]
        np.testing.assert_array_equal(_tich_luy(q, z, l.ma), dap_so)
        s = .03125
        x = ((q.astype(float) - z) * s).astype(np.float32)
        ref = x @ (l.ma.astype(float) * l.scale).astype(np.float32) + b[i]
        y = tinh_lop_uint8(q, s, z, l)
        np.testing.assert_array_equal(tinh_lop_uint8(q, s, z, l, backend="qdq_fp32"), ref)
        # Cận sai số tích vô hướng FP32 theo tổng trị tuyệt đối các tích.
        can = np.abs(x) @ np.abs(l.giai_luong_tu()) + np.abs(b[i])
        assert np.all(abs(y - ref) <= (q.shape[1] + 3) * np.finfo("f").eps * can)
        q = luong_tu_hoa_uint8(np.maximum(y, 0), s, z)
    assert sha == ma_bam_trong_so(lop)


@pytest.mark.parametrize("k, dtype", [(64, np.int32), (70000, np.int64)])
def test_vuot_int16_va_int32(k, dtype):
    q = np.full((1, k), 255, np.uint8)
    w = np.full((k, 1), -127, np.int8)
    a = _tich_luy(q, 0, w)
    assert a.dtype == dtype and a.item() == -k * 255 * 127


def test_lop_khong_va_tran_fp32():
    q = np.full((2, 3), 255, np.uint8)
    lop = LopINT8(np.zeros((3, 1), np.int8), 0, np.array([-2], np.float32))
    np.testing.assert_array_equal(tinh_lop_uint8(q, 1, 0, lop), [[-2], [-2]])
    with pytest.raises(ValueError, match="FP32"):
        tinh_lop_uint8(q, 1e38, 0, _lop_dau())


@pytest.mark.parametrize("loi", ["shape", "dtype", "bias", "ma", "scale", "inf", "backend"])
def test_lop_loi(loi):
    q = np.zeros((1, 3), np.uint8)
    lop = _lop_dau()
    if loi == "shape":
        q = q.T
    if loi == "dtype":
        q = q.astype(np.int8)
    if loi == "bias":
        lop.bias[0] = np.nan
    if loi == "ma":
        lop.ma[0, 0] = -128
    if loi == "scale":
        lop = LopINT8(lop.ma, np.inf, lop.bias)
    with pytest.raises(ValueError):
        tinh_lop_uint8(q, np.inf if loi == "inf" else 1, 0, lop,
                       backend="sai" if loi == "backend" else "integer")
