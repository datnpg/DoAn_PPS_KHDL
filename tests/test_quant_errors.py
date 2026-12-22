"""TD01 – Kiểm chứng bằng đáp số tính tay, chưa chạy thí nghiệm A4."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cau_hinh import doc_cau_hinh
from src.quant_int8 import (
    luong_tu_trong_so, ma_bam_trong_so, luu_trong_so_int8, doc_trong_so_int8,
    giai_luong_tu_int8, hieu_chuan_int8, luong_tu_int8, tach_sai_so,
)


@pytest.fixture(scope="module")
def config():
    return doc_cau_hinh(ROOT / "config.yaml")


def test_tinh_tay(config):
    mien = hieu_chuan_int8([-127, 60], config)
    assert mien.scale == 1
    x = [-130, -1.25, 0, 1.75, 127, 130]
    ma = luong_tu_int8(x, mien)
    assert ma.dtype == np.int8
    np.testing.assert_array_equal(ma, [-127, -1, 0, 2, 127, 127])
    e = tach_sai_so(x, mien)
    np.testing.assert_array_equal(e["cat_bien"], [3, 0, 0, 0, 0, 3])
    np.testing.assert_array_equal(e["lam_tron"], [0, .25, 0, .25, 0, 0])
    np.testing.assert_array_equal(e["tong"], [3, .25, 0, .25, 0, 3])
    assert e["ty_le_vuot_mien"] == pytest.approx(2 / 6)


def test_nua_buoc_chon_chan(config):
    mien = hieu_chuan_int8([0, 254], config)
    assert mien.scale == 2
    ma = luong_tu_int8([-5, -3, -1, 1, 3, 5], mien)
    np.testing.assert_array_equal(ma, [-2, -2, 0, 0, 2, 2])
    np.testing.assert_array_equal(giai_luong_tu_int8(ma, mien), [-4, -4, 0, 0, 4, 4])


def test_mien_toan_khong(config):
    mien = hieu_chuan_int8([0, 0], config)
    assert mien.suy_bien
    with np.errstate(all="raise"):
        e = tach_sai_so([-2, 0, 4], mien)
    np.testing.assert_array_equal(e["cat_bien"], [2, 0, 4])
    np.testing.assert_array_equal(e["lam_tron"], [0, 0, 0])
    assert e["ty_le_vuot_mien"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("gia_tri", [-3, 3])
def test_hang_khac_khong(config, gia_tri):
    mien = hieu_chuan_int8([gia_tri] * 4, config)
    assert not mien.suy_bien
    assert luong_tu_int8([gia_tri], mien)[0] == np.sign(gia_tri) * 127


@pytest.mark.parametrize("bien", [1e-7, 1, 3.14, 1e5])
def test_bat_bien_trong_mien(config, bien):
    mien = hieu_chuan_int8([0, bien], config)
    x = np.linspace(-bien, bien, 4096).reshape(64, 64)
    ma = luong_tu_int8(x, mien)
    assert ma.shape == x.shape
    assert ma.min() == -127 and ma.max() == 127
    khoi_phuc = giai_luong_tu_int8(ma, mien)
    dung_sai = 4 * np.finfo(np.float64).eps * bien
    assert np.max(np.abs(x - khoi_phuc)) <= mien.scale / 2 + dung_sai


@pytest.mark.parametrize("x", [[], [np.nan], [np.inf], [-np.inf], ["1"], [1j]])
def test_du_lieu_loi(config, x):
    with pytest.raises(ValueError):
        hieu_chuan_int8(x, config)
    with pytest.raises(ValueError):
        luong_tu_int8(x, hieu_chuan_int8([1], config))


@pytest.mark.parametrize("ma", [[-128], [128], [1.5]])
def test_ma_loi(config, ma):
    with pytest.raises(ValueError):
        giai_luong_tu_int8(ma, hieu_chuan_int8([1], config))


@pytest.fixture
def mlp():
    w = [np.array([[-127, 1.25], [2.5, 60]], np.float32),
         np.array([[254], [-3]], np.float32)]
    b = [np.array([0.25, -0.5], np.float32), np.array([0.125], np.float32)]
    return w, b


def test_trong_so_tinh_tay(mlp, config):
    w, b = mlp
    a, z = luong_tu_trong_so(w, b, config)
    assert (a.scale, z.scale) == (1, 2)
    np.testing.assert_array_equal(a.ma, [[-127, 1], [2, 60]])
    np.testing.assert_array_equal(z.ma, [[127], [-2]])
    np.testing.assert_array_equal(z.giai_luong_tu(), [[254], [-4]])
    for i, lop in enumerate((a, z)):
        assert lop.ma.dtype == np.int8
        assert lop.giai_luong_tu().dtype == lop.bias.dtype == np.float32
        assert not np.shares_memory(lop.bias, b[i])
        np.testing.assert_array_equal(lop.bias, b[i])
        assert np.max(np.abs(w[i] - lop.giai_luong_tu())) <= lop.scale / 2


def test_mlp_dung_chung(config, tmp_path):
    rng = np.random.default_rng(config["seeds"]["train_seed"])
    hidden, = config["model"]["hidden_layer_sizes"]
    w = [rng.standard_normal(shape, dtype=np.float32)
         for shape in [(64, hidden), (hidden, 10)]]
    b = [rng.random(m.shape[1], dtype=np.float32) for m in w]
    goc = luong_tu_trong_so(w, b, config)
    tep = tmp_path / "models" / "chung.npz"
    sha = luu_trong_so_int8(tep, goc)
    assert sha == ma_bam_trong_so(luong_tu_trong_so(w, b, config))
    int8 = doc_trong_so_int8(tep, sha)
    uint8 = doc_trong_so_int8(tep, sha)
    for bo in (int8, uint8):
        assert len(bo) == 2
        for a, z in zip(goc, bo):
            np.testing.assert_array_equal(a.ma, z.ma)
            np.testing.assert_array_equal(a.bias, z.bias)
            assert a.scale == z.scale
            np.testing.assert_array_equal(a.giai_luong_tu(), z.giai_luong_tu())
    with pytest.raises(ValueError, match="dùng chung"):
        doc_trong_so_int8(tep, "0" * 64)


def test_lop_toan_khong(mlp, config, tmp_path):
    w, b = mlp
    w[0].fill(0)
    tep = tmp_path / "zero.npz"
    luu_trong_so_int8(tep, luong_tu_trong_so(w, b, config))
    a, _ = doc_trong_so_int8(tep)
    assert a.scale == 0
    np.testing.assert_array_equal(a.giai_luong_tu(), w[0])


@pytest.mark.parametrize("key", ["w_0", "s_1", "b_0", "thieu", "ma_cam", "sai_kieu"])
def test_phat_hien_tep_sai(key, mlp, config, tmp_path):
    tep = tmp_path / "loi.npz"
    luu_trong_so_int8(tep, luong_tu_trong_so(*mlp, config))
    with np.load(tep, allow_pickle=False) as f:
        data = dict(f)
    if key == "thieu":
        del data["w_1"]
    elif key == "ma_cam":
        data["w_0"][0, 0] = -128
    elif key == "sai_kieu":
        data["s_0"] = np.float32(1)
    else:
        data[key].flat[-1] += 1
    np.savez(tep, **data)
    with pytest.raises(ValueError):
        doc_trong_so_int8(tep)


@pytest.mark.parametrize("loi", ["rong", "thieu", "dtype", "bias", "nan", "noi_lop"])
def test_mlp_loi(loi, mlp, config):
    w, b = mlp
    if loi == "rong":
        w, b = [], []
    elif loi == "thieu":
        b.pop()
    elif loi == "dtype":
        w[0] = w[0].astype(float)
    elif loi == "bias":
        b[0] = np.zeros(3, np.float32)
    elif loi == "nan":
        b[1][0] = np.nan
    else:
        w[1] = w[1][:1]
    with pytest.raises(ValueError):
        luong_tu_trong_so(w, b, config)
