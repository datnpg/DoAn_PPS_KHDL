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
