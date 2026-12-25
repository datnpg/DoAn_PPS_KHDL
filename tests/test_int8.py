"""Kiểm thử lượng tử hóa đối xứng bằng số nguyên 8 bit có dấu."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cau_hinh import doc_cau_hinh, duong_dan
from src.du_lieu import chuan_bi_du_lieu
from src.hieu_chuan import hieu_chuan_theo_lop
from src.luong_tu_hoa.int8_doi_xung import suy_luan_int8
from src.mo_hinh import chu_ky_huan_luyen, doc_mo_hinh_fp32
from src.quant_int8 import MienINT8, luong_tu_trong_so, ma_bam_trong_so


@pytest.fixture(scope="module")
def bo():
    """Doc checkpoint mot lan. Chi dung anh cal de tinh ba mien."""
    cfg = doc_cau_hinh()
    data = chuan_bi_du_lieu(cfg)
    model = doc_mo_hinh_fp32(
        duong_dan(cfg, "checkpoint_fp32"), chu_ky=chu_ky_huan_luyen(cfg, data)
    )
    cac_lop = luong_tu_trong_so(model.coefs_, model.intercepts_, cfg)
    n = cfg["experiment"]["calibration_sizes"][0]
    mien = hieu_chuan_theo_lop(model, data, data["idx_cal"][:n], cfg)
    return data["X_test"], cac_lop, mien


def test_tinh_tay():
    """Ba scale khac nhau giup phat hien dung nham mien."""
    w1 = np.array([[1, 0], [0, -1]], dtype=np.float32)
    w2 = np.array([[1, -1], [1, 1]], dtype=np.float32)
    b1 = np.array([0.9, 0], dtype=np.float32)
    b2 = np.array([0.6, -0.6], dtype=np.float32)
    cac_lop = luong_tu_trong_so([w1, w2], [b1, b2], doc_cau_hinh())
    mien = {
        "input": MienINT8(0, 127, -127, 127),
        "hidden_relu": MienINT8(0, 254, -127, 127),
        "output_logits": MienINT8(-190.5, 190.5, -127, 127),
    }
    x = np.array([[2.49, 4]], dtype=np.float32)
    # Input [2, 4]. ReLU [2.9, 0] lam tron theo buoc 2 thanh [2, 0].
    # Logits [2.6, -2.6] lam tron theo buoc 1.5 thanh [3, -3].
    np.testing.assert_array_equal(suy_luan_int8(x, cac_lop, mien), [[3, -3]])


def test_checkpoint_that(bo):
    """Moi anh phai co 10 diem huu han o dang FP32."""
    x, cac_lop, mien = bo
    logits = suy_luan_int8(x, cac_lop, mien)
    assert logits.shape == (len(x), 10)
    assert logits.dtype == np.float32
    assert np.isfinite(logits).all()
    assert np.any(logits < 0)
    assert np.unique(logits.argmax(axis=1)).size > 1


def test_lap_lai_khong_sua_du_lieu(bo):
    x, cac_lop, mien = bo
    ban_sao = x.copy()
    sha = ma_bam_trong_so(cac_lop)
    lan1 = suy_luan_int8(x, cac_lop, mien)
    lan2 = suy_luan_int8(x, cac_lop, mien)
    np.testing.assert_array_equal(lan1, lan2)
    np.testing.assert_array_equal(x, ban_sao)
    assert ma_bam_trong_so(cac_lop) == sha


def test_mot_anh_va_cat_bien(bo):
    """Gia tri vuot bien phai cho cung ket qua voi gia tri tai bien."""
    x, cac_lop, mien = bo
    anh = x[:1].copy()
    anh[0, 0] = mien["input"].bien
    tai_bien = suy_luan_int8(anh, cac_lop, mien)
    assert tai_bien.shape == (1, 10)
    anh[0, 0] *= 2
    np.testing.assert_array_equal(suy_luan_int8(anh, cac_lop, mien), tai_bien)


def test_mien_hidden_toan_khong(bo):
    x, cac_lop, mien = bo
    mien_moi = dict(mien, hidden_relu=MienINT8(0, 0, -127, 127))
    # Neu hidden duoc khoi phuc thanh 0, logits chi con phu thuoc bias lop 2.
    y = suy_luan_int8(x[:8], cac_lop, mien_moi)
    assert np.isfinite(y).all()
    np.testing.assert_array_equal(y, np.broadcast_to(y[0], (8, 10)))


@pytest.mark.parametrize("loi", [np.nan, np.inf, -np.inf])
def test_anh_khong_huu_han(bo, loi):
    x, cac_lop, mien = bo
    anh = x[:1].copy()
    anh[0, 0] = loi
    with pytest.raises(ValueError):
        suy_luan_int8(anh, cac_lop, mien)


def test_tap_rong(bo):
    x, cac_lop, mien = bo
    with pytest.raises(ValueError):
        suy_luan_int8(x[:0], cac_lop, mien)
