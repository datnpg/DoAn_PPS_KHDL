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
from src.thuc_nghiem import danh_gia_int8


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


@pytest.fixture(scope="module")
def td05(bo):
    """Dung lai trong so va mien TD04, doc dung checkpoint FP32 cua nhom."""
    x, cac_lop, mien = bo
    cfg = doc_cau_hinh()
    data = chuan_bi_du_lieu(cfg)
    model = doc_mo_hinh_fp32(
        duong_dan(cfg, "checkpoint_fp32"), chu_ky=chu_ky_huan_luyen(cfg, data)
    )
    np.testing.assert_array_equal(x, data["X_test"])
    y = data["y_test"]
    trung_gian = {}
    du_doan = suy_luan_int8(x, cac_lop, mien, trung_gian)
    ket_qua = danh_gia_int8(model, x, y, cac_lop, mien)
    return model.logits(x), du_doan, y, trung_gian, ket_qua


def test_td05_accuracy_va_do_giam(td05):
    fp32, int8, y, _, kq = td05
    dung_fp32 = np.count_nonzero(fp32.argmax(axis=1) == y)
    dung_int8 = np.count_nonzero(int8.argmax(axis=1) == y)
    assert kq["accuracy"] == pytest.approx(dung_int8 / len(y))
    assert kq["acc_drop_pp"] == pytest.approx(100 * (dung_fp32 - dung_int8) / len(y))


def test_td05_l2_toan_bo_logits(td05):
    fp32, int8, _, _, kq = td05
    chenh = fp32.astype(np.float64) - int8.astype(np.float64)
    assert kq["sai_so"] == pytest.approx(np.linalg.norm(chenh))


def test_td05_trung_gian(bo, td05):
    x, cac_lop, _ = bo
    _, int8, _, tg, kq = td05
    assert set(tg) == set(kq["sai_so_tung_lop"]) == {
        "input", "hidden_relu", "output_logits"
    }
    lop1, lop2 = cac_lop
    np.testing.assert_array_equal(tg["input"][0], x)
    h = np.maximum(tg["input"][1] @ lop1.giai_luong_tu() + lop1.bias, 0)
    z = tg["hidden_relu"][1] @ lop2.giai_luong_tu() + lop2.bias
    np.testing.assert_allclose(tg["hidden_relu"][0], h, atol=1e-6)
    np.testing.assert_allclose(tg["output_logits"][0], z, atol=1e-6)
    np.testing.assert_array_equal(tg["output_logits"][1], int8)


@pytest.mark.parametrize("ten", ["input", "hidden_relu", "output_logits"])
def test_td05_tach_sai_so(bo, td05, ten):
    _, _, mien = bo
    _, _, _, tg, kq = td05
    truoc, sau = tg[ten]
    a = truoc.astype(np.float64)
    bien = mien[ten].bien
    cat = np.clip(a, -bien, bien)
    e = kq["sai_so_tung_lop"][ten]
    assert e["mae_cat_bien"] == pytest.approx(np.mean(np.abs(a - cat)))
    assert e["mae_lam_tron"] == pytest.approx(np.mean(np.abs(cat - sau)))
    assert e["ty_le_cat_bien"] == pytest.approx(np.mean(np.abs(a) > bien))
    np.testing.assert_allclose(e["sai_so_cat_bien"] + e["sai_so_lam_tron"],
                               sau - a, atol=1e-12)


def test_td05_dap_so_tinh_tay(bo):
    """Hai gia tri 130 va 1.25 voi scale 1 cho loi cat 3 va loi lam tron 0.25."""
    _, cac_lop, mien = bo
    cfg = doc_cau_hinh()
    model = doc_mo_hinh_fp32(duong_dan(cfg, "checkpoint_fp32"))
    x = np.zeros((1, 64), dtype=np.float32)
    x[0, :2] = [130, 1.25]
    mien_thu = dict(mien, input=MienINT8(-127, 127, -127, 127))
    kq = danh_gia_int8(model, x, np.array([0]), cac_lop, mien_thu)
    e = kq["sai_so_tung_lop"]["input"]
    assert e["mae_cat_bien"] == pytest.approx(3 / 64)
    assert e["mae_lam_tron"] == pytest.approx(0.25 / 64)
    assert e["ty_le_cat_bien"] == pytest.approx(1 / 64)
