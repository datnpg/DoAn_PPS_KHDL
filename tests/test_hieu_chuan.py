"""Kiểm thử lấy mẫu hiệu chuẩn và xác định tham số hiệu chuẩn."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cau_hinh import doc_cau_hinh, duong_dan
from src.du_lieu import chuan_bi_du_lieu
from src.hieu_chuan import hieu_chuan_theo_lop, luu_lan_hieu_chuan
from src.mo_hinh import doc_mo_hinh_fp32, chu_ky_huan_luyen, MoHinhFP32


@pytest.fixture(scope="module")
def bo():
    cfg = doc_cau_hinh()
    data = chuan_bi_du_lieu(cfg)
    model = doc_mo_hinh_fp32(duong_dan(cfg, "checkpoint_fp32"),
                             chu_ky=chu_ky_huan_luyen(cfg, data))
    return model, data, cfg


def test_checkpoint_that(bo, tmp_path):
    model, data, cfg = bo
    for n in cfg["experiment"]["calibration_sizes"]:
        ids = data["idx_cal"][:n]
        mien = hieu_chuan_theo_lop(model, data, ids, cfg)
        x = data["X_cal"][:n]
        w1, w2 = model.coefs_
        b1, b2 = model.intercepts_
        h = np.maximum(x @ w1 + b1, np.float32(0))
        doi_chieu = {"input": x, "hidden_relu": h, "output_logits": h @ w2 + b2}
        assert mien.keys() == doi_chieu.keys()
        for ten, a in doi_chieu.items():
            m = mien[ten]
            assert m.nho_nhat == float(a.min())
            assert m.lon_nhat == float(a.max())
            assert m.scale == pytest.approx(float(np.abs(a).max()) / 127)
            print(n, ten, "min", m.nho_nhat, "max", m.lon_nhat, "scale", m.scale)
        tep = luu_lan_hieu_chuan(tmp_path / f"{n}.json", mien, ids, 1, "kiem_thu")
        obj = json.loads(tep.read_text(encoding="utf-8"))
        assert obj["id_anh"] == ids.tolist()
        assert obj["cac_lop"]["hidden_relu"]["scale"] == mien["hidden_relu"].scale


@pytest.mark.parametrize("tap", ["train", "test"])
def test_chan_anh_ngoai_kho(bo, tap):
    model, data, cfg = bo
    with pytest.raises(ValueError, match="ngoai"):
        hieu_chuan_theo_lop(model, data, [data["idx_" + tap][0]], cfg)


@pytest.mark.parametrize("ids", [[], [2, 2], [1.5], [[0]], [-1]])
def test_id_loi(bo, ids):
    model, data, cfg = bo
    with pytest.raises(ValueError):
        hieu_chuan_theo_lop(model, data, ids, cfg)


@pytest.mark.parametrize("loi", [np.nan, np.inf, -np.inf])
def test_anh_loi(bo, loi):
    model, data, cfg = bo
    x = data["X_cal"].copy()
    x[0, 0] = loi
    with pytest.raises(ValueError):
        hieu_chuan_theo_lop(model, dict(data, X_cal=x), data["idx_cal"][:4], cfg)


def test_mien_khong_va_chi_lay_anh_duoc_chon(bo):
    model, data, cfg = bo
    zero = MoHinhFP32(tuple(np.zeros_like(w) for w in model.coefs_),
                      tuple(np.zeros_like(b) for b in model.intercepts_))
    x = data["X_cal"].copy()
    x[3] = 0
    mien = hieu_chuan_theo_lop(zero, dict(data, X_cal=x), data["idx_cal"][3:4], cfg)
    assert all(m.suy_bien and m.scale == 0 for m in mien.values())
