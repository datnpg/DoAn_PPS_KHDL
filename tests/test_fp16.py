"""Kiểm thử GD04: chuyển FP16, lỗi biểu diễn, checkpoint và thực nghiệm."""

import csv
from copy import deepcopy

import numpy as np
import pytest

from src.cau_hinh import doc_cau_hinh, duong_dan
from src.du_lieu import chuan_bi_du_lieu
from src import mo_hinh as mh
from src.fp_reference import chay_fp16, danh_gia_logits
from src.luong_tu_hoa.fp16 import (
    FP16_MAX, MoHinhFP16, chuyen_mo_hinh_fp16, chuyen_tensor_fp16,
    doc_mo_hinh_fp16, logits_fp16, luu_mo_hinh_fp16, ma_bam_fp16,
    tach_sai_so_fp16,
)
from src.luong_tu_hoa.fp32 import logits_fp32


@pytest.fixture
def model():
    """MLP đơn giản tính tay được, không phải mô hình học từ test."""
    w0 = np.zeros((64, 64), dtype=np.float32)
    w1 = np.zeros((64, 10), dtype=np.float32)
    b0 = np.zeros(64, dtype=np.float32)
    b1 = np.arange(10, dtype=np.float32)
    w0[0, 0], w0[1, 1], w1[0, 0], w1[1, 1] = 2, -3, 4, 5
    return mh.MoHinhFP32((w0, w1), (b0, b1))


@pytest.fixture(scope="module")
def trained():
    cfg = doc_cau_hinh()
    data = chuan_bi_du_lieu(cfg)
    return cfg, data, mh.huan_luyen_fp32(cfg, data)


def test_float16_gia_tri_chinh_xac():
    x = np.array([-2, 0, 0.5, 1, 2, FP16_MAX], dtype=np.float32)
    y = chuyen_tensor_fp16(x)
    assert y.dtype == np.float16
    np.testing.assert_array_equal(x, y)


def test_lam_tron_hoa_chon_chan():
    delta = np.finfo(np.float16).eps
    x = np.array([1 + delta / 2, 1 + 3 * delta / 2], dtype=np.float32)
    np.testing.assert_array_equal(chuyen_tensor_fp16(x), [1, 1 + 2 * delta])


def test_subnormal_va_underflow():
    x = np.array([2**-24, 2**-25, -2**-25], dtype=np.float32)
    y = chuyen_tensor_fp16(x)
    np.testing.assert_array_equal(y, [2**-24, 0, 0])
    assert tach_sai_so_fp16(x)["l2_cat_bien"] == 0
    assert tach_sai_so_fp16(x)["l2_lam_tron"] > 0


def test_tach_sai_so_tinh_tay():
    # ±70000 bị cắt biên; 1 + 2^-11 làm tròn xuống 1.
    x = np.array([-70000, 70000, 1 + 2**-11, 2], dtype=np.float32)
    original = x.copy()
    got = tach_sai_so_fp16(x)
    np.testing.assert_array_equal(chuyen_tensor_fp16(x), [-65504, 65504, 1, 2])
    assert got["so_phan_tu_cat_bien"] == 2
    assert got["ty_le_cat_bien"] == 0.5
    assert got["l2_cat_bien"] == pytest.approx(np.sqrt(2 * 4496**2))
    assert got["l2_lam_tron"] == 2**-11
    np.testing.assert_array_equal(
        got["sai_so_cat_bien"] + got["sai_so_lam_tron"], got["sai_so_tong"])
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("bad", [
    np.array([], dtype=np.float32), np.array([1], dtype=np.float64),
    np.array([1], dtype=np.int32), np.array([np.nan], dtype=np.float32),
    np.array([np.inf], dtype=np.float32), [1.0],
])
def test_tu_choi_tensor_sai(bad):
    with pytest.raises(ValueError):
        chuyen_tensor_fp16(bad)


def test_chuyen_mo_hinh_bao_toan_nguon(model):
    digest = mh.ma_bam_mo_hinh(model)
    dst = chuyen_mo_hinh_fp16(model)
    assert dst.source_model_sha256 == digest
    for src, tar in zip((*model.coefs_, *model.intercepts_),
                        (*dst.coefs_, *dst.intercepts_), strict=True):
        assert tar.dtype == np.float16 and src.shape == tar.shape
        np.testing.assert_array_equal(tar, chuyen_tensor_fp16(src))
        assert not tar.flags.writeable
        assert not np.shares_memory(src, tar)
    assert mh.ma_bam_mo_hinh(model) == digest
    assert ma_bam_fp16(dst) == ma_bam_fp16(chuyen_mo_hinh_fp16(model))


def test_logits_tinh_tay_va_relu(model):
    x = np.ones((1, 64), dtype=np.float32)
    dst = chuyen_mo_hinh_fp16(model)
    values = dst.kich_hoat(x)
    assert set(values) == {"input", "hidden_relu", "output_logits"}
    assert all(a.dtype == np.float16 for a in values.values())
    assert values["hidden_relu"][0, 0] == 2
    assert values["hidden_relu"][0, 1] == 0
    expected = np.arange(10, dtype=np.float16)
    expected[0] = 8
    np.testing.assert_array_equal(logits_fp16(dst, x)[0], expected)
    np.testing.assert_array_equal(logits_fp32(model, x)[0], expected)
    assert dst.predict(x)[0] == 9


@pytest.mark.parametrize("bad", [
    np.zeros((0, 64), dtype=np.float32), np.zeros((1, 63), dtype=np.float32),
    np.zeros((64,), dtype=np.float32), np.zeros((2, 64), dtype=np.float64),
    np.full((1, 64), np.nan, dtype=np.float32),
])
def test_suy_luan_tu_choi_dau_vao_sai(model, bad):
    with pytest.raises(ValueError):
        logits_fp16(chuyen_mo_hinh_fp16(model), bad)


def test_suy_luan_tran_bao_loi():
    w0 = np.full((64, 64), FP16_MAX, dtype=np.float16)
    w1 = np.ones((64, 10), dtype=np.float16)
    b0 = np.zeros(64, dtype=np.float16)
    b1 = np.zeros(10, dtype=np.float16)
    dst = MoHinhFP16((w0, w1), (b0, b1), "0" * 64)
    with pytest.raises(FloatingPointError):
        dst.logits(np.ones((1, 64), dtype=np.float32))


def test_luu_doc_fp16_va_dung_luong(model, tmp_path):
    p32, p16 = tmp_path / "32.npz", tmp_path / "16.npz"
    mh.luu_mo_hinh_fp32(p32, model, "0" * 64)
    dst = chuyen_mo_hinh_fp16(model)
    luu_mo_hinh_fp16(p16, dst)
    read = doc_mo_hinh_fp16(p16, model_fp32=model)
    assert ma_bam_fp16(read) == ma_bam_fp16(dst)
    assert p16.stat().st_size < p32.stat().st_size
    with np.load(p16, allow_pickle=False) as z:
        assert set(z.files) == {"w_0", "b_0", "w_1", "b_1",
                                "source_model_sha256", "model_sha256"}
        assert all(z[k].dtype == np.float16 for k in ("w_0", "b_0", "w_1", "b_1"))


@pytest.mark.parametrize("bad", ["dtype", "shape", "nan", "tamper", "missing", "source"])
def test_checkpoint_hong(model, tmp_path, bad):
    p = tmp_path / "16.npz"
    luu_mo_hinh_fp16(p, chuyen_mo_hinh_fp16(model))
    with np.load(p, allow_pickle=False) as z:
        arrays = dict(z)
    if bad == "dtype":
        arrays["w_0"] = arrays["w_0"].astype(np.float32)
    elif bad == "shape":
        arrays["w_0"] = arrays["w_0"][:1]
    elif bad == "nan":
        arrays["w_0"][0, 0] = np.nan
    elif bad == "tamper":
        arrays["w_0"][0, 0] += np.float16(1)
    elif bad == "source":
        arrays["source_model_sha256"] = np.array("f" * 64)
    else:
        del arrays["b_1"]
    np.savez(p, **arrays)
    with pytest.raises(ValueError):
        doc_mo_hinh_fp16(p)


def test_checkpoint_fp16_khong_dung_nguon(model, tmp_path):
    p = tmp_path / "16.npz"
    luu_mo_hinh_fp16(p, chuyen_mo_hinh_fp16(model))
    other = mh.MoHinhFP32(tuple(w + np.float32(1) for w in model.coefs_),
                         model.intercepts_)
    with pytest.raises(ValueError, match="không khớp"):
        doc_mo_hinh_fp16(p, model_fp32=other)


def test_danh_gia_logits_tinh_tay():
    ref = np.zeros((2, 10), dtype=np.float32)
    ref[0, 0] = ref[1, 1] = 1
    estimate = ref.astype(np.float16)
    estimate[1, 0] = 2
    m = danh_gia_logits(estimate, ref, np.array([0, 1], dtype=np.int64))
    assert m["accuracy"] == 0.5
    assert m["acc_drop_pp"] == 50.0
    assert m["sai_so"] == 2
    assert m["relative_l2"] == pytest.approx(np.sqrt(2))
    assert m["mae"] == pytest.approx(0.1)
    assert m["agreement"] == 0.5


def test_danh_gia_mau_so_bang_khong():
    ref = np.zeros((1, 10), dtype=np.float32)
    y = np.array([0])
    assert danh_gia_logits(ref, ref, y)["relative_l2"] == 0
    assert danh_gia_logits(np.ones_like(ref), ref, y)["relative_l2"] is None


def test_danh_gia_tu_choi_khac_shape():
    with pytest.raises(ValueError):
        danh_gia_logits(np.zeros((1, 10), dtype=np.float16),
                        np.zeros((2, 10), dtype=np.float32), np.array([0]))


def test_danh_gia_tu_choi_nhan_sai():
    ref = np.zeros((1, 10), dtype=np.float32)
    with pytest.raises(ValueError):
        danh_gia_logits(ref, ref, np.array([10]))


def _checkpoint(trained, root):
    cfg, data, model = trained
    path = duong_dan(cfg, "checkpoint_fp32", root=root)
    mh.luu_mo_hinh_fp32(path, model, mh.chu_ky_huan_luyen(cfg, data))
    return path


def test_chay_fp16_thieu_checkpoint(trained, tmp_path):
    cfg, _, _ = trained
    with pytest.raises(FileNotFoundError, match="GD03"):
        chay_fp16(cfg, root=tmp_path)


def test_chay_fp16_sai_seed(trained, tmp_path):
    cfg, _, _ = trained
    _checkpoint(trained, tmp_path)
    other = deepcopy(cfg)
    other["seeds"]["train_seed"] += 1
    with pytest.raises(ValueError, match="không khớp"):
        chay_fp16(other, root=tmp_path)


def test_chay_fp16_khong_huan_luyen_va_giu_checkpoint(trained, tmp_path, monkeypatch):
    cfg, data, model = trained
    p32 = _checkpoint(trained, tmp_path)
    original_bytes = p32.read_bytes()

    def cam_fit(*args, **kwargs):
        pytest.fail("GD04 không được huấn luyện lại mô hình.")

    monkeypatch.setattr(mh, "huan_luyen_fp32", cam_fit)
    monkeypatch.setattr(mh.MLPClassifier, "fit", cam_fit)
    first = chay_fp16(cfg, root=tmp_path)
    p16 = duong_dan(cfg, "checkpoint_fp16", root=tmp_path)
    tables = duong_dan(cfg, "tables_dir", root=tmp_path)
    assert p32.read_bytes() == original_bytes
    assert first[0]["bo_nho_byte"] == p32.stat().st_size
    assert first[1]["bo_nho_byte"] == p16.stat().st_size
    assert first[0]["source_model_sha256"] == first[1]["source_model_sha256"] == mh.ma_bam_mo_hinh(model)
    assert first[0]["sai_so"] == 0
    assert first[1]["sai_so"] >= 0
    assert 0 <= first[1]["accuracy"] <= 1
    with np.load(duong_dan(cfg, "reference_logits", root=tmp_path), allow_pickle=False) as ref:
        with np.load(tables / "fp16_logits.npz", allow_pickle=False) as out:
            assert ref["logits"].dtype == np.float32
            assert out["logits"].dtype == np.float16
            assert ref["logits"].shape == out["logits"].shape == (len(data["y_test"]), 10)
            for key in ("y_test", "idx_test"):
                np.testing.assert_array_equal(out[key], data[key])
                np.testing.assert_array_equal(ref[key], data[key])
            assert out["source_model_sha256"].item() == ref["model_sha256"].item()
            assert first[1]["sai_so"] == pytest.approx(
                np.linalg.norm(out["logits"].astype(np.float64)
                               - ref["logits"].astype(np.float64)))
    with (tables / "fp16_summary.csv").open(encoding="utf-8", newline="") as f:
        summary = list(csv.DictReader(f))
    assert [row["phuong_an"] for row in summary] == ["FP32", "FP16"]
    assert all(row["thoi_gian_s"] == "" for row in summary)
    with (tables / "fp16_conversion.csv").open(encoding="utf-8", newline="") as f:
        conversion = list(csv.DictReader(f))
    assert {r["tensor"] for r in conversion} == {
        "w_0", "b_0", "w_1", "b_1", "input", "hidden_relu", "output_logits"}
    # Khẳng định sai số cắt biên bằng 0 trên dữ liệu đã đăng ký.
    assert all(float(row["l2_cat_bien"]) == 0 for row in conversion)
    output_bytes = (tables / "fp16_logits.npz").read_bytes()
    second = chay_fp16(cfg, root=tmp_path)
    assert first == second
    assert p32.read_bytes() == original_bytes
    assert (tables / "fp16_logits.npz").read_bytes() == output_bytes
