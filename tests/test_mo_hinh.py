"""Nghiệm thu GD03: mô hình FP32 cố định, logits chuẩn và kiểm tra lỗi."""

from copy import deepcopy

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from src.cau_hinh import doc_cau_hinh, duong_dan
from src.du_lieu import chuan_bi_du_lieu
from src import mo_hinh as mh
from src.quant_int8 import luong_tu_trong_so


@pytest.fixture(scope="module")
def cfg():
    return doc_cau_hinh()


@pytest.fixture(scope="module")
def data(cfg):
    return chuan_bi_du_lieu(cfg)


@pytest.fixture(scope="module")
def model(cfg, data):
    return mh.huan_luyen_fp32(cfg, data)


def test_kien_truc_fp32(model):
    assert [w.shape for w in model.coefs_] == [(64, 64), (64, 10)]
    assert [b.shape for b in model.intercepts_] == [(64,), (10,)]
    for a in (*model.coefs_, *model.intercepts_):
        assert a.dtype == np.float32
        assert np.isfinite(a).all()
        assert not a.flags.writeable


def test_logits_tinh_tay():
    w0 = np.zeros((64, 64), dtype=np.float32)
    w1 = np.zeros((64, 10), dtype=np.float32)
    b0 = np.zeros(64, dtype=np.float32)
    b1 = np.arange(10, dtype=np.float32)
    w0[0, 0], w0[1, 1], w1[0, 0], w1[1, 1] = 2, -3, 4, 5
    x = np.ones((1, 64), dtype=np.float32)
    m = mh.MoHinhFP32((w0, w1), (b0, b1))
    values = m.kich_hoat(x)
    assert set(values) == {"input", "hidden_relu", "output_logits"}
    assert values["hidden_relu"][0, 0] == 2
    assert values["hidden_relu"][0, 1] == 0  # ReLU cắt giá trị âm
    expected = np.arange(10, dtype=np.float32)
    expected[0] = 8
    np.testing.assert_array_equal(m.logits(x)[0], expected)
    assert m.predict(x)[0] == 9


def test_chi_huan_luyen_tap_train(cfg, data, monkeypatch):
    seen = {}
    orig = MLPClassifier.fit

    def fit(self, X, y):
        seen["X"], seen["y"] = X, y
        seen["seed"], seen["max_iter"] = self.random_state, self.max_iter
        return orig(self, X, y)

    monkeypatch.setattr(MLPClassifier, "fit", fit)
    # Không truyền tập cal hoặc test cho hàm huấn luyện.
    mh.huan_luyen_fp32(cfg, {k: data[k] for k in ("X_train", "y_train")})
    assert seen["X"] is data["X_train"] and seen["y"] is data["y_train"]
    assert seen["seed"] == cfg["seeds"]["train_seed"]
    assert seen["max_iter"] == cfg["model"]["max_iter"]


def test_tai_lap_hai_lan(cfg, data, model):
    other = mh.huan_luyen_fp32(cfg, data)
    assert mh.ma_bam_mo_hinh(model) == mh.ma_bam_mo_hinh(other)
    with threadpool_limits(limits=cfg["benchmark_t4"]["blas_threads"]):
        np.testing.assert_array_equal(model.logits(data["X_test"]),
                                      other.logits(data["X_test"]))


def test_doi_chieu_sklearn(cfg, data, model):
    m = cfg["model"]
    clf = MLPClassifier(hidden_layer_sizes=tuple(m["hidden_layer_sizes"]),
                        activation=m["activation"], solver=m["solver"],
                        max_iter=m["max_iter"], random_state=cfg["seeds"]["train_seed"])
    X = data["X_test"]
    with threadpool_limits(limits=cfg["benchmark_t4"]["blas_threads"]):
        clf.fit(data["X_train"], data["y_train"])
        logits = model.logits(X)
        np.testing.assert_array_equal(model.predict(X), clf.predict(X))
        # Softmax(logits FP32) phải cho cùng phân phối với sklearn.
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        np.testing.assert_allclose(exp / exp.sum(axis=1, keepdims=True),
                                   clf.predict_proba(X), rtol=1e-5, atol=1e-7)
    assert logits.shape == (cfg["data"]["test_size"], 10)
    assert logits.dtype == np.float32
    assert np.isfinite(logits).all()


def test_checkpoint_doc_lai_khong_fit(cfg, data, model, tmp_path, monkeypatch):
    tep = duong_dan(cfg, "checkpoint_fp32", root=tmp_path)
    monkeypatch.setattr(mh, "huan_luyen_fp32", lambda *_: model)
    first = mh.lay_mo_hinh_co_dinh(cfg, data, root=tmp_path)
    bytes_before = tep.read_bytes()

    def cam_fit(*args):
        pytest.fail("Đã có checkpoint nhưng lại huấn luyện")

    monkeypatch.setattr(mh, "huan_luyen_fp32", cam_fit)
    second = mh.lay_mo_hinh_co_dinh(cfg, data, root=tmp_path)
    assert tep.read_bytes() == bytes_before
    assert mh.ma_bam_mo_hinh(first) == mh.ma_bam_mo_hinh(second)


def test_checkpoint_tu_choi_doi_seed(cfg, data, model, tmp_path):
    tep = duong_dan(cfg, "checkpoint_fp32", root=tmp_path)
    mh.luu_mo_hinh_fp32(tep, model, mh.chu_ky_huan_luyen(cfg, data))
    different = deepcopy(cfg)
    different["seeds"]["train_seed"] += 1
    with pytest.raises(ValueError, match="không khớp"):
        mh.lay_mo_hinh_co_dinh(different, data, root=tmp_path)


def test_chu_ky_phu_thuoc_train_khong_phu_thuoc_test(cfg, data):
    sig = mh.chu_ky_huan_luyen(cfg, data)
    changed = dict(data)
    changed["X_test"] = np.zeros_like(data["X_test"])
    changed["X_cal"] = np.zeros_like(data["X_cal"])
    assert mh.chu_ky_huan_luyen(cfg, changed) == sig
    changed["X_train"] = data["X_train"].copy()
    changed["X_train"][0, 0] += np.float32(0.125)
    assert mh.chu_ky_huan_luyen(cfg, changed) != sig


@pytest.mark.parametrize("bad", ["dtype", "shape", "nan", "tamper", "missing"])
def test_checkpoint_tu_choi_tep_hong(cfg, data, model, tmp_path, bad):
    tep = tmp_path / "model.npz"
    mh.luu_mo_hinh_fp32(tep, model, mh.chu_ky_huan_luyen(cfg, data))
    with np.load(tep, allow_pickle=False) as z:
        arrays = dict(z)
    if bad == "dtype":
        arrays["w_0"] = arrays["w_0"].astype(np.float64)
    elif bad == "shape":
        arrays["w_0"] = arrays["w_0"][:1]
    elif bad == "nan":
        arrays["w_0"][0, 0] = np.nan
    elif bad == "tamper":
        arrays["w_0"][0, 0] += np.float32(1)
    else:
        del arrays["b_0"]
    np.savez(tep, **arrays)
    with pytest.raises(ValueError):
        mh.doc_mo_hinh_fp32(tep)


@pytest.mark.parametrize("bad", [np.zeros((1, 63), dtype=np.float32),
                                np.zeros((1, 64), dtype=np.float64),
                                np.full((1, 64), np.nan, dtype=np.float32),
                                np.zeros((0, 64), dtype=np.float32)])
def test_tu_choi_dau_vao_loi(model, bad):
    with pytest.raises(ValueError):
        model.logits(bad)


def test_logits_chuan_va_accuracy(cfg, data, model, tmp_path):
    tep = mh.luu_logits_chuan(cfg, model, data, root=tmp_path)
    assert tep == duong_dan(cfg, "reference_logits", root=tmp_path)
    with np.load(tep, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["idx_test"], data["idx_test"])
        np.testing.assert_array_equal(z["y_test"], data["y_test"])
        with threadpool_limits(limits=cfg["benchmark_t4"]["blas_threads"]):
            np.testing.assert_array_equal(z["logits"], model.logits(data["X_test"]))
        assert z["model_sha256"].item() == mh.ma_bam_mo_hinh(model)
        assert z["accuracy"].item() == np.mean(
            np.argmax(z["logits"], axis=1) == data["y_test"])
        # Mốc kiểm tra thô để bắt lỗi chọn nhãn/huấn luyện; không tối ưu theo test.
        assert 0.8 < z["accuracy"].item() <= 1


def test_trong_so_tuong_thich_int8(cfg, model):
    int8 = luong_tu_trong_so(model.coefs_, model.intercepts_, cfg)
    assert len(int8) == 2
    for lop, w, b in zip(int8, model.coefs_, model.intercepts_, strict=True):
        assert lop.ma.shape == w.shape
        assert lop.ma.dtype == np.int8
        np.testing.assert_array_equal(lop.bias, b)
