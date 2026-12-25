"""Nghiệm thu A4 trên dữ liệu giả lập, không huấn luyện hay đọc checkpoint."""

import numpy as np
import pytest

from src.cau_hinh import doc_cau_hinh
from src.quant_int8 import luong_tu_trong_so, ma_bam_trong_so
from src.thi_nghiem_nghich import (
    chay_thi_nghiem_nghich, so_sanh_nghich, tim_n_toi_thieu,
)
from src.thong_ke import PHUONG_AN_8_BIT, tong_hop_theo_n


@pytest.fixture
def cfg():
    config = doc_cau_hinh()
    config["experiment"].update(calibration_sizes=[4, 8, 16], n_repeats=4,
                                target_pass_rate=.5)
    config["counter_experiment"].update(calibration_sizes=[2, 4], n_repeats=3,
                                        outlier_count=2)
    return config


def _chinh(n, k, so_lan=4, **them):
    return [dict({"phuong_an": "UINT8_asym", "sampling_strategy": "random",
                  "calibration_size": n, "repeat_id": i, "backend": "qdq_fp32",
                  "acc_drop_pp": 0 if i < k else 1, "sai_so": i + 1}, **them)
            for i in range(so_lan)]


@pytest.mark.parametrize("ds, trang_thai, n, ung_vien, thieu", [
    (_chinh(16, 3) + _chinh(8, 4) + _chinh(4, 2), "dat", 8, 8, ""),
    (_chinh(16, 2) + _chinh(4, 1) + _chinh(8, 0), "khong_dat", None, None, ""),
    (_chinh(8, 4) + _chinh(16, 4), "thieu_du_lieu", None, 8, "4"),
    (_chinh(4, 3, 3) + _chinh(8, 4), "thieu_du_lieu", None, 8, "4,16"),
    (_chinh(4, 0), "thieu_du_lieu", None, None, "8,16"),
    (_chinh(4, 4), "dat", 4, 4, "8,16"),
])
def test_n_toi_thieu_khong_gia_dinh_don_dieu(cfg, ds, trang_thai, n, ung_vien, thieu):
    ds += _chinh(4, 3, 3, experiment_type="counter")
    bang = tim_n_toi_thieu(cfg, ds)
    assert bang == tim_n_toi_thieu(cfg, tong_hop_theo_n(reversed(ds), cfg))
    assert len(bang) == 4
    d, = [d for d in bang if d["backend"] == "qdq_fp32"]
    assert (d["trang_thai"], d["n_toi_thieu"], d["ung_vien"]) == (trang_thai, n, ung_vien)
    assert d["n_thieu"] == thieu
    if n:
        assert d["so_lan_dat"] == 4 and d["ci_lower"] >= .5


def test_khong_co_luot_va_bang_cu(cfg):
    assert all(d["trang_thai"] == "thieu_du_lieu" for d in tim_n_toi_thieu(cfg, []))
    bang = tong_hop_theo_n(_chinh(4, 4), cfg)
    with pytest.raises(ValueError, match="trùng"):
        tim_n_toi_thieu(cfg, bang + bang)
    cfg["uncertainty"]["confidence_level"] = .9
    with pytest.raises(ValueError, match="khớp"):
        tim_n_toi_thieu(cfg, bang)


@pytest.fixture
def du_lieu(cfg):
    # Các hàng có cùng độ sáng, nhờ vậy kiểm tra được cả quy tắc hòa.
    x = np.arange(1, 17, dtype=np.float32)
    cal = np.column_stack((x, 17 - x))
    test = np.array([[1, 2], [3, 4]], np.float32)
    lop = luong_tu_trong_so([np.eye(2, dtype=np.float32)],
                            [np.zeros(2, np.float32)], cfg)
    return cal, test, lop


def test_nghich_ghep_cap_ngoai_lai_va_seed(cfg, du_lieu):
    cal, test, lop = du_lieu
    goc, tham_chieu, bam = cal.copy(), test.copy(), ma_bam_trong_so(lop)
    nhan = []

    def lay_mau(rng, tap, n):
        return rng.permutation(tap)[:n]

    def danh_gia(pa, mau, w, t):
        assert not mau.flags.writeable and not t.flags.writeable
        assert not w[0].ma.flags.writeable and ma_bam_trong_so(w) == bam
        np.testing.assert_array_equal(t, tham_chieu)
        nhan.append((pa, mau.copy()))
        return {"acc_drop_pp": float(mau.max()), "sai_so": float(mau.mean()),
                "backend": "qdq_fp32", "input_scale": float(mau.max()) / 255,
                "input_ty_le_cat_bien": 0., "input_mae_lam_tron": .1}

    def chay(pa):
        return chay_thi_nghiem_nghich(cfg, cal, danh_gia, trong_so=lop,
                                      x_test=test, lay_mau=lay_mau, phuong_an=pa)

    ds = chay(PHUONG_AN_8_BIT)
    assert len(ds) == 2 * 3 * 3 * 2
    for i in range(0, len(nhan), 6):
        for j in (i, i + 2, i + 4):
            assert nhan[j][0] != nhan[j + 1][0]
            np.testing.assert_array_equal(nhan[j][1], nhan[j + 1][1])
        normal, dark, out = [nhan[j][1] for j in (i, i + 2, i + 4)]
        assert set(dark[:, 0]) <= {1, 2, 3, 4} and len(np.unique(dark[:, 0])) == len(dark)
        thay_doi = np.any(out != normal, axis=1)
        assert thay_doi.sum() == 2 and out.shape == normal.shape
        np.testing.assert_array_equal(out[thay_doi], 5 * normal[thay_doi])
        assert out.max() > 1
    assert ds == chay(PHUONG_AN_8_BIT) == chay(PHUONG_AN_8_BIT[::-1])
    cfg["seeds"]["counter_exp_seed"] += 1
    khac = chay(PHUONG_AN_8_BIT)
    assert any(a["calibration_indices"] != b["calibration_indices"]
               for a, b in zip(ds, khac))
    np.testing.assert_array_equal(cal, goc)
    np.testing.assert_array_equal(test, tham_chieu)
    assert ma_bam_trong_so(lop) == bam
    bang = so_sanh_nghich(cfg, ds)
    assert len(bang) == 12 and all(d["tong_so_lan"] == 3 for d in bang)
    assert all(d["input_scale"] > 0 and d["input_mae_lam_tron"] == pytest.approx(.1)
               for d in bang)


def test_nghich_dung_q1_va_suc_chua(cfg, du_lieu):
    cal, test, lop = du_lieu
    cal[:, 1] = 0
    cal = cal[::-1]

    def chay(lay_mau=None):
        return chay_thi_nghiem_nghich(cfg, cal, lambda *_: {"acc_drop_pp": 0},
                                      trong_so=lop, x_test=test, lay_mau=lay_mau)

    for d in chay():
        if d["scenario"] == "dark_only":
            assert set(map(int, d["calibration_indices"].split(","))) <= set(range(12, 16))
    with pytest.raises(ValueError, match="chỉ số"):
        chay(lambda rng, tap, n: np.zeros(n, dtype=int))
    cfg["counter_experiment"]["calibration_sizes"] = [5]
    with pytest.raises(ValueError, match="sức chứa"):
        chay()


def test_d6_cung_giam_khac_dao_hang(cfg):
    ds = []
    for ten, counts in [("normal", (2, 3)), ("dark_only", (0, 1)), ("outlier", (2, 1))]:
        for pa, k in zip(PHUONG_AN_8_BIT, counts):
            ds += _chinh(4, k, 3, phuong_an=pa, experiment_type="counter", scenario=ten)
    for d in so_sanh_nghich(cfg, ds):
        assert d["dao_hang"] == (d["scenario"] == "outlier")
        assert d["cung_giam"] == (d["scenario"] == "dark_only")
        if d["scenario"] == "dark_only":
            assert d["delta_ty_le"] == pytest.approx(-2 / 3)
            assert d["delta_pp"] == pytest.approx(2 / 3)
    ds[-1]["backend"] = "integer"
    for d in so_sanh_nghich(cfg, ds):
        if d["scenario"] == "outlier":
            assert d["dao_hang"] is None
