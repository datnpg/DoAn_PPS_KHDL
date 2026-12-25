"""Nghiệm thu A4 trên dữ liệu giả lập, không huấn luyện hay đọc checkpoint."""

import csv

import numpy as np
from matplotlib.figure import Figure
from PIL import Image
import pytest

from src.cau_hinh import doc_cau_hinh
from src.fp_reference import danh_gia_logits
from src.luong_tu_hoa.uint8_bat_doi_xung import hieu_chuan_uint8, suy_luan_uint8
from src.mo_hinh import MoHinhFP32, ma_bam_mo_hinh
from src.xuat_ket_qua import _ve_truc, xuat_ket_qua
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


def _doc(tep):
    with tep.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _kiem_tra_png(ds):
    assert {p.name for p in ds} == {"sai_so_l2.png", "ty_le_dat.png", "so_sanh.png"}
    for tep in ds:
        with Image.open(tep) as im:
            im.load()
            assert im.format == "PNG" and im.width >= 900 and im.height >= 400
            assert im.convert("L").getextrema()[0] < 100


def test_csv_hon_hop_va_tai_lap(cfg, tmp_path):
    fp = [{"phuong_an": pa, "bai_toan": "sklearn_digits", "kich_co": 397,
           "sai_so": i * .01, "thoi_gian_s": "", "bo_nho_byte": 1000 + i,
           "ghi_chu": "đối chứng", "accuracy": .9, "acc_drop_pp": 0,
           "model_sha256": str(i) * 64, "source_model_sha256": "0" * 64}
          for i, pa in enumerate(("FP32", "FP16"))]
    ds = fp + _chinh(4, 4, phuong_an="INT8_sym", seed=15) + _chinh(4, 3, seed=15)
    ds[-1].update(chi_o_cuoi="mẫu thử", thoi_gian_s=.002)
    ds += _chinh(2, 3, 3, experiment_type="counter", seed=42)
    cfg["paths"].update(main_csv="results/a4.csv", tables_dir="results/bang",
                        figures_dir="results/hinh")
    out = xuat_ket_qua(cfg, ds, root=tmp_path)
    assert out["main_csv"] == tmp_path / "results/a4.csv"
    assert out["thieu"] == {"accuracy": 11, "bo_nho_byte": 11, "thoi_gian_s": 12}
    assert len(out["tables"]) == 4
    assert all(p.parent == tmp_path / "results/bang" for p in out["tables"].values())
    assert all(p.parent == tmp_path / "results/hinh" for p in out["figures"])
    rows = _doc(out["main_csv"])
    assert len(rows) == len(ds)
    assert list(rows[0])[:7] == ["phuong_an", "bai_toan", "kich_co", "sai_so",
                                "thoi_gian_s", "bo_nho_byte", "ghi_chu"]
    assert {"calibration_size", "sampling_strategy", "repeat_id", "seed", "experiment_type",
            "scenario", "backend", "accuracy", "acc_drop_pp"} <= rows[0].keys()
    assert sum(d["chi_o_cuoi"] == "mẫu thử" for d in rows) == 1
    for d in rows:
        pa = d["phuong_an"]
        assert cfg["project"]["owners"][pa] in d["ghi_chu"]
        if pa.startswith("FP"):
            assert d["kich_co"] == "397" and d["calibration_size"] == ""
            assert d["thoi_gian_s"] == "" and d["source_model_sha256"] == "0" * 64
            assert "đối chứng" in d["ghi_chu"]
        else:
            assert d["kich_co"] == d["calibration_size"]
            assert d["bo_nho_byte"] == "" and d["seed"] and d["repeat_id"]
    assert tong_hop_theo_n(rows, cfg) == tong_hop_theo_n(ds, cfg)
    for d, ref in zip(_doc(out["tables"]["thong_ke_theo_n"]),
                      tong_hop_theo_n(rows, cfg), strict=True):
        for k in ("ty_le_dat", "ci_lower", "ci_upper", "trung_binh", "l2_trung_binh"):
            assert float(d[k]) == ref[k]
    assert len(_doc(out["tables"]["thi_nghiem_nghich"])) == 1
    _kiem_tra_png(out["figures"])
    truoc = {p: p.read_bytes() for p in [out["main_csv"], *out["tables"].values()]}
    xuat_ket_qua(cfg, reversed(ds), root=tmp_path)
    assert all(p.read_bytes() == b for p, b in truoc.items())
    assert "backend" not in fp[0] and "kich_co" not in ds[-1]


def test_d6_cau_hinh_nhom_voi_du_lieu_gia_lap(du_lieu):
    cfg = doc_cau_hinh()
    _, test, lop = du_lieu
    cal = np.random.default_rng(7).random((400, 2), dtype=np.float32)

    def do(pa, mau, w, x_test):
        return {"accuracy_fp32": .9, "accuracy": .9, "backend": "qdq_fp32",
                "input_lon_nhat": mau.max(), "input_scale": mau.max() / 255}

    ds = chay_thi_nghiem_nghich(cfg, cal, do, trong_so=lop, x_test=test)
    assert len(ds) == 3 * 100 * 3 * 2
    for a, b in zip(ds[::2], ds[1::2], strict=True):
        assert a["phuong_an"] != b["phuong_an"]
        for k in ("seed", "weights_sha256", "test_sha256", "calibration_indices",
                  "outlier_indices", "brightness", "input_lon_nhat"):
            assert a[k] == b[k]
        if a["scenario"] == "outlier":
            assert int(a["outlier_indices"]) in map(int, a["calibration_indices"].split(","))
    tk = so_sanh_nghich(cfg, ds)
    assert {d["calibration_size"] for d in tk} == {16, 32, 64}
    assert len(tk) == 18
    assert all(d["tong_so_lan"] == 100 and not d["dao_hang"] for d in tk)


@pytest.mark.parametrize("loai", ["sai_so_l2", "ty_le_dat", "so_sanh"])
def test_du_lieu_tren_truc(cfg, loai):
    ds = []
    for pa in PHUONG_AN_8_BIT:
        ds += _chinh(4, 3, phuong_an=pa) + _chinh(8, 4, phuong_an=pa, sai_so=2)
    bang = tong_hop_theo_n(ds, cfg)
    ax = Figure().subplots()
    _ve_truc(ax, loai, bang, {"INT8_sym": 8}, cfg)
    assert [v.get_text() for v in ax.get_xticklabels()] == ["4", "8"]
    if loai == "sai_so_l2":
        assert len(ax.lines) == 2
        for line in ax.lines:
            np.testing.assert_array_equal(line.get_ydata(), [2.5, 2])
    elif loai == "ty_le_dat":
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), [.5, .5])
        assert len(ax.containers) == 2
        for line, _, bar in ax.containers:
            np.testing.assert_array_equal(line.get_ydata(), [.75, 1])
            for j, segment in enumerate(bar[0].get_segments()):
                d = bang[2 * j]
                np.testing.assert_allclose(segment[:, 1], [d["ci_lower"], d["ci_upper"]])
        sao, = [l for l in ax.lines if l.get_marker() == "*"]
        np.testing.assert_allclose(sao.get_xdata(), [.94])
        trai, phai = [c.lines[0].get_xdata(orig=False) for c in ax.containers]
        np.testing.assert_allclose((trai + phai) / 2, [0, 1])
        assert np.all(trai < phai)
    else:
        assert [p.get_height() for p in ax.patches] == [.25, 0, .25, 0]


def test_khong_ghi_de_khi_loi(cfg, tmp_path, monkeypatch):
    ds = _chinh(4, 4)
    tep = tmp_path / cfg["paths"]["main_csv"]
    tep.parent.mkdir()
    tep.write_bytes(b"ban cu")
    with pytest.raises(ValueError, match="Trùng"):
        xuat_ket_qua(cfg, ds + ds, root=tmp_path)
    with pytest.raises(ValueError, match="byte"):
        xuat_ket_qua(cfg, [dict(ds[0], bo_nho_byte=.5)], root=tmp_path)

    def loi(*args, **kwargs):
        raise OSError("hết chỗ")

    monkeypatch.setattr(csv.DictWriter, "writerows", loi)
    with pytest.raises(OSError, match="hết chỗ"):
        xuat_ket_qua(cfg, [{"phuong_an": "FP32", "kich_co": 12}], root=tmp_path)
    assert tep.read_bytes() == b"ban cu"
    assert list(tep.parent.iterdir()) == [tep]


def test_xuyen_suot_mlp_gia_lap(cfg, tmp_path):
    rng = np.random.default_rng(24110084)
    w = tuple(rng.standard_normal(s, dtype=np.float32) / 8 for s in [(64, 64), (64, 10)])
    b = tuple(rng.random(m.shape[1], dtype=np.float32) for m in w)
    model = MoHinhFP32(w, b)
    lop = luong_tu_trong_so(model.coefs_, model.intercepts_, cfg)
    bam = ma_bam_trong_so(lop)
    cal = rng.random((32, 64), dtype=np.float32)
    test = rng.random((12, 64), dtype=np.float32)
    y = rng.integers(0, 10, len(test))
    ref = model.logits(test)
    ds = []
    seed = cfg["seeds"]["calibration_seed"]
    rut = np.random.default_rng(seed)
    for n in cfg["experiment"]["calibration_sizes"]:
        for r in range(cfg["experiment"]["n_repeats"]):
            idx = rut.choice(len(cal), n, replace=False)
            mien = hieu_chuan_uint8(model.kich_hoat(cal[idx]), cfg)
            do = {}
            z = suy_luan_uint8(test, lop, mien, so_do=do, logits_fp32=ref)
            assert z.dtype == np.float32 and z.shape == (12, 10)
            metrics = danh_gia_logits(z, ref, y)
            assert do["sai_so"] == metrics["sai_so"] > 0
            assert do["sai_so"] == pytest.approx(np.linalg.norm(z.astype(float) - ref))
            ds.append(dict(phuong_an="UINT8_asym", calibration_size=n,
                           sampling_strategy="random", repeat_id=r, seed=seed,
                           calibration_indices=",".join(map(str, idx)),
                           weights_sha256=bam, source_model_sha256=ma_bam_mo_hinh(model),
                           **{**do, **metrics}))
    assert ma_bam_trong_so(lop) == bam
    bang = tong_hop_theo_n(ds, cfg)
    n_min = tim_n_toi_thieu(cfg, bang)
    out = xuat_ket_qua(cfg, ds, root=tmp_path)
    rows = _doc(out["main_csv"])
    assert len(rows) == 12 and all(d["weights_sha256"] == bam for d in rows)
    assert all(d["input_scale"] and d["output_logits_mae_lam_tron"] for d in rows)
    assert tong_hop_theo_n(rows, cfg) == bang
    assert tim_n_toi_thieu(cfg, rows) == n_min
    hop_le = [d["calibration_size"] for d in bang
              if d["ci_lower"] >= cfg["experiment"]["target_pass_rate"]]
    assert [d["n_toi_thieu"] for d in n_min if d["backend"] == "integer"] == [min(hop_le)]
    doc_lai = _doc(out["tables"]["co_mau_toi_thieu"])
    assert [d["n_toi_thieu"] for d in doc_lai] == [str(d["n_toi_thieu"] or "") for d in n_min]
    _kiem_tra_png(out["figures"])
