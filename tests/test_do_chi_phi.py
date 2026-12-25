"""Nghiệm thu GD05: giao thức đo, hồi quy và kết quả tái lập ngoài thời gian."""

import csv
from hashlib import sha256
import json

import numpy as np
import pytest

from src import do_chi_phi as cp
from src import mo_hinh as mh
from src.benchmark_fp import chay_benchmark_fp, tao_lo_benchmark
from src.cau_hinh import doc_cau_hinh, duong_dan
from src.du_lieu import chuan_bi_du_lieu


@pytest.fixture
def cfg():
    c = doc_cau_hinh()
    c["benchmark_t4"].update(timing_warmup_runs=2, timing_repeat_runs=3,
                             inference_sizes_M=[8, 16, 32, 64])
    return c


def test_warmup_khong_tinh_va_thu_tu_luan_phien(cfg, monkeypatch):
    calls = []
    # Đồng hồ giả: mỗi khoảng đo đúng 10 ns; warm-up không đọc đồng hồ.
    ticks = iter(range(0, 120, 10))
    monkeypatch.setattr(cp, "perf_counter_ns", lambda: next(ticks))
    times = cp.do_thoi_gian_nhieu_phuong_an(
        {"a": lambda: calls.append("a"), "b": lambda: calls.append("b")}, cfg)
    assert calls == ["a", "b", "b", "a", "a", "b", "b", "a", "a", "b"]
    assert times == {"a": [1e-8] * 3, "b": [1e-8] * 3}
    assert next(ticks, None) is None


def test_gioi_han_luong_va_khoi_phuc(cfg, monkeypatch):
    calls = []

    class FakeLimits:
        def __init__(self, limits):
            assert limits == cfg["benchmark_t4"]["blas_threads"]
            calls.append("init")

        def __enter__(self):
            calls.append("enter")

        def __exit__(self, *_):
            calls.append("exit")

    monkeypatch.setattr(cp, "threadpool_limits", FakeLimits)
    times = cp.do_thoi_gian(lambda: calls.append("call"), cfg)
    assert calls == ["init", "enter"] + ["call"] * 5 + ["exit"]
    assert len(times) == 3 and all(t > 0 for t in times)


def test_context_khoi_phuc_khi_ham_loi(cfg, monkeypatch):
    closed = []

    class Limits:
        def __init__(self, limits):
            pass

        def __enter__(self):
            pass

        def __exit__(self, *_):
            closed.append(True)

    def bad():
        raise RuntimeError("loi do")

    monkeypatch.setattr(cp, "threadpool_limits", Limits)
    with pytest.raises(RuntimeError, match="loi do"):
        cp.do_thoi_gian(bad, cfg)
    assert closed == [True]


@pytest.mark.parametrize("key,value", [
    ("blas_threads", 0), ("timing_warmup_runs", -1),
    ("timing_repeat_runs", 1), ("blas_threads", True),
    ("timing_repeat_runs", 3.5),
])
def test_tu_choi_tham_so_do_sai(cfg, key, value):
    cfg["benchmark_t4"][key] = value
    with pytest.raises(ValueError):
        cp.do_thoi_gian(lambda: None, cfg)


def test_tu_choi_ham_rong(cfg):
    with pytest.raises(ValueError):
        cp.do_thoi_gian_nhieu_phuong_an({}, cfg)


def test_dong_ho_khong_tien(cfg, monkeypatch):
    monkeypatch.setattr(cp, "perf_counter_ns", lambda: 0)
    with pytest.raises(RuntimeError, match="đồng hồ"):
        cp.do_thoi_gian(lambda: None, cfg)


def test_thong_ke_tinh_tay():
    s = cp.tom_tat_thoi_gian([1, 2, 3])
    assert s == {"n_timing": 3, "time_mean_s": 2, "time_median_s": 2,
                 "time_std_s": 1, "time_min_s": 1, "time_max_s": 3}


@pytest.mark.parametrize("bad", [[1], [1, 0], [1, -1], [1, np.nan], [1, np.inf], [[1, 2]]])
def test_thong_ke_tu_choi_sai(bad):
    with pytest.raises(ValueError):
        cp.tom_tat_thoi_gian(bad)


def test_dung_luong_tep_thuc_te(tmp_path):
    p = tmp_path / "model.bin"
    p.write_bytes(b"12345")
    assert cp.dung_luong_tep(p) == 5
    with pytest.raises(FileNotFoundError):
        cp.dung_luong_tep(tmp_path / "none")


@pytest.mark.parametrize("p", [0.5, 1, 2])
def test_hoi_quy_dap_so_tinh_tay(p):
    x = np.array([10, 20, 40, 80, 160])
    f = cp.uoc_luong_do_doc(x, 0.001 * x**p)
    assert f["slope"] == pytest.approx(p)
    assert f["intercept"] == pytest.approx(np.log(0.001))
    assert f["r2"] == pytest.approx(1)
    assert f["n_sizes"] == 5


def test_hoi_quy_hang_so():
    f = cp.uoc_luong_do_doc([1, 2, 3, 4], [2, 2, 2, 2])
    assert f["slope"] == 0 and f["r2"] is None


@pytest.mark.parametrize("x,y", [
    ([1, 2, 3], [1, 2, 3]), ([1, 1, 2, 3], [1, 2, 3, 4]),
    ([1, 2, 3, 4], [0, 2, 3, 4]), ([1, 2, 3, 4], [1, 2, np.nan, 4]),
    ([1, 2, 3, 4], [1, 2, 3]), ([1, 2, 3, 4.5], [1, 2, 3, 4]),
])
def test_hoi_quy_tu_choi_sai(x, y):
    with pytest.raises(ValueError):
        cp.uoc_luong_do_doc(x, y)


def test_lo_benchmark_lap_theo_thu_tu():
    X = np.arange(3 * 64, dtype=np.float32).reshape(3, 64)
    got = tao_lo_benchmark(X, 8)
    np.testing.assert_array_equal(got, X[[0, 1, 2, 0, 1, 2, 0, 1]])
    assert got.flags.c_contiguous and not np.shares_memory(X, got)


@pytest.mark.parametrize("M", [0, -1, True, 1.5])
def test_lo_benchmark_tu_choi_sai(M):
    with pytest.raises(ValueError):
        tao_lo_benchmark(np.ones((2, 64), dtype=np.float32), M)


def test_benchmark_thieu_4_kich_co(cfg, tmp_path):
    cfg["benchmark_t4"]["inference_sizes_M"] = [8, 16, 32]
    with pytest.raises(ValueError, match="4 kích cỡ"):
        chay_benchmark_fp(cfg, root=tmp_path)


def test_benchmark_tich_hop(cfg, tmp_path, monkeypatch):
    data = chuan_bi_du_lieu(cfg)
    model = mh.huan_luyen_fp32(cfg, data)
    p32 = duong_dan(cfg, "checkpoint_fp32", root=tmp_path)
    mh.luu_mo_hinh_fp32(p32, model, mh.chu_ky_huan_luyen(cfg, data))
    before = p32.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("Không được huấn luyện lại.")

    monkeypatch.setattr(mh.MLPClassifier, "fit", forbidden)
    refs = chay_benchmark_fp(cfg, root=tmp_path)
    assert p32.read_bytes() == before
    assert [r["phuong_an"] for r in refs] == ["FP32", "FP16"]
    assert all(r["n_timing"] == 3 and r["experiment_type"] == "reference" for r in refs)
    assert all(r["thoi_gian_s"] == r["time_median_s"] > 0 for r in refs)
    assert all(r["test_sha256"] == sha256(data["X_test"].tobytes()).hexdigest() for r in refs)
    assert refs[0]["bo_nho_byte"] == p32.stat().st_size
    assert refs[1]["bo_nho_byte"] == duong_dan(cfg, "checkpoint_fp16", root=tmp_path).stat().st_size
    tables = duong_dan(cfg, "tables_dir", root=tmp_path)

    def read(name):
        with (tables / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    raw = read("fp_timing_runs.csv")
    summary = read("fp_timing_summary.csv")
    fit = read("fp_complexity.csv")
    assert len(raw) == 2 * (1 + 4) * 3
    assert len(summary) == 2 * (1 + 4)
    assert len(fit) == 2 and all(int(r["n_sizes"]) == 4 for r in fit)
    assert {r["repeat_id"] for r in raw} == {"1", "2", "3"}
    assert all(float(r["thoi_gian_s"]) > 0 for r in raw)
    assert all(r["accuracy"] == "" and r["sai_so"] == ""
               for r in raw if r["benchmark_type"] == "size_sweep")
    assert all(r["accuracy"] != "" for r in raw if r["benchmark_type"] == "fixed_test")
    for row in summary:
        group = [float(r["thoi_gian_s"]) for r in raw if
                 (r["phuong_an"], r["benchmark_type"], r["kich_co"]) ==
                 (row["phuong_an"], row["benchmark_type"], row["kich_co"])]
        assert float(row["time_median_s"]) == np.median(group)
    meta = json.loads((duong_dan(cfg, "logs_dir", root=tmp_path) /
                       "fp_benchmark_environment.json").read_text(encoding="utf-8"))
    assert meta["blas_threads_requested"] == cfg["benchmark_t4"]["blas_threads"]
    assert meta["warmup_runs"] == 2 and meta["repeat_runs"] == 3
    assert all(v["num_threads"] == meta["blas_threads_requested"] for v in meta["threadpools"])
    assert (duong_dan(cfg, "figures_dir", root=tmp_path) /
            "fp_benchmark_loglog.png").stat().st_size > 0
    assert not duong_dan(cfg, "main_csv", root=tmp_path).exists()
