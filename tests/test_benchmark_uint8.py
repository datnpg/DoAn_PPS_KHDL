"""DH11: kiểm tra phép đo, nguồn dữ liệu và các bảng xuất từ run_all."""

import csv
from hashlib import sha256
import json
import shutil
import tracemalloc

import numpy as np
import pytest
from matplotlib.image import imread
from threadpoolctl import threadpool_info

from src import quy_trinh
from src.benchmark_fp import tao_lo_benchmark
from src.benchmark_uint8 import dung_luong_uint8
from src.cau_hinh import doc_cau_hinh, duong_dan, kiem_tra_cau_hinh
from src.do_chi_phi import do_dinh_bo_nho, tom_tat_thoi_gian, uoc_luong_do_doc
from src.du_lieu import chuan_bi_du_lieu
from src.luong_tu_hoa.uint8_bat_doi_xung import hieu_chuan_uint8
from src.quant_int8 import LopINT8, luu_trong_so_int8


def test_hoi_quy_tinh_tay():
    x = np.array([1, 2, 4, 8])
    fit = uoc_luong_do_doc(x, 3 * x**2)
    assert fit["slope"] == pytest.approx(2)
    assert fit["intercept"] == pytest.approx(np.log(3))
    assert fit["r2"] == pytest.approx(1)
    assert fit["n_sizes"] == 4
    constant = uoc_luong_do_doc(range(1, 7), [6] * 6)
    assert constant["slope"] == 0 and constant["r2"] is None


@pytest.mark.parametrize("x,y", [
    ([1, 2, 3], [1, 2, 3]), ([1, 2, 2, 4], [1, 2, 3, 4]),
    ([0, 2, 3, 4], [1, 2, 3, 4]), ([1, 2, 3.5, 4], [1, 2, 3, 4]),
    ([1, 2, np.inf, 4], [1, 2, 3, 4]), ([1, 2, 3, 4], [0, 2, 3, 4]),
    ([1, 2, 3, 4], [1, -1, 3, 4]), ([1, 2, 3, 4], [1, np.nan, 3, 4]),
    ([1, 2, 3, 4], [1, np.inf, 3, 4]),
])
def test_tu_choi_du_lieu_sai(x, y):
    with pytest.raises(ValueError):
        uoc_luong_do_doc(x, y)


def test_n_vuot_kho():
    cfg = doc_cau_hinh()
    cfg["benchmark_t4"]["calibration_sizes_N"][-1] = cfg["data"]["cal_size"] + 1
    with pytest.raises(ValueError, match="calibration_sizes_N"):
        kiem_tra_cau_hinh(cfg)


def test_khong_tu_huan_luyen_khi_thieu_checkpoint(tmp_path):
    cfg = doc_cau_hinh()
    with pytest.raises(FileNotFoundError):
        quy_trinh.chay_toan_bo(cfg, root=tmp_path)
    assert not duong_dan(cfg, "checkpoint_fp32", root=tmp_path).exists()


def test_dung_tracer_khi_thanh_cong_va_khi_loi():
    def loi():
        assert tracemalloc.is_tracing()
        raise ValueError("lỗi đo")

    assert do_dinh_bo_nho(lambda: bytearray(1024)) >= 1024
    assert not tracemalloc.is_tracing()
    with pytest.raises(ValueError, match="lỗi đo"):
        do_dinh_bo_nho(loi)
    assert not tracemalloc.is_tracing()


def test_giu_tracer_ben_ngoai(tmp_path):
    tracemalloc.start()
    try:
        with pytest.raises(RuntimeError, match="tracemalloc"):
            do_dinh_bo_nho(lambda: pytest.fail("Không được gọi hàm"))
        with pytest.raises(RuntimeError, match="tracemalloc"):
            quy_trinh.chay_toan_bo(doc_cau_hinh(), root=tmp_path)
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()


def test_hai_tep_dung_mien_va_nguon(tmp_path):
    cfg = doc_cau_hinh()
    w = tmp_path / "weights_int8_shared.npz"
    a = tmp_path / "activation_UINT8_asym.npz"
    layer = LopINT8(np.array([[127]], dtype=np.int8), 1., np.zeros(1, dtype=np.float32))
    sha = luu_trong_so_int8(w, [layer])
    tensors = {k: np.ones((2, 1)) for k in cfg["quantization"]["quantize_layers"]}
    domain = hieu_chuan_uint8(tensors, cfg, kich_thuoc=(1, 1, 1))
    quy_trinh._luu_activation(a, domain, "UINT8_asym", cfg, "source", sha)
    size = dung_luong_uint8(tmp_path, domain, "source", sha)
    assert size == dict(weights_bytes=w.stat().st_size, activation_bytes=a.stat().st_size,
                        model_bytes=w.stat().st_size + a.stat().st_size)
    with np.load(a, allow_pickle=False) as saved:
        original = dict(saved)
    for key in ("layers", "scale", "zero_point", "source_model_sha256", "weights_sha256"):
        wrong = original[key] + 1 if key in ("scale", "zero_point") else "sai"
        np.savez(a, **{**original, key: wrong})
        with pytest.raises(ValueError, match=key):
            dung_luong_uint8(tmp_path, domain, "source", sha)


def _doc(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("dh11")
    cfg = doc_cau_hinh()
    cfg["experiment"].update(calibration_sizes=[4, 8], n_repeats=2)
    cfg["counter_experiment"].update(calibration_sizes=[4, 8], n_repeats=2)
    cfg["uncertainty"]["coverage_sim_trials"] = 10
    b = cfg["benchmark_t4"]
    b.update(calibration_sizes_N=[4, 8, 16, 32], inference_sizes_M=[8, 32, 64, 800],
             timing_warmup_runs=1, timing_repeat_runs=3)
    ck = duong_dan(cfg, "checkpoint_fp32", root=root)
    ck.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(duong_dan(cfg, "checkpoint_fp32"), ck)

    # Ghi nhận hàm ngay ngoài bộ đếm, vẫn chạy phép đo thật.
    timed, measured = [], []
    timer = quy_trinh.do_thoi_gian_nhieu_phuong_an

    def timing(funcs, config):
        assert not tracemalloc.is_tracing()
        timed.append(tuple(funcs.values()))
        return timer(funcs, config)

    def peak(func):
        assert func in timed[-1]
        assert all(p["num_threads"] == b["blas_threads"] for p in threadpool_info())
        measured.append(func)
        return do_dinh_bo_nho(func)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(quy_trinh, "do_thoi_gian_nhieu_phuong_an", timing)
        patch.setattr(quy_trinh, "do_dinh_bo_nho", peak)
        quy_trinh.chay_toan_bo(cfg, root=root)
    assert measured == [f for group in timed[1:] for f in group]  # Lượt đầu dùng test gốc.
    assert len(measured) == 2 * len(b["calibration_sizes_N"]) + 4 * len(b["inference_sizes_M"])
    return cfg, root, _doc(duong_dan(cfg, "main_csv", root=root))


def test_nguon_lo_va_mien_co_dinh(run):
    cfg, root, rows = run
    data = chuan_bi_du_lieu(cfg)
    logs = duong_dan(cfg, "logs_dir", root=root)
    env = json.loads((logs / "benchmark_all_environment.json").read_text("utf-8"))
    meta = json.loads((logs / "run_all.json").read_text("utf-8"))
    assert meta["main_rows"] == len(rows) == meta["quality_rows"] + meta["benchmark_rows"]
    assert env["benchmark_t4"] == cfg["benchmark_t4"] and env["seeds"] == cfg["seeds"]
    assert env["threadpools"] and "tracemalloc" in env["uint8_peak"]
    ref = next(r for r in rows if r["experiment_type"] == "main"
               and r["phuong_an"] == "UINT8_asym" and r["sampling_strategy"] == "random"
               and r["calibration_size"] == "8" and r["repeat_id"] == "0")
    assert env["calibration_size_fixed"] == 8
    assert env["calibration_indices_fixed"] == list(map(int, ref["calibration_indices"].split(",")))
    assert env["uint8_storage"]["model_bytes"] == int(ref["bo_nho_byte"])
    models = duong_dan(cfg, "models_dir", root=root)
    with np.load(models / "activation_UINT8_asym.npz", allow_pickle=False) as params:
        for key in ("scale", "zero_point"):
            np.testing.assert_array_equal(params[key], [float(ref[f"{k}_{key}"]) for k in params["layers"]])
    for kind, sizes in (("calibration", cfg["benchmark_t4"]["calibration_sizes_N"]),
                        ("inference", cfg["benchmark_t4"]["inference_sizes_M"])):
        for size in sizes:
            if kind == "calibration":
                rng = np.random.default_rng([cfg["seeds"]["calibration_seed"], size, 1, 0])
                batch = data["X_cal"][rng.choice(len(data["X_cal"]), size, replace=False)]
            else:
                batch = tao_lo_benchmark(data["X_test"], size)
            digest = sha256(batch.tobytes()).hexdigest()
            assert env["batch_sha256"][kind][str(size)] == digest
            group = [r for r in rows if r["scenario"] == kind and r["kich_co"] == str(size)
                     and r["phuong_an"] in quy_trinh.BIT8]
            assert {r["phuong_an"] for r in group} == set(quy_trinh.BIT8)
            for r in group:
                assert r["batch_sha256"] == digest and r["backend"] == "qdq_fp32"
                assert r["weights_sha256"] == env["weights_sha256"] == ref["weights_sha256"]
                assert r["accuracy"] == r["sai_so"] == r["acc_drop_pp"] == ""
                assert int(r["calibration_size"]) == (size if kind == "calibration" else 8)
                if r["timing_kind"] == "peak_traced":
                    assert r["thoi_gian_s"] == ""
                    assert int(r["bo_nho_byte"]) > 0 and r["experiment_type"] == "benchmark"
                elif kind == "inference" and r["phuong_an"] == "UINT8_asym":
                    assert r["bo_nho_byte"] == ref["bo_nho_byte"]


def test_tinh_lai_bang_va_hoi_quy(run):
    cfg, root, rows = run
    tables = duong_dan(cfg, "tables_dir", root=root)
    summary = _doc(tables / "uint8_benchmark_summary.csv")
    fits = _doc(tables / "uint8_complexity.csv")
    shared = _doc(tables / "benchmark_all_complexity.csv")
    assert len(summary) == 8 and len(fits) == 4
    assert {r["benchmark_type"] for r in summary} == {"calibration", "inference"}
    for row in summary:
        group = [r for r in rows if r["phuong_an"] == "UINT8_asym"
                 and r["scenario"] == row["benchmark_type"] and r["kich_co"] == row["kich_co"]]
        times = [float(r["thoi_gian_s"]) for r in group if r["timing_kind"] == "benchmark_repeat"]
        peaks = [r["bo_nho_byte"] for r in group if r["timing_kind"] == "peak_traced"]
        assert peaks == [row["peak_traced_bytes"]] and row["n_peak"] == "1"
        assert len(times) == cfg["benchmark_t4"]["timing_repeat_runs"]
        for key, value in tom_tat_thoi_gian(times).items():
            assert float(row[key]) == value
    for fit in fits:
        kind, metric = fit["benchmark_type"], fit["metric"]
        group = [r for r in summary if r["benchmark_type"] == kind]
        expected = uoc_luong_do_doc([int(r["kich_co"]) for r in group],
                                    [float(r[metric]) for r in group])
        assert fit["theory_order_fixed_network"] == "1" and fit["theory_model_storage_order"] == "0"
        for key, value in expected.items():
            assert fit[key] == ("" if value is None else str(value))
        if metric == "time_median_s":
            original = next(f for f in shared if f["benchmark_type"] == kind
                            and f["phuong_an"] == "UINT8_asym")
            assert all(fit[key] == original[key] for key in expected)
    png = imread(duong_dan(cfg, "figures_dir", root=root) / "uint8_benchmark_loglog.png")
    assert png.ndim == 3 and np.ptp(png) > 0
