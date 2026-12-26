"""GD06: một lệnh chạy hết A4, đối chiếu nguồn và tính tái lập."""

import csv
from hashlib import sha256
import shutil

import numpy as np
import pytest

from src.cau_hinh import doc_cau_hinh, duong_dan
from src.du_lieu import chuan_bi_du_lieu
from src.mo_hinh import MLPClassifier
from src.quy_trinh import PHUONG_AN, chay_toan_bo, rut_mau_chung
from src.thi_nghiem_nghich import so_sanh_nghich, tim_n_toi_thieu
from src.thong_ke import bang_quyet_dinh, tong_hop_theo_n


@pytest.fixture
def cfg():
    c = doc_cau_hinh()
    c["experiment"].update(calibration_sizes=[4, 8], n_repeats=2)
    c["counter_experiment"].update(calibration_sizes=[4, 8], n_repeats=2)
    c["benchmark_t4"].update(calibration_sizes_N=[4, 8, 16, 32],
                             inference_sizes_M=[8, 16, 32, 64],
                             timing_warmup_runs=0, timing_repeat_runs=2)
    c["uncertainty"]["coverage_sim_trials"] = 10
    return c


def _read(p):
    with p.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader), reader.fieldnames


@pytest.mark.parametrize("strategy", ["random", "stratified_brightness"])
def test_rut_mau_tai_lap_va_khong_hoan_lai(strategy):
    X = np.arange(20, dtype=np.float32)[:, None]
    a = rut_mau_chung(X, 8, strategy, np.random.default_rng(9), 4)
    b = rut_mau_chung(X, 8, strategy, np.random.default_rng(9), 4)
    np.testing.assert_array_equal(a, b)
    assert len(a) == len(np.unique(a)) == 8
    assert np.all((a >= 0) & (a < 20))
    if strategy == "stratified_brightness":
        np.testing.assert_array_equal(np.bincount(a // 5, minlength=4), [2, 2, 2, 2])


@pytest.mark.parametrize("n,strategy", [(21, "random"), (7, "stratified_brightness"),
                                        (4, "khac"), (0, "random")])
def test_rut_mau_loi(n, strategy):
    with pytest.raises(ValueError):
        rut_mau_chung(np.zeros((20, 1)), n, strategy, np.random.default_rng(9), 4)


def test_thieu_kich_co_t4(cfg, tmp_path):
    cfg["benchmark_t4"]["inference_sizes_M"] = [8, 16, 32]
    with pytest.raises(ValueError, match="4 kích cỡ"):
        chay_toan_bo(cfg, root=tmp_path)


def test_run_all_tai_lap_va_khong_ro_ri(cfg, tmp_path, monkeypatch):
    src = duong_dan(cfg, "checkpoint_fp32")
    dst = duong_dan(cfg, "checkpoint_fp32", root=tmp_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    before = dst.read_bytes()

    def bad(*args, **kwargs):
        pytest.fail("Không được huấn luyện lại checkpoint cố định.")

    monkeypatch.setattr(MLPClassifier, "fit", bad)
    first = chay_toan_bo(cfg, root=tmp_path)
    main_csv = duong_dan(cfg, "main_csv", root=tmp_path)
    data = chuan_bi_du_lieu(cfg)
    rows, cols = _read(main_csv)
    assert cols[:7] == ["phuong_an", "bai_toan", "kich_co", "sai_so",
                        "thoi_gian_s", "bo_nho_byte", "ghi_chu"]
    assert not first["thieu"] and first["status"] == "complete"
    b = cfg["benchmark_t4"]
    n, m = len(b["calibration_sizes_N"]), len(b["inference_sizes_M"])
    timing = (4 * (1 + m) + 2 * n) * b["timing_repeat_runs"]
    assert first["quality_rows"] == 42
    assert first["timing_rows"] == timing == 56
    assert first["peak_rows"] == 2 * n + 4 * m == 24
    assert first["benchmark_rows"] == timing + 2 * n + 4 * m
    assert first["main_rows"] == len(rows) == 42 + timing + 2 * n + 4 * m
    assert sum(r["timing_kind"] == "benchmark_repeat" for r in rows) == timing
    assert sum(r["timing_kind"] == "peak_traced" for r in rows) == 2 * n + 4 * m
    assert set(r["phuong_an"] for r in rows) == set(PHUONG_AN)
    assert {r["source_model_sha256"] for r in rows} == {first["source_model_sha256"]}
    assert {r["test_sha256"] for r in rows} == {sha256(data["X_test"].tobytes()).hexdigest()}
    trials = [r for r in rows if r["experiment_type"] in ("main", "counter")]
    seen = {}
    for row in trials:
        assert row["backend"] == "qdq_fp32"
        assert row["weights_sha256"] == first["weights_sha256"]
        ids = tuple(map(int, row["calibration_indices"].split(",")))
        assert len(ids) == len(set(ids)) == int(row["calibration_size"])
        assert set(ids) <= set(data["idx_cal"])
        assert not set(ids) & set(data["idx_test"])
        assert not set(ids) & set(data["idx_train"])
        key = tuple(row[k] for k in ("experiment_type", "scenario", "sampling_strategy",
                                     "calibration_size", "repeat_id"))
        if key in seen:
            assert seen[key] == ids
        seen[key] = ids
        for layer in ("input", "hidden_relu", "output_logits"):
            for k in ("scale", "zero_point", "mae_cat_bien", "mae_lam_tron"):
                assert row[f"{layer}_{k}"] != ""
        assert float(row["thoi_gian_s"]) > 0
    # Các lượt timing và peak không làm thay đổi kết luận về chất lượng.
    full, quality = tong_hop_theo_n(rows, cfg), tong_hop_theo_n(trials, cfg)
    assert full == quality
    assert bang_quyet_dinh(full) == bang_quyet_dinh(quality)
    assert tim_n_toi_thieu(cfg, rows) == tim_n_toi_thieu(cfg, trials)
    assert so_sanh_nghich(cfg, rows) == so_sanh_nghich(cfg, trials)
    tables = duong_dan(cfg, "tables_dir", root=tmp_path)
    expected = ("thong_ke_theo_n.csv", "bang_quyet_dinh.csv", "co_mau_toi_thieu.csv",
                "thi_nghiem_nghich.csv", "wilson_coverage.csv",
                "benchmark_all_complexity.csv", "benchmark_all_runs.csv",
                "benchmark_all_memory.csv", "benchmark_all_memory_complexity.csv")
    assert all((tables / f).stat().st_size > 0 for f in expected)
    assert (duong_dan(cfg, "processed_dir", root=tmp_path) / "digits.npz").exists()
    assert (duong_dan(cfg, "figures_dir", root=tmp_path) / "benchmark_all_loglog.png").exists()
    assert (duong_dan(cfg, "figures_dir", root=tmp_path) / "benchmark_all_memory_loglog.png").exists()
    from src.kiem_tra_tai_lap import kiem_tra_benchmark
    assert kiem_tra_benchmark(main_csv, cfg)["peak_rows"] == 2 * n + 4 * m
    second = chay_toan_bo(cfg, root=tmp_path)
    after, cols_after = _read(main_csv)
    assert cols == cols_after and second["main_rows"] == len(after)
    assert dst.read_bytes() == before
    timing = {k for k in cols if k == "thoi_gian_s" or k.startswith("time_")}
    # Chỉ các đại lượng thời gian/dung lượng được phép khác.
    ignore = timing | {"bo_nho_byte"}
    assert [{k: v for k, v in r.items() if k not in ignore} for r in rows] == [
        {k: v for k, v in r.items() if k not in ignore} for r in after]


def test_doi_calibration_seed(cfg):
    X = np.arange(400, dtype=np.float32)[:, None]
    seeds = cfg["seeds"]
    a = rut_mau_chung(X, 32, "random", np.random.default_rng(seeds["calibration_seed"]), 4)
    b = rut_mau_chung(X, 32, "random", np.random.default_rng(seeds["calibration_seed"] + 1), 4)
    assert not np.array_equal(a, b)
