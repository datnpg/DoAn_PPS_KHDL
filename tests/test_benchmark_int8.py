"""TD06: kiểm thử benchmark QDQ trên checkpoint cố định, ghi trong tmp_path."""
import csv
import json
from pathlib import Path
import shutil
import sys
import tracemalloc

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark_int8 import chay_benchmark_int8, _dinh_bo_nho
from src.cau_hinh import doc_cau_hinh, duong_dan
from src.do_chi_phi import do_thoi_gian, uoc_luong_do_doc
from src.du_lieu import chuan_bi_du_lieu
from src.quant_int8 import doc_trong_so_int8


@pytest.fixture
def cfg():
    c = doc_cau_hinh()
    c["benchmark_t4"].update(timing_warmup_runs=1, timing_repeat_runs=3,
                             calibration_sizes_N=[8, 16, 32, 64],
                             inference_sizes_M=[16, 32, 64, 800])
    return c


def test_bo_qua_khoi_dong(cfg):
    calls = []
    times = do_thoi_gian(lambda: calls.append(1), cfg)
    assert len(calls) == 4 and len(times) == 3


@pytest.mark.parametrize("p", [0, 1, 2])
def test_bac_ly_thuyet(p):
    x = np.array([8, 16, 32, 64])
    fit = uoc_luong_do_doc(x, 3 * x ** p)
    assert fit["slope"] == pytest.approx(p)


@pytest.mark.parametrize("key", ["calibration_sizes_N", "inference_sizes_M"])
def test_thieu_kich_co(cfg, key, tmp_path):
    cfg["benchmark_t4"][key] = [8, 16, 32]
    with pytest.raises(ValueError, match="4"):
        chay_benchmark_int8(cfg, root=tmp_path)


def test_khong_tu_huan_luyen(cfg, tmp_path):
    with pytest.raises(FileNotFoundError):
        chay_benchmark_int8(cfg, root=tmp_path)


def test_dung_theo_doi_khi_loi():
    def loi():
        raise ValueError("loi")
    with pytest.raises(ValueError):
        _dinh_bo_nho(loi)
    assert not tracemalloc.is_tracing()


def test_tich_hop_int8(cfg, tmp_path):
    def path(key):
        return duong_dan(cfg, key, root=tmp_path)

    def doc(ten):
        with (path("tables_dir") / ten).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    ck = path("checkpoint_fp32")
    ck.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(duong_dan(cfg, "checkpoint_fp32"), ck)
    fixed = chay_benchmark_int8(cfg, root=tmp_path)
    assert ck.read_bytes() == duong_dan(cfg, "checkpoint_fp32").read_bytes()
    assert fixed["kich_co"] == cfg["data"]["test_size"]
    assert 0 <= fixed["accuracy"] <= 1
    assert fixed["bo_nho_byte"] == (path("models_dir") / "model_int8_qdq.npz").stat().st_size
    doc_trong_so_int8(path("models_dir") / "weights_int8.npz", fixed["weights_sha256"])
    raw = doc("int8_timing_runs.csv")
    summary = doc("int8_timing_summary.csv")
    assert len(summary) == 9 and len(raw) == 27
    for r in summary:
        times = [float(t["thoi_gian_s"]) for t in raw
                 if (r["benchmark_type"], r["kich_co"]) == (t["benchmark_type"], t["kich_co"])]
        assert len(times) == 3 and min(times) > 0
        assert float(r["time_median_s"]) == np.median(times)
        assert int(r["peak_traced_bytes"]) > 0
        if r["benchmark_type"] != "fixed_test":
            assert r["accuracy"] == ""
    fits = doc("int8_complexity.csv")
    assert {r["backend"] for r in raw + summary + fits} == {cfg["quantization"]["backend"]}
    assert len(fits) == 4 and all(np.isfinite(float(r["slope"])) for r in fits)
    assert len(doc("int8_benchmark_reference.csv")) == 1
    assert (path("figures_dir") / "int8_benchmark_loglog.png").stat().st_size > 0
    env = json.loads((path("logs_dir") / "int8_benchmark_environment.json").read_text("utf-8"))
    assert set(env["calibration_ids"]).issubset(chuan_bi_du_lieu(cfg)["idx_cal"])
    assert len(set(env["calibration_ids"])) == 64
    assert not path("main_csv").exists()
