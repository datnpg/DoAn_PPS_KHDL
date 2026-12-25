"""Kiểm tra GD01: dữ liệu cấu hình, ràng buộc chéo, YAML và đường dẫn."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest
import yaml

# Hỗ trợ cả pytest -q lẫn python -m pytest -q với pytest.ini hiện tại.
# Không yêu cầu thay đổi tệp thứ năm ngoài phạm vi GD01.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cau_hinh import (
    ROOT,
    LoiCauHinh,
    doc_cau_hinh,
    duong_dan,
    kiem_tra_cau_hinh,
)


@pytest.fixture
def config():
    return doc_cau_hinh()


def test_config_mac_dinh(config):
    assert config["project"]["topic_id"] == "A4"
    assert config["project"]["group_id"] == "Nhom07"
    assert config["data"]["train_size"] == 1000
    assert config["data"]["cal_size"] == 400
    assert config["data"]["test_size"] == 397
    assert config["experiment"]["calibration_sizes"] == [4, 8, 16, 32, 64, 128, 256]
    assert config["experiment"]["n_repeats"] == 200
    assert config["experiment"]["acc_drop_threshold_pp"] == 0.5
    assert config["experiment"]["target_pass_rate"] == 0.95
    assert config["uncertainty"]["confidence_level"] == 0.95
    assert config["counter_experiment"]["calibration_sizes"] == [16, 32, 64]
    assert config["benchmark_t4"]["timing_repeat_runs"] == 50
    assert config["quantization"]["backend"] == "qdq_fp32"
    assert config["benchmark_t4"]["device"] == "cpu"


def test_kiem_tra_khong_sua_config(config):
    before = deepcopy(config)
    assert kiem_tra_cau_hinh(config) is config
    assert config == before


def test_seed_khac_hop_le(config):
    config["seeds"]["split_seed"] = 0
    config["seeds"]["train_seed"] = 2**32 - 1
    kiem_tra_cau_hinh(config)


def test_cau_hinh_mo_rong_hop_le(config):
    config["experiment"]["extra_metric"] = "mae"
    config["paths"]["custom_output"] = "results/tables/custom.csv"
    kiem_tra_cau_hinh(config)


@pytest.mark.parametrize("section", [
    "project", "paths", "seeds", "data", "model", "quantization",
    "experiment", "uncertainty", "counter_experiment", "benchmark_t4",
])
def test_thieu_muc(config, section):
    del config[section]
    with pytest.raises(LoiCauHinh, match=section):
        kiem_tra_cau_hinh(config)


@pytest.mark.parametrize("section,key", [
    ("project", "owners"), ("paths", "main_csv"), ("seeds", "calibration_seed"),
    ("data", "test_size"), ("model", "max_iter"), ("quantization", "int8_qmin"),
    ("experiment", "n_repeats"), ("uncertainty", "confidence_level"),
    ("counter_experiment", "outlier_count"), ("benchmark_t4", "blas_threads"),
    ("quantization", "backend"), ("benchmark_t4", "device"),
])
def test_thieu_truong(config, section, key):
    del config[section][key]
    with pytest.raises(LoiCauHinh, match=fr"{section}\.{key}"):
        kiem_tra_cau_hinh(config)


@pytest.mark.parametrize("section,key,value", [
    ("project", "topic_id", "B1"),
    ("project", "owners", {"FP32": "Gia Dat"}),
    ("quantization", "backend", "integer"),
    ("quantization", "backend", "numpy_qdq"),
    ("quantization", "backend", True),
    ("quantization", "backend", None),
    ("benchmark_t4", "device", "cuda"),
    ("benchmark_t4", "device", "CPU"),
    ("benchmark_t4", "device", 0),
    ("benchmark_t4", "device", None),
    ("seeds", "split_seed", -1),
    ("seeds", "train_seed", 2**32),
    ("seeds", "calibration_seed", True),
    ("seeds", "coverage_sim_seed", 42.0),
    ("seeds", "counter_exp_seed", "2028"),
    ("data", "dataset_name", "other"),
    ("data", "scale_divisor", 0),
    ("data", "scale_divisor", float("nan")),
    ("data", "scale_divisor", float("inf")),
    ("data", "scale_divisor", 10**1000),
    ("data", "train_size", 1001),  # Tổng sai.
    ("data", "cal_size", 0),
    ("data", "test_size", -1),
    ("data", "stratify_split", "true"),
    ("model", "architecture", "MLP_64_32_10"),
    ("model", "hidden_layer_sizes", [32]),
    ("model", "hidden_layer_sizes", [64.0]),
    ("model", "activation", "tanh"),
    ("model", "solver", "sgd"),
    ("model", "max_iter", 0),
    ("model", "dtype_ref", "float64"),
    ("quantization", "int8_qmin", -128),
    ("quantization", "int8_qmax", True),
    ("quantization", "uint8_qmin", -1),
    ("quantization", "uint8_qmax", 256),
    ("quantization", "calibration_method", "percentile"),
    ("quantization", "quantize_layers", ["input", "output_logits"]),
    ("experiment", "calibration_sizes", []),
    ("experiment", "calibration_sizes", [4]),
    ("experiment", "calibration_sizes", [4, 4, 8]),
    ("experiment", "calibration_sizes", [8, 4]),
    ("experiment", "calibration_sizes", [4, 6, 8]),
    ("experiment", "calibration_sizes", [4, 404]),
    ("experiment", "calibration_sizes", [4, 8.0]),
    ("experiment", "n_repeats", 1),
    ("experiment", "sampling_strategies", ["random", "random"]),
    ("experiment", "sampling_strategies", ["random", {}]),
    ("experiment", "brightness_n_bins", 1),
    ("experiment", "brightness_n_bins", 401),
    ("experiment", "acc_drop_threshold_pp", -0.5),
    ("experiment", "acc_drop_threshold_pp", 101),
    ("experiment", "target_pass_rate", 1.01),
    ("experiment", "target_pass_rate", 0),
    ("uncertainty", "ci_method", "bad"),
    ("uncertainty", "confidence_level", 1),
    ("uncertainty", "confidence_level", 0),
    ("uncertainty", "coverage_sim_trials", 1),
    ("uncertainty", "coverage_sim_p_values", [0.9, 1.1]),
    ("uncertainty", "coverage_sim_p_values", [0.9, 0.9]),
    ("counter_experiment", "dark_only_quantile", 0),
    ("counter_experiment", "dark_only_quantile", 5),
    ("counter_experiment", "outlier_scale_factor", 1),
    ("counter_experiment", "calibration_sizes", [16, 32, 64, 128]),
    ("counter_experiment", "outlier_count", 17),
    ("counter_experiment", "n_repeats", 1),
    ("benchmark_t4", "calibration_sizes_N", [8, 512]),
    ("benchmark_t4", "inference_sizes_M", [200, 0]),
    ("benchmark_t4", "blas_threads", 0),
    ("benchmark_t4", "timing_warmup_runs", -1),
    ("benchmark_t4", "timing_repeat_runs", 1),
])
def test_tu_choi_gia_tri_sai(config, section, key, value):
    config[section][key] = value
    with pytest.raises(LoiCauHinh, match=section):
        kiem_tra_cau_hinh(config)


@pytest.mark.parametrize("bad_path", [
    "", ".", "/tmp/ket_qua.csv", "C:/tmp/ket_qua.csv", "C:ket_qua.csv",
    r"C:\tmp\ket_qua.csv", "../ket_qua.csv", "results/../ket_qua.csv",
    "results//ket_qua.csv", "results/ket_qua.txt", "data/ket_qua.csv", 42,
])
def test_duong_dan_khong_hop_le(config, bad_path):
    config["paths"]["main_csv"] = bad_path
    with pytest.raises(LoiCauHinh, match="paths.main_csv"):
        kiem_tra_cau_hinh(config)


def test_duong_dan_trung(config):
    config["paths"]["logs_dir"] = config["paths"]["tables_dir"]
    with pytest.raises(LoiCauHinh, match="paths"):
        kiem_tra_cau_hinh(config)


def test_duong_dan_theo_goc_repo(config, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert doc_cau_hinh() == config
    assert duong_dan(config, "main_csv") == ROOT / "results" / "ket_qua.csv"
    assert duong_dan(config, "main_csv", root=tmp_path) == tmp_path / "results" / "ket_qua.csv"


def test_duong_dan_khoa_khong_ton_tai(config):
    with pytest.raises(LoiCauHinh, match="paths.missing"):
        duong_dan(config, "missing")


def test_duong_dan_symlink_ra_ngoai(config, tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (root / "results").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Hệ thống không cho tạo symlink.")
    with pytest.raises(LoiCauHinh, match="ngoài gốc"):
        duong_dan(config, "main_csv", root=root)


def test_doc_yaml_tuy_chinh(config, tmp_path):
    config["seeds"]["train_seed"] = 123
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert doc_cau_hinh(path) == config


@pytest.mark.parametrize("source", [
    "", "[]", "project: [", "project: {}\nproject: {}",
    "seeds:\n  split_seed: 42\n  split_seed: 43\n",
    "x: !!python/object/apply:os.system ['echo bad']",
    "123: invalid key",
])
def test_yaml_loi(tmp_path, source):
    path = tmp_path / "invalid.yaml"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(LoiCauHinh):
        doc_cau_hinh(path)


def test_khong_ton_tai(tmp_path):
    with pytest.raises(FileNotFoundError):
        doc_cau_hinh(tmp_path / "missing.yaml")


def test_config_khong_phai_mapping():
    with pytest.raises(LoiCauHinh):
        kiem_tra_cau_hinh(None)


def test_duong_dan_config_khong_phai_mapping():
    with pytest.raises(LoiCauHinh):
        duong_dan(None, "main_csv")


@pytest.mark.parametrize("key", ["calibration_sizes_N", "inference_sizes_M"])
@pytest.mark.parametrize("sizes", [[], [8], [8, 16], [8, 16, 32]])
def test_benchmark_phai_du_bon_kich_co(config, key, sizes):
    config["benchmark_t4"][key] = sizes
    with pytest.raises(LoiCauHinh, match=fr"benchmark_t4\.{key}.*4 kích cỡ"):
        kiem_tra_cau_hinh(config)


def test_benchmark_bon_kich_co_hop_le(config):
    config["benchmark_t4"]["calibration_sizes_N"] = [8, 16, 32, 64]
    config["benchmark_t4"]["inference_sizes_M"] = [50, 100, 200, 400]
    assert kiem_tra_cau_hinh(config) is config


def test_chu_so_huu_phuong_an_thua(config):
    config["project"]["owners"]["INT4"] = "Nguoi khac"
    with pytest.raises(LoiCauHinh, match="project.owners"):
        kiem_tra_cau_hinh(config)


@pytest.mark.parametrize("key,path", [
    ("processed_dir", "data/raw/processed"),
    ("logs_dir", "results/tables/logs"),
    ("models_dir", "results/figures/models"),
    ("checkpoint_fp32", "data/processed/digits.npz"),
    ("main_csv", "results/output.csv"),
])
def test_loi_xung_dot_duong_dan(config, key, path):
    config["paths"][key] = path
    if key == "main_csv":
        config["paths"]["logs_dir"] = path + "/logs"
    with pytest.raises(LoiCauHinh, match="paths"):
        kiem_tra_cau_hinh(config)
