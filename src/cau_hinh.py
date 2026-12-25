"""Đọc, kiểm tra và giải quyết đường dẫn config.yaml của đề tài A4."""

from __future__ import annotations

import math
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
MODES = ("FP32", "FP16", "INT8_sym", "UINT8_asym")
DIGITS_SIZE = 1797
# Chỉ khai báo backend đã được cả INT8 và UINT8 hỗ trợ trong run_all.
BACKEND_8_BIT = "qdq_fp32"
BENCHMARK_DEVICE = "cpu"


class LoiCauHinh(ValueError):
    """Cấu hình thiếu trường, sai kiểu hoặc có giá trị không hợp lệ."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """Không cho YAML âm thầm ghi đè một khóa đã khai báo."""

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise LoiCauHinh("Khóa trong YAML phải là chuỗi.")
            if key in mapping:
                raise LoiCauHinh(f"Khóa YAML trùng lặp: {key}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _fail(field: str, message: str) -> None:
    raise LoiCauHinh(f"{field}: {message}")


def _mapping(value: Any, field: str) -> dict:
    if not isinstance(value, dict):
        _fail(field, "phải là một bảng ánh xạ")
    return value


def _get(mapping: dict, key: str, parent: str) -> Any:
    if key not in mapping:
        _fail(f"{parent}.{key}", "thiếu trường bắt buộc")
    return mapping[key]


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(field, "phải là chuỗi không rỗng")
    return value


def _integer(value: Any, field: str, minimum: int = 1,
             maximum: int | None = None) -> int:
    if type(value) is not int:
        _fail(field, "phải là số nguyên (không chấp nhận bool)")
    if value < minimum or (maximum is not None and value > maximum):
        _fail(field, f"phải >= {minimum}" + (f" và <= {maximum}" if maximum is not None else ""))
    return value


def _number(value: Any, field: str, minimum: float,
            maximum: float | None = None, *, strict_min: bool = False,
            strict_max: bool = False) -> float:
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        _fail(field, "phải là số hữu hạn")
    if value < minimum or (strict_min and value == minimum):
        _fail(field, f"phải {'>' if strict_min else '>='} {minimum}")
    if maximum is not None and (value > maximum or (strict_max and value == maximum)):
        _fail(field, f"phải {'<' if strict_max else '<='} {maximum}")
    return float(value)


def _exact(value: Any, expected: Any, field: str) -> None:
    if type(value) is not type(expected) or value != expected:
        _fail(field, f"theo thiết kế A4 phải là {expected!r}")


def _sizes(value: Any, field: str, *, maximum: int | None = None,
           min_length: int = 2, multiple: int = 1) -> list[int]:
    if not isinstance(value, list) or len(value) < min_length:
        _fail(field, f"phải là danh sách có ít nhất {min_length} kích cỡ")
    for n in value:
        _integer(n, field, maximum=maximum)
        if n % multiple != 0:
            _fail(field, f"mỗi cỡ phải chia hết cho {multiple}")
    if value != sorted(set(value)):
        _fail(field, "các cỡ phải tăng dần và không trùng")
    return value


def _relative_path(value: Any, field: str) -> PurePosixPath:
    value = _string(value, field)
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if (posix.is_absolute() or windows.drive or windows.root
            or "\\" in value or ":" in value or "\x00" in value or ".." in posix.parts
            or not posix.parts or value != posix.as_posix()):
        _fail(field, "phải là đường dẫn tương đối chuẩn (dùng /), không chứa ..")
    return posix


def _validate_paths(paths: dict) -> None:
    required = (
        "data_dir", "raw_dir", "processed_dir", "checkpoint_fp32",
        "results_dir", "tables_dir", "figures_dir", "logs_dir", "models_dir",
        "checkpoint_fp16", "reference_logits", "main_csv",
    )
    parsed = {k: _relative_path(_get(paths, k, "paths"), f"paths.{k}") for k in required}
    # Cho phép nhóm bổ sung đường dẫn, nhưng vẫn phải là đường dẫn an toàn.
    for key, value in paths.items():
        _relative_path(value, f"paths.{key}")
    parents = {
        "raw_dir": "data_dir", "processed_dir": "data_dir",
        "checkpoint_fp32": "data_dir", "tables_dir": "results_dir",
        "figures_dir": "results_dir", "logs_dir": "results_dir",
        "models_dir": "results_dir", "main_csv": "results_dir",
        "reference_logits": "tables_dir", "checkpoint_fp16": "models_dir",
    }
    for child, parent in parents.items():
        if parsed[child] == parsed[parent] or not parsed[child].is_relative_to(parsed[parent]):
            _fail(f"paths.{child}", f"phải nằm bên trong paths.{parent}")
    if (parsed["data_dir"].is_relative_to(parsed["results_dir"])
            or parsed["results_dir"].is_relative_to(parsed["data_dir"])):
        _fail("paths.data_dir/results_dir", "dữ liệu đầu vào và kết quả phải tách biệt")
    if len(set(parsed.values())) != len(parsed):
        _fail("paths", "các đường dẫn bắt buộc phải khác nhau")
    # Tệp không thể đồng thời là thư mục cha của một đường dẫn khác.
    file_keys = ("checkpoint_fp32", "checkpoint_fp16", "reference_logits", "main_csv")
    for key in file_keys:
        for other, path in parsed.items():
            if other != key and path.is_relative_to(parsed[key]):
                _fail(f"paths.{key}", f"tệp không được là thư mục cha của paths.{other}")
    # Tách các khu vực dữ liệu thô, đã xử lý và các loại sản phẩm đầu ra.
    for siblings in (("raw_dir", "processed_dir"),
                     ("tables_dir", "figures_dir", "logs_dir", "models_dir")):
        for i, left in enumerate(siblings):
            for right in siblings[i + 1:]:
                if (parsed[left].is_relative_to(parsed[right])
                        or parsed[right].is_relative_to(parsed[left])):
                    _fail(f"paths.{left}/{right}", "hai thư mục phải tách biệt")
    if parsed["checkpoint_fp32"] == parsed["processed_dir"] / "digits.npz":
        _fail("paths.checkpoint_fp32", "không được trùng tệp dữ liệu digits.npz")
    for key, suffix in (("checkpoint_fp32", ".npz"), ("checkpoint_fp16", ".npz"),
                        ("reference_logits", ".npz"), ("main_csv", ".csv")):
        if parsed[key].suffix.lower() != suffix:
            _fail(f"paths.{key}", f"phải có đuôi {suffix}")


def kiem_tra_cau_hinh(config: dict) -> dict:
    """Kiểm tra tính hợp lệ và quan hệ chéo; trả lại cấu hình, không sửa dữ liệu.

    Không kiểm tra sự tồn tại của tệp kết quả: chúng có thể chưa được sinh.
    Ném LoiCauHinh với tên trường khi có lỗi.
    """
    config = _mapping(config, "config")
    sections = ("project", "paths", "seeds", "data", "model", "quantization",
                "experiment", "uncertainty", "counter_experiment", "benchmark_t4")
    groups = {name: _mapping(_get(config, name, "config"), name) for name in sections}

    def read(section, key):
        return _get(groups[section], key, section)

    # Thông tin dự án và chủ sở hữu từng phương án.
    for key in ("group_id", "topic_name"):
        _string(read("project", key), f"project.{key}")
    _exact(read("project", "topic_id"), "A4", "project.topic_id")
    owners = _mapping(read("project", "owners"), "project.owners")
    for mode in MODES:
        _string(_get(owners, mode, "project.owners"), f"project.owners.{mode}")
    if set(owners) != set(MODES):
        _fail("project.owners", "chỉ khai báo đúng bốn phương án của đề tài")

    _validate_paths(groups["paths"])
    # sklearn sử dụng seed uint32; seed 0 hợp lệ.
    for key in ("split_seed", "train_seed", "calibration_seed",
                "coverage_sim_seed", "counter_exp_seed"):
        _integer(read("seeds", key), f"seeds.{key}", 0, 2**32 - 1)

    # load_digits có đúng 1797 ảnh; ba tập không giao nhau và dùng hết dữ liệu.
    d = "data"
    _exact(read(d, "dataset_name"), "sklearn_digits", "data.dataset_name")
    _number(read(d, "scale_divisor"), "data.scale_divisor", 0, strict_min=True)
    split_stratified = read(d, "stratify_split")
    if type(split_stratified) is not bool:
        _fail("data.stratify_split", "phải là bool")
    train, cal, test = [
        _integer(read(d, key), f"data.{key}", 10 if split_stratified else 1)
        for key in ("train_size", "cal_size", "test_size")
    ]
    if train + cal + test != DIGITS_SIZE:
        _fail("data.train_size/cal_size/test_size", f"tổng phải là {DIGITS_SIZE}")

    # Giữ mô hình đã đăng ký; số vòng huấn luyện vẫn là tham số cấu hình.
    m = "model"
    for key, expected in (
        ("architecture", "MLP_64_64_10"), ("hidden_layer_sizes", [64]),
        ("activation", "relu"), ("solver", "adam"), ("dtype_ref", "float32"),
    ):
        _exact(read(m, key), expected, f"{m}.{key}")
    if any(type(n) is not int for n in read(m, "hidden_layer_sizes")):
        _fail("model.hidden_layer_sizes", "kích cỡ lớp phải là số nguyên")
    _integer(read(m, "max_iter"), "model.max_iter")

    q = "quantization"
    # Đây là ràng buộc với backend đang hiện thực, không phải bộ chọn runtime.
    _exact(read(q, "backend"), BACKEND_8_BIT, f"{q}.backend")
    for key, expected in (
        ("weight_mode", "int8_symmetric_per_tensor"), ("int8_qmin", -127),
        ("int8_qmax", 127), ("uint8_qmin", 0), ("uint8_qmax", 255),
        ("calibration_method", "minmax"),
        ("quantize_layers", ["input", "hidden_relu", "output_logits"]),
    ):
        _exact(read(q, key), expected, f"{q}.{key}")

    e = "experiment"
    bins = _integer(read(e, "brightness_n_bins"), f"{e}.brightness_n_bins", 2, cal)
    strategies = read(e, "sampling_strategies")
    if (not isinstance(strategies, list) or len(strategies) != 2
            or not all(isinstance(s, str) for s in strategies)
            or set(strategies) != {"random", "stratified_brightness"}):
        _fail(f"{e}.sampling_strategies", "cần đúng hai chiến lược random và stratified_brightness")
    # Rút đều từ các nhóm có kích thước gần bằng nhau, không hoàn lại.
    _sizes(read(e, "calibration_sizes"), f"{e}.calibration_sizes",
           maximum=(cal // bins) * bins, multiple=bins)
    _integer(read(e, "n_repeats"), f"{e}.n_repeats", 2)
    _number(read(e, "acc_drop_threshold_pp"), f"{e}.acc_drop_threshold_pp", 0, 100,
            strict_min=True)
    _number(read(e, "target_pass_rate"), f"{e}.target_pass_rate", 0, 1, strict_min=True)

    u = "uncertainty"
    _exact(read(u, "ci_method"), "wilson", f"{u}.ci_method")
    _number(read(u, "confidence_level"), f"{u}.confidence_level", 0, 1,
            strict_min=True, strict_max=True)
    _integer(read(u, "coverage_sim_trials"), f"{u}.coverage_sim_trials", 2)
    probs = read(u, "coverage_sim_p_values")
    if not isinstance(probs, list) or len(probs) < 2:
        _fail(f"{u}.coverage_sim_p_values", "cần ít nhất hai xác suất")
    for p in probs:
        _number(p, f"{u}.coverage_sim_p_values", 0, 1)
    if len(set(probs)) != len(probs):
        _fail(f"{u}.coverage_sim_p_values", "không được trùng xác suất")

    c = "counter_experiment"
    _integer(read(c, "dark_only_quantile"), f"{c}.dark_only_quantile", 1, bins)
    _number(read(c, "outlier_scale_factor"), f"{c}.outlier_scale_factor", 1, strict_min=True)
    counter_sizes = _sizes(read(c, "calibration_sizes"), f"{c}.calibration_sizes",
                           maximum=cal // bins)
    _integer(read(c, "outlier_count"), f"{c}.outlier_count", 1, min(counter_sizes))
    _integer(read(c, "n_repeats"), f"{c}.n_repeats", 2)

    b = "benchmark_t4"
    _exact(read(b, "device"), BENCHMARK_DEVICE, f"{b}.device")
    _sizes(read(b, "calibration_sizes_N"), f"{b}.calibration_sizes_N",
           maximum=cal, min_length=4)
    _sizes(read(b, "inference_sizes_M"), f"{b}.inference_sizes_M", min_length=4)
    _integer(read(b, "blas_threads"), f"{b}.blas_threads")
    _integer(read(b, "timing_warmup_runs"), f"{b}.timing_warmup_runs", 0)
    _integer(read(b, "timing_repeat_runs"), f"{b}.timing_repeat_runs", 2)
    return config


def doc_cau_hinh(path: str | Path = "config.yaml") -> dict:
    """Đọc YAML UTF-8, kiểm tra cấu hình; đường dẫn tương đối tính từ gốc repo."""
    source = Path(path)
    if not source.is_absolute():
        source = ROOT / source
    try:
        with source.open(encoding="utf-8") as f:
            config = yaml.load(f, Loader=_UniqueKeyLoader)
    except (yaml.YAMLError, UnicodeError) as exc:
        raise LoiCauHinh(f"{source.name}: YAML/UTF-8 không hợp lệ") from exc
    return kiem_tra_cau_hinh(config)


def duong_dan(config: dict, key: str, *, root: str | Path = ROOT) -> Path:
    """Lấy Path tuyệt đối khi chạy; config chỉ lưu đường dẫn tương đối."""
    config = _mapping(config, "config")
    paths = _mapping(_get(config, "paths", "config"), "paths")
    relative = _relative_path(_get(paths, key, "paths"), f"paths.{key}")
    base = Path(root).resolve()
    result = (base / relative).resolve()
    if not result.is_relative_to(base):
        _fail(f"paths.{key}", "đường dẫn thực nằm ngoài gốc dự án")
    return result
