"""GD05: đo FP32/FP16 cùng giao thức CPU, lưu toàn bộ lượt đo."""

from hashlib import sha256
import json
import os
from pathlib import Path
import platform

import numpy as np
import sklearn
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from threadpoolctl import threadpool_info, threadpool_limits

from .cau_hinh import duong_dan, kiem_tra_cau_hinh
from .do_chi_phi import (
    do_thoi_gian_nhieu_phuong_an, dung_luong_tep, tom_tat_thoi_gian,
    uoc_luong_do_doc,
)
from .du_lieu import chuan_bi_du_lieu
from .fp_reference import _luu_csv, chay_fp16
from .luong_tu_hoa.fp16 import doc_mo_hinh_fp16, logits_fp16
from .luong_tu_hoa.fp32 import logits_fp32
from .mo_hinh import chu_ky_huan_luyen, doc_mo_hinh_fp32


def tao_lo_benchmark(X: np.ndarray, M: int) -> np.ndarray:
    """Lặp tuần hoàn hàng test theo đúng thứ tự, chỉ để đo chi phí.

    Không tạo thêm mẫu độc lập, không lấy accuracy/CI từ các lô lặp.
    """
    if (not isinstance(X, np.ndarray) or X.ndim != 2 or X.shape[1] != 64
            or not len(X) or X.dtype != np.float32 or not np.isfinite(X).all()
            or type(M) is not int or M < 1):
        raise ValueError("Tập test FP32 hoặc kích cỡ lô không hợp lệ.")
    return np.ascontiguousarray(X[np.arange(M) % len(X)])


def _cpu_model() -> str:
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine()


def _moi_truong(config: dict, source: str, test_sha: str) -> dict:
    b = config["benchmark_t4"]
    with threadpool_limits(limits=b["blas_threads"]):
        pools = [{k: d.get(k) for k in
                  ("user_api", "internal_api", "prefix", "version", "num_threads", "architecture")}
                 for d in threadpool_info()]
    return {
        "cpu": _cpu_model(), "logical_cpu_count": os.cpu_count(),
        "cpu_affinity_available": (sorted(os.sched_getaffinity(0))
                                   if hasattr(os, "sched_getaffinity") else None),
        "platform": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        "blas_threads_requested": b["blas_threads"], "threadpools": pools,
        "warmup_runs": b["timing_warmup_runs"], "repeat_runs": b["timing_repeat_runs"],
        "inference_sizes_M": b["inference_sizes_M"], "test_size": config["data"]["test_size"],
        "source_model_sha256": source, "test_sha256": test_sha,
        "timer": "perf_counter_ns", "time_unit": "seconds",
        "order": "cyclic rotation, sequential",
        "backend": {"FP32": "numpy_fp32", "FP16": "numpy_fp16"},
        "note": "CPU software inference; no hardware-specific speed claim. "
                "Threadpool limit does not isolate other processes.",
    }


def _ve_loglog(path: Path, summary: list[dict], complexity: list[dict]) -> None:
    """Điểm median đo được và đường OLS trên hai trục log."""
    fig = Figure(figsize=(8, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for fit, color in zip(complexity, ("#2563eb", "#b45309"), strict=True):
        mode = fit["phuong_an"]
        rows = [r for r in summary if r["phuong_an"] == mode
                and r["benchmark_type"] == "size_sweep"]
        x = np.array([r["kich_co"] for r in rows])
        y = np.array([r["time_median_s"] for r in rows])
        ax.loglog(x, y, "o", color=color, label=f"{mode} — đo")
        ax.loglog(x, np.exp(fit["intercept"] + fit["slope"] * np.log(x)),
                  "--", color=color, label=f"{mode} — dốc {fit['slope']:.3f}")
    ax.set_xticks(x, labels=[str(M) for M in x])
    ax.set(xlabel="Kích cỡ lô M (ảnh)", ylabel="Thời gian trung vị (giây)",
           title="Chi phí suy luận theo kích cỡ lô")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def chay_benchmark_fp(config: dict, *, root: str | Path | None = None) -> list[dict]:
    """Trả 2 dòng đối chứng (median test), raw timing và hồi quy ở CSV phụ.

    Không huấn luyện lại, không ghi ket_qua.csv tích hợp của cả nhóm.
    """
    kiem_tra_cau_hinh(config)
    sizes = config["benchmark_t4"]["inference_sizes_M"]
    if len(sizes) < 4:
        raise ValueError("T4 cần ít nhất 4 kích cỡ suy luận.")
    paths = {"root": root} if root is not None else {}
    base = {row["phuong_an"]: row for row in chay_fp16(config, **paths)}
    data = chuan_bi_du_lieu(config)
    p32 = duong_dan(config, "checkpoint_fp32", **paths)
    p16 = duong_dan(config, "checkpoint_fp16", **paths)
    model32 = doc_mo_hinh_fp32(p32, chu_ky=chu_ky_huan_luyen(config, data))
    model16 = doc_mo_hinh_fp16(p16, model_fp32=model32)
    X = data["X_test"]
    test_sha = sha256(X.tobytes()).hexdigest()
    source = base["FP32"]["source_model_sha256"]
    tables = duong_dan(config, "tables_dir", **paths)
    logs = duong_dan(config, "logs_dir", **paths)
    logs.mkdir(parents=True, exist_ok=True)
    env = _moi_truong(config, source, test_sha)
    if any(pool["num_threads"] != env["blas_threads_requested"]
           for pool in env["threadpools"]):
        raise RuntimeError("Không xác minh được số luồng của thread pool.")

    raw, summary, reference = [], [], []

    def measure(batch, kind):
        # Cả hai dùng chính cùng mảng; chuyển dtype đầu vào của FP16
        # nằm trong inference như GD04. Không tính tải file và chuẩn bị lô.
        functions = {"FP32": lambda: logits_fp32(model32, batch),
                     "FP16": lambda: logits_fp16(model16, batch)}
        times = do_thoi_gian_nhieu_phuong_an(functions, config)
        batch_sha = sha256(batch.tobytes()).hexdigest()
        for mode in functions:
            b = base[mode]
            metrics = {
                "phuong_an": mode, "bai_toan": b["bai_toan"],
                "kich_co": len(batch), "sai_so": b["sai_so"] if kind == "fixed_test" else "",
                "bo_nho_byte": dung_luong_tep(p32 if mode == "FP32" else p16),
                "ghi_chu": b["ghi_chu"], "benchmark_type": kind,
                "backend": env["backend"][mode],
                "source_model_sha256": source, "weights_sha256": b["model_sha256"],
                "test_sha256": test_sha, "batch_sha256": batch_sha,
                "accuracy": b["accuracy"] if kind == "fixed_test" else "",
                "acc_drop_pp": b["acc_drop_pp"] if kind == "fixed_test" else "",
            }
            for repeat_id, t in enumerate(times[mode], 1):
                raw.append({**metrics, "repeat_id": repeat_id, "thoi_gian_s": t})
            stat = tom_tat_thoi_gian(times[mode])
            row = {**metrics, **stat, "thoi_gian_s": stat["time_median_s"]}
            summary.append(row)
            if kind == "fixed_test":
                reference.append({**b, **row, "experiment_type": "reference",
                                  "calibration_size": "", "sampling_strategy": ""})

    measure(X, "fixed_test")
    for M in sorted(sizes):
        measure(tao_lo_benchmark(X, M), "size_sweep")

    complexity = []
    for mode in ("FP32", "FP16"):
        rows = [row for row in summary
                if row["phuong_an"] == mode and row["benchmark_type"] == "size_sweep"]
        fit = uoc_luong_do_doc([row["kich_co"] for row in rows],
                                [row["time_median_s"] for row in rows])
        complexity.append({"phuong_an": mode, "backend": env["backend"][mode],
                           "theory_time_order": 1, "theory_working_memory_order": 1, "theory_model_storage_order": 0,
                           **fit, "source_model_sha256": source, "test_sha256": test_sha})
    _luu_csv(tables / "fp_timing_runs.csv", raw)
    _luu_csv(tables / "fp_timing_summary.csv", summary)
    _luu_csv(tables / "fp_complexity.csv", complexity)
    _luu_csv(tables / "fp_benchmark_reference.csv", reference)
    _ve_loglog(duong_dan(config, "figures_dir", **paths) / "fp_benchmark_loglog.png",
               summary, complexity)
    (logs / "fp_benchmark_environment.json").write_text(
        json.dumps(env, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return reference
