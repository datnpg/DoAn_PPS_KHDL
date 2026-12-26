"""TD06: benchmark INT8 QDQ trên CPU. Không suy diễn tốc độ phần cứng INT8.

Với kiến trúc và kho ảnh cố định, lượt truyền qua mạng và MinMax có
chi phí tuyến tính theo số ảnh. TD03 còn kiểm tra ID bằng np.unique
(có thể cần sắp xếp) và dựng bảng tra toàn kho. Vì vậy hệ số góc theo
N của toàn hàm có thể khác 1. Bộ nhớ tạm tăng theo số hàng, trong khi
dung lượng mô hình không phụ thuộc kích cỡ lô. Đo bộ nhớ tách khỏi timing.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import tracemalloc

import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info

from .cau_hinh import duong_dan, kiem_tra_cau_hinh
from .do_chi_phi import (do_thoi_gian, dung_luong_tep, tom_tat_thoi_gian,
                         uoc_luong_do_doc)
from .du_lieu import chuan_bi_du_lieu
from .fp_reference import _luu_csv, danh_gia_logits
from .hieu_chuan import hieu_chuan_theo_lop
from .luong_tu_hoa.int8_doi_xung import suy_luan_int8
from .mo_hinh import chu_ky_huan_luyen, doc_mo_hinh_fp32, ma_bam_mo_hinh
from .quant_int8 import (luong_tu_trong_so,
                         luu_trong_so_int8, doc_trong_so_int8)


def _dinh_bo_nho(ham):
    """Đỉnh cấp phát được tracemalloc ghi nhận, không phải RSS của tiến trình."""
    if tracemalloc.is_tracing():
        raise RuntimeError("Hãy chạy riêng TD06 khi tracemalloc chưa bật.")
    tracemalloc.start()
    try:
        ket_qua = ham()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _luu_mo_hinh(tep, mien):
    """NPZ hoàn chỉnh gồm mã INT8, scale trọng số, bias và miền kích hoạt."""
    voi_mien = {}
    with np.load(tep, allow_pickle=False) as weights:
        voi_mien.update(weights)
    for ten, m in mien.items():
        voi_mien["range_" + ten] = np.array([m.nho_nhat, m.lon_nhat])
    dich = tep.with_name("model_int8_qdq.npz")
    np.savez(dich, **voi_mien)
    with np.load(dich, allow_pickle=False) as saved:
        for key, value in voi_mien.items():
            if not np.array_equal(saved[key], value):
                raise ValueError("Sai dữ liệu mô hình INT8 khi đọc lại.")
    return dung_luong_tep(dich)


def _do(ham, config, thong_tin, raw, summary):
    times = do_thoi_gian(ham, config)
    for i, t in enumerate(times, 1):
        raw.append({**thong_tin, "repeat_id": i, "thoi_gian_s": t})
    stats = tom_tat_thoi_gian(times)
    summary.append({**thong_tin, **stats, "thoi_gian_s": stats["time_median_s"],
                    "peak_traced_bytes": _dinh_bo_nho(ham)})


def _hoi_quy(summary):
    rows = []
    for kind in ("calibration", "size_sweep"):
        ds = [r for r in summary if r["benchmark_type"] == kind]
        for metric, order in (("time_median_s", 1), ("peak_traced_bytes", 1)):
            fit = uoc_luong_do_doc([r["kich_co"] for r in ds], [r[metric] for r in ds])
            rows.append({"phuong_an": "INT8_sym", "backend": ds[0]["backend"],
                         "benchmark_type": kind, "metric": metric,
                         "theory_order_fixed_network": order,
                         "theory_model_storage_order": 0, **fit,
                         "source_model_sha256": ds[0]["source_model_sha256"],
                         "test_sha256": ds[0]["test_sha256"]})
    return rows


def chay_benchmark_int8(config: dict, *, root=None) -> dict:
    """Đo N ảnh hiệu chuẩn, M ảnh suy luận và tập test gốc. Trả dòng test."""
    kiem_tra_cau_hinh(config)
    b = config["benchmark_t4"]
    ns, ms = b["calibration_sizes_N"], b["inference_sizes_M"]
    if min(len(ns), len(ms)) < 4:
        raise ValueError("T4 cần ít nhất 4 kích cỡ cho mỗi phép đo.")

    def path(key):
        return duong_dan(config, key, **({} if root is None else {"root": root}))

    data = chuan_bi_du_lieu(config)
    model = doc_mo_hinh_fp32(path("checkpoint_fp32"), chu_ky=chu_ky_huan_luyen(config, data))
    x = data["X_test"]
    seed = config["seeds"]["calibration_seed"]
    ids = np.random.default_rng(seed).permutation(data["idx_cal"])
    lop = luong_tu_trong_so(model.coefs_, model.intercepts_, config)
    tep = path("models_dir") / "weights_int8.npz"
    sha = luu_trong_so_int8(tep, lop)
    lop = doc_trong_so_int8(tep, sha)
    common = {"phuong_an": "INT8_sym", "backend": config["quantization"]["backend"],
              "bai_toan": config["project"]["topic_id"],
              "source_model_sha256": ma_bam_mo_hinh(model),
              "weights_sha256": sha, "test_sha256": sha256(x.tobytes()).hexdigest(),
              "ghi_chu": config["project"]["owners"]["INT8_sym"],
              "calibration_seed": seed, "sampling_strategy": "random"}
    raw, summary = [], []
    with threadpool_limits(limits=b["blas_threads"]):
        pools = threadpool_info()
        if not pools or any(t["num_threads"] != b["blas_threads"] for t in pools):
            raise RuntimeError("Không xác nhận được số luồng CPU.")
        for n in ns:
            chon = ids[:n]
            info = {**common, "benchmark_type": "calibration", "kich_co": n,
                    "calibration_size": n, "batch_sha256": sha256(chon.tobytes()).hexdigest(),
                    "bo_nho_byte": "", "accuracy": "", "acc_drop_pp": "", "sai_so": ""}
            _do(lambda: hieu_chuan_theo_lop(model, data, chon, config),
                config, info, raw, summary)

        # Cố định miền từ N lớn nhất cho toàn bộ phép đo theo M.
        mien = hieu_chuan_theo_lop(model, data, ids[:ns[-1]], config)
        size = _luu_mo_hinh(tep, mien)
        scores = danh_gia_logits(suy_luan_int8(x, lop, mien), model.logits(x), data["y_test"])

        def do_lo(batch, kind):
            info = {**common, "benchmark_type": kind, "kich_co": len(batch),
                    "calibration_size": ns[-1], "batch_sha256": sha256(batch.tobytes()).hexdigest(),
                    "bo_nho_byte": size}
            for key in ("accuracy", "acc_drop_pp", "sai_so"):
                info[key] = scores[key] if kind == "fixed_test" else ""
            _do(lambda: suy_luan_int8(batch, lop, mien), config, info, raw, summary)

        do_lo(x, "fixed_test")
        fixed = summary[-1]
        for m in ms:
            # Cùng thứ tự lặp như GD05, không dùng lô lặp để tính Accuracy.
            do_lo(np.ascontiguousarray(x[np.arange(m) % len(x)]), "size_sweep")

    tables = path("tables_dir")
    _luu_csv(tables / "int8_timing_runs.csv", raw)
    _luu_csv(tables / "int8_timing_summary.csv", summary)
    fits = _hoi_quy(summary)
    _luu_csv(tables / "int8_complexity.csv", fits)
    _ve_do_thi(path("figures_dir") / "int8_benchmark_loglog.png", summary, fits)
    _luu_csv(tables / "int8_benchmark_reference.csv", [fixed])
    env = {**common, **b, "cpu": os.getenv("PROCESSOR_IDENTIFIER") or platform.processor()
           or platform.machine(), "platform": platform.platform(), "python": platform.python_version(),
           "numpy": np.__version__, "threadpools": pools, "calibration_ids": ids[:ns[-1]].tolist(),
           "timer": "perf_counter_ns", "test_size": len(x), "weights_bytes": dung_luong_tep(tep),
           "note": "Software QDQ, FP32 matmul. Peak traced allocations exclude untracked native memory."}
    logs = path("logs_dir")
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "int8_benchmark_environment.json").write_text(
        json.dumps(env, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return fixed


def _ve_do_thi(tep, summary, fits):
    """Vẽ thời gian và bộ nhớ trên hai trục log, tách N và M."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 7), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle("INT8 QDQ trên CPU · Chi phí theo số ảnh", fontsize=16)
    for ax, fit in zip(fig.subplots(2, 2).flat, fits, strict=True):
        kind, key = fit["benchmark_type"], fit["metric"]
        rows = [r for r in summary if r["benchmark_type"] == kind]
        x = np.array([r["kich_co"] for r in rows])
        tg = key == "time_median_s"
        factor = 1000 if tg else 1 / 1024
        y = np.array([r[key] for r in rows]) * factor
        line = np.exp(fit["intercept"] + fit["slope"] * np.log(x)) * factor
        ax.loglog(x, y, "o", color="#047873", label="Đo thực tế")
        ax.loglog(x, line, "--", color="#b34b11", label=f"Độ dốc {fit['slope']:.3f}")
        ax.set_xticks(x, labels=[str(n) for n in x])
        ax.set_xlabel("Số ảnh hiệu chuẩn N" if kind == "calibration" else "Số ảnh suy luận M")
        ax.set_ylabel("Thời gian trung vị (ms)" if tg else "Đỉnh cấp phát theo dõi được (KiB)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9)
    tep.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tep, dpi=150)
