"""DH11: tổng hợp chi phí UINT8 từ đúng các lượt đo chung của GD06."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .do_chi_phi import dung_luong_tep, uoc_luong_do_doc
from .fp_reference import _luu_csv
from .quant_int8 import doc_trong_so_int8


def dung_luong_uint8(models, mien, source, weights_sha):
    """Kiểm tra hai tệp dùng để suy luận với miền cố định trước khi cộng byte."""
    weights = models / "weights_int8_shared.npz"
    activation = models / "activation_UINT8_asym.npz"
    doc_trong_so_int8(weights, weights_sha)
    expected = dict(mode="UINT8_asym", backend="qdq_fp32", layers=list(mien),
                    source_model_sha256=source, weights_sha256=weights_sha)
    for key in ("scale", "zero_point", "nho_nhat", "lon_nhat", "can_duoi", "can_tren"):
        expected[key] = [getattr(m, key) for m in mien.values()]
    with np.load(activation, allow_pickle=False) as saved:
        for key, value in expected.items():
            if key not in saved or not np.array_equal(saved[key], value):
                raise ValueError(f"Tham số UINT8 không khớp miền cố định: {key}")
        if saved["scale"].dtype != np.float64 or saved["zero_point"].dtype != np.int64:
            raise ValueError("Sai kiểu scale hoặc zero_point UINT8.")
    w = dung_luong_tep(weights)
    a = dung_luong_tep(activation)
    return dict(weights_bytes=w, activation_bytes=a, model_bytes=w + a)


def _hoi_quy(rows, fits):
    """Dùng lại hai hồi quy thời gian, chỉ khớp thêm hai đường bộ nhớ."""
    result = []
    for kind in ("calibration", "inference"):
        group = [r for r in rows if r["benchmark_type"] == kind]
        time_fit = next(f for f in fits if f["phuong_an"] == "UINT8_asym"
                        and f["benchmark_type"] == kind)
        memory_fit = uoc_luong_do_doc([r["kich_co"] for r in group],
                                      [r["peak_traced_bytes"] for r in group])
        for metric, fit in (("time_median_s", time_fit), ("peak_traced_bytes", memory_fit)):
            result.append(dict(phuong_an="UINT8_asym", backend=time_fit["backend"],
                               benchmark_type=kind, metric=metric,
                               theory_order_fixed_network=1, theory_model_storage_order=0,
                               slope=fit["slope"], intercept=fit["intercept"],
                               r2=fit["r2"], n_sizes=fit["n_sizes"]))
    return result


def _ve_loglog(path, rows, fits):
    fig = Figure(figsize=(11, 7), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle("UINT8 bất đối xứng · QDQ trên CPU", fontsize=16)
    for ax, fit in zip(fig.subplots(2, 2).flat, fits, strict=True):
        kind, metric = fit["benchmark_type"], fit["metric"]
        group = [r for r in rows if r["benchmark_type"] == kind]
        x = np.array([r["kich_co"] for r in group])
        y = np.array([r[metric] for r in group])
        predicted = np.exp(fit["intercept"] + fit["slope"] * np.log(x))
        # CSV lưu giây và byte. Đổi cả điểm lẫn đường khớp sang ms và KiB.
        timing = metric == "time_median_s"
        factor = 1000 if timing else 1 / 1024
        ax.loglog(x, y * factor, "o", color="#086c74", label="Đo thực tế")
        ax.loglog(x, predicted * factor, "--", color="#ac4717",
                  label=f"Độ dốc p = {fit['slope']:.3f}")
        ax.set_xticks(x, labels=[str(v) for v in x])
        ax.set_xlabel("N (ảnh hiệu chuẩn)" if kind == "calibration" else "M (ảnh suy luận)")
        ax.set_ylabel("Thời gian trung vị (ms)" if timing else "Đỉnh tracemalloc (KiB)")
        ax.grid(True, which="both", alpha=.2)
        ax.legend(fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    fig.clear()


def xuat_benchmark_uint8(tables, figures, summary, peaks, fits, storage, weights_sha):
    """Ghép theo cả trục và cỡ vì N và M có thể bằng nhau."""
    by_size = {(p["benchmark_type"], p["kich_co"]): p["bo_nho_byte"] for p in peaks}
    rows = []
    for r in summary:
        kind = r["benchmark_type"]
        if r["phuong_an"] == "UINT8_asym" and kind != "fixed_test":
            peak = by_size[kind, r["kich_co"]]
            rows.append(dict(r, peak_traced_bytes=peak, n_peak=1,
                             weights_sha256=weights_sha, **storage))
    complexity = _hoi_quy(rows, fits)
    _luu_csv(tables / "uint8_benchmark_summary.csv", rows)
    _luu_csv(tables / "uint8_complexity.csv", complexity)
    _ve_loglog(figures / "uint8_benchmark_loglog.png", rows, complexity)
