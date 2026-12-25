"""Giao thức đo CPU dùng chung cho các phương án số học."""

from collections.abc import Callable, Mapping, Sequence
from math import isfinite
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits


def do_thoi_gian_nhieu_phuong_an(
    cac_ham: Mapping[str, Callable[[], object]], config: dict,
) -> dict[str, list[float]]:
    """Warm-up rồi đo tuần tự, luân phiên thứ tự, không chạy song song.

    Mỗi hàm chỉ chứa công việc cần đo. Chuẩn bị dữ liệu, checkpoint,
    hiệu chuẩn (khi đo suy luận), ghi tệp và tổng hợp ở ngoài bộ đếm.
    Đơn vị kết quả là giây, một phần tử cho mỗi lượt đo.
    """
    if not cac_ham or any(not callable(f) for f in cac_ham.values()):
        raise ValueError("Cần ít nhất một hàm đo hợp lệ.")
    b = config["benchmark_t4"]
    threads, warmup, repeats = (b[k] for k in
                                ("blas_threads", "timing_warmup_runs", "timing_repeat_runs"))
    if any(type(v) is not int for v in (threads, warmup, repeats)):
        raise ValueError("Số luồng và số lượt đo phải là số nguyên.")
    if threads < 1 or warmup < 0 or repeats < 2:
        raise ValueError("Cần >=1 luồng, >=0 warm-up và >=2 lần đo.")
    names = tuple(cac_ham)
    times = {name: [] for name in names}

    def thu_tu(i):
        offset = i % len(names)
        return names[offset:] + names[:offset]

    # Giới hạn tất cả thread pool BLAS/OpenMP mà threadpoolctl nhận diện.
    # Context được đặt ngoài bộ đếm, khôi phục cấu hình luồng khi kết thúc.
    with threadpool_limits(limits=threads):
        for i in range(warmup):
            for name in thu_tu(i):
                cac_ham[name]()
        for i in range(repeats):
            for name in thu_tu(i):
                start = perf_counter_ns()
                result = cac_ham[name]()
                elapsed = perf_counter_ns() - start
                if elapsed <= 0:
                    raise RuntimeError("Độ phân giải đồng hồ không đủ cho phép đo.")
                times[name].append(elapsed / 1_000_000_000)
                # Giải phóng kết quả ngoài khoảng thời gian của lượt tiếp theo.
                del result
    return times


def do_thoi_gian(ham: Callable[[], object], config: dict) -> list[float]:
    """Đo một hàm, dùng cùng warm-up, số luồng và số lượt lặp."""
    return do_thoi_gian_nhieu_phuong_an({"phep_do": ham}, config)["phep_do"]


def tom_tat_thoi_gian(times: Sequence[float]) -> dict:
    """Thống kê giây: trung bình, trung vị và độ lệch chuẩn mẫu (ddof=1)."""
    a = np.asarray(times, dtype=np.float64)
    if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("Cần ít nhất hai thời gian dương, hữu hạn.")
    return {
        "n_timing": len(a),
        "time_mean_s": float(a.mean()),
        "time_median_s": float(np.median(a)),
        "time_std_s": float(a.std(ddof=1)),
        "time_min_s": float(a.min()),
        "time_max_s": float(a.max()),
    }


def dung_luong_tep(tep: str | Path) -> int:
    """Số byte trên đĩa của tệp thực tế, không ước tính số tham số."""
    tep = Path(tep)
    if not tep.is_file():
        raise FileNotFoundError(f"Không có tệp mô hình: {tep}")
    return tep.stat().st_size


def uoc_luong_do_doc(kich_co: Sequence[int], thoi_gian: Sequence[float]) -> dict:
    """OLS log(t) = intercept + slope*log(M), dùng ít nhất 4 kích cỡ.

    R² trên thang log-log; None khi mọi giá trị log(t) bằng nhau.
    """
    x, y = np.asarray(kich_co, dtype=np.float64), np.asarray(thoi_gian, dtype=np.float64)
    if (x.ndim != 1 or y.shape != x.shape or len(x) < 4
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.any(x <= 0) or np.any(y <= 0)
            or np.any(x != np.floor(x)) or len(np.unique(x)) != len(x)):
        raise ValueError("Cần ít nhất 4 kích cỡ nguyên dương phân biệt và thời gian dương.")
    lx, ly = np.log(x), np.log(y)
    dx, dy = lx - lx.mean(), ly - ly.mean()
    slope = float(np.dot(dx, dy) / np.dot(dx, dx))
    intercept = float(ly.mean() - slope * lx.mean())
    ss_total = float(np.dot(dy, dy))
    residual = dy - slope * dx
    r2 = None if ss_total == 0 else float(1 - np.dot(residual, residual) / ss_total)
    if not isfinite(slope) or not isfinite(intercept):
        raise ValueError("Hồi quy không hữu hạn.")
    return {"slope": slope, "intercept": intercept, "r2": r2, "n_sizes": len(x)}
