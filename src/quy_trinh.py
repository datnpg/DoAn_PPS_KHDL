"""GD06: điều phối A4 bằng các mô-đun đã nghiệm thu, không học lại theo chế độ."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import tracemalloc

import numpy as np
from threadpoolctl import threadpool_limits
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .benchmark_fp import chay_benchmark_fp, tao_lo_benchmark, _moi_truong
from .benchmark_uint8 import dung_luong_uint8, xuat_benchmark_uint8
from .cau_hinh import ROOT, duong_dan, kiem_tra_cau_hinh
from .do_chi_phi import (
    do_dinh_bo_nho, do_thoi_gian_nhieu_phuong_an, dung_luong_tep, tom_tat_thoi_gian,
    uoc_luong_do_doc,
)
from .du_lieu import chuan_bi_du_lieu, luu_du_lieu
from .fp_reference import _luu_csv, danh_gia_logits
from .luong_tu_hoa.fp16 import doc_mo_hinh_fp16, logits_fp16
from .luong_tu_hoa.fp32 import logits_fp32
from .luong_tu_hoa.int8_doi_xung import suy_luan_int8
from .luong_tu_hoa.uint8_bat_doi_xung import hieu_chuan_uint8, suy_luan_uint8
from .mo_hinh import chu_ky_huan_luyen, doc_mo_hinh_fp32, ma_bam_mo_hinh
from .quant_int8 import hieu_chuan_int8, luong_tu_trong_so, luu_trong_so_int8, doc_trong_so_int8
from .thi_nghiem_nghich import chay_thi_nghiem_nghich
from .thong_ke import mo_phong_do_bao_phu_wilson
from .xuat_ket_qua import _ghi_csv, xuat_ket_qua

PHUONG_AN = ("FP32", "FP16", "INT8_sym", "UINT8_asym")
BIT8 = PHUONG_AN[2:]
BACKEND = {"FP32": "numpy_fp32", "FP16": "numpy_fp16",
           "INT8_sym": "qdq_fp32", "UINT8_asym": "qdq_fp32"}
COT_LOI = ("ty_le_cat_bien", "mae_cat_bien", "mae_lam_tron",
           "mse_cat_bien", "mse_lam_tron")


def rut_mau_chung(X_cal, N, chien_luoc, rng, bins):
    """Rút chỉ số vị trí trong cal, không hoàn lại; mỗi nhóm sáng nhận N/bins."""
    if (type(N) is not int or N < 1 or N > len(X_cal)
            or type(bins) is not int or not 1 <= bins <= len(X_cal)):
        raise ValueError("N hoặc số nhóm không hợp lệ.")
    if chien_luoc == "random":
        return rng.choice(len(X_cal), N, replace=False)
    if chien_luoc != "stratified_brightness" or N % bins:
        raise ValueError("Chiến lược hoặc kích cỡ phân tầng không hợp lệ.")
    order = np.argsort(X_cal.mean(axis=1, dtype=np.float64), kind="stable")
    groups = np.array_split(order, bins)
    k = N // bins
    if any(len(g) < k for g in groups):
        raise ValueError("Không đủ ảnh trong nhóm sáng.")
    return rng.permutation(np.concatenate([rng.choice(g, k, replace=False) for g in groups]))


def _mien(model, X_cal, config, mode):
    # Cùng định nghĩa tensor FP32 MinMax như TD/DH; chỉ dùng cal.
    kich_hoat = model.kich_hoat(X_cal)
    if mode == "INT8_sym":
        return {key: hieu_chuan_int8(kich_hoat[key], config)
                for key in config["quantization"]["quantize_layers"]}
    if mode == "UINT8_asym":
        return hieu_chuan_uint8(kich_hoat, config)
    raise ValueError("Chỉ hiệu chuẩn hai phương án 8 bit.")


def _tham_so(mien, mode, config):
    layers = config["quantization"]["quantize_layers"]
    rows = {}
    for key in layers:
        m = mien[key]
        lo, hi, zp = (-m.bien, m.bien, 0) if mode == "INT8_sym" else (
            m.can_duoi, m.can_tren, m.zero_point)
        for field, value in (("nho_nhat", m.nho_nhat), ("lon_nhat", m.lon_nhat),
                             ("scale", m.scale), ("zero_point", zp),
                             ("can_duoi", lo), ("can_tren", hi)):
            rows[f"{key}_{field}"] = value
    return rows


def _luu_activation(path, mien, mode, config, source, weights_sha):
    """Tệp tham số kích hoạt đi kèm trọng số dùng chung; NPZ không nén."""
    layers = config["quantization"]["quantize_layers"]
    p = _tham_so(mien, mode, config)
    a = {field: np.array([p[f"{key}_{field}"] for key in layers],
                        dtype=np.int64 if field == "zero_point" else np.float64)
         for field in ("nho_nhat", "lon_nhat", "scale", "zero_point", "can_duoi", "can_tren")}
    np.savez(path, layers=np.array(layers), mode=mode, backend=BACKEND[mode],
             source_model_sha256=source, weights_sha256=weights_sha, **a)
    return dung_luong_tep(path)


def _suy_luan(mode, X, weights, mien):
    if mode == "INT8_sym":
        return suy_luan_int8(X, weights, mien)
    if mode == "UINT8_asym":
        return suy_luan_uint8(X, weights, mien, backend="qdq_fp32")
    raise ValueError("Sai phương án 8 bit.")


def _ve_t4(path, summaries, fits, *, metric="time_median_s",
           ylabel="Thời gian trung vị (giây)"):
    fig = Figure(figsize=(10, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    for ax, kind, xlabel in zip(fig.subplots(1, 2), ("inference", "calibration"),
                                ("M (ảnh suy luận)", "N (ảnh hiệu chuẩn)"), strict=True):
        for fit in fits:
            if fit["benchmark_type"] != kind:
                continue
            pa = fit["phuong_an"]
            rows = [r for r in summaries if r["benchmark_type"] == kind
                    and r["phuong_an"] == pa]
            x = np.array([r["kich_co"] for r in rows])
            y = np.array([r[metric] for r in rows])
            line, = ax.loglog(x, y, "o", label=pa)
            ax.loglog(x, np.exp(fit["intercept"] + fit["slope"] * np.log(x)),
                      "--", color=line.get_color())
        ax.set_xticks(x, labels=[str(v) for v in x])
        ax.set(xlabel=xlabel, ylabel=ylabel,
               title="Suy luận" if kind == "inference" else "Hiệu chuẩn")
        ax.grid(True, which="both", alpha=.25)
        ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    fig.clear()


def _benchmark(config, root, model, model16, weights, data, source, weights_sha):
    """So sánh 4 phương án cùng một lần đo; 8 bit khóa miền ở N lớn nhất đã cấu hình."""
    b = config["benchmark_t4"]
    if min(len(b["calibration_sizes_N"]), len(b["inference_sizes_M"])) < 4:
        raise ValueError("T4 cần ít nhất 4 kích cỡ cho mỗi phép quét.")
    X, cal = data["X_test"], data["X_cal"]
    e = config["experiment"]
    seed = config["seeds"]["calibration_seed"]
    N_ref = max(e["calibration_sizes"])
    idx = rut_mau_chung(cal, N_ref, "random", np.random.default_rng([seed, N_ref, 0, e["sampling_strategies"].index("random")]),
                        e["brightness_n_bins"])
    sample = cal[idx]
    with threadpool_limits(limits=b["blas_threads"]):
        domains = {pa: _mien(model, sample, config, pa) for pa in BIT8}
    raw, summary, fits, peaks = [], [], [], []
    test_sha = sha256(X.tobytes()).hexdigest()
    batch_hashes = {"fixed_test": {}, "inference": {}, "calibration": {}}

    def record(kind, batch, funcs, cal_size):
        size = len(batch)
        batch_sha = sha256(batch.tobytes()).hexdigest()
        batch_hashes[kind][size] = batch_sha
        times = do_thoi_gian_nhieu_phuong_an(funcs, config)
        for pa, vals in times.items():
            common = dict(phuong_an=pa, benchmark_type=kind, kich_co=size,
                          backend=BACKEND[pa], calibration_size=cal_size if pa in BIT8 else "",
                          source_model_sha256=source, test_sha256=test_sha, batch_sha256=batch_sha)
            for r, t in enumerate(vals, 1):
                raw.append(dict(common, repeat_id=r, thoi_gian_s=t))
            summary.append(dict(common, **tom_tat_thoi_gian(vals)))
            if kind != "fixed_test":
                # Đo lại đúng hàm và lô vừa tính giờ, trước khi đổi sang cỡ khác.
                with threadpool_limits(limits=b["blas_threads"]):
                    peak = do_dinh_bo_nho(funcs[pa])
                peaks.append(dict(common, timing_kind="peak_traced", bo_nho_byte=peak))

    def inference(batch):
        return {"FP32": lambda: logits_fp32(model, batch),
                "FP16": lambda: logits_fp16(model16, batch),
                **{pa: (lambda pa=pa: _suy_luan(pa, batch, weights, domains[pa]))
                   for pa in BIT8}}

    record("fixed_test", X, inference(X), N_ref)
    for M in sorted(b["inference_sizes_M"]):
        batch = tao_lo_benchmark(X, M)
        record("inference", batch, inference(batch), N_ref)
    for N in sorted(b["calibration_sizes_N"]):
        rng = np.random.default_rng([seed, N, 1, 0])
        sample_n = cal[rng.choice(len(cal), N, replace=False)]
        funcs = {pa: (lambda pa=pa: _mien(model, sample_n, config, pa)) for pa in BIT8}
        record("calibration", sample_n, funcs, N)
    for kind, modes in (("inference", PHUONG_AN), ("calibration", BIT8)):
        for pa in modes:
            rows = [r for r in summary if r["benchmark_type"] == kind and r["phuong_an"] == pa]
            fit = uoc_luong_do_doc([r["kich_co"] for r in rows], [r["time_median_s"] for r in rows])
            fits.append(dict(phuong_an=pa, backend=BACKEND[pa], benchmark_type=kind,
                             theory_time_order=1, **fit))
    memory = [dict(r, peak_traced_bytes=r["bo_nho_byte"]) for r in peaks]
    memory_fits = []
    for kind, modes in (("inference", PHUONG_AN), ("calibration", BIT8)):
        for pa in modes:
            rows = [r for r in memory if r["benchmark_type"] == kind and r["phuong_an"] == pa]
            fit = uoc_luong_do_doc([r["kich_co"] for r in rows],
                                  [r["peak_traced_bytes"] for r in rows])
            memory_fits.append(dict(phuong_an=pa, backend=BACKEND[pa],
                                    benchmark_type=kind, theory_working_memory_order=1,
                                    theory_model_storage_order=0, **fit))
    tables = duong_dan(config, "tables_dir", root=root)
    _luu_csv(tables / "benchmark_all_memory.csv", memory)
    _luu_csv(tables / "benchmark_all_memory_complexity.csv", memory_fits)
    _luu_csv(tables / "benchmark_all_runs.csv", raw)
    _luu_csv(tables / "benchmark_all_summary.csv", summary)
    _luu_csv(tables / "benchmark_all_complexity.csv", fits)
    figures = duong_dan(config, "figures_dir", root=root)
    _ve_t4(figures / "benchmark_all_loglog.png", summary, fits)
    _ve_t4(figures / "benchmark_all_memory_loglog.png", memory, memory_fits,
           metric="peak_traced_bytes", ylabel="Đỉnh cấp phát ghi nhận (byte)")
    models = duong_dan(config, "models_dir", root=root)
    for pa in BIT8:
        path = models / f"activation_{pa}.npz"
        _luu_activation(path, domains[pa], pa, config, source, weights_sha)
    storage = dung_luong_uint8(models, domains["UINT8_asym"], source, weights_sha)
    xuat_benchmark_uint8(tables, figures, summary,
                         [r for r in peaks if r["phuong_an"] == "UINT8_asym"],
                         fits, storage, weights_sha)
    env = _moi_truong(config, source, test_sha)
    env.update(backend=BACKEND, calibration_size_fixed=N_ref,
               benchmark_t4=b, seeds=config["seeds"], weights_sha256=weights_sha,
               batch_sha256=batch_hashes, uint8_storage=storage,
               memory_peak="tracemalloc, 1 lượt riêng mỗi N/M cho từng phương án; không phải RSS.",
               uint8_peak="tracemalloc, 1 lượt riêng sau timing mỗi N/M. "
                          "Có thể bỏ sót cấp phát native hoặc BLAS, không đo RSS.",
               calibration_indices_fixed=data["idx_cal"][idx].tolist(),
               calibration_strategy_fixed="random")
    if any(p["num_threads"] != env["blas_threads_requested"] for p in env["threadpools"]):
        raise RuntimeError("Thread pool không khớp giao thức.")
    logs = duong_dan(config, "logs_dir", root=root)
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "benchmark_all_environment.json").write_text(
        json.dumps(env, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fixed = {r["phuong_an"]: r for r in summary if r["benchmark_type"] == "fixed_test"}
    fixed["UINT8_asym"]["bo_nho_byte"] = storage["model_bytes"]
    return fixed, raw, peaks


def chay_toan_bo(config: dict, *, root: str | Path = ROOT) -> dict:
    """Tái tạo tất cả sản phẩm A4 từ config, checkpoint cố định và mã nguồn."""
    if tracemalloc.is_tracing():
        raise RuntimeError("tracemalloc đang bật bên ngoài. Hãy tắt trước khi tính giờ.")
    # TD05 cung cấp đo sai số dọc đường suy luận; không âm thầm thay bằng
    # sai số tensor tham chiếu nếu nhánh này chưa tích hợp TD05.
    try:
        from .thuc_nghiem import danh_gia_int8
    except ImportError as exc:
        raise RuntimeError("Cần merge TD05 của Tuấn Đạt trước khi chạy GD06.") from exc
    kiem_tra_cau_hinh(config)
    if min(len(config["benchmark_t4"][k]) for k in
           ("calibration_sizes_N", "inference_sizes_M")) < 4:
        raise ValueError("T4 cần ít nhất 4 kích cỡ cho mỗi phép quét.")
    started = perf_counter_ns()
    root = Path(root)
    data = chuan_bi_du_lieu(config)
    # Dừng nếu thiếu checkpoint đối chứng, tránh tự huấn luyện trong benchmark.
    checkpoint = duong_dan(config, "checkpoint_fp32", root=root)
    model = doc_mo_hinh_fp32(checkpoint, chu_ky=chu_ky_huan_luyen(config, data))
    luu_du_lieu(config, root=root)
    source = ma_bam_mo_hinh(model)
    refs = chay_benchmark_fp(config, root=root)
    model16 = doc_mo_hinh_fp16(duong_dan(config, "checkpoint_fp16", root=root), model_fp32=model)
    X, y, cal = (data[k] for k in ("X_test", "y_test", "X_cal"))
    test_sha = sha256(X.tobytes()).hexdigest()
    models = duong_dan(config, "models_dir", root=root)
    models.mkdir(parents=True, exist_ok=True)
    weights_path = models / "weights_int8_shared.npz"
    weights_sha = luu_trong_so_int8(weights_path, luong_tu_trong_so(model.coefs_, model.intercepts_, config))
    weights = doc_trong_so_int8(weights_path, weights_sha)
    weight_bytes = dung_luong_tep(weights_path)
    fixed, benchmark_raw, peaks = _benchmark(
        config, root, model, model16, weights, data, source, weights_sha)
    for r in refs:
        stat = fixed[r["phuong_an"]]
        for k in ("n_timing", "time_mean_s", "time_median_s", "time_std_s", "time_min_s", "time_max_s"):
            r[k] = stat[k]
        r["thoi_gian_s"] = stat["time_median_s"]
        r["timing_kind"] = "median_fixed_benchmark"
    e, seed = config["experiment"], config["seeds"]["calibration_seed"]
    rows = []
    with threadpool_limits(limits=config["benchmark_t4"]["blas_threads"]):
        ref_logits = model.logits(X)
        accuracy_fp32 = float(np.mean(ref_logits.argmax(axis=1) == y))
        with TemporaryDirectory(dir=models) as tmp:
            tmp = Path(tmp)
            def evaluate(pa, sample, wsp, test):
                mien = _mien(model, sample, config, pa)
                t0 = perf_counter_ns()
                logits = _suy_luan(pa, test, wsp, mien)
                duration = (perf_counter_ns() - t0) / 1e9
                if duration <= 0:
                    raise RuntimeError("Đồng hồ không đủ độ phân giải.")
                metrics = danh_gia_logits(logits, ref_logits, y)
                do = _tham_so(mien, pa, config)
                if pa == "INT8_sym":
                    details = danh_gia_int8(model, test, y, wsp, mien)
                    if not np.isclose(details["sai_so"], metrics["sai_so"], rtol=1e-10, atol=1e-12):
                        raise ValueError("Logits và phép đo TD05 không khớp.")
                    for layer, loi in details["sai_so_tung_lop"].items():
                        do.update({f"{layer}_{k}": loi[k] for k in COT_LOI})
                else:
                    actual = suy_luan_uint8(test, wsp, mien, backend="qdq_fp32", so_do=do)
                    if not np.array_equal(actual, logits):
                        raise ValueError("Logits UINT8 khác khi đo sai số.")
                # Tệp activation đo thực tế, cùng weight file cho cả hai chế độ.
                do.pop("backend", None)
                size = weight_bytes + _luu_activation(tmp / f"{pa}.npz", mien, pa, config, source, weights_sha)
                return dict(**metrics, **do, accuracy_fp32=accuracy_fp32,
                            thoi_gian_s=duration, bo_nho_byte=size,
                            source_model_sha256=source, weights_sha256=weights_sha,
                            test_sha256=test_sha, timing_kind="single_trial",
                            evaluation_size=len(test), backend=BACKEND[pa])

            for strategy_no, strategy in enumerate(e["sampling_strategies"]):
                for N in sorted(e["calibration_sizes"]):
                    for r in range(e["n_repeats"]):
                        rng = np.random.default_rng([seed, N, r, strategy_no])
                        idx = rut_mau_chung(cal, N, strategy, rng, e["brightness_n_bins"])
                        sample = cal[idx]
                        # Một lần rút duy nhất; hai phương án dùng cùng ảnh.
                        common = dict(experiment_type="main", scenario="normal", sampling_strategy=strategy,
                                      calibration_size=N, repeat_id=r, seed=seed,
                                      calibration_indices=",".join(map(str, data["idx_cal"][idx])),
                                      brightness=float(sample.mean(dtype=np.float64)))
                        for pa in (BIT8 if r % 2 == 0 else BIT8[::-1]):
                            rows.append(dict(**evaluate(pa, sample, weights, X), **common, phuong_an=pa))
            counter = chay_thi_nghiem_nghich(config, cal, evaluate, trong_so=weights, x_test=X)
            # DH dùng vị trí trong cal; chuẩn hóa về ID ảnh gốc để bảng thống nhất.
            for row in counter:
                for k in ("calibration_indices", "outlier_indices"):
                    if row.get(k):
                        row[k] = ",".join(str(data["idx_cal"][int(i)]) for i in row[k].split(","))
            rows.extend(counter)
    tables = duong_dan(config, "tables_dir", root=root)
    u = config["uncertainty"]
    sim = []
    for n in sorted({e["n_repeats"], config["counter_experiment"]["n_repeats"]}):
        for p in u["coverage_sim_p_values"]:
            s = config["seeds"]["coverage_sim_seed"]
            sim.append(dict(p_true=p, n=n, trials=u["coverage_sim_trials"],
                            confidence_level=u["confidence_level"], seed=s,
                            coverage=mo_phong_do_bao_phu_wilson(p, n, u["coverage_sim_trials"],
                                                                u["confidence_level"], s)))
    _luu_csv(tables / "wilson_coverage.csv", sim)
    result = xuat_ket_qua(config, [*refs, *rows], root=root)
    if result["thieu"]:
        raise RuntimeError(f"Kết quả chưa đủ: {result['thieu']}.")
    expected = 2 * len(e["sampling_strategies"]) * len(e["calibration_sizes"]) * e["n_repeats"]
    c = config["counter_experiment"]
    expected += 2 * 3 * len(c["calibration_sizes"]) * c["n_repeats"]
    if len(rows) != expected:
        raise RuntimeError("Số lượt 8 bit không khớp cấu hình.")
    # Chỉ nối timing và peak sau khi tổng hợp chất lượng để giữ nguyên Wilson.
    reference_by_mode = {r["phuong_an"]: r for r in refs}
    N_ref = max(e["calibration_sizes"])
    reference_by_mode.update({r["phuong_an"]: r for r in rows
                              if r["experiment_type"] == "main"
                              and r["sampling_strategy"] == "random"
                              and r["calibration_size"] == N_ref and r["repeat_id"] == 0})
    if reference_by_mode["UINT8_asym"]["bo_nho_byte"] != fixed["UINT8_asym"]["bo_nho_byte"]:
        raise ValueError("Dung lượng UINT8 khác lượt random đối chứng tại N_ref.")
    bench_rows = []
    for raw in [*benchmark_raw, *peaks]:
        pa, kind = raw["phuong_an"], raw["benchmark_type"]
        ref = reference_by_mode[pa]
        model_bytes = ref["bo_nho_byte"] if kind != "calibration" else ""
        d = dict(raw, experiment_type="benchmark", scenario=kind,
                 bai_toan=config["data"]["dataset_name"],
                 ghi_chu=config["project"]["owners"][pa],
                 timing_kind=raw.get("timing_kind", "benchmark_repeat"),
                 weights_sha256=ref["weights_sha256"],
                 bo_nho_byte=raw.get("bo_nho_byte", model_bytes),
                 sai_so=ref["sai_so"] if kind == "fixed_test" else "",
                 accuracy=ref["accuracy"] if kind == "fixed_test" else "",
                 acc_drop_pp=ref["acc_drop_pp"] if kind == "fixed_test" else "",
                 seed=seed if pa in BIT8 else "",
                 sampling_strategy="random" if pa in BIT8 else "")
        bench_rows.append(d)
    with result["main_csv"].open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        quality_rows, columns = list(reader), tuple(reader.fieldnames)
    _ghi_csv(result["main_csv"], [*quality_rows, *bench_rows], columns)
    logs = duong_dan(config, "logs_dir", root=root)
    metadata = dict(status="complete", main_rows=len(quality_rows) + len(bench_rows),
                    quality_rows=len(quality_rows), benchmark_rows=len(bench_rows),
                    timing_rows=len(benchmark_raw), peak_rows=len(peaks),
                    source_model_sha256=source, weights_sha256=weights_sha,
                    test_sha256=test_sha, elapsed_s=(perf_counter_ns() - started) / 1e9,
                    config=config)
    (logs / "run_all.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    return {**result, **metadata}
