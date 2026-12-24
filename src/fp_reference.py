"""Thực nghiệm GD04: FP32 và FP16 trên đúng một checkpoint, một tập test."""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from threadpoolctl import threadpool_limits

from .cau_hinh import duong_dan, kiem_tra_cau_hinh
from .du_lieu import chuan_bi_du_lieu
from .do_sai_so import (
    tinh_do_giam_accuracy, tinh_mae, tinh_rmse, tinh_sai_so_l2,
    tinh_sai_so_tuong_doi, tinh_sai_so_tuyet_doi_lon_nhat,
)
from .luong_tu_hoa.fp16 import (
    chuyen_mo_hinh_fp16, doc_mo_hinh_fp16, luu_mo_hinh_fp16, ma_bam_fp16,
    logits_fp16, tach_sai_so_fp16,
)
from .luong_tu_hoa.fp32 import logits_fp32
from .mo_hinh import (
    _luu_npz, chu_ky_huan_luyen, doc_mo_hinh_fp32, ma_bam_mo_hinh,
)


def danh_gia_logits(logits: np.ndarray, reference: np.ndarray,
                   y: np.ndarray) -> dict:
    """Đo accuracy, điểm phần trăm suy giảm và sai số logits trước softmax."""
    if (not isinstance(logits, np.ndarray) or not isinstance(reference, np.ndarray)
            or logits.dtype not in (np.float16, np.float32)
            or reference.dtype != np.float32 or logits.ndim != 2
            or logits.shape != reference.shape or logits.shape[1] != 10
            or not logits.shape[0] or not np.isfinite(logits).all()
            or not np.isfinite(reference).all()
            or not isinstance(y, np.ndarray) or y.shape != (logits.shape[0],)
            or y.dtype.kind not in "iu" or np.any((y < 0) | (y > 9))):
        raise ValueError("Logits và nhãn phải hữu hạn, cùng thứ tự và đúng hình dạng.")
    pred = np.argmax(logits, axis=1)
    pred_ref = np.argmax(reference, axis=1)
    accuracy = float(np.mean(pred == y))
    acc_ref = float(np.mean(pred_ref == y))
    l2 = tinh_sai_so_l2(reference, logits)
    # Khi reference toàn 0 mà sai số khác 0, tỷ lệ không xác định.
    relative = (tinh_sai_so_tuong_doi(reference, logits)
                if np.any(reference) or l2 == 0 else None)
    return {
        "accuracy": accuracy,
        "acc_drop_pp": tinh_do_giam_accuracy(acc_ref, accuracy),
        "sai_so": l2,
        "relative_l2": relative,
        "mae": tinh_mae(reference, logits),
        "rmse": tinh_rmse(reference, logits),
        "max_abs_error": tinh_sai_so_tuyet_doi_lon_nhat(reference, logits),
        "agreement": float(np.mean(pred == pred_ref)),
    }


def _bang_chuyen_doi(model, X: np.ndarray) -> list[dict]:
    """Sai số chuyển FP32 -> FP16 tại 4 tensor tham số và 3 kích hoạt chuẩn.

    Không cộng các sai số cục bộ này thành sai số logits cuối: lan truyền
    qua phép nhân, cộng và ReLU còn tạo ra sai số số học.
    """
    tensors = {}
    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_, strict=True)):
        tensors.update({f"w_{i}": w, f"b_{i}": b})
    tensors.update(model.kich_hoat(X))
    fields = ("so_phan_tu", "so_phan_tu_cat_bien", "ty_le_cat_bien",
              "l2_cat_bien", "l2_lam_tron", "l2_tong",
              "mae_cat_bien", "mae_lam_tron", "mse_cat_bien", "mse_lam_tron")
    rows = []
    for name, tensor in tensors.items():
        metrics = tach_sai_so_fp16(tensor)
        rows.append({
            "tensor": name, "min": float(tensor.min()), "max": float(tensor.max()),
            "dtype_source": "float32", "dtype_target": "float16",
            **{key: metrics[key] for key in fields},
        })
    return rows


def _luu_csv(tep: Path, rows: list[dict]) -> None:
    tep.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                            dir=tep.parent, delete=False) as stream:
        tam = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            stream.close()
            tam.replace(tep)
        finally:
            stream.close()
            tam.unlink(missing_ok=True)


def chay_fp16(config: dict, *, root: str | Path | None = None) -> list[dict]:
    """Đọc checkpoint GD03, chuyển FP16 và xuất dữ liệu đánh giá; không fit."""
    kiem_tra_cau_hinh(config)
    paths = {"root": root} if root is not None else {}
    data = chuan_bi_du_lieu(config)
    fp32_path = duong_dan(config, "checkpoint_fp32", **paths)
    fp16_path = duong_dan(config, "checkpoint_fp16", **paths)
    tables = duong_dan(config, "tables_dir", **paths)
    ref_path = duong_dan(config, "reference_logits", **paths)
    if not fp32_path.is_file():
        raise FileNotFoundError("Chưa có checkpoint FP32; hoàn thành GD03 trước.")
    original = doc_mo_hinh_fp32(fp32_path, chu_ky=chu_ky_huan_luyen(config, data))
    luu_mo_hinh_fp16(fp16_path, chuyen_mo_hinh_fp16(original))
    model16 = doc_mo_hinh_fp16(fp16_path, model_fp32=original)
    X, y, idx = (data[k] for k in ("X_test", "y_test", "idx_test"))
    with threadpool_limits(limits=config["benchmark_t4"]["blas_threads"]):
        reference = logits_fp32(original, X)
        estimate = logits_fp16(model16, X)
        conversion = _bang_chuyen_doi(original, X)

    # Tái sinh logits chuẩn từ chính cùng checkpoint và test, giữ nguyên schema GD03.
    source = ma_bam_mo_hinh(original)
    _luu_npz(ref_path, logits=reference, y_test=y, idx_test=idx,
             accuracy=np.float64(np.mean(np.argmax(reference, axis=1) == y)),
             model_sha256=source)
    _luu_npz(tables / "fp16_logits.npz", logits=estimate, y_test=y, idx_test=idx,
             accuracy=np.float64(np.mean(np.argmax(estimate, axis=1) == y)),
             source_model_sha256=source, model_sha256=ma_bam_fp16(model16))

    rows = []
    for mode, output, path in (("FP32", reference, fp32_path),
                               ("FP16", estimate, fp16_path)):
        metrics = danh_gia_logits(output, reference, y)
        rows.append({
            "phuong_an": mode, "bai_toan": config["data"]["dataset_name"],
            "kich_co": len(y), "sai_so": metrics.pop("sai_so"),
            "thoi_gian_s": "",  # Đo thời gian ở GD05, không điền số giả.
            "bo_nho_byte": path.stat().st_size,
            "ghi_chu": config["project"]["owners"][mode],
            **metrics, "model_sha256": source if mode == "FP32" else ma_bam_fp16(model16),
            "source_model_sha256": source,
        })
    _luu_csv(tables / "fp16_summary.csv", rows)
    _luu_csv(tables / "fp16_conversion.csv", conversion)
    return rows
