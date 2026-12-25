"""Chuẩn bị một bộ Digits dùng chung cho các phương án A4."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from .cau_hinh import ROOT, duong_dan, kiem_tra_cau_hinh


def chuan_bi_du_lieu(config: dict) -> dict[str, np.ndarray]:
    """Chia theo chỉ số gốc, trả về X, y và idx cho train, cal, test."""
    kiem_tra_cau_hinh(config)
    data = config["data"]
    seed = config["seeds"]["split_seed"]
    pixels, labels = load_digits(return_X_y=True)
    ids = np.arange(len(labels), dtype=np.int64)
    sizes = {name: data[name + "_size"] for name in ("train", "cal", "test")}
    if pixels.shape != (sum(sizes.values()), 64) or labels.shape != (len(pixels),):
        raise ValueError("Kích thước Digits khác cấu hình.")
    if not np.array_equal(np.unique(labels), np.arange(10)):
        raise ValueError("Nhãn Digits phải gồm các chữ số từ 0 đến 9.")
    # Hệ số cố định, không ước lượng thống kê từ tập test.
    with np.errstate(over="ignore", invalid="ignore"):
        x = (pixels / data["scale_divisor"]).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Chuẩn hóa tạo giá trị không hữu hạn.")

    def tach(indices, n):
        strata = labels[indices] if data["stratify_split"] else None
        return train_test_split(indices, train_size=n, random_state=seed,
                                stratify=strata)

    train, remaining = tach(ids, sizes["train"])
    cal, test = tach(remaining, sizes["cal"])
    if not np.array_equal(np.sort(np.concatenate((train, cal, test))), ids):
        raise ValueError("Các tập bị trùng hoặc thiếu chỉ số gốc.")

    result = {}
    seen = set()
    for name, index in (("train", train), ("cal", cal), ("test", test)):
        images = x[index]
        keys = {row.tobytes() for row in images}
        if seen.intersection(keys):
            raise ValueError("Ảnh trùng nội dung giữa các tập.")
        seen.update(keys)
        result["X_" + name] = images
        result["y_" + name] = labels[index].astype(np.int64)
        result["idx_" + name] = index
    return result


def luu_du_lieu(config: dict, *, root: str | Path = ROOT) -> Path:
    """Tạo lại tệp dùng chung, chỉ thay bản cũ khi ghi thành công."""
    arrays = chuan_bi_du_lieu(config)
    folder = duong_dan(config, "processed_dir", root=root)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "digits.npz"
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("wb") as output:
            np.savez_compressed(output, **arrays)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target
