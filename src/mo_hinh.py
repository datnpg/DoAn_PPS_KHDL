"""Mô hình FP32 cố định cho mọi phương án số học của đề tài A4."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import sklearn
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from .cau_hinh import duong_dan, kiem_tra_cau_hinh


@dataclass(frozen=True)
class MoHinhFP32:
    """Hai ma trận (đầu vào, đầu ra) và bias theo thứ tự lớp của sklearn."""

    coefs_: tuple[np.ndarray, ...]
    intercepts_: tuple[np.ndarray, ...]

    def __post_init__(self):
        if len(self.coefs_) != 2 or len(self.intercepts_) != 2:
            raise ValueError("MLP cần đúng hai lớp có tham số.")
        weights, biases = [], []
        for w, b, shape in zip(self.coefs_, self.intercepts_,
                               ((64, 64), (64, 10)), strict=True):
            for a, expected, output in ((w, shape, weights),
                                        (b, (shape[1],), biases)):
                a = np.asarray(a)
                if (a.shape != expected or a.dtype != np.float32
                        or not np.isfinite(a).all()):
                    raise ValueError("Tensor FP32 sai hình dạng, dtype hoặc không hữu hạn.")
                a = a.copy()
                a.flags.writeable = False
                output.append(a)
        object.__setattr__(self, "coefs_", tuple(weights))
        object.__setattr__(self, "intercepts_", tuple(biases))

    def logits(self, X: np.ndarray) -> np.ndarray:
        """Tính đầu ra trước softmax, không làm thay đổi checkpoint."""
        return self.kich_hoat(X)["output_logits"]

    def kich_hoat(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Tensor FP32 tại đúng ba vị trí hiệu chuẩn đã đăng ký."""
        X = np.asarray(X)
        if (X.ndim != 2 or X.shape[1] != 64 or X.shape[0] == 0
                or X.dtype != np.float32 or not np.isfinite(X).all()):
            raise ValueError("Đầu vào phải là mảng FP32 hữu hạn (n, 64), n > 0.")
        w1, w2 = self.coefs_
        b1, b2 = self.intercepts_
        with np.errstate(over="ignore", invalid="ignore"):
            hidden = np.maximum(X @ w1 + b1, np.float32(0))
            logits = hidden @ w2 + b2
        if not np.isfinite(hidden).all() or not np.isfinite(logits).all():
            raise ValueError("Kích hoạt FP32 không hữu hạn.")
        return {"input": X, "hidden_relu": hidden, "output_logits": logits}

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Nhãn 0–9: argmax logits tương đương argmax softmax."""
        return np.argmax(self.logits(X), axis=1)


def _kiem_tra_train(config: dict, X: np.ndarray, y: np.ndarray) -> None:
    if (X.shape != (config["data"]["train_size"], 64)
            or X.dtype != np.float32 or not np.isfinite(X).all()):
        raise ValueError("Tập train không khớp kích thước/dtype FP32 trong cấu hình.")
    if (y.shape != (len(X),) or y.dtype.kind not in "iu"
            or not np.array_equal(np.unique(y), np.arange(10))):
        raise ValueError("Tập train phải có đủ mười nhãn nguyên từ 0 đến 9.")


def huan_luyen_fp32(config: dict, du_lieu: dict) -> MoHinhFP32:
    """Fit đúng một MLP, chỉ dùng X_train/y_train; không dò siêu tham số."""
    kiem_tra_cau_hinh(config)
    X, y = du_lieu["X_train"], du_lieu["y_train"]
    _kiem_tra_train(config, X, y)
    m = config["model"]
    clf = MLPClassifier(
        hidden_layer_sizes=tuple(m["hidden_layer_sizes"]),
        activation=m["activation"], solver=m["solver"],
        max_iter=m["max_iter"], random_state=config["seeds"]["train_seed"],
    )
    with threadpool_limits(limits=config["benchmark_t4"]["blas_threads"]):
        clf.fit(X, y)
    return MoHinhFP32(
        tuple(np.asarray(w, dtype=np.float32) for w in clf.coefs_),
        tuple(np.asarray(b, dtype=np.float32) for b in clf.intercepts_),
    )


def _bam_mang(h, a: np.ndarray) -> None:
    """Băm nội dung theo thứ tự và kiểu dữ liệu, không phụ thuộc ZIP."""
    a = np.asarray(a)
    a = a.astype(a.dtype.newbyteorder("<"), copy=False)
    h.update(str(a.dtype).encode("ascii") + b":")
    h.update(str(a.shape).encode("ascii") + b":")
    h.update(a.tobytes(order="C"))


def chu_ky_huan_luyen(config: dict, du_lieu: dict) -> str:
    """Dấu vân tay của tập train, seed, tham số và phiên bản thuật toán."""
    h = sha256(json.dumps({
        "model": config["model"],
        "train_seed": config["seeds"]["train_seed"],
        "blas_threads": config["benchmark_t4"]["blas_threads"],
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
    }, sort_keys=True).encode("utf-8"))
    for key in ("X_train", "y_train", "idx_train"):
        _bam_mang(h, du_lieu[key])
    return h.hexdigest()


def ma_bam_mo_hinh(model: MoHinhFP32) -> str:
    """SHA-256 của toàn bộ tham số FP32 theo thứ tự lớp."""
    h = sha256()
    for w, b in zip(model.coefs_, model.intercepts_, strict=True):
        _bam_mang(h, w)
        _bam_mang(h, b)
    return h.hexdigest()


def _luu_npz(tep: Path, **arrays) -> Path:
    """Chỉ thay tệp đích khi đã ghi thành công, dùng NPZ không nén."""
    tep = Path(tep)
    tep.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=tep.parent, delete=False) as f:
        tam = Path(f.name)
    try:
        with tam.open("wb") as f:
            np.savez(f, **arrays)
        tam.replace(tep)
    finally:
        tam.unlink(missing_ok=True)
    return tep


def luu_mo_hinh_fp32(tep: Path, model: MoHinhFP32, chu_ky: str) -> Path:
    """Lưu hai lớp cùng chữ ký huấn luyện và mã băm tham số."""
    return _luu_npz(
        tep, w_0=model.coefs_[0], b_0=model.intercepts_[0],
        w_1=model.coefs_[1], b_1=model.intercepts_[1],
        train_signature=chu_ky, model_sha256=ma_bam_mo_hinh(model),
    )


def doc_mo_hinh_fp32(tep: Path, *, chu_ky: str | None = None) -> MoHinhFP32:
    """Đọc NPZ an toàn, từ chối checkpoint hỏng hoặc sai chữ ký train."""
    with np.load(tep, allow_pickle=False) as z:
        if set(z.files) != {"w_0", "b_0", "w_1", "b_1",
                            "train_signature", "model_sha256"} or len(z.files) != 6:
            raise ValueError("Cấu trúc checkpoint FP32 không hợp lệ.")
        model = MoHinhFP32((z["w_0"], z["w_1"]), (z["b_0"], z["b_1"]))
        signature, digest = z["train_signature"], z["model_sha256"]
        for value in (signature, digest):
            if (value.shape != () or value.dtype.kind != "U"
                    or len(value.item()) != 64
                    or any(c not in "0123456789abcdef" for c in value.item())):
                raise ValueError("Chữ ký checkpoint không hợp lệ.")
        if digest.item() != ma_bam_mo_hinh(model):
            raise ValueError("Tham số checkpoint đã bị thay đổi.")
        if chu_ky is not None and signature.item() != chu_ky:
            raise ValueError("Checkpoint không khớp tập train/cấu hình; "
                             "hãy dùng đường dẫn checkpoint mới cho thí nghiệm mới.")
    return model


def lay_mo_hinh_co_dinh(config: dict, du_lieu: dict, *,
                       root: str | Path | None = None) -> MoHinhFP32:
    """Chỉ huấn luyện khi chưa có checkpoint; không huấn luyện lại theo phương án."""
    kiem_tra_cau_hinh(config)
    _kiem_tra_train(config, du_lieu["X_train"], du_lieu["y_train"])
    tep = duong_dan(config, "checkpoint_fp32", **({"root": root} if root is not None else {}))
    signature = chu_ky_huan_luyen(config, du_lieu)
    if not tep.exists():
        model = huan_luyen_fp32(config, du_lieu)
        luu_mo_hinh_fp32(tep, model, signature)
    return doc_mo_hinh_fp32(tep, chu_ky=signature)


def luu_logits_chuan(config: dict, model: MoHinhFP32, du_lieu: dict, *,
                    root: str | Path | None = None) -> Path:
    """Ghi logits FP32 và nhãn/thứ tự test để đối chiếu các chế độ số."""
    kiem_tra_cau_hinh(config)
    X, y, idx = (du_lieu[k] for k in ("X_test", "y_test", "idx_test"))
    n = config["data"]["test_size"]
    if (X.shape != (n, 64) or y.shape != (n,) or idx.shape != (n,)
            or y.dtype.kind not in "iu" or idx.dtype.kind not in "iu"
            or np.any((y < 0) | (y > 9)) or len(np.unique(idx)) != n):
        raise ValueError("Tập test không đúng cấu hình hoặc thứ tự chỉ số.")
    with threadpool_limits(limits=config["benchmark_t4"]["blas_threads"]):
        logits = model.logits(X)
    accuracy = float(np.mean(np.argmax(logits, axis=1) == y))
    tep = duong_dan(config, "reference_logits", **({"root": root} if root is not None else {}))
    return _luu_npz(tep, logits=logits, y_test=y, idx_test=idx,
                   accuracy=np.float64(accuracy), model_sha256=ma_bam_mo_hinh(model))
