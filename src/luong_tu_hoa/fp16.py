"""FP16 (IEEE binary16) từ một checkpoint FP32, không học lại tham số.

Chính sách chuyển đổi: bão hòa giá trị hữu hạn ngoài miền ±65504,
sau đó NumPy làm tròn thành float16 (gần nhất, hòa chọn chẵn).
Suy luận dùng toán tử NumPy với tensor FP16; không giả định bộ tích
lũy nội bộ của phép nhân ma trận là FP16. Tràn trong phép tính bị báo lỗi.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..do_sai_so import tach_sai_so_luong_tu_hoa, tinh_sai_so_l2
from ..mo_hinh import MoHinhFP32, _bam_mang, _luu_npz, ma_bam_mo_hinh

FP16_MAX = float(np.finfo(np.float16).max)


def _kiem_tra_tensor_fp32(x: np.ndarray) -> np.ndarray:
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
            or x.dtype != np.float32 or not x.size or not np.isfinite(x).all()):
        raise ValueError("Cần tensor FP32 hữu hạn, không rỗng.")
    return x


def chuyen_tensor_fp16(x: np.ndarray) -> np.ndarray:
    """Cắt biên hữu hạn rồi làm tròn thành FP16; không sửa tensor gốc."""
    x = _kiem_tra_tensor_fp32(x)
    with np.errstate(under="ignore"):
        return np.clip(x, -FP16_MAX, FP16_MAX).astype(np.float16)


def tach_sai_so_fp16(x: np.ndarray) -> dict:
    """Đo riêng hai nguồn lỗi chuyển đổi cục bộ trên cùng tensor FP32.

    x -> clip(x) -> FP16(clip(x)). Tính sai số trong FP64;
    sai số dưới chuẩn nhỏ (subnormal/underflow) nằm trong lỗi làm tròn.
    """
    y = chuyen_tensor_fp16(x)
    result = tach_sai_so_luong_tu_hoa(x, y, -FP16_MAX, FP16_MAX)
    result.update({
        "l2_cat_bien": tinh_sai_so_l2(x, result["gia_tri_cat_bien"]),
        "l2_lam_tron": tinh_sai_so_l2(result["gia_tri_cat_bien"], y),
        "l2_tong": tinh_sai_so_l2(x, y),
        "so_phan_tu_cat_bien": int(np.count_nonzero((x < -FP16_MAX) | (x > FP16_MAX))),
        "so_phan_tu": int(x.size),
    })
    return result


def _kiem_tra_ma_bam(value: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("Mã băm SHA-256 không hợp lệ.")
    return value


@dataclass(frozen=True)
class MoHinhFP16:
    """Kiến trúc giống FP32, mọi ma trận và bias lưu bằng float16."""

    coefs_: tuple[np.ndarray, ...]
    intercepts_: tuple[np.ndarray, ...]
    source_model_sha256: str

    def __post_init__(self):
        _kiem_tra_ma_bam(self.source_model_sha256)
        if len(self.coefs_) != 2 or len(self.intercepts_) != 2:
            raise ValueError("MLP cần đúng hai lớp có tham số.")
        weights, biases = [], []
        for w, b, shape in zip(self.coefs_, self.intercepts_,
                               ((64, 64), (64, 10)), strict=True):
            for a, expected, output in ((w, shape, weights),
                                        (b, (shape[1],), biases)):
                a = np.asarray(a)
                if (a.shape != expected or a.dtype != np.float16
                        or not np.isfinite(a).all()):
                    raise ValueError("Tensor FP16 sai hình dạng, dtype hoặc không hữu hạn.")
                a = a.copy()
                a.flags.writeable = False
                output.append(a)
        object.__setattr__(self, "coefs_", tuple(weights))
        object.__setattr__(self, "intercepts_", tuple(biases))

    def kich_hoat(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Chuyển đầu vào FP32 đúng một lần, tính ba tensor FP16."""
        X = _kiem_tra_tensor_fp32(X)
        if X.ndim != 2 or X.shape[1] != 64:
            raise ValueError("Đầu vào cần có hình dạng (n, 64).")
        x = chuyen_tensor_fp16(X)
        w1, w2 = self.coefs_
        b1, b2 = self.intercepts_
        # Mỗi toán tử NumPy trả một tensor float16. Không bỏ qua Inf/NaN.
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            z1 = x @ w1 + b1
            hidden = np.maximum(z1, np.float16(0))
            logits = hidden @ w2 + b2
        for a in (z1, hidden, logits):
            if a.dtype != np.float16 or not np.isfinite(a).all():
                raise FloatingPointError("Phép suy luận FP16 tràn hoặc không hữu hạn.")
        return {"input": x, "hidden_relu": hidden, "output_logits": logits}

    def logits(self, X: np.ndarray) -> np.ndarray:
        """Logits FP16 trước softmax."""
        return self.kich_hoat(X)["output_logits"]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Nhãn dự đoán 0–9."""
        return np.argmax(self.logits(X), axis=1)


def chuyen_mo_hinh_fp16(model: MoHinhFP32) -> MoHinhFP16:
    """Chuyển đúng các tham số của mô hình gốc; không dùng tập train/cal."""
    if not isinstance(model, MoHinhFP32):
        raise ValueError("Cần mô hình FP32 của GD03.")
    return MoHinhFP16(
        tuple(chuyen_tensor_fp16(w) for w in model.coefs_),
        tuple(chuyen_tensor_fp16(b) for b in model.intercepts_),
        ma_bam_mo_hinh(model),
    )


def ma_bam_fp16(model: MoHinhFP16) -> str:
    """Băm tensor FP16 cùng mã băm nguồn FP32, độc lập metadata ZIP."""
    h = sha256(model.source_model_sha256.encode("ascii"))
    for w, b in zip(model.coefs_, model.intercepts_, strict=True):
        _bam_mang(h, w)
        _bam_mang(h, b)
    return h.hexdigest()


def luu_mo_hinh_fp16(tep: Path, model: MoHinhFP16) -> Path:
    """Lưu NPZ không nén, cùng quy ước hai lớp như FP32."""
    return _luu_npz(
        tep, w_0=model.coefs_[0], b_0=model.intercepts_[0],
        w_1=model.coefs_[1], b_1=model.intercepts_[1],
        source_model_sha256=model.source_model_sha256,
        model_sha256=ma_bam_fp16(model),
    )


def doc_mo_hinh_fp16(tep: Path, *,
                     model_fp32: MoHinhFP32 | None = None) -> MoHinhFP16:
    """Kiểm tra cấu trúc, toàn vẹn tham số và nguồn FP32 nếu được truyền."""
    with np.load(tep, allow_pickle=False) as z:
        keys = {"w_0", "b_0", "w_1", "b_1", "source_model_sha256", "model_sha256"}
        if set(z.files) != keys or len(z.files) != len(keys):
            raise ValueError("Cấu trúc checkpoint FP16 không hợp lệ.")
        codes = []
        for key in ("source_model_sha256", "model_sha256"):
            value = z[key]
            if value.shape != () or value.dtype.kind != "U":
                raise ValueError("Mã băm checkpoint FP16 không hợp lệ.")
            codes.append(_kiem_tra_ma_bam(value.item()))
        source, digest = codes
        model = MoHinhFP16((z["w_0"], z["w_1"]), (z["b_0"], z["b_1"]), source)
    if digest != ma_bam_fp16(model):
        raise ValueError("Tham số FP16 đã bị thay đổi.")
    if model_fp32 is not None and digest != ma_bam_fp16(chuyen_mo_hinh_fp16(model_fp32)):
        raise ValueError("Checkpoint FP16 không khớp mô hình nguồn FP32.")
    return model


def logits_fp16(model: MoHinhFP16, X: np.ndarray) -> np.ndarray:
    """Suy luận trên tensor FP16 từ checkpoint đã chuyển đổi."""
    if not isinstance(model, MoHinhFP16):
        raise ValueError("Cần mô hình FP16 đã chuyển đổi.")
    return model.logits(X)
