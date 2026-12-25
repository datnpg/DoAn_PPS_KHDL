"""Lượng tử hóa đối xứng bằng số nguyên 8 bit có dấu."""
import numpy as np

from ..quant_int8 import (
    LopINT8,
    MienINT8,
    luong_tu_int8,
    giai_luong_tu_int8,
)

def suy_luan_int8(x : np.ndarray, cac_lop : tuple[LopINT8, ...],
                  mien: dict[str, MienINT8], trung_gian : dict | None = None) -> np.ndarray:

    lop1, lop2 = cac_lop

    w1 = lop1.giai_luong_tu()
    w2 = lop2.giai_luong_tu()

    b1 = lop1.bias
    b2 = lop2.bias

    mien_input = mien["input"]
    x_int8 =  luong_tu_int8(x, mien_input)
    x_hat = giai_luong_tu_int8(x_int8, mien_input).astype(np.float32)

    #Tinh lop an H = ReLu(x_hat @ w1 + b1) = max(x_hat @ w1 + b1, 0)
    hidden = np.maximum(x_hat @ w1 + b1, 0)
    mien_hidden = mien["hidden_relu"]

    hidden_int8 = luong_tu_int8(hidden, mien_hidden)
    hidden_hat = giai_luong_tu_int8(hidden_int8, mien_hidden).astype(np.float32)

    #Tinh diem du doan: Z = H_hat @ w2 + b2
    logits = hidden_hat @ w2 + b2
    mien_output = mien["output_logits"]

    logits_int8 = luong_tu_int8(logits, mien_output)
    logits_hat = giai_luong_tu_int8(logits_int8, mien_output).astype(np.float32)

    if trung_gian is not None:
        trung_gian["input"] = (x, x_hat)
        trung_gian["hidden_relu"] = (hidden, hidden_hat)
        trung_gian["output_logits"] = (logits, logits_hat)

    return logits_hat