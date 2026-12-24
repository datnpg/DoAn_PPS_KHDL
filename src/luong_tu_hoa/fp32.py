"""FP32 đối chứng: dùng trực tiếp mô hình cố định và logits của GD03."""

import numpy as np

from ..mo_hinh import MoHinhFP32


def logits_fp32(model: MoHinhFP32, X: np.ndarray) -> np.ndarray:
    """Suy luận FP32, không softmax và không huấn luyện lại."""
    if not isinstance(model, MoHinhFP32):
        raise ValueError("Cần mô hình đối chứng FP32 của GD03.")
    return model.logits(X)
