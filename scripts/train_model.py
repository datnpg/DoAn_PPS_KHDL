"""Tạo hoặc đọc checkpoint FP32 chung và sinh logits chuẩn từ tập test."""

import argparse
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cau_hinh import doc_cau_hinh, duong_dan
from src.du_lieu import chuan_bi_du_lieu
from src.mo_hinh import lay_mo_hinh_co_dinh, luu_logits_chuan, ma_bam_mo_hinh


def main():
    """Chạy ngoại tuyến với cấu hình chung; không huấn luyện lại nếu đã có tệp."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="Tệp YAML của nhóm")
    args = parser.parse_args()
    config = doc_cau_hinh(args.config)
    du_lieu = chuan_bi_du_lieu(config)
    checkpoint = duong_dan(config, "checkpoint_fp32")
    existed = checkpoint.exists()
    model = lay_mo_hinh_co_dinh(config, du_lieu)
    logits_path = luu_logits_chuan(config, model, du_lieu)
    with np.load(logits_path, allow_pickle=False) as z:
        accuracy, shape = float(z["accuracy"]), z["logits"].shape
    print(f"{'Đọc lại' if existed else 'Tạo mới'} checkpoint: {checkpoint}")
    print(f"SHA-256 tham số: {ma_bam_mo_hinh(model)}")
    print(f"FP32 accuracy={accuracy:.6f} ({accuracy:.2%}) | logits={shape}")
    print(f"Logits chuẩn: {logits_path}")


if __name__ == "__main__":
    main()
