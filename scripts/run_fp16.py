"""Chạy riêng GD04: kiểm tra FP16 trên checkpoint cố định của GD03."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cau_hinh import doc_cau_hinh, duong_dan
from src.fp_reference import chay_fp16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = doc_cau_hinh(args.config)
    rows = chay_fp16(config)
    for row in rows:
        print(f"{row['phuong_an']}: accuracy={row['accuracy']:.2%} | "
              f"drop={row['acc_drop_pp']:.6f} pp | L2={row['sai_so']:.8f} | "
              f"size={row['bo_nho_byte']} byte")
    print(f"SHA-256 nguồn FP32: {rows[0]['source_model_sha256']}")
    print(f"Checkpoint FP16: {duong_dan(config, 'checkpoint_fp16')}")
    print(f"Bảng GD04: {duong_dan(config, 'tables_dir')}")


if __name__ == "__main__":
    main()
