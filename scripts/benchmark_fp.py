"""Chạy riêng GD05 trên CPU; dùng checkpoint đã chốt, không fit."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmark_fp import chay_benchmark_fp
from src.cau_hinh import doc_cau_hinh, duong_dan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = doc_cau_hinh(args.config)
    rows = chay_benchmark_fp(config)
    for row in rows:
        print(f"{row['phuong_an']}: median={row['time_median_s'] * 1000:.6f} ms | "
              f"mean={row['time_mean_s'] * 1000:.6f} ms | "
              f"std={row['time_std_s'] * 1000:.6f} ms | "
              f"size={row['bo_nho_byte']} byte | n={row['n_timing']}")
    print(f"Bảng GD05: {duong_dan(config, 'tables_dir')}")
    print(f"Nhật ký môi trường: {duong_dan(config, 'logs_dir')}")


if __name__ == "__main__":
    main()
