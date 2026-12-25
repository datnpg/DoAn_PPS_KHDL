"""Chạy riêng TD06 trên checkpoint FP32 cố định."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmark_int8 import chay_benchmark_int8
from src.cau_hinh import doc_cau_hinh, duong_dan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    cfg = doc_cau_hinh(parser.parse_args().config)
    row = chay_benchmark_int8(cfg)
    print(f"INT8 QDQ | {row['kich_co']} ảnh | {row['n_timing']} lượt | "
          f"median={row['time_median_s'] * 1000:.6f} ms | "
          f"size={row['bo_nho_byte']} byte | accuracy={row['accuracy']:.2%}")
    print(duong_dan(cfg, "tables_dir") / "int8_complexity.csv")


if __name__ == "__main__":
    main()
