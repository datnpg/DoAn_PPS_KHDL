"""Điểm chạy duy nhất để sinh lại toàn bộ kết quả A4."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cau_hinh import doc_cau_hinh
from src.quy_trinh import chay_toan_bo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    result = chay_toan_bo(doc_cau_hinh(args.config))
    print(f"Hoan thanh: {result['main_rows']} dong | {result['elapsed_s']:.2f} s")
    print(f"Bang chinh: {result['main_csv']}")


if __name__ == "__main__":
    main()
