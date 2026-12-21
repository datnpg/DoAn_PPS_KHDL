"""Tạo bộ dữ liệu chung từ cấu hình A4."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cau_hinh import doc_cau_hinh
from src.du_lieu import luu_du_lieu


def main():
    """Đọc cấu hình và hiển thị số ảnh đã lưu."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="Tệp YAML của nhóm")
    args = parser.parse_args()
    config = doc_cau_hinh(args.config)
    path = luu_du_lieu(config)
    data = config["data"]
    print(f"{path} | train={data['train_size']} cal={data['cal_size']} "
          f"test={data['test_size']} seed={config['seeds']['split_seed']}")


if __name__ == "__main__":
    main()
