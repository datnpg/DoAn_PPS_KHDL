"""GD07: đối chiếu đầu ra và chứng minh kiểm thử bắt được phép đo sai."""

import csv
import subprocess
import sys

import numpy as np
import pytest

from src import fp_reference
from src.kiem_tra_tai_lap import COT_BAT_BUOC, doi_chieu_csv, kiem_tra_nguon


def _csv(path, rows, cols=COT_BAT_BUOC):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(rows)


ROW = ["FP32", "digits", "397", "0", ".001", "21244", "Gia Dat"]


def test_csv_chi_khac_chi_phi(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _csv(a, [ROW])
    _csv(b, [ROW[:4] + [".002", "20000", ROW[-1]]])
    result = doi_chieu_csv(a, b)
    assert result["rows"] == 1
    assert result["sha256_run_1"] == result["sha256_run_2"]
    assert kiem_tra_nguon(a, {"FP32": "Gia Dat"}) == 1


@pytest.mark.parametrize("index,value", [(0, "FP16"), (2, "398"), (3, "1"), (6, "Khac")])
def test_csv_phat_hien_khac_noi_dung(tmp_path, index, value):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    row = ROW.copy()
    row[index] = value
    _csv(a, [ROW])
    _csv(b, [row])
    with pytest.raises(ValueError, match="Khác dữ liệu"):
        doi_chieu_csv(a, b)


def test_csv_phat_hien_khac_so_dong(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _csv(a, [ROW])
    _csv(b, [ROW, ROW])
    with pytest.raises(ValueError, match="số dòng"):
        doi_chieu_csv(a, b)


def test_csv_phat_hien_thieu_cot(tmp_path):
    a = tmp_path / "a.csv"
    _csv(a, [ROW[:-1]], COT_BAT_BUOC[:-1])
    with pytest.raises(ValueError, match="thiếu cột"):
        doi_chieu_csv(a, a)


def test_csv_phat_hien_sai_nguoi(tmp_path):
    a = tmp_path / "a.csv"
    _csv(a, [ROW])
    with pytest.raises(ValueError, match="người phụ trách"):
        kiem_tra_nguon(a, {"FP32": "Khac"})


def _kiem_tra_l2_tinh_tay():
    reference = np.zeros((1, 10), dtype=np.float32)
    logits = reference.copy()
    logits[0, :2] = [3, 4]
    result = fp_reference.danh_gia_logits(logits, reference, np.array([1]))
    assert result["sai_so"] == pytest.approx(5), "L2 phải bằng 5"


def test_l2_tinh_tay():
    _kiem_tra_l2_tinh_tay()


def test_loi_do_co_y_bi_phat_hien(monkeypatch):
    correct = fp_reference.tinh_sai_so_l2
    # Mô phỏng lỗi thật ở chính hàm được pipeline gọi, không sửa file.
    with monkeypatch.context() as m:
        m.setattr(fp_reference, "tinh_sai_so_l2", lambda x, y: correct(x, y) ** 2)
        with pytest.raises(AssertionError, match="L2 phải bằng 5"):
            _kiem_tra_l2_tinh_tay()
    _kiem_tra_l2_tinh_tay()


def test_chan_mang_khong_gui_goi_tin():
    # Tiến trình riêng vì audit hook không thể gỡ; chặn trước DNS/network.
    code = """
import socket
from src.kiem_tra_tai_lap import chan_mang_python
attempts = []
chan_mang_python(attempts)
try:
    socket.getaddrinfo('localhost', 80)
except RuntimeError:
    assert attempts == ['socket.getaddrinfo']
else:
    raise AssertionError('Không chặn truy cập mạng')
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
