# Phân công công việc

- **Học phần:** MTH10607 — Phương pháp số cho Khoa học Dữ liệu (HK1, 2026–2027)
- **Lớp:** 24TTH_TN — **Nhóm:** Nhóm 07
- **Đề tài:** A4 — Cần bao nhiêu mẫu hiệu chuẩn
- **Mô hình & dữ liệu cố định:** `sklearn.datasets.load_digits()` (chia 1.000 Train / 400 Hiệu chuẩn / 397 Đánh giá, chuẩn hóa `/ 16.0`), MLP `64 → 64 (ReLU) → 10 (logits)` huấn luyện một lần và lưu cố định ở FP32.

---

## 1. Bảng phân công phương án số học, mã nguồn và báo cáo

| Thành viên (MSSV) | Vai trò & Phương án phụ trách | Mã ghi trong `results/ket_qua.csv` | Phần mã nguồn & kiểm thử phụ trách | Phần báo cáo phụ trách (8 mục) |
| :--- | :--- | :--- | :--- | :--- |
| **Nguyễn Phúc Gia Đạt** (`24110009`) | **FP32 (chuẩn đối chứng) + FP16**; giữ checkpoint, tạo logits chuẩn, đo thời gian và dung lượng | `phuong_an`: `FP32`, `FP16`; `ghi_chu` ghi rõ `Nguyen Phuc Gia Dat` | `config.yaml`, `data/README_data.md`, `src/data_model.py`, `scripts/run_all.py`, `tests/test_reproducibility.py` (gồm test tính xác định & test bắt lỗi đo cố ý đưa vào), `README.md` | Mục 1; phần FP32/FP16 ở Mục 2, 3, 5; phần dung lượng tệp & thời gian suy luận ở Mục 4 |
| **Phan Tuấn Đạt** (`24110011`) | **INT8 đối xứng**; viết hiệu chuẩn Min-Max, đo sai số cắt biên và làm tròn | `phuong_an`: `INT8_sym`; `ghi_chu` ghi rõ `Phan Tuan Dat` | `src/quant_int8.py` (trọng số INT8 chung, kích hoạt INT8 Min-Max, tách sai số cắt biên/làm tròn), benchmark độ phức tạp T4 trong `src/experiment.py`, `tests/test_quant_errors.py` (test tính tay & bất biến $\le \Delta$) | Phần INT8 ở Mục 2, 3, 5; **chủ trì Mục 4** (Độ phức tạp & chi phí); đồng viết **Thí nghiệm nghịch** ở Mục 6 |
| **Phan Đức Huy** (`24110084`) | **UINT8 bất đối xứng**; phân tích `zero_point`, tổng hợp tỷ lệ đạt theo số ảnh và khoảng tin cậy | `phuong_an`: `UINT8_asym`; `ghi_chu` ghi rõ `Phan Duc Huy` | `src/quant_uint8.py` (kích hoạt UINT8 & `zero_point`), vòng lặp rút mẫu 2 chiến lược, Wilson CI & mô phỏng kiểm chứng độ bao phủ, thí nghiệm nghịch trong `src/experiment.py`, `src/plotting.py`, `tests/test_outputs.py` | Phần UINT8 ở Mục 2, 3, 5; **chủ trì Mục 5, Mục 6** (Bảng quyết định), **Mục 7** (Định lượng bất định), **Mục 8** (đối chiếu `du_doan.md`) và `report/phan_cong.md` |

---

## 2. Phần phối hợp chung và trách nhiệm bảo vệ

- **Phối hợp chung:** Cả ba thành viên cùng xây dựng `report/du_doan.md` trước khi chạy thí nghiệm, thống nhất thiết kế Thí nghiệm nghịch, chạy chéo `python scripts/run_all.py --config config.yaml` cùng `pytest -q` trên môi trường sạch và kiểm tra 100% số liệu trong báo cáo khớp với `results/`.
- **Buổi bảo vệ (20 phút trình bày, 15 phút hỏi đáp):**
  - *Nguyễn Phúc Gia Đạt:* Trình bày bài toán, sự thật đối chứng, kiến trúc tái lập và kết quả FP32 vs FP16.
  - *Phan Tuấn Đạt:* Trình bày cơ chế INT8 đối xứng, tách nguồn sai số cắt biên/làm tròn, độ phức tạp thực nghiệm T4 và thí nghiệm nghịch.
  - *Phan Đức Huy:* Trình bày cơ chế UINT8 bất đối xứng (`zero_point`), tỷ lệ đạt kèm khoảng tin cậy Wilson 95%, kiểm chứng mô phỏng và bảng quyết định.
  - Mỗi thành viên chịu trách nhiệm chính trả lời câu hỏi về phương án mình phụ trách và nắm vững toàn bộ quy trình để trả lời câu hỏi chéo về các phần còn lại của nhóm.
