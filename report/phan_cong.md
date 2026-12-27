
# TUYÊN BỐ PHÂN CÔNG

- **Học phần:** MTH10607 – Phương pháp số cho Khoa học Dữ liệu
- **Lớp:** 24TTH_TN
- **Nhóm:** 07
- **Đề tài:** A4 – Cần bao nhiêu mẫu hiệu chuẩn?

## 1. Phân công phương án số học

| Thành viên | MSSV | Phương án | Mã phương án trong kết quả |
|---|---|---|---|
| Nguyễn Phúc Gia Đạt | 24110009 | FP32 đối chứng và FP16 | `FP32`, `FP16` |
| Phan Tuấn Đạt | 24110011 | INT8 đối xứng | `INT8_sym` |
| Phan Đức Huy | 24110084 | UINT8 bất đối xứng | `UINT8_asym` |

Tên người phụ trách được khai báo tại `project.owners` trong
`config.yaml` và ghi tại cột `ghi_chu` của `results/ket_qua.csv`.

## 2. Phân công mã nguồn và kiểm thử

### Nguyễn Phúc Gia Đạt

- Cấu hình, dữ liệu và mô hình đối chứng:
  `config.yaml`, `src/cau_hinh.py`, `src/du_lieu.py`,
  `src/mo_hinh.py`.
- FP32 và FP16: `src/fp_reference.py`,
  `src/luong_tu_hoa/fp32.py`, `src/luong_tu_hoa/fp16.py`.
- Benchmark và tái lập: `src/benchmark_fp.py`,
  `src/kiem_tra_tai_lap.py`, `scripts/kiem_tra_tai_lap.py`.
- Kiểm thử: `test_cau_hinh.py`, `test_du_lieu.py`,
  `test_mo_hinh.py`, `test_fp16.py`, `test_tai_lap.py`.
- Notebook: `01_fp32_fp16.ipynb`.
- Hoàn thiện `README.md` và tích hợp `scripts/run_all.py`.

### Phan Tuấn Đạt

- Lượng tử hóa INT8, trọng số INT8 dùng chung và hiệu chuẩn MinMax:
  `src/quant_int8.py`, `src/hieu_chuan.py`.
- Suy luận và đánh giá INT8:
  `src/luong_tu_hoa/int8_doi_xung.py`, `src/thuc_nghiem.py`.
- Benchmark INT8: `src/benchmark_int8.py`,
  `scripts/benchmark_int8.py`.
- Kiểm thử: `test_quant_errors.py`, `test_hieu_chuan.py`,
  `test_int8.py`, `test_benchmark_int8.py`,
  `test_tich_hop_int8.py`.
- Notebook: `02_int8_doi_xung.ipynb`.

### Phan Đức Huy

- Hiệu chuẩn và suy luận UINT8 bất đối xứng:
  `src/luong_tu_hoa/uint8_bat_doi_xung.py`.
- Đo sai số, thống kê và khoảng tin cậy Wilson:
  `src/do_sai_so.py`, `src/thong_ke.py`.
- Thí nghiệm nghịch và xuất kết quả:
  `src/thi_nghiem_nghich.py`, `src/xuat_ket_qua.py`.
- Benchmark UINT8: `src/benchmark_uint8.py`.
- Kiểm thử: `test_uint8.py`, `test_do_sai_so.py`,
  `test_thong_ke.py`, `test_thuc_nghiem.py`,
  `test_benchmark_uint8.py`.
- Notebook: `03_uint8_bat_doi_xung.ipynb`,
  `04_phan_tich_ket_qua.ipynb`.

### Phần mã nguồn phối hợp chung

Cả ba thành viên phối hợp tích hợp thực nghiệm tại
`src/quy_trinh.py`, đo chi phí tại `src/do_chi_phi.py`
và kiểm thử quy trình tại `tests/test_quy_trinh.py`.

Các phương án INT8 và UINT8 sử dụng chung trọng số INT8
và backend `qdq_fp32`.

## 3. Phân công báo cáo

| Mục | Nội dung | Thành viên phụ trách |
|---|---|---|
| 1 | Bài toán, dữ liệu và sự thật đối chứng | Gia Đạt |
| 2 | Các phương án số học được so sánh | Cả ba thành viên theo phương án phụ trách |
| 3 | Độ chính xác: sai số đo được và nguồn gốc | Cả ba thành viên theo phương án phụ trách |
| 4 | Độ phức tạp và chi phí | Tuấn Đạt chủ trì, Gia Đạt và Đức Huy phối hợp |
| 5 | Ưu điểm và nhược điểm | Đức Huy chủ trì, cả nhóm phối hợp |
| 6 | Bảng quyết định và thí nghiệm nghịch | Đức Huy và Tuấn Đạt |
| 7 | Định lượng bất định | Đức Huy |
| 8 | Hạn chế, dự đoán sai và điều sẽ làm khác | Đức Huy chủ trì, cả nhóm phối hợp |

## 4. Trách nhiệm chung và bảo vệ

Cả nhóm thống nhất thiết kế thực nghiệm, kiểm tra tính tái lập,
đối chiếu số liệu báo cáo với kết quả sinh tự động và hoàn thiện
tài liệu nộp.

Mỗi thành viên trình bày, giải thích mã nguồn và trả lời câu hỏi
về phương án số học mình phụ trách trong buổi bảo vệ.
