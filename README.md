# A4 – Cần bao nhiêu mẫu hiệu chuẩn?

Đồ án Phương pháp số cho Khoa học Dữ liệu, nhóm 07.

## Cài đặt và chạy A4

Nhóm 07 – Phương pháp số cho Khoa học Dữ liệu.
Gia Đạt: FP32/FP16; Tuấn Đạt: INT8 đối xứng; Đức Huy: UINT8 bất đối xứng.

Dùng Python 3.12, cài đúng các phiên bản trong requirements.txt. Từ gốc repo:

```bash
python -m pip install -r requirements.txt
python scripts/run_all.py --config config.yaml
python -m pytest -q
```

Không truy cập mạng khi chạy thí nghiệm. Checkpoint FP32 đã chốt nằm trong
data/model_fp32.npz. Thay seed rút mẫu hiệu chuẩn không huấn luyện lại mô hình.
Nếu thay seed huấn luyện hoặc chia dữ liệu, dùng đường dẫn checkpoint mới
trong data/ cho thực nghiệm mới; không ghi đè checkpoint đối chứng cũ.
Mọi chế độ dùng cùng bộ dữ liệu, cùng checkpoint và cùng ảnh hiệu chuẩn
cho hai phương án 8 bit. Nguồn dữ liệu và quy ước số học ở data/README.md.

## Kết quả sinh tự động

- results/ket_qua.csv: bảng chính có 7 cột bắt buộc. experiment_type
  phân biệt reference (FP32/FP16), main, counter và benchmark (lượt timing).
  Chỉ main/counter dùng để tổng hợp Wilson và so sánh theo N.
- results/tables/: logits, sai số, tỷ lệ đạt, Wilson, cỡ mẫu tối thiểu,
  bảng quyết định, thí nghiệm nghịch, mô phỏng độ bao phủ, benchmark.
- results/figures/: hình về accuracy, L2, tỷ lệ đạt và hồi quy log-log.
- results/models/: FP16, một tệp trọng số INT8 chung và hai tệp tham số
  hiệu chuẩn đại diện. Dung lượng 8 bit gồm cả hai tệp cần cho suy luận;
  mỗi lượt đo kích cỡ tệp tham số thực tế, các tham số được ghi trong CSV.
- results/logs/run_all.json: số lượt và thời gian chạy thực tế.
  benchmark_all_environment.json ghi CPU, backend, luồng, seed/mẫu qua config
  và mã băm nguồn. Không sửa tay số liệu.

## Điều kiện thực nghiệm và hạn chế

FP32/FP16 chạy NumPy float32/float16. INT8 và UINT8 dùng chung trọng số
INT8 đối xứng và cùng backend QDQ trên CPU, không phải kernel INT8/UINT8
chuyên dụng. Phép đo chính thức benchmark_all dùng 5 warm-up, 50 lần lặp
(mặc định config), chạy tuần tự và luân phiên thứ tự cả bốn phương án.
Đo N hiệu chuẩn và M suy luận trên ít nhất bốn kích cỡ.
Ở main/counter, thời gian là thời gian của riêng một lượt suy luận
sau khi hiệu chuẩn; không trộn với trung vị benchmark_all. Lô lặp ở
benchmark chỉ dùng đo chi phí, không tính chất lượng từ các ảnh lặp.
Mô phỏng Wilson kiểm tra độ bao phủ dưới giả định Bernoulli độc lập.
Độ tin cậy về phân bố người viết khác chưa được kết luận.

Thời gian phụ thuộc CPU và tải máy. Chạy các phương án trên một máy,
cùng phiên bản gói; không chạy pytest cùng lúc với benchmark.
Thời gian chính thức và hình/bảng kết quả chính sẽ lấy từ lần chạy
cuối trên máy nhóm đã thống nhất, không dùng số liệu chạy thử.

## Nghiệm thu tính tái lập (GD07)

Sau khi cài vào môi trường ảo sạch theo requirements.txt, từ thư mục gốc:

```bash
python scripts/kiem_tra_tai_lap.py --config config.yaml
```

Tập lệnh xác minh phiên bản gói trực tiếp, tạo các bản sao mã nguồn và dữ liệu
trong thư mục tạm, chạy run_all.py hai lần độc lập (mỗi lần tối đa 900 giây)
và pytest (tối đa 180 giây), không ghi đè kết quả chính đang có. So khớp toàn bộ
CSV theo đúng thứ tự dòng và tên cột, chỉ bỏ qua các cột chi phí thực đo;
kiểm tra đủ phương án, người phụ trách và checkpoint không đổi.
Minh chứng được ghi vào results/logs/gd07_acceptance.json (gồm thời gian,
số dòng, mã băm nội dung xác định, phiên bản và trạng thái).
Kiểm thử GD07 cố ý thay L2 bằng L2 bình phương trong bộ nhớ, xác nhận lỗi
bị bắt, rồi khôi phục hàm đúng.

Nghiệm thu chặn các kết nối và phân giải DNS qua socket Python trong tiến
trình run_all.py và pytest. Đây không phải tường lửa cấp hệ điều hành;
để xác nhận ngoại tuyến hoàn toàn, ngắt mạng sau khi cài thư viện rồi chạy.
Thời gian trong minh chứng GD07 là thời gian nghiệm thu, không thay thế
benchmark chính thức của nhóm.
