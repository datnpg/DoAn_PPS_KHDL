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
data/model_fp32.npz. `run_all.py` dừng nếu thiếu checkpoint hoặc sai chữ ký.
Thay seed rút mẫu hiệu chuẩn không huấn luyện lại mô hình.
Nếu thay seed huấn luyện hoặc chia dữ liệu, dùng đường dẫn checkpoint mới
trong data/ cho thực nghiệm mới; không ghi đè checkpoint đối chứng cũ.
Mọi chế độ dùng cùng bộ dữ liệu, cùng checkpoint và cùng ảnh hiệu chuẩn
cho hai phương án 8 bit. Nguồn dữ liệu và quy ước số học ở data/README.md.

## Kết quả sinh tự động

- results/ket_qua.csv: bảng chính có 7 cột bắt buộc. experiment_type
  phân biệt reference (FP32/FP16), main, counter và benchmark (thời gian và đỉnh cấp phát).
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

## DH11 · Đọc chi phí UINT8 bất đối xứng

`run_all.py` dùng `benchmark_t4` trong config. So sánh các phương án trong
cùng lần chạy qua `results/tables/benchmark_all_*.csv`. Không ghép thời gian
từ các lần chạy riêng GD05 hoặc TD06.

- **N ảnh hiệu chuẩn** được rút từ X_cal không hoàn lại, cùng lô với INT8.
  Thời gian gồm truyền FP32 và MinMax cho input, hidden_relu, output_logits.
- **M ảnh suy luận** được tạo trước khi đo. Mọi lô dùng cùng trọng số và
  miền từ lượt random số 0 tại N lớn nhất của `experiment.calibration_sizes`.
  QDQ giải lượng tử rồi nhân ma trận FP32. `fixed_test` là đối chứng trên
  tập test gốc, được loại khỏi cả bốn hồi quy.

Trong `results/ket_qua.csv`, lọc `experiment_type=benchmark` rồi tách theo
`timing_kind`. Chỉ dùng `benchmark_repeat` để tính trung vị theo phương án,
scenario và kích cỡ. Trên dòng tính giờ suy luận, `bo_nho_byte` là dung lượng
mô hình. Với UINT8, cộng một lần `weights_int8_shared.npz` và một lần
`activation_UINT8_asym.npz` trong `results/models/`.

Mỗi cỡ N có hai dòng INT8/UINT8 và mỗi cỡ M có bốn dòng FP32/FP16/INT8/UINT8 `peak_traced`. Sau khi tính giờ,
chạy lại cùng hàm một lần với cùng lô và giới hạn luồng. `bo_nho_byte` là
đỉnh cấp phát tracemalloc ghi nhận, có thể bỏ sót bộ nhớ native hoặc BLAS.
Đây không phải RSS hay tổng RAM. Thời gian, sai số và accuracy để trống.
`results/logs/run_all.json` đếm riêng `timing_rows` và `peak_rows`.
`benchmark_all_environment.json` ghi mã băm lô, nguồn và dung lượng từng tệp.
Bảng chung `benchmark_all_memory.csv`, `benchmark_all_memory_complexity.csv`
và hình `benchmark_all_memory_loglog.png` so sánh đỉnh cấp phát trên cùng giao thức.
Bảng `benchmark_all_complexity.csv` và hình `benchmark_all_loglog.png` là hồi quy thời gian.
Dùng kết quả chung từ run_all, không ghép các lần benchmark độc lập.

### Gợi ý cho mục 4 của báo cáo (Tuấn Đạt)

Đối chiếu `results/tables/uint8_benchmark_summary.csv` (giây, byte) với
`uint8_complexity.csv` cùng thư mục và `results/figures/uint8_benchmark_loglog.png`
(ms, KiB). Với mỗi phép đo, khớp `log(y) = a + p log(x)`. Khi x gấp đôi,
đường khớp dự đoán y nhân với 2^p. R² để trống nếu y hằng.

So từng p với 1 vì mỗi ảnh đi qua cùng số lớp và số hàng của tensor tạm
tăng theo lô. Dự kiến thời gian và đỉnh cấp phát tăng theo O(N) hoặc O(M).
Số tham số lưu cố định nên dung lượng tệp là O(1). Chi phí gọi hàm và
vùng nhớ cố định có thể làm p thấp hơn 1 ở lô nhỏ. Cache hoặc BLAS có thể
làm thời gian thay đổi theo cỡ lô. Đây là các giả thuyết cần đối chiếu với
điểm đo chính thức. R² cao riêng lẻ chưa chứng minh bậc tăng trưởng.

## Nghiệm thu tính tái lập (GD07)

Sau khi cài vào môi trường ảo sạch theo requirements.txt, từ thư mục gốc:

```bash
python scripts/kiem_tra_tai_lap.py --config config.yaml
```

Tập lệnh xác minh phiên bản gói trực tiếp, tạo các bản sao mã nguồn và dữ liệu
trong thư mục tạm, chạy run_all.py hai lần độc lập (mỗi lần tối đa 900 giây)
và pytest (tối đa 180 giây), không ghi đè kết quả chính đang có. So khớp toàn bộ
CSV theo đúng thứ tự dòng và tên cột, chỉ bỏ qua các cột chi phí thực đo;
kiểm tra đủ phương án, người phụ trách và checkpoint không đổi; xác nhận mỗi
cỡ có đúng số lượt timing/peak theo cấu hình, thống nhất backend và mã băm lô.
Minh chứng được ghi vào results/logs/ket_qua_kiem_tra_tai_lap.json (gồm thời gian,
số dòng, mã băm nội dung xác định, phiên bản và trạng thái).
Kiểm thử GD07 cố ý thay L2 bằng L2 bình phương trong bộ nhớ, xác nhận lỗi
bị bắt, rồi khôi phục hàm đúng.

Nghiệm thu chặn các kết nối và phân giải DNS qua socket Python trong tiến
trình run_all.py và pytest. Đây không phải tường lửa cấp hệ điều hành;
để xác nhận ngoại tuyến hoàn toàn, ngắt mạng sau khi cài thư viện rồi chạy.
Thời gian trong minh chứng GD07 là thời gian nghiệm thu, không thay thế
benchmark chính thức của nhóm.
