# A4 – Cần bao nhiêu mẫu hiệu chuẩn?

Đồ án Phương pháp số cho Khoa học Dữ liệu (MTH10607), lớp 24TTH_TN,
nhóm 07 (Nhom07). Đề tài A4 nghiên cứu số ảnh hiệu chuẩn cần thiết để
chất lượng lượng tử hóa ổn định khi lặp lại việc chọn mẫu.

## Thành viên và phương án phụ trách

| Thành viên | MSSV | Phương án |
|---|---|---|
| Nguyễn Phúc Gia Đạt | 24110009 | FP32 đối chứng, FP16 |
| Phan Tuấn Đạt | 24110011 | INT8 đối xứng (MinMax) |
| Phan Đức Huy | 24110084 | UINT8 bất đối xứng (MinMax, zero_point) |

Chi tiết trách nhiệm mã nguồn, báo cáo và bảo vệ:
[report/phan_cong.md](report/phan_cong.md).
Bản dự đoán trước thí nghiệm được giữ nguyên tại
[report/du_doan.md](report/du_doan.md).

## Bài toán, dữ liệu và thiết kế thí nghiệm

- Dữ liệu nhận diện chữ số Digits từ `sklearn.datasets.load_digits`, gồm
  1.797 ảnh 8 × 8, nhãn 0–9. Chia phân tầng theo nhãn thành 1.000 ảnh
  huấn luyện, 400 ảnh hiệu chuẩn và 397 ảnh đánh giá; các tập rời nhau.
  Chia điểm ảnh cho 16 để chuẩn hóa về [0, 1].
- MLP cố định 64 → 64 (ReLU) → 10 logits, huấn luyện một lần trên tập train.
  FP32 là đối chứng số học; nhãn gốc là đối chứng phân loại. Không dò
  kiến trúc hoặc huấn luyện lại riêng cho mỗi phương án.
- FP16 chuyển các tensor sang float16 từ cùng checkpoint. Hai phương án
  8 bit dùng chung trọng số INT8, khác lưới lượng tử hóa kích hoạt, và
  dùng cùng ảnh hiệu chuẩn trong từng cặp lần rút.
- Thí nghiệm chính quét N = 4, 8, 16, 32, 64, 128, 256 ảnh, chọn ngẫu nhiên
  hoặc phân tầng theo độ sáng (4 nhóm), mỗi cấu hình 200 lần. Đạt khi độ
  chính xác giảm dưới 0,5 điểm phần trăm so với FP32; cỡ N đạt nếu cận
  dưới Wilson hai phía 95% của tỷ lệ đạt không nhỏ hơn 95%.
- Thí nghiệm nghịch gồm lấy ảnh tối, thêm ngoại lai và mẫu so sánh đi kèm;
  đo lại sai số, chất lượng và độ bất định. Xem `counter_experiment`
  trong [config.yaml](config.yaml).

Nguồn dữ liệu, giấy phép, quy ước ID và kiểm tra rò rỉ:
[data/README.md](data/README.md). Dữ liệu có sẵn trong gói scikit-learn;
không cần tải tập ảnh bên ngoài.

## Cài đặt và chạy A4

Python 3.12 là phiên bản khuyến nghị đã kiểm thử; lần chạy được lưu
trong kho này sử dụng Python 3.13.15. Cần CPU, không cần GPU.

Mở terminal tại thư mục gốc có `config.yaml`. Tạo môi trường ảo:

```bash
python -m venv .venv
```

Kích hoạt (chọn đúng hệ điều hành):

- Windows Git Bash: `source .venv/Scripts/activate`
- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
- Linux/macOS: `source .venv/bin/activate`

Cài thư viện và chạy lại thí nghiệm:

```bash
python -m pip install -r requirements.txt
python scripts/run_all.py --config config.yaml
python -m pytest -q -rs
```

Chỉ bước cài đặt có thể cần Internet. Sau khi cài xong, có thể ngắt mạng.
`run_all.py` tự chuẩn bị dữ liệu và sinh lại các bảng, hình, mô hình
và nhật ký thực nghiệm; không cần notebook hoặc bước chuẩn bị tay.
Nhật ký nghiệm thu độc lập được tạo bằng lệnh GD07 ở cuối README.

Checkpoint FP32 đã chốt nằm tại `data/model_fp32.npz`. `run_all.py` dừng
nếu thiếu checkpoint hoặc sai chữ ký. Thay seed rút mẫu không làm thay
checkpoint; với thực nghiệm mới thay seed huấn luyện, cách chia dữ liệu
hay tham số mô hình, dùng đường dẫn checkpoint mới trong `config.yaml`
rồi chạy `python scripts/train_model.py --config config.yaml` trước
`run_all.py`. Không ghi đè checkpoint đối chứng đã nộp.

### Thư viện và phiên bản

| Gói | Phiên bản | Vai trò |
|---|---|---|
| NumPy | 2.3.5 | Tensor, float32/float16, nhân ma trận, lượng tử hóa, lấy mẫu và hồi quy log-log |
| SciPy | 1.17.0 | Hàm thống kê và tính toán số |
| scikit-learn | 1.8.0 | `load_digits`, `train_test_split`, `MLPClassifier` |
| joblib | 1.5.3 | Phụ thuộc tính toán của scikit-learn |
| threadpoolctl | 3.6.0 | Kiểm soát và ghi nhận luồng BLAS |
| PyYAML | 6.0.3 | Đọc YAML cấu hình |
| pandas | 2.2.3 | Đọc và phân tích bảng |
| matplotlib | 3.10.8 | Vẽ biểu đồ |
| pytest | 8.4.2 | Kiểm thử tự động |

Phiên bản trực tiếp được khóa trong [requirements.txt](requirements.txt).
Phần thí nghiệm do nhóm tự viết trong `src/`; NumPy và scikit-learn
được dùng cho các phép toán số và mô hình. Không phụ thuộc notebook.

### Cấu trúc kho

| Tệp/thư mục | Mục đích |
|---|---|
| `config.yaml` | Tham số, seed, đường dẫn và người phụ trách |
| `requirements.txt` | Phiên bản gói |
| `data/` | Checkpoint FP32, tài liệu dữ liệu; `processed/` chứa dữ liệu sinh lại |
| `src/` | Nạp dữ liệu, mô hình, lượng tử hóa, đo sai số/chi phí, thống kê, xuất kết quả |
| `scripts/run_all.py` | Điểm vào duy nhất của toàn bộ thực nghiệm |
| `scripts/kiem_tra_tai_lap.py` | Nghiệm thu GD07 độc lập |
| `results/` | Kết quả và nhật ký sinh tự động |
| `tests/` | Kiểm thử mô-đun và tích hợp |
| `notebooks/` | Xem và trình bày kết quả, không cần để chạy |
| `report/` | Nguồn báo cáo, dự đoán và phân công |

## Kết quả chính – Cỡ mẫu hiệu chuẩn nhỏ nhất

**Bảng kết quả chính duy nhất:** [results/tables/co_mau_toi_thieu.csv](results/tables/co_mau_toi_thieu.csv),
tổng hợp từ các dòng `main` của [results/ket_qua.csv](results/ket_qua.csv).

| Phương án | Cách rút | N nhỏ nhất đã thử và đạt | Lần đạt / tổng | Tỷ lệ đạt | Khoảng tin cậy Wilson 95% |
|---|---|---:|---:|---:|---:|
| INT8 đối xứng | Ngẫu nhiên | 4 | 198/200 | 99,0% | [96,43%; 99,73%] |
| UINT8 bất đối xứng | Ngẫu nhiên | 4 | 200/200 | 100,0% | [98,12%; 100,00%] |
| INT8 đối xứng | Phân tầng độ sáng | 4 | 198/200 | 99,0% | [96,43%; 99,73%] |
| UINT8 bất đối xứng | Phân tầng độ sáng | 4 | 199/200 | 99,5% | [97,22%; 99,91%] |

Trong lần chạy đã lưu, cả bốn tổ hợp đều đạt ngay ở N = 4, cỡ nhỏ nhất
được khảo sát. Không thể kết luận N = 4 là mức tối thiểu tuyệt đối
vì N < 4 chưa được thử; cũng không suy rộng sang tập ảnh hay mô hình khác.
Các khoảng Wilson áp dụng riêng cho từng cấu hình và không phải khoảng
tin cậy đồng thời khi chọn cỡ mẫu trên toàn bộ lưới.

### Đối chứng FP32/FP16 (kết quả bổ trợ)

| Phương án | Accuracy | L2 logits | Trung vị suy luận (ms) | Dung lượng tệp (byte) |
|---|---:|---:|---:|---:|
| FP32 | 96,98% | 0 | 0,19380 | 21.244 |
| FP16 | 96,98% | 0,156281 | 14,85610 | 11.632 |

Nguồn: hai dòng `reference` của `results/ket_qua.csv` và
`fixed_test` trong [benchmark_all_summary.csv](results/tables/benchmark_all_summary.csv).
Trung vị tính trên cùng 397 ảnh, 50 lượt, số liệu giây đổi sang ms.
L2 là chuẩn Frobenius của ma trận chênh lệch logits trên toàn tập đánh giá,
không phải trung bình L2 từng ảnh. Accuracy không đổi trong lần chạy này;
FP16 giảm dung lượng tệp khoảng 45,25% nhưng thời gian suy luận NumPy
cao hơn FP32 khoảng 76,66 lần trên máy đã đo. Không suy rộng sang phần
cứng có kernel FP16 chuyên dụng.

### Thời gian thực đo và kiểm thử

Số liệu lấy từ lần chạy đã lưu trên kho, không phải số ước tính.
Môi trường ghi nhận: Windows 10 (build 19045), Python 3.13.15,
CPU `Intel64 Family 6 Model 60 Stepping 3, GenuineIntel`,
4 CPU logic, OpenBLAS 0.3.30, giới hạn 1 luồng.

| Phép chạy | Kết quả ghi trong nhật ký | Giới hạn đề bài |
|---|---|---|
| run_all.py (lần sinh kết quả đã lưu) | 234,41 giây, 9.234 dòng | 900 giây |
| GD07 – lần 1 | 182,75 giây (tính cả khởi động tiến trình), 9.234 dòng | 900 giây |
| GD07 – lần 2 | 206,92 giây (tính cả khởi động tiến trình), 9.234 dòng | 900 giây |
| pytest trong GD07 | 63,25 giây: 636 passed, 1 skipped | 180 giây |
| Đối chiếu GD07 | PASS, hai mã băm nội dung xác định giống nhau | Khớp ngoài chi phí thực đo |

Nguồn: [run_all.json](results/logs/run_all.json),
[benchmark_all_environment.json](results/logs/benchmark_all_environment.json)
và [ket_qua_kiem_tra_tai_lap.json](results/logs/ket_qua_kiem_tra_tai_lap.json).
Ca skipped trên Windows kiểm tra symlink, hệ thống không cho tạo liên kết.
Danh tính CPU lấy nguyên từ nhật ký; không khẳng định đây là CPU phòng
thực hành hoặc một mẫu CPU khác. Nếu chạy lại trên máy chính thức khác,
cập nhật số đo README và báo cáo từ kết quả mới.

## Kết quả sinh tự động

- results/ket_qua.csv: bảng chính có 7 cột bắt buộc: `phuong_an`, `bai_toan`, `kich_co`, `sai_so`,
  `thoi_gian_s`, `bo_nho_byte`, `ghi_chu`. Cột `experiment_type`
  phân biệt reference (FP32/FP16), main, counter và benchmark (thời gian và đỉnh cấp phát).
  Chỉ main/counter dùng để tổng hợp Wilson và so sánh theo N.
- results/tables/: logits, sai số, tỷ lệ đạt, Wilson, cỡ mẫu tối thiểu,
  bảng quyết định, thí nghiệm nghịch, mô phỏng độ bao phủ, benchmark.
  Xem `thong_ke_theo_n.csv` để đọc độ phân tán; `bang_quyet_dinh.csv` để
  đối chiếu điều kiện lựa chọn; `thi_nghiem_nghich.csv` và
  `wilson_coverage.csv` cho hai phần thí nghiệm tương ứng.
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
Độ tin cậy về phân bố người viết khác chưa được kết luận. Tập Digits nhỏ,
không có ID người viết; không khẳng định tính khái quát ra dữ liệu khác.
Độ phân tán giữa các lần rút được ghi trong `thong_ke_theo_n.csv`.
Với FP16, NumPy không đảm bảo kiểu bộ tích lũy nội bộ của phép nhân ma trận;
đo kiểu tensor thực tế, không suy diễn độ chính xác tích lũy chuyên dụng.
Tách sai số cắt biên và làm tròn chuyển đổi cục bộ, không cộng hai sai số
để suy ra trực tiếp sai số logits toàn mạng.

Thời gian phụ thuộc CPU và tải máy. Chạy các phương án trên một máy,
cùng phiên bản gói; không chạy pytest cùng lúc với benchmark.
Khi thay máy hoặc cấu hình, sinh lại toàn bộ kết quả và ghi rõ môi trường
mới; không ghép số đo từ các máy hoặc lần chạy khác nhau.

## Đọc benchmark chi phí chung (gồm UINT8)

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
