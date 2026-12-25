# Digits dùng chung cho đề tài A4

## Nguồn và giấy phép

GD02 dùng 1.797 ảnh thuộc phần kiểm thử gốc của
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)
(E. Alpaydin và C. Kaynak, UCI, 1998), giấy phép
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Hàm [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
đọc dữ liệu đi kèm scikit-learn. Nhóm chia lại phần này cho thí nghiệm A4.
GD02 không sử dụng mô hình có sẵn và không tạo checkpoint.

## Tạo dữ liệu

Cài trước các thư viện trong requirements.txt. Từ gốc dự án, chạy ngoại tuyến:

```bash
python scripts/prepare_data.py --config config.yaml
python -m pytest tests/test_du_lieu.py -q
```

Không cần tải ảnh vào raw/. Script tạo lại digits.npz trong paths.processed_dir
(mặc định data/processed/). Chạy lại sau khi sửa cấu hình. Tệp sinh ra có thể
tái tạo, không cần đưa vào Git. Nếu chạy nhiều phương án, tạo tệp một lần và
dùng chung cho cả FP32, FP16, INT8 đối xứng và UINT8 bất đối xứng.

## Quy ước mảng

| Hậu tố | Số ảnh mặc định | Mục đích |
|---|---:|---|
| train | 1.000 | Huấn luyện mô hình gốc |
| cal | 400 | Rút mẫu hiệu chuẩn, xác định miền kích hoạt |
| test | 397 | Đánh giá cuối, không dùng để khớp mô hình hoặc hiệu chuẩn |

Mỗi hậu tố có ba mảng cùng thứ tự hàng. X là float32 (n, 64), mỗi hàng
là ảnh 8 × 8 trải phẳng, chia mức sáng 0–16 cho data.scale_divisor
(mặc định 16 để thu được [0, 1]). y là nhãn int64 (n,) từ 0 đến 9.
idx là chỉ số int64 (n,) trong dữ liệu gốc, bắt đầu từ 0.

```python
import numpy as np
from src.cau_hinh import doc_cau_hinh, duong_dan

cfg = doc_cau_hinh()
with np.load(duong_dan(cfg, "processed_dir") / "digits.npz", allow_pickle=False) as d:
    X_train, y_train = d["X_train"], d["y_train"]
    X_cal, idx_cal = d["X_cal"], d["idx_cal"]
    X_test, y_test = d["X_test"], d["y_test"]
```

Có thể gọi trực tiếp chuan_bi_du_lieu(cfg) trong src.du_lieu để nhận
dict có cùng chín khóa. Hai lần tách dùng seeds.split_seed (mặc định 42):
lấy train trước, sau đó chia phần còn lại thành cal và test. Khi
data.stratify_split bật, cả hai bước phân tầng theo nhãn. Cố định phiên bản
thư viện, dữ liệu và cấu hình để tái lập thứ tự hàng. Seed rút mẫu hiệu chuẩn
được dùng ở bước sau. Hai phương án 8 bit phải dùng cùng chỉ số mẫu mỗi lần lặp.

Chương trình kiểm tra mỗi chỉ số xuất hiện đúng một lần và từ chối ảnh
giống hệt nhau giữa các tập. Phép chia theo ảnh không bảo đảm tách biệt
người viết vì load_digits không cung cấp mã người viết cho từng ảnh.

## GD03 – Mô hình đối chứng FP32 cố định

Từ gốc repo, sau GD02:

```bash
python scripts/train_model.py --config config.yaml
python -m pytest tests/test_mo_hinh.py -q
```

Script gọi trực tiếp `chuan_bi_du_lieu(config)` của GD02 để nhận đúng các
tập tái lập đã đăng ký, không dựa vào một tệp digits.npz có thể đã cũ.
MLPClassifier của scikit-learn học **chỉ** trên X_train/y_train, kiến trúc
64 → 64 (ReLU) → 10, dùng Adam, max_iter, train_seed và số luồng theo config.
Các tham số còn lại dùng mặc định của phiên bản scikit-learn đã ghim;
không tìm kiến trúc hoặc siêu tham số bằng tập test. Trọng số, bias và
phép suy luận tham chiếu dùng FP32. Không có softmax ở đầu ra tham chiếu.

Checkpoint mặc định `data/model_fp32.npz` chứa `w_0` (64, 64),
`b_0` (64,), `w_1` (64, 10), `b_1` (10,), `train_signature`
(chữ ký dữ liệu train, seed, tham số và phiên bản) và `model_sha256`
(mã băm tham số). Lần chạy sau đọc lại checkpoint, kiểm tra chữ ký
và mã băm; nếu thay cấu hình huấn luyện thì chọn một đường dẫn
checkpoint mới cho thí nghiệm mới. Không tự ghi đè mô hình cũ.
Mọi chế độ dùng cùng checkpoint, không huấn luyện lại theo chế độ.

`results/tables/fp_reference_logits.npz` chứa logits FP32 (n_test, 10),
y_test, idx_test, accuracy (tỷ lệ từ 0 đến 1) và model_sha256.
Thứ tự các hàng khớp chính xác tập test GD02. Cùng phiên bản gói,
seed và môi trường chạy cho phép tái lập; không cam kết giống từng bit
giữa BLAS/hệ điều hành khác nhau.

```python
from src.cau_hinh import doc_cau_hinh, duong_dan
from src.mo_hinh import doc_mo_hinh_fp32
from src.quant_int8 import luong_tu_trong_so

cfg = doc_cau_hinh()
model = doc_mo_hinh_fp32(duong_dan(cfg, "checkpoint_fp32"))
# Một bộ trọng số INT8 dùng chung cho INT8_sym và UINT8_asym:
weights_int8 = luong_tu_trong_so(model.coefs_, model.intercepts_, cfg)
# model.kich_hoat(X_cal) trả input, hidden_relu, output_logits FP32.
# model.logits(X_test) trả logits trước softmax.
```

Giữ checkpoint đã thống nhất khi đo từng chế độ. Kết quả logits là
tệp sinh tự động, không sửa tay. Khi nộp đồ án, lưu checkpoint chung
để mọi thành viên có đúng cùng trọng số.

## GD04 – Chuyển mô hình sang FP16

Điều kiện: đã có checkpoint FP32 của GD03, giữ nguyên tập Digits và seed.
Chạy riêng phần FP16 từ gốc dự án:

```bash
python scripts/run_fp16.py --config config.yaml
python -m pytest tests/test_fp16.py -q
```

Script đọc và kiểm tra chữ ký checkpoint GD03; không gọi fit, không
hiệu chuẩn lại, không học tham số bằng tập test. Nếu checkpoint không
khớp cấu hình hoặc chưa có, chương trình báo lỗi thay vì huấn luyện lại.

Các tham số của MLP (trọng số và bias) được chuyển sang IEEE binary16:
1 bit dấu, 5 bit số mũ, 10 bit phần trị lưu (11 bit chính xác bao gồm
bit ẩn đối với số chuẩn), epsilon (2^{-10}), giá trị hữu hạn lớn nhất
65504, số dương chuẩn nhỏ nhất (2^{-14}), số dương dưới chuẩn nhỏ nhất
(2^{-24}). Chuyển đổi FP32 sang FP16 dùng chính sách cắt giá trị hữu
hạn ra ngoài miền [-65504, 65504], sau đó làm tròn gần nhất, hòa chọn
chẵn. Đây là bão hòa hữu hạn được chọn có chủ đích, không phải quy tắc
tràn mặc định sang vô cực của mọi phép ép kiểu IEEE.

Suy luận: đầu vào, trọng số, bias, kết quả mỗi phép nhân ma trận, phép
cộng bias, ReLU và logits đều là float16. Dùng toán tử NumPy trên CPU;
không khẳng định bộ tích lũy bên trong matmul dùng 16 bit hay đây là
tốc độ của phần cứng FP16 gốc. Tràn trong phép tính bị báo lỗi.
Logits được so với FP32 trước softmax, tính sai số bằng FP64.

Điểm khác giữa hai nguồn sai số cục bộ trên tensor nguồn x:
- cắt biên: clip(x) - x;
- làm tròn: FP16(clip(x)) - clip(x).

Dưới chuẩn/underflow thuộc sai số làm tròn. Đo riêng từng tensor
trọng số, bias và kích hoạt FP32 chuẩn (input, hidden_relu, output_logits).
Các sai số cục bộ không được cộng trực tiếp thành sai số logits cuối
vì phép nhân, cộng và ReLU truyền và biến đổi sai số trong mạng.

Tệp sinh tự động (không sử dụng để huấn luyện):
- paths.checkpoint_fp16 (mặc định results/models/model_fp16.npz):
  bốn tensor FP16, mã băm nguồn FP32 và mã băm mô hình FP16.
- paths.reference_logits: logits FP32 theo schema GD03, sinh lại từ
  chính checkpoint và thứ tự test đang dùng.
- results/tables/fp16_logits.npz: logits FP16, y_test, idx_test,
  accuracy, source_model_sha256 và model_sha256.
- results/tables/fp16_conversion.csv: min/max, số/tỷ lệ phần tử cắt
  biên, L2, MAE và MSE riêng của hai nguồn lỗi chuyển đổi trên từng tensor.
- results/tables/fp16_summary.csv: accuracy (tỷ lệ), giảm accuracy
  (điểm phần trăm), L2 toàn tensor, L2 tương đối, MAE, RMSE, sai số
  tuyệt đối lớn nhất, tỷ lệ trùng nhãn và số byte của tệp checkpoint
  NPZ không nén đo bằng stat. Thời gian còn để trống cho GD05;
  đây là bảng phụ, chưa phải kết quả tích hợp của toàn đồ án.

```python
from src.cau_hinh import doc_cau_hinh, duong_dan
from src.mo_hinh import doc_mo_hinh_fp32
from src.luong_tu_hoa.fp16 import doc_mo_hinh_fp16
from src.luong_tu_hoa.fp32 import logits_fp32

cfg = doc_cau_hinh()
model32 = doc_mo_hinh_fp32(duong_dan(cfg, "checkpoint_fp32"))
model16 = doc_mo_hinh_fp16(duong_dan(cfg, "checkpoint_fp16"), model_fp32=model32)
# logits_fp32(model32, X_test) và model16.logits(X_test) cùng thứ tự.
```

## GD05 – Giao thức đo chi phí FP32 và FP16

Từ gốc dự án, dùng cùng môi trường đã chạy GD03/04:

```bash
python scripts/benchmark_fp.py --config config.yaml
python -m pytest tests/test_do_chi_phi.py -q
```

Dùng đúng checkpoint FP32 đã chốt. Đọc model và chuẩn bị lô trước khi
đo; không huấn luyện lại. Hai phương án chạy tuần tự trên cùng CPU,
cùng dữ liệu, cùng số luồng BLAS/OpenMP (threadpoolctl), luân phiên
thứ tự theo vòng để giảm lệch do thứ tự chạy. Số warm-up và số lượt
đo lấy từ benchmark_t4 (mặc định 5 và 50). Dùng perf_counter_ns;
đổi kết quả sang giây. Không đo đọc tệp, tạo lô, hiệu chuẩn, tính
accuracy hay ghi tệp trong thời gian suy luận. Chuyển dtype đầu vào
và kiểm tra tensor trong hàm suy luận là một phần chi phí triển khai.
Hàm do_thoi_gian_nhieu_phuong_an trong src/do_chi_phi.py có thể dùng
lại cho INT8/UINT8; chuẩn bị scale và cùng bộ trọng số trước khi đo.

FP32 dùng NumPy float32; FP16 giữ nguyên cách suy luận NumPy float16
của GD04. Với INT8/UINT8 mô phỏng QDQ, phải ghi backend thực tế và
không diễn giải thời gian là hiệu năng kernel INT8/UINT8 chuyên dụng.
Giới hạn BLAS không cô lập tiến trình, không đảm bảo xung CPU cố định.
Nên chạy cả bốn phương án trên cùng máy, cùng môi trường, sau khi
đóng các ứng dụng nặng, không chạy song song hoặc chạy pytest cùng lúc.
Không trộn thời gian chạy trên máy khác nhau trong bảng chính.
Thời gian có dao động nên dùng trung vị, trung bình, độ lệch chuẩn mẫu;
không yêu cầu số thời gian giống từng bit giữa hai lần chạy.

Hai phép đo tách biệt:
- fixed_test: đúng 397 ảnh test mặc định; accuracy và L2 lấy từ GD04.
- size_sweep: M theo config (200, 400, 800, 1600, 3200 mặc định).
  Lặp tuần hoàn hàng của X_test nếu M vượt số ảnh. Chỉ dùng để khảo sát
  chi phí, không tính accuracy, tỷ lệ đạt hay CI trên số ảnh lặp.

Lý thuyết: với kiến trúc cố định, hai phép nhân ma trận có chi phí
O(M * (64*64 + 64*10)), tức O(M). Mảng đầu vào và kích hoạt cần bộ nhớ
làm việc O(M), nhưng dung lượng tệp trọng số độc lập M, tức O(1).
Đây là phân tích lý thuyết bộ nhớ làm việc, không phải số đo peak RAM.
Độ dốc thực nghiệm lấy OLS log(median thời gian) theo log(M) trên ít
nhất bốn kích cỡ. R² được tính trên thang log-log. Độ dốc có thể lệch 1
do chi phí cố định, triển khai NumPy, cache và cấp phát.

Tệp sinh ra:
- results/tables/fp_timing_runs.csv: từng lượt đo, mặc định 600 dòng
  (2 phương án × 6 nhóm kích cỡ × 50 lượt).
- results/tables/fp_timing_summary.csv: trung bình, trung vị, độ lệch
  chuẩn mẫu, min, max và số lượt, riêng cho từng nhóm.
- results/tables/fp_complexity.csv: bậc lý thuyết, độ dốc và R².
- results/figures/fp_benchmark_loglog.png: số đo và đường hồi quy.
- results/tables/fp_benchmark_reference.csv: hai dòng test cố định,
  thời gian trung vị, accuracy, L2, số byte tệp thực tế, backend và
  mã băm nguồn; có thể dùng khi tích hợp bảng kết quả chính.
- results/logs/fp_benchmark_environment.json: CPU, hệ điều hành,
  phiên bản gói, số luồng yêu cầu và số luồng thread pool ghi nhận,
  quy trình đo và mã băm checkpoint/test.

Không ghi đè ket_qua.csv của cả nhóm. Giữ nguyên bảng phụ GD04;
tổng hợp kết quả GD05 từ các tệp trên, không sửa số liệu bằng tay.
