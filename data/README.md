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
