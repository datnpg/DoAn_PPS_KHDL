# Bản dự đoán trước thí nghiệm

- **Học phần:** MTH10607 — Phương pháp số cho Khoa học Dữ liệu (Lớp 24TTH_TN)
- **Đề tài:** A4 — Cần bao nhiêu mẫu hiệu chuẩn
- **Nhóm thực hiện:** Nhóm 07 (Nguyễn Phúc Gia Đạt, Phan Tuấn Đạt, Phan Đức Huy)
- **Trạng thái:** Ghi nhận trước khi chạy thí nghiệm chính thức (khóa nội dung, không chỉnh sửa sau khi có số liệu; dùng để đối chiếu tại Mục 8 báo cáo).

---

## 1. Dự đoán so sánh giữa các phương án số học

- **D1 — FP16 so với chuẩn FP32:**
  Trên mô hình MLP `64 → 64 (ReLU) → 10` với dữ liệu đầu vào đã chuẩn hóa về `[0, 1]`, các giá trị trọng số và kích hoạt đều nằm rất xa giới hạn tràn số của FP16 (`max ≈ 65504`). Vì vậy FP16 sẽ không phát sinh sai số cắt biên (tràn số), chỉ còn sai số làm tròn bậc $\epsilon_{\text{mach, FP16}} = 2^{-10} \approx 9{,}77 \times 10^{-4}$. Sai số chuẩn $L_2$ của logits rất nhỏ và độ chính xác phân loại gần như giữ nguyên so với FP32 (mức giảm $< 0{,}5$ điểm phần trăm).

- **D2 — UINT8 bất đối xứng so với INT8 đối xứng:**
  Khi giữ chung cùng trọng số INT8 và cùng tập ảnh hiệu chuẩn, sau lớp kích hoạt ReLU mọi giá trị kích hoạt đều không âm ($a \ge 0$). INT8 đối xứng buộc phải dùng lưới `[-127, 127]` nên bỏ phí toàn bộ nửa âm, bước lượng tử là $\Delta_{\text{INT8}} = a_{\max}/127$. Ngược lại, UINT8 bất đối xứng đặt `zero_point = 0` và trải toàn bộ 256 mức `[0, 255]` lên nửa dương nên $\Delta_{\text{UINT8}} = a_{\max}/255 \approx \frac{1}{2}\Delta_{\text{INT8}}$. Do đó, ở cùng cỡ mẫu hiệu chuẩn $N$ lớn đủ để khống chế cắt biên, UINT8 được dự đoán có **sai số làm tròn nhỏ hơn, chuẩn $L_2$ logits nhỏ hơn và cần ít mẫu hiệu chuẩn hơn** để đạt yêu cầu giảm độ chính xác $< 0{,}5$ điểm phần trăm ở ít nhất 95% lần rút.

---

## 2. Dự đoán về vai trò của cỡ mẫu $N$, hai nguồn sai số và cách chọn ảnh

- **D3 — Cán cân sai số cắt biên và sai số làm tròn theo $N$:**
  - Khi $N$ rất nhỏ (ví dụ $N = 4$ hoặc $8$): ước lượng Min-Max từ tập hiệu chuẩn dễ hụt ngưỡng cực đại thật của tập đánh giá, làm **tỷ lệ kích hoạt vượt miền cao** và **sai số cắt biên** chiếm ưu thế, gây biến động lớn cho độ chính xác giữa các lần rút lặp.
  - Khi $N$ tăng dần ($N \ge 32$): ngưỡng cực đại ước lượng tiến sát miền thật, sai số cắt biên giảm nhanh về gần $0$, sai số còn lại chủ yếu là **sai số làm tròn** tỷ lệ với bước lượng tử $\Delta$. Tuy nhiên, nếu $N$ quá lớn và gặp ảnh có giá trị kích hoạt cực đoan, ngưỡng Min-Max giãn rộng sẽ làm tăng nhẹ bước lượng tử $\Delta$ (đánh đổi cắt biên – làm tròn).

- **D4 — Chọn mẫu phân tầng theo độ sáng so với chọn ngẫu nhiên:**
  Vì giá trị đầu vào ảnh tỷ lệ thuận với cường độ sáng điểm ảnh, việc phân tầng theo 4 nhóm tứ phân vị độ sáng và rút đều $N/4$ ảnh mỗi nhóm đảm bảo tập hiệu chuẩn luôn chứa cả ảnh tối lẫn ảnh sáng. Do đó, ở các cỡ mẫu $N$ nhỏ và trung bình ($N \in \{4, 8, 16, 32\}$), cách chọn phân tầng theo độ sáng được dự đoán cho **tỷ lệ vượt miền thấp hơn, độ phân tán độ chính xác nhỏ hơn và đạt ngưỡng tin cậy $\ge 95\%$ sớm hơn** so với chọn ngẫu nhiên.

---

## 3. Dự đoán về chi phí tính toán và dung lượng (Tiêu chí T4)

- **D5 — Thời gian chạy và dung lượng tệp thực tế:**
  - **Dung lượng tệp:** Tệp lưu FP16 giảm gần một nửa và tệp 8-bit giảm gần một phần tư phần dữ liệu trọng số so với FP32, nhưng tỷ lệ giảm tổng dung lượng tệp `.npz` trên đĩa sẽ **nhỏ hơn tỷ lệ lý thuyết** ($2\times$ và $4\times$) do MLP chỉ có 4.810 tham số nên phần siêu dữ liệu (header tệp nén, bias FP32, các `scale` và `zero_point`) chiếm tỷ trọng đáng kể.
  - **Thời gian chạy:** Về lý thuyết, pha hiệu chuẩn Min-Max có độ phức tạp $O(N)$ và pha suy luận có độ phức tạp $O(M)$ (độ dốc kỳ vọng $= 1$ trên thang log-log). Tuy nhiên khi đo trên CPU bằng mô phỏng lượng tử hóa NumPy, độ dốc thực nghiệm ở kích cỡ nhỏ có thể **nhỏ hơn 1** do chi phí cố định của vòng lặp Python/cấp phát bộ nhớ, và thời gian suy luận INT8/UINT8 mô phỏng có thể **chậm hơn FP32** do phải thực hiện thêm phép làm tròn, cắt biên và giải lượng tử hóa trên phần mềm.

---

## 4. Dự đoán cho Thí nghiệm nghịch (Tiêu chí T2)

- **D6 — Khi phương án tốt nhất bị thất bại:**
  Nếu tập hiệu chuẩn bị lệch phân bố độ sáng (chỉ rút từ nhóm ảnh tối nhất Q1) hoặc bị nhiễm 1 ảnh ngoại lai có biên độ lớn gấp $5\times$:
  - Trường hợp **chỉ lấy ảnh tối (Q1)**: ngưỡng $a_{\max}$ ước lượng quá nhỏ khiến tỷ lệ kích hoạt vượt miền trên tập đánh giá tăng vọt, kéo theo độ chính xác giảm mạnh bất kể tăng $N$.
  - Trường hợp **dính ảnh ngoại lai $5\times$**: ngưỡng Min-Max bị kéo giãn gấp nhiều lần làm bước lượng tử $\Delta$ phình to, sai số làm tròn bùng nổ khiến cả UINT8 và INT8 đều không đạt chuẩn dù tỷ lệ cắt biên bằng $0\%$.

