# Chương 6 – Đặc trưng mẫu và phương pháp ước lượng: Phân tích (≤ 1 trang)

Trọng tâm: Đặc trưng mẫu, khoảng tin cậy, OLS, MLE, MAP

## Bài tự đặt
| Bài | Loại | Dữ liệu | Oracle | Kết quả / sai số |
|---|---|---|---|---|
| 1 | Cơ bản | | | |
| 2 | Ứng dụng ML | | | |

## Kết quả kiểm chứng chính
- - **Chệch của phương sai** (n=5, σ²=4, 200 000 mẫu): trung bình S² = 3,190 (lý thuyết (n−1)/n·σ² = 3,2); trung bình S′² = 3,988 (lý thuyết 4,0).
- **Độ phủ khoảng tin cậy** (10 000 lần lặp):

| Loại | γ=0,90 | γ=0,95 | γ=0,99 |
|---|---|---|---|
| Trung bình, σ đã biết (n=20) | 0,904 | 0,952 | 0,991 |
| Trung bình, σ chưa biết, Student (n=10) | 0,907 | 0,955 | 0,992 |
| Phương sai, χ² (n=15) | 0,896 | 0,948 | 0,990 |

  Sai số mô phỏng cho phép ≈ 4√(γ(1−γ)/10000) (≈0,012 với γ=0,9), mọi ô đều nằm trong ngưỡng.
- **Tỷ lệ (Wald)**: n=15, p=0,1 → phủ chỉ 0,792 (mục tiêu 0,95); n=500, p=0,4 → 0,951. Wald cần n lớn và p không sát 0/1.
- **Dùng z thay t với n=5**: phủ < 0,90 thay vì 0,95 (test `test_wrong_t_vs_z_matters_for_small_n`).
- **OLS**: phương trình chuẩn khớp np.linalg.lstsq và np.polyfit tới 1e-8; gradient của ‖Xw−y‖² tại nghiệm có chuẩn < 1e-5 (kiểm bằng numerical_gradient).
- **MLE** khớp scipy (norm.fit, expon.fit) và cực đại hoá log-hợp lý: nhiễu loạn ngẫu nhiên đều làm log-hợp lý giảm; gradient ascent số cho μ̂ lệch < 1e-5, σ̂² lệch tương đối < 1e-4. Sai số MLE của μ giảm đúng theo 1/√n (tỷ lệ RMSE n=25 và n=400 ≈ 4).
- **MAP** (θ thật 0,4, tiên nghiệm lệch Beta(10,2)): 2/5 mẫu → 0,733; 20/50 → 0,483; 2000/5000 → 0,401, tiến về MLE=0,4 khi n tăng. α=β=1 thì MAP = MLE.
- Bộ phân loại Gaussian**: khớp QDA của sklearn (≥99,5 % cùng nhãn, xác suất lệch ≤0,02), độ chính xác > 85 % trên hai khối dữ liệu tự sinh.

## Câu hỏi phản biện

### 1. Vì sao MLE của phương sai chuẩn bị chệch?
> _trả lời_MLE của phương sai chuẩn bị chệch vì công thức cực đại hóa likelihood cho kết quả:

σ²_MLE = (1/n) Σ(xi-x̄)²

Trong khi kỳ vọng của ước lượng này bằng:

((n-1)/n)σ²

nên nhỏ hơn giá trị thật của phương sai.

### 2. MAP khác MLE ở đâu, và khi nào hai ước lượng trùng nhau (α = β = 1)?
> _trả lời_MAP sử dụng thêm thông tin tiên nghiệm còn MLE chỉ sử dụng dữ liệu quan sát.

Hai ước lượng trùng nhau khi prior là phân phối đều, ví dụ Beta(1,1) trong bài toán Bernoulli.

### 3. Tiên nghiệm liên hợp là gì và vì sao thuận tiện?
> _trả lời_Tiên nghiệm liên hợp là tiên nghiệm giúp phân phối hậu nghiệm vẫn thuộc cùng họ phân phối với tiên nghiệm.

Ví dụ:

Beta + Bernoulli

sẽ cho hậu nghiệm tiếp tục là phân phối Beta.

Điều này giúp việc tính toán đơn giản và có công thức đóng.

## AI sai ở đâu trong chương này
- AI từng sử dụng phương sai không chệch (1/(n-1)) khi suy ra công thức MLE của phương sai chuẩn. Sau khi đối chiếu lại quá trình cực đại hóa log-likelihood, nhóm xác nhận MLE phải dùng hệ số 1/n.ss
