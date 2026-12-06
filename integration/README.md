# Phần C1 – Mini-pipeline tích hợp

**Người làm:** Khang (hỗ trợ: Quốc Trí) · **Công cụ AI:** Claude Code (Claude Opus 5.5) · **Mã prompt:** [C1-01], [C1-02]
Hồ sơ theo [flow/bai_toan_template.md](../flow/bai_toan_template.md), đi đủ 9 bước như các bài trong Phần B.

## 1. Đề bài (nhóm tự đặt theo gợi ý của đề)

> Xây dựng một pipeline phân loại nhị phân chỉ dùng hàm trong `mlmath/`: chia train/test → chuẩn hóa (fit trên tập
> train) → PCA (Chương 2) → hồi quy logistic bằng gradient descent (gradient Chương 3, thuật toán Chương 5) → ước lượng
> tham số và khoảng tin cậy. Đối chiếu từng bước với scikit-learn (chỉ làm oracle).

**Dữ liệu (tổng hợp, seed 0):** n = 300 mẫu, d = 6 đặc trưng. Hai biến ẩn z ∈ R², z ~ N(0, I); X = z·M + 0,5·nhiễu
(M ∈ R^{2×6} cố định); nhãn y ~ Bernoulli(σ(2,5·z₁ − 1,5·z₂)). Dữ liệu có cấu trúc 2 chiều thật nên PCA với k = 2
có ý nghĩa.

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** học có giám sát, phân loại nhị phân; ghép kiến thức Chương 1 (ma trận), 2 (PCA), 3 (gradient, Hessian
  của hàm mất mát logistic), 5 (gradient descent, Newton), 6 (MLE và khoảng tin cậy).
- **Công thức và shape** (n_tr = 210, n_te = 90 sau khi chia 70/30):
  - Chuẩn hóa: μ = (1/n)Σxᵢ, s = √((1/n)Σ(xᵢ − μ)²) (ddof = 0, như `StandardScaler`), x̃ = (x − μ)/s; X̃ (n, 6).
  - PCA: Z = (X̃ − mean)·P_k, P_k (6, 2) gồm 2 vector riêng ứng trị riêng lớn nhất của ma trận hiệp phương sai; Z (n, 2).
  - Logistic: thêm cột 1, Φ = [1, Z] (n, 3); L(w) = (1/n)Σ[log(1 + e^{φᵢᵀw}) − yᵢφᵢᵀw];
    ∇L = (1/n)Φᵀ(σ(Φw) − y); ∇²L = (1/n)Φᵀdiag(σ(1 − σ))Φ.
  - Ước lượng hợp lý cực đại ŵ = argmin L. Khoảng tin cậy Wald 95%: ŵⱼ ± z₀,₉₇₅·seⱼ, se = √diag((n·∇²L(ŵ))⁻¹),
    z₀,₉₇₅ ≈ 1,959964.
- **Rủi ro R6 (rò rỉ dữ liệu):** μ, s và các thành phần PCA phải tính **chỉ trên tập train**, rồi áp dụng nguyên cho
  tập test. Nếu fit trên toàn bộ dữ liệu, thông tin của tập test lọt vào mô hình và độ chính xác test bị lạc quan.
- **Điểm phải chốt:**
  1. Vector riêng có **dấu tùy ý**, nên so với scikit-learn phải so **xác suất dự đoán** hoặc so hệ số sau khi chỉnh dấu,
     không so trực tiếp hệ số.
  2. scikit-learn mặc định có chính quy hóa L2 (C = 1); muốn so với MLE không chính quy hóa phải đặt C rất lớn.
  3. Chương 6 (Thái Tuấn) chưa có hàm `ci_*`. Bước khoảng tin cậy **tạm** tính bằng Hessian (Chương 3) và `inverse_gj`
     (Chương 1); thay bằng hàm Chương 6 khi chương này merge.
  4. Logistic trên dữ liệu tách được hoàn toàn thì MLE không tồn tại (‖w‖ → ∞). Dữ liệu có nhiễu nhãn (Bernoulli)
     nên không tách được hoàn toàn.

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| ∇L, ∇²L của logistic | Có | `mlmath.ch3.numerical_gradient/hessian` (test) | ⏳ |
| PCA qua chéo hóa ma trận hiệp phương sai | Có | `sklearn.decomposition.PCA` (test) | ⏳ |
| Wald CI từ ma trận thông tin Fisher | Có | Mô phỏng độ phủ (test) | ⏳ (bài giảng Chương 6) |

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải** (file [pipeline.py](pipeline.py)):
1. `make_dataset(n, seed)` sinh dữ liệu như mục 1.
2. `train_test_split(X, y, test_ratio=0.3, seed)` hoán vị chỉ số bằng `rng.permutation`.
3. `standardize_fit(X_tr)` → (μ, s), cột có s ≈ 0 thì báo lỗi; `standardize_apply(X, μ, s)`.
4. `mlmath.ch2.pca(X̃_tr, k=2)` → mean, components; chiếu tập test bằng `mlmath.ch1.matmul`.
5. `fit_logistic(Φ_tr, y_tr)`: `mlmath.ch5.gradient_descent` (backtracking) với `mlmath.ch3.loss_logistic`,
   `grad_logistic`; đối chiếu `mlmath.ch5.newton` với `hess_logistic`.
6. `wald_ci(Φ_tr, y_tr, ŵ)`: H = `hess_logistic`; Cov = `inverse_gj`(n·H); se = √diag; CI = ŵ ± 1,959964·se.
7. Dự đoán ŷ = 1{σ(Φw) ≥ 0,5}; độ chính xác trên tập test.
8. Minh họa R6: lặp lại với chuẩn hóa + PCA fit trên **toàn bộ** dữ liệu, so độ chính xác.

**Hàm dùng lại:** Ch1 `matmul`, `inverse_gj`, `transpose`; Ch2 `pca`; Ch3 `sigmoid`, `loss_logistic`, `grad_logistic`,
`hess_logistic`; Ch5 `gradient_descent`, `newton`. scikit-learn chỉ dùng trong test.

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**

| # | Nguồn | Kiểm tra | Kỳ vọng |
|---|---|---|---|
| 1 | Tính chất | chia train/test | 210/90 mẫu, không giao nhau, hợp lại đủ 300, cùng seed thì cùng kết quả |
| 2 | Oracle `StandardScaler` | chuẩn hóa fit trên train | μ, s khớp tới 1e-12; train có trung bình 0, độ lệch 1; test thì **không** đúng bằng 0, 1 (chứng tỏ không rò rỉ) |
| 3 | Oracle `PCA` | tỷ lệ phương sai giữ lại; không gian con | explained_ratio khớp tới 1e-8; \|cos\| giữa thành phần tương ứng = 1 (sai khác dấu) |
| 4 | Tính chất | gradient descent | hội tụ (‖∇L‖ < 1e-6); L không tăng theo vòng lặp |
| 5 | Thuật toán độc lập | Newton (`ch5.newton`) | ŵ trùng gradient descent tới 1e-5 |
| 6 | Oracle `LogisticRegression(C=1e10)` | trên cùng đặc trưng Φ | xác suất dự đoán tập test khớp tới 1e-4; độ chính xác bằng nhau |
| 7 | Oracle | se từ `inverse_gj` | khớp `np.linalg.inv` tới 1e-10; ∇²L giải tích khớp `numerical_hessian` tới 1e-6 |
| 8 | Mô phỏng | độ phủ CI 95% trên dữ liệu logistic biết trước w (không PCA), 200 lần lặp | tỷ lệ phủ trong [0,90; 0,99] |
| 9 | Thống kê (lỏng) | độ chính xác tập test | > 0,75 (nhãn có nhiễu Bernoulli nên không thể đạt 100%) |

## 4. Code (template T1)
_(điền sau khi có code)_

## 5. Hiểu code · GATE 3
_(điền sau khi có code)_

## 6. Kết quả
_(điền sau khi chạy)_

## 7. Test kết quả · GATE 4
_(điền sau khi có test)_

## 8. Gỡ lỗi
_(điền nếu có)_

## 9. Phản tư · GATE 5
_(điền cuối cùng)_
