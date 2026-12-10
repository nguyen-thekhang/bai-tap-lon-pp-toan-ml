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
  3. Chương 6 chỉ có khoảng tin cậy cho trung bình, tỷ lệ và phương sai (`ci_*`), không có khoảng cho hệ số hồi quy.
     Ma trận hiệp phương sai của ŵ tính bằng Hessian (Chương 3) và `inverse_gj` (Chương 1); phân vị z₀,₉₇₅ lấy từ
     `normal_ppf` của Chương 4 (cập nhật 10/12/2026, trước đó ghi tay hằng số).
  4. Logistic trên dữ liệu tách được hoàn toàn thì MLE không tồn tại (‖w‖ → ∞). Dữ liệu có nhiễu nhãn (Bernoulli)
     nên không tách được hoàn toàn.

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| ∇L, ∇²L của logistic | Có | `mlmath.ch3.numerical_gradient/hessian` (test) | ⏳ |
| PCA qua chéo hóa ma trận hiệp phương sai | Có | `sklearn.decomposition.PCA` (test) | ⏳ |
| Wald CI từ ma trận thông tin Fisher | Có | Mô phỏng độ phủ (test) | `Math_for_ML_chapter5,6.pdf` tr. 20 (mục 5.2.2a): KTC đối xứng X̄ ± u·S/√n, cùng dạng ước lượng ± phân vị chuẩn × sai số chuẩn. Slide không có phần thông tin Fisher. Khang cần xác nhận |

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
| 9′ | *Sửa ở bước 8* | độ chính xác tập test | trong [Bayes − 3SE; Bayes + 3SE] = [0,714; 0,950]; trung bình 10 seed trong [0,75; 0,832] |

## 4. Code (template T1)
- Prompt: [C1-02]. File [pipeline.py](pipeline.py): `make_dataset`, `train_test_split`, `standardize_fit`,
  `standardize_apply`, `add_bias`, `fit_logistic` (GD), `fit_logistic_newton`, `wald_ci`, `predict_proba`, `accuracy`,
  `run_pipeline`; `sklearn_reference` chỉ để đối chiếu; `plot_scores` lưu [pipeline_pca.png](pipeline_pca.png).
- So với hướng giải: đúng 8 bước. Phần tính toán chỉ dùng hàm trong `mlmath/`.

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 2. Chia train/test | `idx = np.random.default_rng(seed).permutation(n)`; `te, tr = idx[:n_te], idx[n_te:]` |
| 3. Chuẩn hóa (fit trên train) | `mu, s = standardize_fit(X_fit)` với `X_fit = X_tr` (mặc định) |
| 4. PCA | `P = pca(standardize_apply(X_fit, mu, s), k)`; `project(A) = matmul(standardize_apply(A) − mean, components)` |
| 5. Logistic | `gradient_descent(loss_logistic, grad_logistic, 0, method="backtracking")` |
| 6. Khoảng tin cậy | `cov = inverse_gj(n * hess_logistic(w, Phi, y))`; `se = sqrt(diag(cov))`; `w ± Z_975·se`, `Z_975 = normal_ppf(0.975)` (Ch4) |
| 7. Dự đoán | `sigmoid(matmul(Phi, w))`; `accuracy` với ngưỡng 0,5 |
| 8. Minh họa R6 | `run_pipeline(..., fit_on_all=True)` |

**Khang tự viết lại bằng lời của mình** (⏳). Câu tự kiểm tra:
- Vì sao `wald_ci` phải nhân Hessian với n? (`hess_logistic` là Hessian của hàm mất mát **trung bình**.)
- Vì sao so xác suất dự đoán với scikit-learn mà không so hệ số w?
- Nếu fit chuẩn hóa trên toàn bộ dữ liệu thì sai ở đâu, dù độ chính xác có thể không đổi?

## 6. Kết quả
```text
$ python -m integration.pipeline
Ty le phuong sai giu lai (k = 2): [0.5953, 0.2287] | tong = 0.824
GD: 162 vong lap, |grad| = 9.4e-09, hoi tu = True
Newton: 6 vong lap, max |w_GD - w_Newton| = 8.9e-08
 he so         w       se                 CI 95%
    w0   -0.3404   0.1828   [ -0.6988,   0.0179]
    w1   -0.6020   0.1164   [ -0.8301,  -0.3739]
    w2    1.3628   0.2137   [  0.9440,   1.7816]
Do chinh xac: train 0.7810 | test 0.7333 | sklearn test 0.7333
max |p_test - p_test(sklearn)| = 2.5e-08
Ty le phuong sai sklearn: [0.5953, 0.2287]
Ro ri (fit chuan hoa + PCA tren toan bo du lieu): test 0.7333
```
![Dữ liệu train sau PCA và biên quyết định](pipeline_pca.png)

**Diễn giải:**
- 2 thành phần chính giữ 82,4% phương sai, khớp scikit-learn. Gradient descent hội tụ sau 162 vòng; Newton chỉ cần
  6 vòng và cho cùng ŵ (lệch 9·10⁻⁸). Đúng như lý thuyết: Newton hội tụ bậc hai nhưng mỗi vòng phải giải hệ với Hessian.
- Xác suất dự đoán trên tập test trùng scikit-learn tới 2,5·10⁻⁸, nên mọi bước của pipeline tự cài là đúng.
- Khoảng tin cậy của w₀ chứa 0 (hệ số chặn không có ý nghĩa thống kê ở mức 5%); w₁, w₂ khác 0 rõ rệt.
- Độ chính xác test 0,733 thấp hơn mức kỳ vọng ban đầu (xem mục 8). Trên 10 seed, trung bình là 0,78, giới hạn Bayes
  là 0,832.
- Rò rỉ dữ liệu: fit chuẩn hóa + PCA trên toàn bộ dữ liệu làm đổi tham số chuẩn hóa (test xác nhận) nhưng ở đây không
  đổi độ chính xác, vì hai bước này không dùng nhãn và dữ liệu đồng nhất. Quy trình vẫn sai; với bước có dùng nhãn
  (chọn đặc trưng, chọn siêu tham số) thì mức lạc quan sẽ lớn hơn nhiều.
- Độ phủ của khoảng tin cậy Wald 95% qua mô phỏng 200 lần (600 khoảng): **571/600 = 95,2%**.

**Bảng so sánh dùng cho báo cáo (mục C.1):**

| Chỉ số | Pipeline của nhóm | scikit-learn | Chênh lệch |
|---|---|---|---|
| Tỷ lệ phương sai giữ lại (k = 2) | 0,5953 + 0,2287 = 0,8240 | 0,5953 + 0,2287 | < 10⁻⁸ |
| Độ chính xác tập test | 0,7333 | 0,7333 | 0 |
| Xác suất dự đoán tập test | — | — | max 2,5·10⁻⁸ |
| Hệ số w (GD so với Newton) | 162 vòng / 6 vòng | — | 8,9·10⁻⁸ |

## 7. Test kết quả · GATE 4
- File: [test_pipeline.py](test_pipeline.py), 15 test ứng với đáp án 1–9 (2 test mô phỏng đánh dấu `slow`).
  Test thứ 15 (`test_z975_from_ch4_matches_scipy`) thêm ngày 10/12/2026 khi đổi sang `normal_ppf` của Chương 4.
- `pytest integration`: 15 passed (khoảng 7 giây).

## 8. Gỡ lỗi

| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| Đáp án 9 “độ chính xác test > 0,75” không đạt: thực tế 0,7333 | 6 (chạy ra kết quả) | Ngưỡng được đặt ở bước hướng giải **mà không tính**. Kiểm tra: scikit-learn cũng ra 0,7333, nên không phải lỗi code | 3 (sửa đáp án) | Tính giới hạn Bayes bằng Monte Carlo: 0,832; sai số chuẩn với 90 mẫu test là 0,039. Đáp án mới: độ chính xác nằm trong [Bayes − 3SE; Bayes + 3SE] = [0,714; 0,950]; trung bình 10 seed trong [0,75; giới hạn Bayes]. Seed 0 là lần chia kém nhất trong 20 seed đã thử (0,733), trung bình 20 seed là 0,796 |

Dòng đáp án 9 ở mục 3 giữ nguyên để thấy lỗi; đáp án đã sửa nằm trong `test_accuracy_within_bayes_band` và
`test_mean_accuracy_over_seeds`.

## 9. Phản tư · GATE 5
- Mọi kiểm tra **tất định** (khớp scikit-learn, khớp Newton, khớp `np.linalg.inv`, khớp Hessian số) đạt ngay. Chỗ
  duy nhất sai là một kỳ vọng **thống kê** đặt theo cảm tính. Bài học: ngưỡng thống kê phải tính từ mô hình (giới hạn
  Bayes, sai số chuẩn theo cỡ mẫu), không đặt một con số “nghe hợp lý”.
- Bản đầu ghi tay hằng số z₀,₉₇₅ vì lúc đó chưa có Chương 4, 6. Ngày 10/12/2026 đã thay bằng `normal_ppf(0.975)` của
  Chương 4 (lệch hằng số cũ 4,4·10⁻¹⁶) và thêm test đối chiếu `scipy.stats.norm.ppf`; test độ phủ vẫn đạt. `wald_ci`
  giữ nguyên vì Chương 6 không có khoảng tin cậy cho hệ số hồi quy.
- Pipeline là bằng chứng các chương ghép được với nhau: Ch1 (`matmul`, `inverse_gj`) → Ch2 (`pca`, dùng lại
  `orthogonal_diagonalize`) → Ch3 (`loss/grad/hess_logistic`) → Ch5 (`gradient_descent`, `newton`).
- **Còn chờ người:** GATE 1 (Khang xác nhận phần đối chiếu Wald CI với slide Chương 6 tr. 20 ở mục 2), GATE 3 (Khang tự giải thích,
  Quốc Trí hỗ trợ phần logistic).
