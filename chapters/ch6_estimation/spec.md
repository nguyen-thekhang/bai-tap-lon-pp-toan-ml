# Chương 6 – Spec

Mã nguồn: `mlmath/ch6.py` · Test: `chapters/ch6_estimation/tests/test_ch6.py` (29 test)

| Module | Hàm | Công thức | Biên / lỗi |
|---|---|---|---|
| sample_stats | sample_mean, sample_variance(corrected), sample_std | S²=(1/n)Σ(x−x̄)² ; S′²=(1/(n−1))Σ(x−x̄)² | n=1 mà corrected → ValueError; dùng dạng tâm hoá (ổn định khi dữ liệu lệch 1e9) |
| sample_stats | stats_from_freq_table, stats_from_intervals | đại diện = trung điểm khoảng | edges phải tăng chặt, len(edges)=len(freqs)+1 |
| sample_stats | sample_mean_vector_and_cov, variance_bias_simulation | Σ̂=(1/(n−1))Σ(x−x̄)(x−x̄)ᵀ | |
| confidence | ci_mean_known_sigma | x̄ ± z·σ/√n | γ∈(0,1); side ∈ two/lower/upper |
| confidence | ci_mean_unknown_sigma | x̄ ± t_{n−1}·S′/√n | |
| confidence | ci_proportion | f ± z√(f(1−f)/n) (Wald) | cắt về [0,1]; kém khi n nhỏ, f≈0/1 |
| confidence | ci_variance | ((n−1)S′²/χ²_{1−α/2}, (n−1)S′²/χ²_{α/2}) | giả thiết X chuẩn |
| confidence | coverage_simulation | đếm tỷ lệ khoảng chứa tham số thật, ≥10 000 lần | |
| ols | fit_line, design_matrix_poly, ols_normal_equations, ridge_map | b=Cov/Var ; w=(XᵀX)⁻¹Xᵀy ; w=(XᵀX+λI)⁻¹Xᵀy | mọi x bằng nhau, cột phụ thuộc, n<p → lỗi; λ≥0 |
| mle | mle_normal, mle_mvn, mle_categorical, mle_poisson, mle_exponential, mle_binomial_p (+ loglik_*) | μ̂=x̄, σ̂²=S² ; λ̂ᵢ=Xᵢ/n ; λ̂=x̄ ; λ̂=1/x̄ | |
| map_est | mle_bernoulli, map_bernoulli | θ̂=(m+α−1)/(n+α+β−2) | tham số hậu nghiệm <1 → ValueError (không có mode hữu hạn) |
| gaussian_classifier | GaussianGenerativeClassifier(ridge) | MLE μ_k, Λ_k theo lớp; log P(y)+log N(x;μ_k,Λ_k) | Λ_k suy biến → LinAlgError, ridge>0 để cứu |

## Oracle
np.var(ddof=0/1), np.cov, stats.norm/t/chi2 (interval, ppf), stats.norm.fit, stats.expon.fit, np.polyfit, np.linalg.lstsq, scipy.optimize.minimize / minimize_scalar, sklearn QDA; bảng t₀,₉₇₅(9)=2,262 và χ²₀,₉₅(10)=18,307; tính tay đường thẳng (1,2),(2,4),(3,5) → b=1,5, a=2/3; MAP Beta(2,2), 7/10 → 8/12.

## Phụ thuộc (hợp đồng giao diện)
- `inverse_gj` (Khang, Ch1): OLS và ridge. `numerical_gradient` (Quốc Trí, Ch3) và `gradient_descent` (Hồ Bảo, Ch5): kiểm tra MLE bằng số.
- `inverse_gj`, `rank` (Ch1) và `cholesky` (Ch2) được import trực tiếp từ `mlmath.ch1`, `mlmath.ch2`. Bản tạm `mlmath/_compat.py` không có trên kho (làm `import mlmath.ch6` lỗi) nên đã bỏ; `loglik_mvn` và bộ phân loại tính log det và nghịch đảo bằng `cholesky` và `inverse_gj` thay cho `np.linalg` (10/12/2026). Phân vị t và χ² lấy từ `scipy.special` (như tra bảng); phân vị chuẩn là bản tự cài (Ch4).
