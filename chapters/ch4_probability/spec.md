# Chương 4 – Spec

Mã nguồn: `mlmath/ch4.py` · Test: `chapters/ch4_probability/tests/test_ch4.py` (58 test)

Hàm cần cài (đề cương): perm, arrange, comb (log-gamma), total_probability, bayes, binom_pmf, poisson_pmf,
normal_pdf/cdf, uniform/exp sampler (biến đổi ngược), discrete_stats (EX, DX, Mod, Med), joint_table_stats,
sample_mvn (dùng cholesky Ch2)

| Nhóm | Hàm | Công thức | Biên / lỗi |
|---|---|---|---|
| Tổ hợp | permutations, arrangements, combinations, log_combinations | n!; A(n,k) = n!/(n−k)!; C(n,j) = C(n,j−1)(n−j+1)/j (chia hết từng bước); log C(n,k) bằng log-gamma | k > n → 0; n, k âm hoặc không nguyên → lỗi; n lớn dùng log |
| Xác suất | total_probability, bayes_posterior, simulate_bayes | P(B) = Σ P(Aᵢ)P(B\|Aᵢ); P(Aᵢ\|B) = P(Aᵢ)P(B\|Aᵢ)/P(B) | priors phải ≥ 0, tổng 1; P(B) = 0 → ZeroDivisionError |
| Rời rạc | binomial_pmf/cdf, most_likely_successes, hypergeometric_pmf, poisson_pmf/cdf | tính trong miền log để không tràn | mốt B(n,p) có thể có 2 giá trị |
| Liên tục | normal_pdf/cdf/ppf, uniform_pdf/cdf, exponential_pdf/cdf | Φ(z) = ½ erfc(−z/√2); phân vị chuẩn bằng chia đôi | đuôi trái dùng erfc; b ≤ a → ValueError |
| Sinh mẫu | sample_uniform, sample_exponential, sample_normal, sample_mvn, estimate_mvn | biến đổi ngược F⁻¹(u); Box–Muller; x = μ + Lz với Σ = LLᵀ (cholesky Ch2) | dùng 1 − u để tránh log 0 |
| Đại lượng ngẫu nhiên | DiscreteRV, JointDiscrete | EX, DX dạng tâm hoá, mốt; phân phối biên, EX, EY | xác suất âm hoặc tổng ≠ 1 → ValueError |
| Bất đẳng thức | markov_bound, chebyshev_bound, empirical_tail, empirical_deviation | P(X ≥ a) ≤ EX/a; P(\|X − EX\| ≥ ε) ≤ DX/ε² | cận cắt về 1 |
| Ứng dụng ML | CategoricalNaiveBayes | P(y\|x) ∝ P(y)∏P(xⱼ\|y), làm trơn Laplace α | tính trong miền log |

## Oracle
math.comb, math.perm, math.factorial; scipy.stats (binom, hypergeom, poisson, norm, expon, kstest); np.cov;
tính tay (ví dụ Bayes 3 giả thuyết, DiscreteRV (0,1,2,3) với xác suất (0.1, 0.3, 0.4, 0.2) → EX = 1.7, DX = 0.81);
mô phỏng Monte Carlo cho Bayes và bất đẳng thức Markov, Chebyshev.

## Phụ thuộc (hợp đồng giao diện)
- `cholesky` (Anh Hoàng, Ch2): `sample_mvn`. Import trực tiếp từ `mlmath.ch2`; bản tạm `mlmath/_compat.py` không có trên
  kho (làm `import mlmath.ch4` lỗi) nên đã bỏ (10/12/2026).
- `normal_ppf` được Ch6 dùng cho khoảng tin cậy.
