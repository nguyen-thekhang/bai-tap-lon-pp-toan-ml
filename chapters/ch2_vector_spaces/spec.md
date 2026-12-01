# Chương 2 – Spec

Mỗi hàm một mục, theo [flow/spec_template.md](../../flow/spec_template.md).

## 0. Quy ước chung (chốt trước khi viết mã – RULES.md §2.3)

| Vấn đề | Quy ước |
|---|---|
| Hệ vector | Ma trận `V` shape `(n, k)`, **mỗi CỘT là một vector** của ℝⁿ (hoặc ℂⁿ). Nhất quán với `QᵀQ = I` và với ma trận cơ sở `B*`, `S*` trong bài giảng. Khi đề cho vector dạng hàng thì truyền `V.T`. |
| Ma trận chuyển cơ sở | `change_of_basis_matrix(B, S)` trả `P(B→S) = B*⁻¹·S*`: **cột j của P là tọa độ của s_j trong cơ sở B**, và `[u]_B = P·[u]_S`. Tính bằng khử Gauss–Jordan `(B* \| S*) → (I \| P)`. (Nhiều sách tiếng Anh gọi chính ma trận này là “từ S sang B”: đây là chỗ dễ nhầm, xem câu phản biện 3.) |
| Đa thức đặc trưng | `char_poly(A)` trả hệ số của **det(λI − A)** (đa thức monic), thứ tự từ bậc cao xuống thấp. Khác det(A − λI) trong bài giảng một hệ số (−1)ⁿ; trị riêng giống nhau. |
| Tìm nghiệm đa thức đặc trưng | Bậc bất kỳ: **Durand–Kerner tự cài** (`poly_roots`, 500 vòng lặp). Ma trận **đối xứng**: không cần nghiệm đa thức, dùng **Jacobi** (`orthogonal_diagonalize`). Không dùng `np.roots` (bên trong nó gọi `eigvals`). Đã ghi rõ ở đây; nếu giảng viên cấm thì chỉ phải đổi `poly_roots`. |
| Chéo hóa | `orthogonal_diagonalize(A)` trả `(w, P)`: `w` shape `(n,)` tăng dần, cột `P[:, j]` là vector riêng đơn vị ứng với `w[j]`; `A = P·diag(w)·Pᵀ`. Dấu mỗi cột chuẩn hóa: thành phần khác 0 đầu tiên dương. |
| Ngưỡng | Mọi so sánh với 0 dùng `tol` (tham số, mặc định `1e-10`), **tương đối** theo phần tử lớn nhất của đầu vào. |
| Hàm Chương 1 dùng lại | Chỉ `mlmath.ch1.matmul` (đã merge). `inverse_gj`, `det_triangular`, `rank` của Khang chưa có: Ch2 tự có hàm private `_solve`, `_rref`, `_det`; khi Khang merge thì thay (ghi trong `prompts.md`). |
| Cấm (RULES §4) | `np.linalg.*` (đặc biệt `qr/eig/eigh/eigvals/cholesky/norm`), `scipy.*`, `sympy`, `sklearn`, `@`, `np.dot/matmul/einsum/tensordot/inner/vdot`. Test tĩnh bằng `ast` kiểm tra cả module. |
| Chung | Không sửa mảng đầu vào; type hint + docstring; sai đầu vào → `ValueError`; không trả `None` âm thầm. |

Hàm cần cài: is_linearly_independent, rank_of_vectors, extract_basis, norm_2, norm_inf, norm_p, norm_frobenius, change_of_basis_matrix, gram_schmidt, kernel_basis, image_basis, char_poly, eigenspace, orthogonal_diagonalize, sylvester_positive_definite, cholesky
Hàm phụ trợ theo “Cài đặt bắt buộc”: coordinates, unit_ball_points, plot_unit_balls, linear_map_matrix, is_linear_map, similar_matrix, poly_roots, eigenvalues, matrix_power_diag, leading_principal_minors, pca.

---

## Spec: rank_of_vectors / is_linearly_independent / extract_basis

**Mục tiêu:** hạng (= số chiều của không gian sinh), kiểm tra độc lập tuyến tính, trích cơ sở từ hệ sinh.

**Công thức:** khử Gauss–Jordan `V → R` (dạng bậc thang rút gọn). `rank = số cột pivot`; độc lập ⇔ `rank = k`; cơ sở của span = **các cột gốc** của `V` tại vị trí pivot.

**Đầu vào:** `V` array-like 2 chiều `(n, k)`, thực hoặc phức; `tol: float = 1e-10`.

**Đầu ra:** `rank_of_vectors` → `int`; `is_linearly_independent` → `bool`; `extract_basis` → `(B, idx)` với `B` shape `(n, r)` gồm các cột gốc, `idx` list chỉ số cột (tăng dần).

**Ràng buộc:** chỉ dùng NumPy cơ bản + `_rref` tự cài. Không dùng `np.linalg.matrix_rank`.

**Raises:** `ValueError` nếu `V` không 2 chiều.

**Trường hợp biên:**
1. Hệ rỗng `k = 0` → hạng 0, độc lập (đúng theo định nghĩa), `B` shape `(n, 0)`.
2. Có vector 0 / hai vector trùng nhau / hệ nhiều vector hơn số chiều (k > n) → phụ thuộc.
3. Ma trận gần suy biến (`1e-13` nhiễu) → coi là phụ thuộc với `tol` mặc định.

**Oracle kiểm chứng:**
1. Tính tay: {(1,1,1),(1,1,0),(0,1,1)} độc lập; {(1,2),(2,4),(0,1)} có hạng 2, cơ sở là cột 0 và 2.
2. Thư viện: `np.linalg.matrix_rank` trên ma trận ngẫu nhiên hạng thấp (xây `U·W`, seed cố định).
3. Tính chất: các cột `extract_basis` độc lập và có cùng hạng với `V`; rank ≤ min(n, k).

**Definition of Done:** khớp `matrix_rank` trên mọi ca; test pass; giải thích được vì sao chọn cột *gốc* chứ không phải cột của R.

## Spec: norm_2, norm_inf, norm_p, norm_frobenius

**Mục tiêu:** các chuẩn vector và chuẩn Frobenius, cộng hàm vẽ hình cầu đơn vị trong ℝ².

**Công thức:** ‖x‖₂ = (Σ|xᵢ|²)^{1/2}; ‖x‖∞ = maxᵢ|xᵢ|; ‖x‖ₚ = (Σ|xᵢ|ᵖ)^{1/p}, p ≥ 1; ‖A‖_F = (Σᵢⱼ|aᵢⱼ|²)^{1/2}.
Để tránh tràn số: đặt m = max|xᵢ|, tính m·(Σ|xᵢ/m|ᵖ)^{1/p} (m = 0 → 0).

**Đầu vào:** `x` array-like 1 chiều (số thực/phức); `p: float ≥ 1` (cho phép `np.inf` → `norm_inf`); `A` 2 chiều cho Frobenius.

**Đầu ra:** `float`.

**Raises:** `ValueError` nếu `x` không 1 chiều / `A` không 2 chiều; `p < 1` hoặc `p` là NaN.

**Trường hợp biên:** (1) vector rỗng → 0.0; (2) vector 0; (3) phần tử cực lớn `1e200` (không tràn); (4) phần tử phức; (5) `p = 1`, `p = 2`, `p = inf` khớp công thức riêng.

**Oracle:** tính tay ‖(3,−4)‖₂ = 5, ‖(1,−2,3)‖₁ = 6, ‖·‖∞ = 3; `np.linalg.norm(x, ord)` (chỉ trong test); tính chất: dương xác định, thuần nhất ‖αx‖ = |α|‖x‖, bất đẳng thức tam giác, ‖x‖∞ ≤ ‖x‖₂ ≤ ‖x‖₁.

**`unit_ball_points(p, n=720)` / `plot_unit_balls(ps, path)`:** điểm x/‖x‖ₚ theo n hướng đều trên [0, 2π); mọi điểm có chuẩn = 1 (test kiểm tra). Hình lưu ở `docs/ch2_unit_balls.png`.

**Definition of Done:** sai số tương đối ≤ 1e-12 so với `np.linalg.norm`; test pass; giải thích được vì sao p < 1 không phải chuẩn.

## Spec: change_of_basis_matrix, coordinates

**Mục tiêu:** ma trận chuyển cơ sở và tọa độ một vector trong cơ sở mới.

**Công thức:** `(B* | S*) → (I | P)` bằng Gauss–Jordan ⇒ `P = B*⁻¹S*`, `[u]_B = P·[u]_S`. `coordinates(B, u)` giải `B*·c = u`.

**Đầu vào:** `B`, `S` ma trận vuông `(n, n)` có cột độc lập (hai cơ sở), `u` vector độ dài n.

**Đầu ra:** `P` `(n, n)`; `c` `(n,)`.

**Raises:** `ValueError` nếu shape không khớp hoặc `B` suy biến (các cột phụ thuộc).

**Trường hợp biên:** (1) `B = S` → `P = I`; (2) `B = I` → `P = S`; (3) n = 1; (4) `B` suy biến → `ValueError`; (5) ℝ⁴.

**Oracle:** tính tay (R²: B = {(1,0),(1,1)}, S = chính tắc ⇒ P = [[1,−1],[0,1]]); `np.linalg.solve`; tính chất `P(B→S)·P(S→B) = I`, `[u]_B = P·[u]_S`, `B*·[u]_B = u`.

**Definition of Done:** sai số ≤ 1e-10 so với `solve`; test pass; tự trả lời được “P(B→S) hay P(S→B)” theo quy ước ở §0.

## Spec: gram_schmidt

**Mục tiêu:** trực chuẩn hóa hệ độc lập tuyến tính, giữ nguyên không gian sinh.

**Công thức:** `q̃_j = v_j − Σ_{i<j} ⟨q_i, v_j⟩ q_i`, `q_j = q̃_j / ‖q̃_j‖`. Cổ điển (`modified=False`) dùng `v_j` trong tích vô hướng; biến thể modified (MGS) dùng vector đang bị trừ dần.

**Đầu vào:** `V` `(n, k)` độc lập; `tol`; `modified: bool = False`.

**Đầu ra:** `Q` `(n, k)` với `QᴴQ = I`; `span(Q[:, :j]) = span(V[:, :j])` với mọi j.

**Raises:** `ValueError` nếu không 2 chiều, `k > n`, hoặc có cột phụ thuộc (‖q̃_j‖ ≤ tol·max|V|).

**Trường hợp biên:** (1) k = 1 chỉ chuẩn hóa; (2) vector đầu đã trực giao; (3) cột phụ thuộc → `ValueError`; (4) ma trận Hilbert 8×8 hoặc cột gần song song: kiểm tra CGS mất trực giao nhiều hơn MGS; (5) số phức.

**Oracle:** tính tay đề mẫu {(1,1,1),(1,1,0),(0,1,1)} (kết quả đóng ở `analysis.md`); `np.linalg.qr` (so `|Q|` vì dấu có thể khác); tính chất `QᴴQ = I`, `V = Q·R` với R tam giác trên đường chéo dương, hạng `[V | Q]` = k.

**Definition of Done:** `‖QᵀQ − I‖_max ≤ 1e-12` trên ca tốt; test pass; giải thích được vì sao CGS mất trực giao.

## Spec: kernel_basis, image_basis, linear_map_matrix, is_linear_map, similar_matrix

**Mục tiêu:** từ công thức ánh xạ tuyến tính lập ma trận, tìm Ker f, Im f, đổi cơ sở.

**Công thức:** `A[:, j] = f(e_j)`; Ker = nghiệm `A x = 0`: với mỗi cột tự do j, `x_j = 1`, `x_{pivot i} = −R[i, j]`; Im = các cột pivot **gốc** của A; `dim Im + dim Ker = n`; `A′ = P⁻¹·A·P` (P có cột là cơ sở mới viết trong cơ sở cũ).

**Đầu vào:** `A` `(m, n)`; `f` callable nhận vector độ dài n, trả vector độ dài m; `P` `(n, n)` khả nghịch.

**Đầu ra:** `kernel_basis` → `(n, d)`; `image_basis` → `(m, r)`; `linear_map_matrix` → `(m, n)`; `is_linear_map` → `bool` (kiểm tra ngẫu nhiên, seed cố định: f(αx + βy) = αf(x) + βf(y)); `similar_matrix` → `(n, n)`.

**Raises:** `ValueError` nếu `A` không 2 chiều; `P` không vuông / suy biến / sai cỡ; `f` trả sai độ dài.

**Trường hợp biên:** (1) A đầy hạng cột → Ker = {0}, cơ sở shape `(n, 0)`; (2) A = 0 → Ker = ℝⁿ, Im rỗng; (3) A đầy hạng hàng; (4) `f` không tuyến tính (có hằng số) → `is_linear_map` = False; (5) `P = I`.

**Oracle:** tính tay đề mẫu f(x,y,z) = (2x, x+y, x−y, x+z): ma trận 4×3, hạng 3, Ker = {0}, Im có 3 cơ sở; `scipy.linalg.null_space` (so không gian bằng ma trận chiếu); tính chất `A·K = 0`, rank–nullity, `trace(P⁻¹AP) = trace(A)`.

**Definition of Done:** `‖A·K‖_max ≤ 1e-10`; rank–nullity đúng trên 50 ma trận ngẫu nhiên (seed); test pass.

## Spec: char_poly, poly_roots, eigenvalues, eigenspace

**Mục tiêu:** trị riêng, vector riêng của ma trận vuông.

**Công thức:** Faddeev–LeVerrier: `M₀ = 0, c_n = 1`; với k = 1..n: `M_k = A·M_{k−1} + c_{n−k+1}·I`, `c_{n−k} = −tr(A·M_k)/k` ⇒ `det(λI − A) = Σ c_i λⁱ`. `eigenspace(A, λ) = Ker(A − λI)`. Nghiệm: Durand–Kerner `z_i ← z_i − p(z_i)/Π_{j≠i}(z_i − z_j)` (không chỉnh Newton thêm, vì Newton trên nghiệm bội chỉ hội tụ tuyến tính).

**Đầu vào:** `A` `(n, n)`; `lam` số; `tol`.

**Đầu ra:** `char_poly` → `(n+1,)` hệ số (cao → thấp); `poly_roots` → mảng phức `(n,)` sắp theo (Re, Im); `eigenvalues(A)` → mảng phức; `eigenspace` → `(n, d)` (d = 0 nếu λ không là trị riêng).

**Raises:** `ValueError` nếu `A` không vuông; hệ số đầu bằng 0.

**Trường hợp biên:** (1) A 1×1; (2) ma trận 0 (đa thức λⁿ); (3) trị riêng bội (ma trận B đề mẫu, trị riêng 5 bội 2); (4) trị riêng phức (ma trận quay 90°); (5) λ không là trị riêng → không gian riêng rỗng.

**Hạn chế đã biết:** nghiệm bội m có sai số cỡ ε^{1/m} (Durand–Kerner hội tụ chậm); vì vậy test dùng sai số 1e-5 cho nghiệm bội và `eigenspace` dùng `tol = 1e-6`. Ma trận đối xứng nên dùng Jacobi.

**Oracle:** tính tay B = [[3,−2,0],[−2,3,0],[0,0,5]]: `det(λI − B) = (λ−1)(λ−5)²`, N₁ = span(1,1,0), N₅ = span((1,−1,0),(0,0,1)); `np.poly`, `np.linalg.eigvals`, `eigh`; tính chất `A·v = λ·v`, Σλ = trace, Πλ = det.

**Definition of Done:** `‖A·v − λ·v‖ ≤ 1e-6`, hệ số khớp `np.poly` ≤ 1e-9; test pass.

## Spec: orthogonal_diagonalize, matrix_power_diag, pca

**Mục tiêu:** chéo hóa trực giao ma trận đối xứng thực `A = P·D·Pᵀ`, tính Aᵏ = P·Dᵏ·Pᵀ, và PCA từ đầu.

**Công thức:** Jacobi cyclic: với mỗi cặp (p, q), `θ = (a_qq − a_pp)/(2a_pq)`, `t = sgn θ/(|θ| + √(θ²+1))`, `c = 1/√(t²+1)`, `s = t·c`; `A ← JᵀAJ`, `V ← VJ` với J là phép quay Givens; lặp đến khi `off(A) ≤ tol·‖A‖_F`. PCA: `Xc = X − mean`, `C = XcᵀXc/(n−1)`, chéo hóa C, lấy k trị riêng lớn nhất; `Z = Xc·P_k`; tỷ lệ phương sai giữ lại = Σ_{i≤k}λᵢ / Σλᵢ.

**Đầu vào:** `A` đối xứng thực `(n, n)` (sai số đối xứng ≤ `tol·max|A|`); `k` nguyên (`matrix_power_diag`, có thể âm nếu khả nghịch); `X` `(N, d)`, `1 ≤ k ≤ d`, `N ≥ 2`.

**Đầu ra:** `(w, P)` như §0; `matrix_power_diag` → `(n, n)`; `pca` → `dict(mean, components (d,k), scores (N,k), explained_variance (k,), explained_ratio (k,))`.

**Raises:** `ValueError` nếu không vuông / không đối xứng / `k` sai miền / (k < 0 và có trị riêng ≈ 0) / không hội tụ sau `max_sweeps`.

**Trường hợp biên:** (1) A đã chéo; (2) 1×1; (3) trị riêng bội (ma trận B, hoặc I); (4) ma trận hạng thấp (có trị riêng 0); (5) đầu vào không đối xứng → `ValueError`.

**Oracle:** tính tay B (trị riêng 1, 5, 5); `np.linalg.eigh`; sklearn `PCA` (so |thành phần|, hoặc so ma trận chiếu); tính chất `PᵀP = I`, `PᵀAP = D`, `A·v = λv`, Σλ = trace, Πλ = det, `A²` bằng `matmul(A, A)`.

**Definition of Done:** `‖PᵀAP − D‖_max ≤ 1e-10`; trị riêng khớp `eigh` ≤ 1e-10; PCA: ma trận chiếu khớp sklearn ≤ 1e-8; test pass; giải thích được vì sao phép quay Jacobi giữ tính đối xứng và trực giao.

## Spec: sylvester_positive_definite, leading_principal_minors, cholesky

**Mục tiêu:** xét xác định dương bằng Sylvester và phân rã Cholesky `A = L·Lᴴ`.

**Công thức:** Sylvester: đối xứng A xác định dương ⇔ mọi định thức con chính cấp k (k = 1..n) dương. Cholesky: `L_jj = √(A_jj − Σ_{k<j}|L_jk|²)`, `L_ij = (A_ij − Σ_{k<j} L_ik·conj(L_jk))/L_jj` (i > j).

**Đầu vào:** `A` `(n, n)` đối xứng (Hermite với Cholesky); `tol`.

**Đầu ra:** `leading_principal_minors` → `(n,)`; `sylvester_positive_definite` → `bool`; `cholesky` → `L` `(n, n)` tam giác dưới, đường chéo dương thực.

**Raises:** `ValueError` nếu không vuông / không đối xứng (Hermite); với `cholesky`: không xác định dương (pivot ≤ tol), thông báo nêu chỉ số j.

**Trường hợp biên:** (1) 1×1 dương / âm / 0; (2) bán xác định dương (định thức = 0) → không xác định dương; (3) xác định dương nhưng cần pivot nhỏ (ma trận Hilbert 5×5); (4) đối xứng nhưng không xác định dương, minor cấp 1 dương mà cấp 2 âm; (5) Hermite phức.

**Oracle:** tính tay [[2,−1],[−1,2]] (minor 2 và 3, L = [[√2,0],[−1/√2,√(3/2)]]); `np.linalg.cholesky`, `eigvalsh` (xác định dương ⇔ mọi trị riêng > 0); tính chất `L·Lᴴ = A`, đối chiếu Sylvester ⇔ Cholesky chạy được ⇔ trị riêng > 0 trên 100 ma trận ngẫu nhiên.

**Definition of Done:** `‖L·Lᴴ − A‖_max ≤ 1e-12`, khớp `np.linalg.cholesky` ≤ 1e-10; Sylvester trùng `eigvalsh` trên 100 ca; test pass.
