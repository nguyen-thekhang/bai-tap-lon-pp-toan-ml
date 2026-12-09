# Chương 1 – Spec

Mỗi hàm một mục, theo [flow/spec_template.md](../../flow/spec_template.md).

## Spec: matmul  *(pilot – Phần A7)*

**Mục tiêu:** nhân hai ma trận theo định nghĩa, không dùng phép nhân ma trận có sẵn.

**Công thức:** với A ∈ K^{m×n}, B ∈ K^{n×p}: C = A·B ∈ K^{m×p}, `c_ij = Σ_{k=1..n} a_ik · b_kj`.

**Đầu vào:**
- `A`: array-like 2 chiều, shape `(m, n)`, số thực, số nguyên hoặc số phức
- `B`: array-like 2 chiều, shape `(n, p)`

**Đầu ra:** `np.ndarray` shape `(m, p)`, dtype = `np.result_type(A, B)`
(int × int → int, giữ kết quả chính xác; có float → float; có complex → complex).

**Ràng buộc:**
- Chỉ dùng: tạo mảng, indexing, vòng lặp Python, phép nhân/cộng vô hướng.
- Không dùng: `@`, `np.dot`, `np.matmul`, `np.einsum`, `np.tensordot`, `np.inner`, `np.vdot`.
- Không sửa `A`, `B`; có type hint và docstring.

**Raises:**
- `ValueError` khi `A` hoặc `B` không phải mảng 2 chiều (kể cả vector 1 chiều, vì không tự đoán là cột hay hàng).
- `ValueError` khi số cột của `A` ≠ số hàng của `B`.

**Trường hợp biên:**
1. Ma trận 1×1.
2. Ma trận không vuông (m ≠ n ≠ p).
3. `n = 0` (A shape `(m, 0)`, B shape `(0, p)`): tổng rỗng nên kết quả là ma trận 0 shape `(m, p)`.
4. Input kiểu `int` có giá trị lớn: kết quả phải chính xác, không bị ép sang float.
5. Input là list lồng nhau (không phải `ndarray`).

**Oracle kiểm chứng:**
1. Tính tay: `[[1,2],[3,4]]·[[5,6],[7,8]] = [[19,22],[43,50]]`;
   `[[1,0,2],[-1,3,1]]·[[3,1],[2,1],[1,0]] = [[5,1],[4,2]]`.
2. Thư viện: `np.matmul` (chỉ trong test), trên ma trận ngẫu nhiên thực và phức, seed cố định.
3. Tính chất: `A·I = I·A = A`; `(A·B)ᵀ = Bᵀ·Aᵀ`; `(A·B)·C = A·(B·C)`; `A·(B + C) = A·B + A·C`.
4. Tĩnh: mã nguồn của `matmul` không chứa toán tử `@` hay lời gọi hàm bị cấm (kiểm tra bằng `ast`).

**Definition of Done:** `np.allclose(..., atol=1e-12)` trên mọi oracle; test pass; tự giải thích được vì sao
vòng `k` là vòng trong cùng và vì sao `n = 0` cho ma trận 0.

---

> Ba spec dưới đây làm theo **flow đã sửa**: mỗi spec được chốt ở bước 3 (hướng giải) của hồ sơ bài tương ứng trong
> [bai/](bai/). Ba hàm dùng chung các hàm phụ private `_as_square`, `_working_copy`, `_threshold`, `_pivot_row`.
>
> **Quy ước ngưỡng chung:** một pivot được coi là 0 khi |pivot| ≤ tol · max|aᵢⱼ| (ngưỡng **tương đối**). Nhân A với
> một hằng số thì kết luận “suy biến hay không” không đổi.

## Spec: inverse_gj

**Mục tiêu:** tính A⁻¹ bằng Gauss–Jordan trên (A | I), có chọn pivot từng phần. Hồ sơ: [bai/nghich_dao_gj.md](bai/nghich_dao_gj.md).

**Công thức:** biến đổi sơ cấp hàng (A | I) → (I | A⁻¹). Cột k: p = argmax_{i ≥ k} |m_ik|, đổi hàng k ↔ p, chia hàng
k cho m_kk, khử cột k ở mọi hàng i ≠ k.

**Đầu vào:**
- `A`: array-like 2 chiều, shape `(n, n)`, n ≥ 1, số nguyên / thực / phức
- `tol`: float, mặc định `1e-12`

**Đầu ra:** `np.ndarray` shape `(n, n)`, dtype float64 (complex128 nếu A phức).

**Ràng buộc:** không dùng `@`, `np.dot`, `np.matmul`, `np.einsum`, `np.linalg.*`. Không sửa `A`.

**Raises:** `ValueError` khi A không 2 chiều, không vuông, n = 0, hoặc suy biến (|pivot| ≤ tol·max|aᵢⱼ|).

**Trường hợp biên:** pivot bằng 0 nhưng A khả nghịch (phải đổi hàng); n = 1; thang đo rất nhỏ (1e-14·I); suy biến;
ma trận 0.

**Oracle:** tính tay 2×2 và đề mẫu (adj/det); `np.linalg.inv` (thực, phức); A·A⁻¹ = A⁻¹·A = I.

**Definition of Done:** sai số ≤ 1e-8 so với `np.linalg.inv` trên ma trận điều kiện tốt; giải thích được vì sao chọn
pivot lớn nhất và vì sao khử cả phía trên pivot.

## Spec: det_triangular

**Mục tiêu:** tính det A bằng khử Gauss về tam giác trên, theo dõi dấu khi đổi hàng. Hồ sơ: [bai/dinh_thuc_tam_giac.md](bai/dinh_thuc_tam_giac.md).

**Công thức:** chỉ dùng đổi hàng (det đổi dấu) và cộng bội hàng (det không đổi):
det A = (−1)ˢ · Π uₖₖ, s là số lần đổi hàng.

**Đầu vào:** `A` shape `(n, n)`, n ≥ 1, số nguyên / thực / phức; `tol` mặc định `1e-12`.

**Đầu ra:** một số `np.float64` (hoặc `np.complex128` nếu A phức). A suy biến thì trả về **0** (không báo lỗi).

**Ràng buộc:** như `inverse_gj`; cấm `np.linalg.det`.

**Raises:** `ValueError` khi A không 2 chiều, không vuông, hoặc n = 0.

**Trường hợp biên:** cần đổi hàng (dấu); suy biến → 0; n = 1; ma trận tam giác.

**Oracle:** tính tay 2×2 và đề mẫu (= 2); `np.linalg.det`; det(AB) = det A·det B; det Aᵀ = det A.

**Definition of Done:** sai số tương đối ≤ 1e-9 so với `np.linalg.det`; giải thích được vì sao đổi hàng thì đổi dấu.

## Spec: rank

**Mục tiêu:** tính hạng ma trận bất kỳ bằng biến đổi về dạng bậc thang. Hồ sơ: [bai/hang_ma_tran.md](bai/hang_ma_tran.md).

**Công thức:** rank A = số pivot trong dạng bậc thang. Duyệt từng cột; cột không có pivot (mọi |r_ic| ≤ ngưỡng với
i ≥ hàng hiện tại) thì bỏ qua cột, **giữ nguyên hàng**.

**Đầu vào:** `A` shape `(m, n)` bất kỳ (kể cả m = 0 hoặc n = 0); `tol` mặc định `1e-10`.

**Đầu ra:** `int`, 0 ≤ r ≤ min(m, n).

**Ràng buộc:** như `inverse_gj`; cấm `np.linalg.matrix_rank`.

**Raises:** `ValueError` khi A không 2 chiều.

**Trường hợp biên:** gần suy biến (kết quả phụ thuộc `tol`); cột đầu toàn 0; ma trận 0; ma trận rỗng.

**Oracle:** tính tay ma trận ví dụ 3×5 (= 2); `np.linalg.matrix_rank` trên X·Y hạng k; rank A = rank Aᵀ.

**Definition of Done:** khớp `np.linalg.matrix_rank` trên mọi ma trận test; giải thích được vai trò của `tol`.

## Spec: transpose, conj_transpose, add, matrix_power

**Mục tiêu:** các phép toán ma trận cơ bản tự viết. Hồ sơ: [bai/phep_toan_ma_tran.md](bai/phep_toan_ma_tran.md).

**Công thức:**
- `transpose(A)`: B = Aᵀ ∈ K^{n×m}, `b_ji = a_ij`.
- `conj_transpose(A)`: Aᴴ = conj(Aᵀ), `b_ji = conj(a_ij)`. A thực thì Aᴴ = Aᵀ.
- `add(A, B)`: C = A + B, `c_ij = a_ij + b_ij`, **chỉ khi A, B cùng shape** (không broadcasting).
- `matrix_power(A, k)`: A⁰ = I, Aᵏ = A·A⋯A (k lần). Cài bằng bình phương liên tiếp:
  k chẵn thì Aᵏ = (A^{k/2})², k lẻ thì Aᵏ = A·A^{k−1}; mọi phép nhân dùng `matmul`.

**Đầu vào:** `A`, `B` array-like 2 chiều (nguyên / thực / phức). `matrix_power`: `A` vuông n×n (n ≥ 1), `k` số nguyên
≥ 0 (kiểu `int` hoặc `np.integer`, không nhận `bool`, không nhận số thực).

**Đầu ra:** `np.ndarray` mới, dtype theo `np.result_type` của input (int giữ int, nên tính chính xác).

**Ràng buộc:** không dùng `.T`, `np.transpose`, `@`, `np.dot`, `np.linalg.matrix_power`. Không sửa input.

**Raises:** `ValueError` khi input không 2 chiều; `add` khác shape; `matrix_power` không vuông, k âm, k không nguyên.

**Trường hợp biên:** k = 0 (ra I), k = 1; ma trận rỗng shape (0, 3) khi chuyển vị; số nguyên lớn (2⁴⁰).

**Oracle:** tính tay; `.T`, `.conj().T`, `A + B` của NumPy (chỉ trong test); `np.linalg.matrix_power`;
tính chất (Aᵀ)ᵀ = A, (AB)ᵀ = BᵀAᵀ, A^{p+q} = A^p·A^q; ma trận Fibonacci [[1, 1], [1, 0]]ⁿ.

**Definition of Done:** khớp oracle trên mọi test; giải thích được vì sao bình phương liên tiếp chỉ cần O(log k) phép nhân.

## Spec: is_row_echelon, is_upper_triangular, is_lower_triangular, is_diagonal, is_symmetric, is_hermitian

**Mục tiêu:** nhận dạng các dạng ma trận đặc biệt. Hồ sơ: [bai/nhan_dang_ma_tran.md](bai/nhan_dang_ma_tran.md).

**Định nghĩa** (“bằng 0” nghĩa là |x| ≤ thr với thr = tol·max|aᵢⱼ|, `tol` mặc định `1e-12`):
- **bậc thang** (m×n bất kỳ): hàng 0 nằm dưới mọi hàng khác 0; chỉ số cột của phần tử khác 0 đầu tiên tăng ngặt theo
  hàng. Không đòi hỏi pivot bằng 1 (đó là bậc thang rút gọn).
- **tam giác trên / dưới:** ma trận vuông, aᵢⱼ = 0 với mọi i > j (trên) hoặc i < j (dưới).
- **chéo:** ma trận vuông, aᵢⱼ = 0 với mọi i ≠ j.
- **đối xứng:** vuông, aᵢⱼ = aⱼᵢ. **Hermitian:** vuông, aᵢⱼ = conj(aⱼᵢ) (đường chéo phải thực).

**Đầu vào:** `A` array-like 2 chiều; `tol` float ≥ 0.

**Đầu ra:** `bool`. Ma trận **không vuông** thì các hàm tam giác, chéo, đối xứng, Hermitian trả `False` (không báo lỗi):
theo bài giảng các dạng này chỉ định nghĩa cho ma trận vuông.

**Raises:** `ValueError` khi A không 2 chiều.

**Trường hợp biên:** ma trận 0 (bậc thang, tam giác, chéo, đối xứng đều đúng); hàng 0 nằm giữa; phần tử cỡ 1e-15
(phụ thuộc `tol`); số phức (đối xứng nhưng không Hermitian và ngược lại); đường chéo phức.

**Oracle:** bảng tính tay cho 9 ma trận; `np.allclose(A, np.triu(A))`, `np.tril`, `np.diag`, `A.T`, `A.conj().T`
(chỉ trong test).

## Spec: det_laplace

**Mục tiêu:** định thức bằng khai triển Laplace đệ quy theo hàng đầu. Hồ sơ: [bai/dinh_thuc_laplace.md](bai/dinh_thuc_laplace.md).

**Công thức:** det [a] = a; với n ≥ 2: det A = Σⱼ (−1)ʲ · a₀ⱼ · det M₀ⱼ, M₀ⱼ là ma trận bỏ hàng 0 và cột j.

**Đầu vào:** `A` vuông n×n, n ≥ 1, nguyên / thực / phức.

**Đầu ra:** một số cùng kiểu với phần tử của A (int giữ int, nên tính **chính xác** với ma trận nguyên).

**Ràng buộc:** cấm `np.linalg.det`; không sửa A.

**Raises:** `ValueError` khi A không 2 chiều, không vuông, n = 0.

**Độ phức tạp:** O(n!) (T(n) = n·T(n−1) + O(n²)). Chỉ dùng cho n nhỏ (≤ 9) để học và để đo thời gian.

**Oracle:** tính tay đề mẫu (= 2) và 2×2; `np.linalg.det`; khớp `det_triangular`; det Aᵀ = det A; đổi 2 hàng đổi dấu.

## Spec: inverse_adjugate

**Mục tiêu:** A⁻¹ = adj(A) / det(A). Hồ sơ: [bai/nghich_dao_phu_hop.md](bai/nghich_dao_phu_hop.md).

**Công thức:** phần phụ đại số Cᵢⱼ = (−1)^{i+j} det Mᵢⱼ; adj(A) = Cᵀ, tức adj(A)ⱼᵢ = Cᵢⱼ; A⁻¹ = adj(A) / det A.
Với n = 1: adj = [[1]].

**Kiểm tra khả nghịch:** A khả nghịch ⇔ rank A = n. Dùng `rank(A, tol)` với **cùng `tol` mặc định `1e-12` như
`inverse_gj`**, để hai cách tính nghịch đảo kết luận giống nhau về tính khả nghịch (cùng một dãy pivot). Không so sánh
det với 0, vì det có thang đo max|aᵢⱼ|ⁿ nên khó chọn ngưỡng.

**Đầu vào:** `A` vuông n×n, n ≥ 1; `tol` mặc định `1e-12`.

**Đầu ra:** `np.ndarray` (n, n), float64 (complex128 nếu A phức).

**Raises:** `ValueError` khi không vuông, n = 0, hoặc không khả nghịch (thông báo “không khả nghịch”).

**Độ phức tạp:** n² định thức con, mỗi cái O(n³) bằng `det_triangular` ⇒ O(n⁵).

**Oracle:** tính tay đề mẫu (adj = [[−3, −3, 4], [2, 2, −2], [−1, 1, 0]]) và 2×2; `np.linalg.inv`; khớp `inverse_gj`.

## Spec: classify_system

**Mục tiêu:** phân loại hệ Ax = b theo định lý Kronecker–Capelli. Hồ sơ: [bai/tu_dat_he_phuong_trinh.md](bai/tu_dat_he_phuong_trinh.md).

**Công thức:** r = rank A, r̄ = rank (A | b), n = số ẩn.
r < r̄ → `"vo_nghiem"`; r = r̄ = n → `"duy_nhat"`; r = r̄ < n → `"vo_so_nghiem"`.

**Đầu vào:** `A` shape (m, n), n ≥ 1; `b` shape (m,) hoặc (m, 1); `tol` mặc định `1e-10` (như `rank`).

**Đầu ra:** một trong ba chuỗi trên. Hàm **chỉ phân loại**, không giải (mỗi hàm một việc); trường hợp nghiệm duy nhất
với A vuông thì giải bằng `inverse_gj` trong script.

**Raises:** `ValueError` khi A không 2 chiều, n = 0, b không khớp số hàng của A.

**Oracle:** tính tay hệ có tham số m (3 trường hợp); `np.linalg.matrix_rank` của A và (A | b).
