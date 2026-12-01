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
