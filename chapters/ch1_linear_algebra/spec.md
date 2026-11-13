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
