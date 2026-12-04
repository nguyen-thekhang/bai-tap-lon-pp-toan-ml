# Chương 3 – Spec

Mỗi hàm một mục, theo [flow/spec_template.md](../../flow/spec_template.md).

Hàm cần cài: numerical_gradient (forward, central), numerical_jacobian, numerical_hessian, bảng đạo hàm giải tích (≥ 8 hàm), taylor_1, taylor_2

## Quy ước chung (thống nhất với Ch5, Ch6)

| Đối tượng | Shape | Ghi chú |
|---|---|---|
| Gradient f: Rⁿ→R | `(n,)` | vector cột; GD viết `x - lr*grad` không cần reshape |
| Hessian | `(n, n)` | đối xứng |
| Jacobian f: Rⁿ→Rᵐ | `(m, n)` | hàng i là gradient của fᵢ |
| Gradient theo ma trận X | cùng shape với X | |
| dtype | float64 | |

---

## Spec: numerical_gradient

**Mục tiêu:** xấp xỉ gradient của f: Rⁿ→R bằng sai phân.

**Công thức:** central: ∂f/∂xᵢ ≈ [f(x+δeᵢ) − f(x−δeᵢ)]/(2δ), sai số O(δ²); forward: [f(x+δeᵢ) − f(x)]/δ, sai số O(δ).

**Đầu vào:**
- `f`: callable nhận mảng shape `(n,)`, trả số thực
- `x`: ArrayLike, shape `(n,)`, float64
- `delta`: float > 0, mặc định 1e-5
- `method`: `"central"` (mặc định) hoặc `"forward"`

**Đầu ra:** `np.ndarray`, shape `(n,)`, float64

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi `x` không 1 chiều
- `ValueError` khi `method` không phải `central`/`forward`

**Trường hợp biên:**
1. n = 1
2. `x` chứa số 0
3. `f` trả về kiểu `int`
4. `x` không bị sửa sau khi gọi

**Oracle kiểm chứng:**
1. Tính tay: f = x·x tại (1, 2) → (2, 4)
2. Công thức đóng: aᵀx → a; xᵀAx (A KHÔNG đối xứng) → (A+Aᵀ)x; ‖Ax−b‖² → 2Aᵀ(Ax−b)
3. Tính chất: Σ sin xᵢ → cos x; sai số forward lớn hơn central ≥ 10 lần ở δ = 1e-5

**Definition of Done:** sai số tương đối < 1e-6 trên mọi oracle; test pass; tự giải thích được vì sao sai phân trung tâm triệt tiêu số hạng δ² (O(δ²)) còn sai phân tiến thì không.

---

## Spec: numerical_jacobian

**Mục tiêu:** Jacobian số của f: Rⁿ→Rᵐ.

**Công thức:** J[:, j] ≈ [f(x+δeⱼ) − f(x−δeⱼ)]/(2δ).

**Đầu vào:**
- `f`: callable nhận `(n,)`, trả `(m,)`
- `x`: shape `(n,)`
- `delta`: mặc định 1e-5

**Đầu ra:** shape `(m, n)`; hàng i là gradient của fᵢ

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi `x` không 1 chiều

**Trường hợp biên:**
1. m = 1 (Jacobian là gradient dạng hàng)
2. n = 1

**Oracle kiểm chứng:**
1. Tính tay: g(x,y,z) = (x+z, y−z) → [[1,0,1],[0,1,−1]]
2. Công thức đóng: x ↦ Ax → A
3. Tính chất (quy tắc chuỗi): J(g∘f) = Jg(f(x))·Jf(x), đề mẫu f=(y,z,x), g=(x+z,y−z) → [[1,1,0],[−1,0,1]]

**Definition of Done:** sai số tuyệt đối < 1e-7 trên oracle tính tay; test pass; tự giải thích được vì sao thứ tự nhân của quy tắc chuỗi là Jg·Jf.

---

## Spec: numerical_hessian

**Mục tiêu:** Hessian số của f: Rⁿ→R.

**Công thức:** Hᵢⱼ ≈ [f(++) − f(+−) − f(−+) + f(−−)]/(4δ²), ± là x ± δeᵢ ± δeⱼ.

**Đầu vào:**
- `f`: callable nhận `(n,)`, trả số thực
- `x`: shape `(n,)`
- `delta`: mặc định 1e-4 (chia cho δ² nên không dùng 1e-5)

**Đầu ra:** shape `(n, n)`, đối xứng

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi `x` không 1 chiều

**Trường hợp biên:**
1. n = 1
2. hàm tuyến tính (Hessian = 0)

**Oracle kiểm chứng:**
1. Tính tay: f = x₁² − 2x₁x₂ + 2x₂² → [[2,−2],[−2,4]]
2. Công thức đóng: ‖Xw−y‖² → 2XᵀX; loss logistic → (1/n)Xᵀdiag(σ(1−σ))X
3. Tính chất: H = Hᵀ

**Definition of Done:** sai số tuyệt đối < 1e-5 (hàm bậc 2) trên oracle; test pass; tự giải thích được vì sao δ cho Hessian lớn hơn δ cho gradient.

---

## Spec: numerical_matrix_gradient

**Mục tiêu:** gradient số của f(X) theo biến ma trận.

**Công thức:** duỗi X thành vector, dùng `numerical_gradient`, gấp lại shape của X.

**Đầu vào:**
- `f`: callable nhận `(p, q)`, trả số thực
- `X`: shape `(p, q)`
- `delta`: mặc định 1e-5

**Đầu ra:** shape `(p, q)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi `X` không 2 chiều

**Trường hợp biên:**
1. X là ma trận 1×1
2. X vuông và X không vuông

**Oracle kiểm chứng:**
1. Tính tay: ‖X‖_F² → 2X
2. Thư viện oracle: `np.linalg.det` cho f = det X
3. Tính chất: cùng shape với X

**Definition of Done:** sai số tương đối < 1e-6; test pass; giải thích được quy ước gradient cùng shape với X.

---

## Spec: grad_linear

**Mục tiêu:** ∇ₓ(aᵀx).

**Công thức:** a

**Đầu vào:**
- `a`: `(n,)`
- `x`: `(n,)`

**Đầu ra:** `(n,)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi a, x khác độ dài

**Trường hợp biên:**
1. ma trận 1×1 hoặc n = 1
2. A không đối xứng (nếu có A)

**Oracle kiểm chứng:**
1. Tính tay: a=(1,2) → (1,2)
2. Thư viện/độ lệch: so với `numerical_gradient` hoặc `numerical_matrix_gradient` (đạo hàm số)
3. Tính chất: đúng shape; không sửa đầu vào

**Definition of Done:** sai số tương đối < 1e-6 (det: < 1e-5) so với đạo hàm số; test pass; tự giải thích được công thức quy ước shape của đạo hàm.

---

## Spec: jac_linear_map

**Mục tiêu:** Jacobian của x ↦ Ax.

**Công thức:** A

**Đầu vào:**
- `A`: `(m, n)`
- `x`: `(n,)`

**Đầu ra:** `(m, n)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi số cột A ≠ độ dài x

**Trường hợp biên:**
1. ma trận 1×1 hoặc n = 1
2. A không đối xứng (nếu có A)

**Oracle kiểm chứng:**
1. Tính tay: A=[[1,2]] → [[1,2]]
2. Thư viện/độ lệch: so với `numerical_gradient` hoặc `numerical_matrix_gradient` (đạo hàm số)
3. Tính chất: đúng shape; không sửa đầu vào

**Definition of Done:** sai số tương đối < 1e-6 (det: < 1e-5) so với đạo hàm số; test pass; tự giải thích được công thức quy ước shape của đạo hàm.

---

## Spec: grad_quadratic_form

**Mục tiêu:** ∇ₓ(xᵀAx), A bất kỳ.

**Công thức:** (A + Aᵀ)x

**Đầu vào:**
- `A`: `(n, n)`
- `x`: `(n,)`

**Đầu ra:** `(n,)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi A không vuông hoặc không khớp x

**Trường hợp biên:**
1. ma trận 1×1 hoặc n = 1
2. A không đối xứng (nếu có A)

**Oracle kiểm chứng:**
1. Tính tay: A=[[1,2],[3,4]], x=(1,1) → (7,13)
2. Thư viện/độ lệch: so với `numerical_gradient` hoặc `numerical_matrix_gradient` (đạo hàm số)
3. Tính chất: đúng shape; không sửa đầu vào

**Definition of Done:** sai số tương đối < 1e-6 (det: < 1e-5) so với đạo hàm số; test pass; tự giải thích được công thức quy ước shape của đạo hàm.

---

## Spec: grad_least_squares

**Mục tiêu:** ∇ₓ‖Ax−b‖².

**Công thức:** 2Aᵀ(Ax − b)

**Đầu vào:**
- `A`: `(m, n)`
- `b`: `(m,)`
- `x`: `(n,)`

**Đầu ra:** `(n,)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi shape không khớp

**Trường hợp biên:**
1. ma trận 1×1 hoặc n = 1
2. A không đối xứng (nếu có A)

**Oracle kiểm chứng:**
1. Tính tay: A=I, b=(1,1), x=(2,3) → (2,4)
2. Thư viện/độ lệch: so với `numerical_gradient` hoặc `numerical_matrix_gradient` (đạo hàm số)
3. Tính chất: đúng shape; không sửa đầu vào

**Definition of Done:** sai số tương đối < 1e-6 (det: < 1e-5) so với đạo hàm số; test pass; tự giải thích được công thức quy ước shape của đạo hàm.

---

## Spec: grad_trace_AX

**Mục tiêu:** ∇_X tr(AX).

**Công thức:** Aᵀ

**Đầu vào:**
- `A`: `(p, q)`
- `X`: `(q, p)`

**Đầu ra:** `(q, p)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi A, X không nhân được thành ma trận vuông

**Trường hợp biên:**
1. ma trận 1×1 hoặc n = 1
2. A không đối xứng (nếu có A)

**Oracle kiểm chứng:**
1. Tính tay: A=[[1,2],[3,4]] → [[1,3],[2,4]]
2. Thư viện/độ lệch: so với `numerical_gradient` hoặc `numerical_matrix_gradient` (đạo hàm số)
3. Tính chất: đúng shape; không sửa đầu vào

**Definition of Done:** sai số tương đối < 1e-6 (det: < 1e-5) so với đạo hàm số; test pass; tự giải thích được công thức quy ước shape của đạo hàm.

---

## Spec: grad_trace_XtAX

**Mục tiêu:** ∇_X tr(XᵀAX).

**Công thức:** (A + Aᵀ)X

**Đầu vào:**
- `A`: `(n, n)`
- `X`: `(n, k)`

**Đầu ra:** `(n, k)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi A không vuông hoặc không khớp X

**Trường hợp biên:**
1. ma trận 1×1 hoặc n = 1
2. A không đối xứng (nếu có A)

**Oracle kiểm chứng:**
1. Tính tay: A=I, X=[[1,2],[3,4]] → 2X
2. Thư viện/độ lệch: so với `numerical_gradient` hoặc `numerical_matrix_gradient` (đạo hàm số)
3. Tính chất: đúng shape; không sửa đầu vào

**Definition of Done:** sai số tương đối < 1e-6 (det: < 1e-5) so với đạo hàm số; test pass; tự giải thích được công thức quy ước shape của đạo hàm.

---

## Spec: grad_aXb

**Mục tiêu:** ∇_X(aᵀXb).

**Công thức:** abᵀ

**Đầu vào:**
- `a`: `(p,)`
- `b`: `(q,)`
- `X`: `(p, q)`

**Đầu ra:** `(p, q)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi X không đúng shape (len a, len b)

**Trường hợp biên:**
1. ma trận 1×1 hoặc n = 1
2. A không đối xứng (nếu có A)

**Oracle kiểm chứng:**
1. Tính tay: a=(1,2), b=(3,4) → [[3,4],[6,8]]
2. Thư viện/độ lệch: so với `numerical_gradient` hoặc `numerical_matrix_gradient` (đạo hàm số)
3. Tính chất: đúng shape; không sửa đầu vào

**Definition of Done:** sai số tương đối < 1e-6 (det: < 1e-5) so với đạo hàm số; test pass; tự giải thích được công thức quy ước shape của đạo hàm.

---

## Spec: grad_frobenius_sq

**Mục tiêu:** ∇_X‖X‖_F².

**Công thức:** 2X

**Đầu vào:**
- `X`: `(p, q)`

**Đầu ra:** `(p, q)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi X không 2 chiều

**Trường hợp biên:**
1. ma trận 1×1 hoặc n = 1
2. A không đối xứng (nếu có A)

**Oracle kiểm chứng:**
1. Tính tay: X=[[1,2],[3,4]] → 2X
2. Thư viện/độ lệch: so với `numerical_gradient` hoặc `numerical_matrix_gradient` (đạo hàm số)
3. Tính chất: đúng shape; không sửa đầu vào

**Definition of Done:** sai số tương đối < 1e-6 (det: < 1e-5) so với đạo hàm số; test pass; tự giải thích được công thức quy ước shape của đạo hàm.

---

## Spec: grad_det

**Mục tiêu:** ∇_X det X.

**Công thức:** ma trận phụ hợp C_ij = (−1)^(i+j)·det(minor_ij); bằng det(X)·X⁻ᵀ khi X khả nghịch, và vẫn đúng khi X suy biến

**Đầu vào:**
- `X`: `(n, n)`

**Đầu ra:** `(n, n)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi X không vuông

**Trường hợp biên:**
1. ma trận 1×1 hoặc n = 1
2. A không đối xứng (nếu có A)

**Oracle kiểm chứng:**
1. Tính tay: X=[[1,2],[3,4]] → [[4,−3],[−2,1]]; X suy biến [[1,2],[2,4]] → [[4,−2],[−2,1]]
2. Thư viện/độ lệch: so với `numerical_gradient` hoặc `numerical_matrix_gradient` (đạo hàm số)
3. Tính chất: đúng shape; không sửa đầu vào

**Definition of Done:** sai số tương đối < 1e-6 (det: < 1e-5) so với đạo hàm số; test pass; tự giải thích được công thức quy ước shape của đạo hàm.

---

## Spec: grad_composite

**Mục tiêu:** ∇_X‖AXB − C‖_F² (hàm hợp nhiều lớp).

**Công thức:** 2Aᵀ(AXB − C)Bᵀ

**Đầu vào:**
- `A`: `(m, p)`
- `X`: `(p, q)`
- `B`: `(q, r)`
- `C`: `(m, r)`

**Đầu ra:** `(p, q)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi shape không khớp

**Trường hợp biên:**
1. ma trận 1×1 hoặc n = 1
2. A không đối xứng (nếu có A)

**Oracle kiểm chứng:**
1. Tính tay: A=B=I, C=0 → 2X
2. Thư viện/độ lệch: so với `numerical_gradient` hoặc `numerical_matrix_gradient` (đạo hàm số)
3. Tính chất: đúng shape; không sửa đầu vào

**Definition of Done:** sai số tương đối < 1e-6 (det: < 1e-5) so với đạo hàm số; test pass; tự giải thích được công thức quy ước shape của đạo hàm.

---

## Spec: loss_linreg / grad_linreg / hess_linreg

**Mục tiêu:** hàm mất mát hồi quy tuyến tính có chính quy hóa L(w)=‖Xw−y‖²+λ‖w‖², gradient và Hessian.

**Công thức:** ∇L = 2Xᵀ(Xw−y) + 2λw; ∇²L = 2XᵀX + 2λI

**Đầu vào:**
- `w`: `(d,)`
- `X`: `(n, d)`
- `y`: `(n,)`
- `lam`: float ≥ 0, mặc định 0

**Đầu ra:** loss: float; grad: `(d,)`; hess: `(d, d)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi shape của w, X, y không khớp

**Trường hợp biên:**
1. điểm số rất lớn (z = 1000) không tràn số
2. n = 1

**Oracle kiểm chứng:**
1. Tính tay: w=0, X=[[1]], y=1 → grad = −2; X=[[1],[2]] → H = 10
2. Thư viện/độ lệch: so với `numerical_gradient` và `numerical_hessian`
3. Tính chất: Hessian xác định dương (Sylvester hoặc trị riêng, oracle trong test)

**Definition of Done:** sai số < 1e-6 so với đạo hàm số; test pass; tự giải thích được vì sao dùng `logaddexp` và sigmoid tách nhánh dấu.

---

## Spec: loss_logistic / grad_logistic / hess_logistic / sigmoid

**Mục tiêu:** hàm mất mát logistic (y∈{0,1}), gradient, Hessian, sigmoid ổn định.

**Công thức:** L = (1/n)Σ[log(1+e^zᵢ) − yᵢzᵢ]; ∇L = (1/n)Xᵀ(σ(Xw)−y); ∇²L = (1/n)Xᵀdiag(σ(1−σ))X

**Đầu vào:**
- `w`: `(d,)`
- `X`: `(n, d)`
- `y`: `(n,)`

**Đầu ra:** loss: float; grad: `(d,)`; hess: `(d, d)`

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi shape của w, X, y không khớp

**Trường hợp biên:**
1. điểm số rất lớn (z = 1000) không tràn số
2. n = 1

**Oracle kiểm chứng:**
1. Tính tay: w=0, X=[[1]], y=1 → L=ln 2, grad=−0.5, H=0.25
2. Thư viện/độ lệch: so với `numerical_gradient` và `numerical_hessian`
3. Tính chất: Hessian xác định dương (Sylvester hoặc trị riêng, oracle trong test)

**Definition of Done:** sai số < 1e-6 so với đạo hàm số; test pass; tự giải thích được vì sao dùng `logaddexp` và sigmoid tách nhánh dấu.

---

## Spec: taylor_1

**Mục tiêu:** khai triển Taylor bậc 1 quanh x₀.

**Công thức:** f(x) ≈ f(x₀) + ∇f(x₀)ᵀ(x − x₀); sai số O(‖x−x₀‖²).

**Đầu vào:**
- `f`, `grad`: callable
- `x0`, `x`: `(n,)`

**Đầu ra:** float

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi x0, x khác độ dài

**Trường hợp biên:**
1. x = x₀ (sai số 0)
2. n = 1

**Oracle kiểm chứng:**
1. Tính tay: f = x² tại x₀=1, x=1.5 → 2.0
2. Hàm eˣ sin y: sai số giảm 100 lần khi t giảm 10 lần
3. Tính chất: độ dốc log-log của sai số theo t ≈ 2

**Definition of Done:** độ dốc log-log ≈ 2 (đo được 2.01); test pass; giải thích được vì sao sai số là O(t²).

---

## Spec: taylor_2

**Mục tiêu:** khai triển Taylor bậc 2 quanh x₀.

**Công thức:** f(x) ≈ f(x₀) + ∇fᵀd + ½dᵀH(x₀)d, d = x − x₀; sai số O(‖d‖³).

**Đầu vào:**
- `f`, `grad`, `hess`: callable
- `x0`, `x`: `(n,)`

**Đầu ra:** float

**Ràng buộc:**
- Chỉ dùng: `numpy` (không `np.linalg.*`, `scipy`).
- Không dùng: `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` (chỉ làm oracle trong test).
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi x0, x khác độ dài

**Trường hợp biên:**
1. x = x₀
2. hàm bậc 2 (Taylor bậc 2 chính xác tuyệt đối)

**Oracle kiểm chứng:**
1. Tính tay: f = x² tại x₀=1, x=1.5 → 2.25 (chính xác)
2. Hàm eˣ sin y: sai số giảm 1000 lần khi t giảm 10 lần
3. Tính chất: độ dốc log-log ≈ 3

**Definition of Done:** độ dốc log-log ≈ 3 (đo được 3.00); test pass; giải thích được vì sao bậc 2 chính xác hơn bậc 1.
