# Chương 5 – Spec

Mỗi hàm một mục, theo [flow/spec_template.md](../../flow/spec_template.md).

Hàm cần cài: is_convex_sampling, is_convex_hessian, gradient_descent (fixed, decay, backtracking, momentum), newton, lagrange_equality, LP/QP models (cvxopt/linprog), projected_gradient / frank_wolfe (nâng cao)

---

## Bài toán vận tải – 2 ví dụ dùng cho bài tập lớn

Theo slide 16 “Bài toán tối ưu – Ví dụ (Bài toán vận tải)” và tin nhắn lớp “BTL 2 BÀI VD CHƯƠNG 5”.
Hai ví dụ phủ **hai trường hợp vận tải mở** trên slide. Sau khi thêm điểm giả, cả hai đều thành **vận tải đóng**,
nên trường hợp đóng cũng được phủ.

> ⚠ Cách hiểu “2 bài VD” ở trên **chưa được giảng viên xác nhận**. Hỏi lại trước khi nộp.

### Mô hình chung (slide 16)

m điểm phát A₁…Aₘ có lượng hàng S₁…Sₘ, n điểm thu B₁…Bₙ cần R₁…Rₙ, cước cᵢⱼ cho một đơn vị hàng từ Aᵢ tới Bⱼ.
S = ΣSᵢ, R = ΣRⱼ.

- **Đóng (S = R):** f(x) = ΣᵢΣⱼ cᵢⱼxᵢⱼ → min, với Σⱼ xᵢⱼ = Sᵢ (i = 1..m), Σᵢ xᵢⱼ = Rⱼ (j = 1..n), xᵢⱼ ≥ 0.
- **Mở, S < R:** thêm điểm phát giả Aₘ₊₁ với Sₘ₊₁ = R − S, cₘ₊₁,ⱼ = 0 với mọi j, rồi giải bài đóng.
- **Mở, S > R:** thêm điểm thu giả Bₙ₊₁ với Rₙ₊₁ = S − R, cᵢ,ₙ₊₁ = 0 với mọi i, rồi giải bài đóng.

Slide ghi chú: bài đóng giải được bằng **phương pháp thế vị**.

### VD1 – Nhà xuất bản (đề mẫu trong file đề) · trường hợp **S > R**

Cần chuyển 800 cuốn tới tỉnh A và 600 cuốn tới tỉnh B, từ kho C (1000 cuốn) và kho D (800 cuốn).
Đơn giá (nghìn đồng/cuốn):

| | A | B | Lượng phát |
|---|---|---|---|
| **C** | 50 | 80 | 1000 |
| **D** | 100 | 40 | 800 |
| **Nhu cầu** | 800 | 600 | S = 1800 > R = 1400 |

**Yêu cầu**
1. Lập mô hình 4 biến gốc: x_CA + x_CB ≤ 1000, x_DA + x_DB ≤ 800, x_CA + x_DA = 800, x_CB + x_DB = 600, x ≥ 0.
2. Đưa về bài đóng bằng điểm thu giả B₃ (nhận S − R = 400 cuốn, cước 0), thành mô hình 6 biến, toàn đẳng thức.
3. Giải cả hai mô hình, so sánh hai kết quả với nghiệm tính tay.

**Đáp án đối chiếu** (đã kiểm bằng `scipy.optimize.linprog` và bằng thế vị)

| x | A | B | B₃ (giả) |
|---|---|---|---|
| **C** | 800 | 0 | 200 |
| **D** | 0 | 600 | 200 |

- f* = 50·800 + 40·600 = **64 000 nghìn đồng**. Mô hình 4 biến cho cùng giá trị: x = (800, 0, 0, 600).
- Ý nghĩa: kho C còn dư 200 cuốn, kho D còn dư 200 cuốn.
- Thế vị (u_C = 0): u = (0, 0), v = (50, 40, 0). Các Δᵢⱼ = cᵢⱼ − uᵢ − vⱼ ngoài cơ sở: Δ_CB = 40, Δ_DA = 50.
  Tất cả đều > 0, nên **nghiệm tối ưu duy nhất**. Có 4 ô dương = m + n − 1, nên **không suy biến**.

### VD2 – Phân phối xi măng (nhóm tự đặt) · trường hợp **S < R**

Một công ty có 3 kho xi măng A₁, A₂, A₃ chứa 60, 50, 40 tấn. Ba công trình B₁, B₂, B₃ cần 70, 60, 50 tấn.
Cước vận chuyển (nghìn đồng/tấn):

| | B₁ | B₂ | B₃ | Lượng phát |
|---|---|---|---|
| **A₁** | 8 | 5 | 6 | 60 |
| **A₂** | 4 | 7 | 5 | 50 |
| **A₃** | 6 | 4 | 9 | 40 |
| **Nhu cầu** | 70 | 60 | 50 | S = 150 < R = 180 |

Lập kế hoạch giao hết hàng trong kho với tổng chi phí nhỏ nhất. Cho biết công trình nào bị thiếu hàng và thiếu bao nhiêu.

**Yêu cầu**
1. Thêm điểm phát giả A₄ (phát R − S = 30 tấn, cước 0), thành bài đóng 4 × 3 (12 biến).
2. Giải bằng `linprog` hoặc `cvxopt`. Tính tay bằng phương án ban đầu (góc Tây Bắc hoặc cước nhỏ nhất) rồi lặp thế vị.
3. Kiểm tra nghiệm thỏa mọi ràng buộc, rồi diễn giải phần hàng “nhận từ A₄”.

**Đáp án đối chiếu** (đã kiểm bằng `scipy.optimize.linprog` và bằng thế vị)

| x | B₁ | B₂ | B₃ |
|---|---|---|---|
| **A₁** | 0 | 20 | 40 |
| **A₂** | 50 | 0 | 0 |
| **A₃** | 0 | 40 | 0 |
| **A₄ (giả)** | 20 | 0 | 10 |

- f* = 5·20 + 6·40 + 4·50 + 4·40 = **700 nghìn đồng**.
- Ý nghĩa: **B₁ thiếu 20 tấn, B₃ thiếu 10 tấn**, B₂ nhận đủ.
- Thế vị (u₁ = 0): u = (0, −2, −1, −6), v = (6, 5, 6). Các Δ ngoài cơ sở: Δ₁₁ = 2, Δ₂₂ = 4, Δ₂₃ = 1, Δ₃₁ = 1,
  Δ₃₃ = 4, Δ₄₂ = 1. Tất cả đều > 0, nên **nghiệm tối ưu duy nhất**. Có 6 ô dương = m + n − 1, nên **không suy biến**.

### Kiểm chứng cần có trong `tests/`

- [ ] f* khớp đáp án trên (`pytest.approx`, `abs=1e-6`); nghiệm x khớp (nghiệm duy nhất nên được so cả x)
- [ ] Ràng buộc: tổng hàng mỗi điểm phát = Sᵢ, tổng mỗi điểm thu = Rⱼ (tính cả điểm giả), x ≥ −1e-9
- [ ] VD1: mô hình 4 biến và mô hình 6 biến cho cùng f*
- [ ] Thế vị: Δᵢⱼ ≥ 0 với mọi ô, và = 0 trên các ô cơ sở (chứng nhận tối ưu, độc lập với solver)
- [ ] Biên: bài đã cân bằng (S = R) thì **không** thêm điểm giả; S ≠ R thì thêm đúng một điểm giả, đúng lượng |S − R|
- [ ] *(Nếu tự cài thế vị)* kết quả khớp `linprog` trên cả VD1, VD2 và vài bài ngẫu nhiên có seed

### Câu phản biện gợi ý cho `analysis.md`

- Bài vận tải mở khác bài cân bằng ở đâu, và AI có thêm điểm giả đúng phía không (phát giả hay thu giả)?
- Với cước giả bằng 0, mô hình tự chọn công trình bị thiếu hàng **chỉ dựa vào chi phí**. Nếu muốn ưu tiên một công
  trình (ví dụ B₁ không được thiếu), cần sửa mô hình thế nào? (gợi ý: cước phạt cho ô giả, hoặc ràng buộc cứng)
- Vì sao bài vận tải có dữ liệu nguyên luôn có nghiệm tối ưu nguyên?

## Chữ ký hàm Chương 5 (đã cài trong mlmath/ch5.py)

- `solve_transportation(cost, supply, demand)`
- `transportation_potentials(cost, basis_cells)`
- `basis_from_solution(x)`
- `is_convex_sampling(f, points)`
- `is_convex_hessian(hessian, points)` — nhận Hessian callable
- `gradient_descent(f, grad, x0, method fixed/decay/backtracking, momentum)` — trả x/fun/grad_norm/n_iter/converged/history
- `newton(f, grad, hess, x0)`
- `lagrange_equality(Q, c, A, b)`
- `nearest_point_polyhedron(point, G, h)` — bằng CVXOPT
- `solve_cutting_stock(stock_length, lengths, demands)`
- `projected_gradient` và `frank_wolfe`

Ghi chú: số liệu cắt thanh và thuyền tới đảo không có trong spec gốc, hồ sơ dùng số liệu minh hoạ tự chọn cần nhóm xác nhận.

## Số liệu tự chọn cho hai đề mẫu

> Các số liệu dưới đây là số liệu tự chọn, chưa có xác nhận của Khang.

- Bài cắt thanh: thanh dài 10; cần 2 đoạn dài 6 và 3 đoạn dài 4; dùng 3 thanh, dư 6.
- Bài thuyền tới đảo (QP điểm gần nhất): vùng an toàn [0, 2]×[0, 2]; đảo ở (3, 1); điểm gần nhất (2, 1).

## Chi tiết từng hàm

### `solve_transportation(cost, supply, demand) -> dict`

- Công thức: cực tiểu tổng cước vận chuyển với ràng buộc cung/cầu; bài mở được đóng bằng điểm giả cước 0.
- Tham số: `cost` ma trận cước 2-D; `supply`, `demand` vector khớp kích thước với `cost`.
- Trả về: `x`, `x_original`, `objective`, `dummy`.
- Raises: `ValueError` nếu `cost` không phải ma trận 2-D, shape cung/cầu không khớp, dữ liệu không hữu hạn, hoặc cung/cầu âm; `RuntimeError` nếu `linprog` thất bại.
- Trường hợp biên: S = R; S < R; nghiệm tối ưu không duy nhất chỉ kiểm giá trị tối ưu và ràng buộc.
- Oracle: đáp án tính tay/spec và kiểm thế vị.
- Thư viện: dùng `scipy.optimize.linprog` cho mô hình LP vận tải.

### `transportation_potentials(cost, basis_cells) -> (u, v, delta)`

- Công thức: thế vị thỏa `u_i + v_j = c_ij` trên ô cơ sở, với `u_0 = 0`; `delta` là chi phí rút gọn.
- Tham số: `cost` ma trận cước 2-D; `basis_cells` danh sách ô cơ sở.
- Raises: `ValueError` nếu `cost` không phải ma trận 2-D, ô cơ sở ngoài phạm vi, hoặc cơ sở không nối đủ hàng/cột.
- Trường hợp biên: cơ sở thiếu liên thông; ô cơ sở ngoài ma trận.
- Oracle: đối chiếu điều kiện thế vị và nghiệm vận tải đã chốt.

### `basis_from_solution(x, tol=1e-7) -> list[tuple[int, int]]`

- Công thức: lấy các ô có lượng vận chuyển dương lớn hơn `tol` làm ứng viên cơ sở.
- Trường hợp biên: nghiệm có ô bằng 0; nghiệm suy biến có ít ô dương hơn số ô cơ sở lý thuyết.
- Oracle: nghiệm `x` từ `solve_transportation`.

### `is_convex_sampling(f, points, *, n_pairs=200, seed=0, tol=1e-9) -> bool`

- Công thức: kiểm `f(tx + (1-t)y) <= t f(x) + (1-t) f(y)` trên các cặp điểm lấy mẫu.
- Tham số: `points` có shape `(N, d)` với `N >= 2`.
- Raises: `ValueError` nếu `points` sai shape.
- Trường hợp biên: `N < 2`; hàm lồi biên như hàm tuyến tính.
- Oracle: hàm mẫu có tính lồi đã biết.

### `is_convex_hessian(hessian, points, *, tol=1e-9) -> bool`

- Công thức: kiểm Hessian nửa xác định dương tại các điểm cho trước.
- Tham số: `points` có shape `(N, d)` với `N >= 1`; `hessian` là callable trả ma trận `(d, d)`.
- Raises: `ValueError` nếu `points` sai shape hoặc Hessian không trả ma trận `(d, d)`.
- Trường hợp biên: Hessian suy biến; điểm kiểm tra đơn lẻ.
- Oracle: Hessian giải tích của hàm mẫu; khi Chương 3 bàn giao, có thể dùng `numerical_hessian`.

### `gradient_descent(f, grad, x0, *, step=0.1, max_iter=1000, tol=1e-8, method="fixed", momentum=0.0, decay=0.99) -> dict`

- Công thức: lặp `x := x - step * grad(x)`; `method` gồm `fixed`, `decay`, `backtracking`; có tùy chọn momentum.
- Trả về: `x`, `fun`, `grad_norm`, `n_iter`, `converged`, `history`.
- Raises: `ValueError` nếu `method` không hợp lệ.
- Trường hợp biên: decay quá nhanh làm không hội tụ; gradient ban đầu bằng 0.
- Oracle: nghiệm giải tích của hàm mẫu.
- Thư viện bị cấm: không dùng `scipy.optimize.minimize` cho phần tự cài.

### `newton(f, grad, hess, x0, *, max_iter=100, tol=1e-10) -> dict`

- Công thức: mỗi bước giải `H p = -g`, rồi cập nhật `x := x + p`.
- Trả về: cùng dạng dict với `gradient_descent`.
- Raises: `ValueError` nếu Hessian suy biến.
- Trường hợp biên: Hessian suy biến; điểm khởi đầu đã là nghiệm.
- Oracle: nghiệm giải tích của hàm mẫu.
- Thư viện bị cấm: không dùng `scipy.optimize.minimize` cho phần tự cài.

### `lagrange_equality(Q, c, A, b) -> dict`

- Công thức: cực tiểu `1/2 x^T Q x + c^T x` với `A x = b` qua hệ KKT.
- Trả về: `x`, `lambda`, `objective`.
- Raises: `ValueError` nếu shape đầu vào không khớp hoặc hệ KKT suy biến.
- Trường hợp biên: hệ KKT suy biến; ràng buộc thừa.
- Oracle: nghiệm giải tay bằng điều kiện KKT.

### `nearest_point_polyhedron(point, G, h) -> dict`

- Công thức: tìm điểm gần nhất trong `{x : G x <= h}` tới `point`, giải như QP.
- Trả về: `x`, `distance`, `objective`.
- Raises: `ValueError` nếu shape đầu vào không khớp; `RuntimeError` nếu CVXOPT QP không đạt trạng thái tối ưu.
- Trường hợp biên: điểm nằm trong miền chấp nhận; điểm chiếu nằm trên biên.
- Oracle: đáp án hình học/tính tay của bài thuyền tới đảo.
- Thư viện: dùng CVXOPT cho QP.

### `solve_cutting_stock(stock_length, lengths, demands) -> dict`

- Công thức: liệt kê mẫu cắt khả thi của một thanh, chọn số lượng nguyên của từng mẫu để đáp ứng nhu cầu với ít thanh nhất.
- Trả về: `patterns`, `n_bars`, `waste`.
- Raises: `ValueError` nếu độ dài không dương/không vừa thanh, hoặc nhu cầu âm/không khớp độ dài; `RuntimeError` nếu `milp` thất bại.
- Trường hợp biên: độ dài bằng chiều dài thanh; nhu cầu bằng 0 cho một loại.
- Oracle: đáp án tính tay của hồ sơ cắt thanh.
- Thư viện: dùng `scipy.optimize.milp` cho mô hình nguyên.

### `projected_gradient(f, grad, x0, lower, upper, ...) -> dict`

- Công thức: gradient descent kèm chiếu điểm lên hộp `[lower, upper]` sau mỗi bước.
- Trường hợp biên: nghiệm nằm trên biên hộp; điểm khởi đầu ngoài hộp được chiếu vào hộp.
- Oracle: nghiệm giải tích trên miền hộp của hàm mẫu.

### `frank_wolfe(f, grad, x0, linear_oracle, ...) -> dict`

- Công thức: mỗi bước đi về đỉnh do `linear_oracle` trả về theo hướng gradient âm.
- Trường hợp biên: oracle trả chính điểm hiện tại; bước đi giảm dần theo lịch Frank-Wolfe.
- Oracle: nghiệm giải tích của hàm mẫu trên miền lồi compact.
