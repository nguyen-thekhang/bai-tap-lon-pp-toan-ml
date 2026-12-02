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
|---|---|---|---|---|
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
