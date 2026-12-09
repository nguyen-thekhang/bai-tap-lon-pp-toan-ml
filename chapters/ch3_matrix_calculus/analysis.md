# Chương 3 – Giải tích ma trận: Phân tích (≤ 1 trang)

Trọng tâm: Gradient, Hessian, Jacobian, đạo hàm theo ma trận, kiểm tra đạo hàm

## Bài tự đặt
| Bài | Loại | Dữ liệu | Oracle | Kết quả / sai số |
|---|---|---|---|---|
| 1 | Cơ bản: ∇‖AXB − C‖²_F (3×3) | A = diag(1,2,3), B = I, C = 0, X = ma trận 1 | Tính tay 2AAX = [[2,2,2],[8,8,8],[18,18,18]]; đạo hàm số | giải tích khớp tay tuyệt đối; số: 1.7e-11; ma trận ngẫu nhiên 1.6e-11 |
| 2 | Ứng dụng ML: hồi quy tuyến tính L(w) = ‖Xw − y‖² | (x, y) = (0,1),(1,3),(2,2),(3,5) | Tính tay w* = (1.1, 1.1), H = [[8,12],[12,28]]; Sylvester 8 > 0, 80 > 0 | gradient tại w* ≈ 1e-15; Hessian số khớp giải tích; H xác định dương |

(Bài thêm: loss logistic, gradient khớp số 3e-11, Hessian xác định dương, ổn định với điểm số 1000.)

## Kết quả kiểm chứng chính
- 10 công thức trong bảng đạo hàm khớp đạo hàm số, sai số tương đối ~1e-11; đáp án sai hay gặp "2Ax" cho xᵀAx bị lệch 0.64 nên test bắt được.
- Sai phân trung tâm đạt 4.7e-12 tại δ ≈ 5.6e-6; sai phân tiến chỉ 7.3e-9 tại δ ≈ 1.8e-8; δ = 1e-12 làm sai số tăng lại lên ~1e-4.
- Taylor eˣ sin y: độ dốc log-log 2.01 (bậc 1) và 3.00 (bậc 2), đúng O(t²), O(t³).
- Đề mẫu: Hessian [[2,−2],[−2,4]]; chuỗi Jg·Jf = [[1,1,0],[−1,0,1]]; quy tắc tích (15, 2, 7), cả ba khớp tính tay.
- `pytest` toàn repo: 200 passed (53 test Ch3, có test tĩnh `ast` cấm `np.linalg.*`, `sympy`, `jax`, `torch`).

## Câu hỏi phản biện

### 1. Vì sao quy tắc tích cho hàm ma trận không giao hoán được các thừa số?
> Phép nhân ma trận không giao hoán, và mỗi thừa số mang một shape. Với ∇(fᵀg) = Jfᵀ·g + Jgᵀ·f, đổi chỗ thừa số cho kết quả khác (ví dụ bài của chương: đúng là (15, 2, 7), còn Jf·g cho (9, 7, 5)). Quy tắc chuỗi J(g∘f) = Jg(f(x))·Jf(x) cũng bị shape ép thứ tự: Jg (2×3) nhân Jf (3×3), đổi chỗ thì không nhân được.

### 2. AI có nhầm giữa gradient dạng cột và dạng hàng (quy ước bố trí đạo hàm) không?
> Rủi ro có thật vì nhiều tài liệu dùng layout khác nhau (gradient hàng, Jacobian chuyển vị). Nhóm chốt: gradient shape (n,) như vector cột, Jacobian (m, n), gradient theo ma trận cùng shape với biến. Trong phiên làm việc này AI không nhầm quy ước; test `test_2_Ax_jacobian`, `test_9_det` (quên chuyển vị thì bị bắt) bảo vệ quy ước.

### 3. Vì sao δ quá nhỏ làm sai số số học tăng trở lại?
> Sai số tổng ≈ sai số xấp xỉ (∝ δ² hoặc δ) + sai số làm tròn (∝ ε/δ, ε ≈ 1e-16). δ nhỏ thì f(x+δ) và f(x−δ) gần nhau, phép trừ mất chữ số có nghĩa rồi chia cho δ bé làm nhiễu khuếch đại. Đồ thị log-log có hình chữ V, đáy ở δ ≈ ε^(1/3) ≈ 6e-6 (trung tâm) và ε^(1/2) ≈ 1e-8 (tiến), khớp số đo. Hessian chia cho δ² nên dùng δ lớn hơn (1e-4).

## AI sai ở đâu trong chương này
- `grad_det` dùng `np.linalg.det/inv`, vi phạm `RULES.md` §4; test giá trị không thấy, test tĩnh `ast` mới bắt ([Ch3-03]).
- Đặt tên `taylor_order1/2` lệch khung nhóm (`taylor_1/2`); AI nói "khoảng 30 hàm" nhưng thực tế 24.
- Gỡ lỗi môi trường: AI đoán sai nguyên nhân lỗi `cvxopt` ([Ch3-06]).
- Thứ tự làm việc không đúng GATE 2: code có trước, đáp án đối chiếu hệ thống hóa sau.
