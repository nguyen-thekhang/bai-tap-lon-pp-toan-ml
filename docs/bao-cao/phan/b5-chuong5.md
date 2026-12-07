# B.5 — Chương 5: Tối ưu hoá

- Người làm: Hồ Bảo (baoho545-debug) · Người phản biện: Khang · Công cụ AI: Muse

## 1. Phạm vi

Chương 5 gồm 9 bài, mỗi bài có hồ sơ đủ 9 mục (đề bài, AI phân tích, hướng giải và đáp án đối chiếu, code, hiểu code, kết quả, test, gỡ lỗi, phản tư) trong `chapters/ch5_optimization/bai/`, và 12 hàm trong `mlmath/ch5.py` (`solve_transportation`, `transportation_potentials`, `basis_from_solution`, `is_convex_sampling`, `is_convex_hessian`, `gradient_descent`, `newton`, `lagrange_equality`, `nearest_point_polyhedron`, `solve_cutting_stock`, `projected_gradient`, `frank_wolfe`). Cách làm chung của cả chương: chốt đáp án tính tay trước khi viết code, để test có chuẩn độc lập để đối chiếu thay vì biến đầu ra của thư viện thành đáp án.

## 2. Hai ví dụ vận tải

VD1 — Vận tải nhà xuất bản (S > R): kho C có 1000 cuốn, kho D có 800 cuốn; tỉnh A cần 800 cuốn, tỉnh B cần 600 cuốn; cước (nghìn đồng/cuốn) C→A 50, C→B 80, D→A 100, D→B 40. Tổng cung S = 1800 lớn hơn tổng cầu R = 1400 nên thêm điểm thu giả nhận 400 cuốn, cước 0. Nghiệm tối ưu: C gửi A 800 cuốn, D gửi B 600 cuốn, mỗi kho dư 200 cuốn; f* = 64 000 nghìn đồng ở cả mô hình mở 4 biến và mô hình đóng 6 biến. Thế vị u = (0, 0), v = (50, 40, 0); các Δ ngoài cơ sở bằng 40 và 50, đều dương nên nghiệm tối ưu duy nhất, không suy biến.

VD2 — Vận tải xi măng (S < R): ba nhà máy cung cấp 60, 50, 40 tấn; ba công trường cần 70, 60, 50 tấn; cước (nghìn đồng/tấn) A1: 8, 5, 6; A2: 4, 7, 5; A3: 6, 4, 9. Tổng cung S = 150 nhỏ hơn tổng cầu R = 180 nên thêm điểm phát giả A4 phát 30 tấn, cước 0. Nghiệm tối ưu: A1 = (0, 20, 40), A2 = (50, 0, 0), A3 = (0, 40, 0), A4 = (20, 0, 10); f* = 700 nghìn đồng; thế vị u = (0, −2, −1, −6), v = (6, 5, 6); Δ ngoài cơ sở nhỏ nhất bằng 1 nên nghiệm duy nhất. Công trường B1 thiếu 20 tấn, B3 thiếu 10 tấn, B2 nhận đủ. VD2 dùng lại hai hàm `solve_transportation` và `transportation_potentials` của VD1 mà không sửa hàm dùng chung.

## 3. Đề mẫu LP và QP

Cắt thanh vật liệu: cắt các thanh dài 10 thành các đoạn cần dùng sao cho tổng phần dư nhỏ nhất. Số liệu là số liệu tự chọn, chưa có xác nhận của Khang: cần 2 đoạn dài 6 và 3 đoạn dài 4. Tổng nhu cầu dài 24, lớn hơn 20 nên cần ít nhất 3 thanh; 3 thanh đạt được nên tối ưu là 3 thanh, phần dư 30 − 24 = 6. Bài toán được đưa về chọn số lượng nguyên cho từng mẫu cắt và giải bằng `scipy.optimize.milp`. Nghiệm tối ưu không duy nhất: tổ hợp solver chọn (mẫu (1,0), (1,1), (0,2), mỗi mẫu một thanh) và tổ hợp tính tay ((6+4)×2 và (4)×1) cùng tối ưu như nhau, nên test chỉ chốt số thanh, phần dư và sản lượng khớp nhu cầu.

Thuyền tới đảo (QP): tìm điểm trong vùng đa giác lồi gần đảo nhất, tức là hình chiếu của đảo lên đa diện lồi, giải bằng CVXOPT. Số liệu là số liệu tự chọn, chưa có xác nhận của Khang: vùng nước an toàn là hình vuông [0, 2] × [0, 2], đảo ở (3, 1). Điểm gần nhất là (2, 1) trên cạnh phải của hình vuông, khoảng cách 1, khớp đáp án tính tay. Mục tiêu bậc hai lồi chặt và ràng buộc tuyến tính nên QP có nghiệm duy nhất; trường hợp biên cũng rõ ràng: điểm đã ở trong vùng thì nghiệm là chính nó.

## 4. Thuật toán tối ưu

Kiểm tra tính lồi: hai phương pháp (lấy mẫu theo định nghĩa và Hessian) cho cùng kết luận trên cả 6 hàm — x²+y² lồi chặt; x² lồi không chặt; exp(x)+exp(y) lồi chặt; −x²−y² lõm; x²−y² yên ngựa; x³ không lồi toàn cục (Hessian 6x âm khi x < 0 và định nghĩa vi phạm trên đoạn qua gốc). Lấy mẫu bác bỏ được tính lồi nhưng không chứng minh được; Hessian nửa xác định dương mới là điều kiện đủ.

Gradient descent và Newton: hàm kiểm tra f(x, y) = x² + 10y², cực tiểu giải tích (0, 0). GD bước cố định cần 182 vòng, bước giảm dần 202 vòng, backtracking 182 vòng, momentum 174 vòng; Newton đúng 1 vòng; mọi phương pháp đạt ||∇f|| < 1e−8. Newton thắng trên hàm bậc hai vì dùng thông tin cong; GD chậm theo hướng x do hệ số điều kiện 10.

Nhân tử Lagrange: cực tiểu x² + y² với ràng buộc x + y = 1. Điều kiện KKT gộp thành hệ tuyến tính [[Q, Aᵀ], [A, 0]] [x; λ] = [−c; b]. Nghiệm x = (0.5, 0.5), λ = −1, f* = 0.5, khớp nghiệm hình học (điểm gần gốc nhất trên đường thẳng).

## 5. Hai bài tự đặt

LP 2 biến: cực tiểu −3x − 2y với x + y ≤ 4, x ≤ 2, y ≤ 3, x, y ≥ 0. Miền chấp nhận là đa giác lồi bị chặn với 5 đỉnh (0,0), (2,0), (2,2), (1,3), (0,3); giá trị tại các đỉnh lần lượt là 0, −6, −10, −9, −6. Nghiệm tối ưu là đỉnh (2, 2), giá trị −10, khớp kết quả `linprog`. Đồ thị vùng chấp nhận được lưu trong `lp_vung_chap_nhan.png`.

Hồi quy logistic có phạt L2: dữ liệu tổng hợp 60 mẫu, 2 đặc trưng, trọng số thật (1.5, −2.0), seed cố định 0, hệ số phạt λ = 0.1. Loss lồi chặt nên nghiệm duy nhất. Cả ba cách cho cùng w ≈ (0.7378, −0.7862), loss 0.547682: GD 70 vòng, Newton 4 vòng, oracle scipy BFGS 8 vòng. Newton cần ít vòng lặp hơn GD vì dùng độ cong; w ước lượng lệch trọng số thật do mẫu nhỏ và phạt L2 kéo về 0. Cùng một hàm GD dùng cho MLE ở Chương 6 bằng cách cực tiểu hoá log-likelihood âm.

## 6. Kết quả test

Bộ test gồm 18 hàm test trong 3 file: `tests/test_ch5_functions.py` (9 test: kiểm tra lồi 6 hàm, các biến thể GD, Newton 1 bước, Lagrange, điểm gần nhất, cắt thanh, projected gradient và Frank–Wolfe, cấm dùng `minimize` trong `mlmath/ch5.py`, đầu vào sai ném lỗi), `tests/test_van_tai_nha_xuat_ban.py` (6 test: f* và nghiệm VD1, điểm giả và ràng buộc, thế vị chứng minh tối ưu, biên cân bằng/thiếu/thừa, đầu vào sai) và `tests/test_van_tai_xi_mang.py` (3 test: f* và nghiệm VD2, điểm phát giả và phần thiếu, thế vị chứng minh tối ưu). Đáp án kỳ vọng lấy từ tính tay, không sinh từ chính hàm đang kiểm tra; `scipy.optimize.minimize` chỉ xuất hiện trong test với vai trò oracle. Hai bài tự đặt được đối chiếu trực tiếp bằng script (logistic đối chiếu GD/Newton với oracle BFGS; LP 2 biến đối chiếu `linprog` với bảng đỉnh tính tay). Hồ sơ VD1 ghi nhận toàn bộ test Chương 5 pass.

## 7. Bằng chứng dùng AI

Công cụ AI dùng cho Chương 5 là Muse, không ghi phiên bản vì Muse không có số phiên bản công khai. Các lần dùng AI được ghi trong `chapters/ch5_optimization/prompts.md` và `PROMPT_LOG.md`: [Pilot-02] (VD1 vận tải nhà xuất bản), [Ch5-02] (VD2 vận tải xi măng), [Ch5-03] (GD/Newton, kiểm tra lồi, Lagrange), [Ch5-04] (cắt thanh, QP thuyền tới đảo, hai bài tự đặt). Thống kê Chương 5: 4 prompt, 2 đúng ngay lần đầu, 2 lỗi AI đã ghi lại. Hai lỗi đáng nhớ: test biên S = R ở [Pilot-02] (AI giả định nghiệm LP duy nhất, trong khi bài có hai nghiệm tối ưu cùng giá trị; test được sửa thành chỉ kiểm giá trị tối ưu và ràng buộc) và cấu hình test decay = 0.99 ở [Ch5-03] (bước tắt quá nhanh nên GD không hội tụ; đổi sang 0.999 thì hội tụ). Chi tiết xem mục Gỡ lỗi (mục 8) trong từng hồ sơ bài và mục phản tư Chương 5 trong `docs/reflection.md`.

## 8. Hạn chế và việc còn lại

GATE 3 (hiểu code) của 9 hồ sơ đang chờ Khang hỏi trong PR; GATE 5 (phản tư) đã viết xong theo 2 lỗi đã ghi lại. Hai bộ số liệu tự chọn (cắt thanh và thuyền tới đảo) cần Khang xác nhận trước khi nộp. Bảng thống kê mục 1 trong `docs/reflection.md` hiện vẫn ghi Chương 5 là 4 prompt và tổng 20 prompt; nhóm cập nhật bảng này khi chốt C2.
