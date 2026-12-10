# Gradient descent và Newton

- Chương: 5 · Loại bài: cài đặt bắt buộc (GD + Newton)
- Người làm: Hồ Bảo · Người phản biện: Khang · Công cụ AI: Muse · Mã prompt: [Ch5-03]

## 1. Đề bài

Tự cài gradient descent với bước cố định, bước giảm dần, backtracking line search, có và không có momentum; tự cài phương pháp Newton. Vẽ đường đồng mức kèm quỹ đạo, so sánh số vòng lặp. Không dùng `scipy.optimize.minimize` trong phần tự cài.

## 2. AI phân tích bài toán (T0) — GATE 1

- GD lặp x ← x − α∇f(x); tốc độ phụ thuộc số điều kiện của Hessian. Hàm kiểm tra f(x, y) = x² + 10y² có cực tiểu giải tích (0, 0), Hessian diag(2, 20).
- Backtracking Armijo chọn α đủ nhỏ để f giảm; momentum cộng quán tính theo hướng cũ; Newton giải H p = −g nên trên hàm bậc hai tới đích trong 1 bước.
- Điểm đặc biệt: bước giảm dần quá nhanh làm tổng quãng đường hữu hạn, thuật toán dừng trước khi gradient đủ nhỏ.

## 3. Hướng giải (T0b) — GATE 2

- Đáp án đối chiếu: cực tiểu (0, 0), f* = 0; Newton đúng 1 vòng lặp.
- Spec hàm: `gradient_descent(f, grad, x0, step, method, momentum, decay, tol)` trả x, fun, grad_norm, n_iter, converged, history; `newton(f, grad, hess, x0)` cùng dạng trả về.
- Biên: method lạ ném ValueError; Hessian suy biến ở Newton ném ValueError.

## 4. Code (T1)

`mlmath/ch5.py` hai hàm trên; script `bai/gd_newton.py` chạy 5 cấu hình và lưu `gd_quy_dao.png`.

## 5. Hiểu code — GATE 3

Vòng lặp GD kiểm tra ||∇f|| < tol trước mỗi bước; backtracking giảm α một nửa tới khi điều kiện Armijo thỏa; momentum giữ vận tốc v ← βv − αg. Newton thay bước gradient bằng nghiệm của hệ tuyến tính H p = −g.
- Câu hỏi của người phản biện (Khang, PR #14, 11/12/2026): (1) backtracking cùng momentum: Armijo kiểm tại `x − α·g` nhưng bước thật là `x + momentum·v − α·g`, còn bảo đảm f giảm không? (2) `decay=0.99` giới hạn tổng quãng đường ở 100·step, vì sao vẫn để mặc định? (3) `newton` gọi `np.linalg.solve`, có thay bằng `inverse_gj` của Ch1 được không? Chờ Hồ Bảo trả lời trong PR #14. Cập nhật 11/12/2026 ([C1-05]): Khang đã thay câu (3) bằng `inverse_gj`, kết quả không đổi; câu (1), (2) vẫn chờ Hồ Bảo.

## 6. Kết quả và diễn giải

Fixed 182 vòng, decay 202, backtracking 182, momentum 174, Newton 1 vòng; mọi phương pháp đạt ||∇f|| < 1e-8. Newton thắng trên hàm bậc hai vì dùng thông tin cong; GD chậm theo hướng x do hệ số điều kiện 10.

## 7. Test — GATE 4

`tests/test_ch5_functions.py`: mọi biến thể GD hội tụ về (0, 0), Newton đúng 1 bước, test tĩnh AST cấm import `minimize` trong `mlmath/ch5.py`.

## 8. Gỡ lỗi

Test decay ban đầu dùng decay = 0.99 khiến bước tắt trước khi gradient đạt 1e-8; đổi sang 0.999 và ghi nhận đây là chẩn đoán không hội tụ do bước giảm quá nhanh.

## 9. Phản tư — GATE 5

Lỗi đáng nhớ ở bài này là test decay dùng decay = 0.99: bước tắt quá nhanh nên GD dừng trước khi gradient đạt 1e−8; đổi sang 0.999 thì hội tụ. Bài học: bước giảm dần phải giảm đủ chậm để tổng quãng đường không bị chặn trước khi tới đích — và số vòng lặp chỉ có nghĩa khi kèm chuẩn gradient cuối, một cấu hình "dừng" chưa chắc đã hội tụ.
