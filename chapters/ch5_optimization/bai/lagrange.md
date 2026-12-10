# Ràng buộc đẳng thức bằng nhân tử Lagrange

- Chương: 5 · Loại bài: cài đặt bắt buộc (Lagrange)
- Người làm: Hồ Bảo · Người phản biện: Khang · Công cụ AI: Muse · Mã prompt: [Ch5-03]

## 1. Đề bài

Cực tiểu hoá hàm bậc hai ½xᵀQx + cᵀx với ràng buộc đẳng thức Ax = b bằng nhân tử Lagrange, đối chiếu nghiệm giải tích.

## 2. AI phân tích bài toán (T0) — GATE 1

Điều kiện KKT: Qx + c + Aᵀλ = 0 và Ax = b, gộp thành hệ tuyến tính [[Q, Aᵀ], [A, 0]] [x; λ] = [−c; b]. Hệ có nghiệm duy nhất khi Q xác định dương trên không gian null của A và A đủ hạng hàng.

## 3. Hướng giải (T0b) — GATE 2

Bài kiểm tra: cực tiểu x² + y² với x + y = 1. Đáp án giải tích chốt trước code: điểm gần gốc nhất trên đường thẳng là (0.5, 0.5), f* = 0.5, λ = −1. Biên: hệ KKT suy biến ném ValueError.

## 4. Code (T1)

`lagrange_equality(Q, c, A, b)` dựng ma trận KKT và giải bằng `inverse_gj` của Chương 1 (bản đầu dùng `numpy.linalg.solve`, Khang thay ngày 11/12/2026 theo RULES §4); script `bai/lagrange.py`.

## 5. Hiểu code — GATE 3

Hàng trên của hệ là điều kiện dừng ∇f + Aᵀλ = 0, hàng dưới ép ràng buộc Ax = b; λ đo độ nhạy của giá trị tối ưu theo b.
- Câu hỏi của người phản biện (Khang, PR #14, 11/12/2026): `lagrange_equality` gọi `np.linalg.solve` cho hệ KKT, trong khi RULES §4 chỉ cho dùng `np.linalg` trong test; có thay bằng `inverse_gj` của Ch1 được không? Chờ Hồ Bảo trả lời trong PR #14. Cập nhật 11/12/2026 ([C1-05], Khang cùng Claude Code): đã thay bằng hàm tự cài, kết quả không đổi; câu hỏi vẫn chờ Hồ Bảo giải thích vì sao lúc đầu dùng `np.linalg`.

## 6. Kết quả và diễn giải

x = (0.5, 0.5), λ = −1, f* = 0.5, khớp nghiệm hình học.

## 7. Test — GATE 4

`test_lagrange_equality_known_solution` kiểm x, λ, f* và ràng buộc; test đầu vào sai shape ném ValueError.

## 8. Gỡ lỗi

Không phát sinh lỗi.

## 9. Phản tư — GATE 5

Bài này không phát sinh lỗi: nghiệm x = (0.5, 0.5), λ = −1, f* = 0.5 khớp nghiệm hình học ngay lần đầu. Bài học: Lagrange biến bài có ràng buộc thành một hệ tuyến tính duy nhất khi mục tiêu là bậc hai — nhưng hệ KKT chỉ có nghiệm duy nhất khi Q xác định dương trên không gian null của A và A đủ hạng hàng, nên test biên suy biến phải ném ValueError.
