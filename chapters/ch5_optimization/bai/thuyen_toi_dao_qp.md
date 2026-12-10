# Thuyền tới đảo (QP)

- Chương: 5 · Loại bài: đề mẫu QP
- Người làm: Hồ Bảo · Người phản biện: Khang · Công cụ AI: Muse · Mã prompt: [Ch5-04]

## 1. Đề bài

Tìm đường ngắn nhất từ thuyền tới đảo trong vùng đa giác lồi. Repo không ghi số liệu, nên nhóm tự chọn tình huống minh hoạ: vùng nước an toàn là hình vuông [0, 2] × [0, 2], đảo ở (3, 1); thuyền phải tới điểm trong vùng gần đảo nhất (cần Khang xác nhận số liệu trước khi nộp).

## 2. AI phân tích bài toán (T0) — GATE 1

Điểm cần tìm là hình chiếu của đảo lên đa diện lồi: cực tiểu ½||x − p||² với Gx ≤ h. Mục tiêu bậc hai lồi chặt, ràng buộc tuyến tính, nên đây là QP có nghiệm duy nhất.

## 3. Hướng giải (T0b) — GATE 2

Giải bằng CVXOPT theo spec. Đáp án tính tay: điểm (2, 1) trên cạnh phải của hình vuông, khoảng cách 1. Biên: điểm đã ở trong vùng thì nghiệm là chính nó.

## 4. Code (T1)

`nearest_point_polyhedron(point, G, h)` dựng QP với P = I, q = −p và gọi `cvxopt.solvers.qp`; script `bai/thuyen_toi_dao_qp.py`.

## 5. Hiểu code — GATE 3

Cực tiểu ½||x−p||² tương đương cực tiểu khoảng cách; CVXOPT trả trạng thái optimal kèm nghiệm, code kiểm tra trạng thái trước khi dùng.
- Câu hỏi của người phản biện: Khang không hỏi riêng bài này trong PR #14. Ghi chú khi bổ sung test (11/12/2026): điểm nằm đúng ở góc miền cho khoảng cách 6,9e-4 thay vì 0, vì CVXOPT dừng theo sai số hàm mục tiêu cỡ 1e-7 (`test_ch5_bo_sung.py`).

## 6. Kết quả và diễn giải

Điểm gần nhất (2, 1), khoảng cách 1, khớp tính tay.

## 7. Test — GATE 4

`test_nearest_point_polyhedron`: điểm ngoài vùng cho (2, 1) khoảng cách 1; điểm trong vùng giữ nguyên.

## 8. Gỡ lỗi

Không phát sinh lỗi.

## 9. Phản tư — GATE 5

Bài này không phát sinh lỗi: điểm gần nhất (2, 1), khoảng cách 1, khớp đáp án tính tay ngay lần đầu. Bài học: bài hình học "gần nhất" dịch trực tiếp thành QP nhờ mục tiêu khoảng cách bình phương — mục tiêu bậc hai lồi chặt và ràng buộc tuyến tính nên QP có nghiệm duy nhất; biên cũng rõ ràng: điểm đã ở trong vùng thì nghiệm là chính nó. Số liệu là số liệu tự chọn, chưa có xác nhận của Khang.
