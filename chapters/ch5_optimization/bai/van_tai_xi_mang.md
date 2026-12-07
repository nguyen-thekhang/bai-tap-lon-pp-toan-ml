# VD2 — Vận tải xi măng

- Chương: 5 (tối ưu hoá) · Loại bài: LP vận tải mở S < R
- Người làm: Hồ Bảo (baoho545-debug) · Người phản biện: Khang
- Công cụ AI: Muse · Mã prompt: [Ch5-02]

## 1. Đề bài

Ba nhà máy A1, A2, A3 cung cấp 60, 50, 40 tấn xi măng. Ba công trường B1, B2, B3 cần 70, 60, 50 tấn. Cước (nghìn đồng/tấn): A1: 8, 5, 6; A2: 4, 7, 5; A3: 6, 4, 9. Lập kế hoạch vận chuyển tổng cước nhỏ nhất và diễn giải phần thiếu hàng.

## 2. AI phân tích bài toán (T0) — GATE 1

- S = 150 < R = 180: bài mở phía cầu, thêm điểm phát giả A4 phát 30 tấn cước 0; hàng nhận từ A4 là phần thiếu.
- Biến x_ij tấn từ Ai tới Bj; mô hình đóng 4×3 toàn đẳng thức, x ≥ 0.
- Điểm đặc biệt: cước giả 0 khiến mô hình tự chọn thiếu ở nơi chi phí cơ hội cao nhất; muốn ưu tiên công trường nào phải dùng cước phạt hoặc ràng buộc cứng.
- Đối chiếu của người làm: điểm giả đúng phía phát; diễn giải thiếu hàng lấy từ hàng A4.

## 3. Hướng giải (T0b) — GATE 2

- Tính tay bằng phương án ban đầu rồi lặp thế vị tới khi mọi Δ ≥ 0.
- Đáp án đối chiếu chốt trước code: A1→(0, 20, 40), A2→(50, 0, 0), A3→(0, 40, 0), A4→(20, 0, 10); f* = 700 nghìn đồng; u = (0, −2, −1, −6), v = (6, 5, 6); B1 thiếu 20 tấn, B3 thiếu 10 tấn, B2 đủ.
- Dùng lại `solve_transportation` và `transportation_potentials` của VD1; biên S > R đã kiểm ở VD1.

## 4. Code (T1)

Script `bai/van_tai_xi_mang.py` gọi hai hàm dùng chung, in nghiệm đóng, phần thiếu và bảng Δ. Không sửa hàm dùng chung.

## 5. Hiểu code — GATE 3

Cùng ba khối như VD1; khác biệt duy nhất là `_close_problem` thêm hàng phát giả vì S < R. Δ ngoài cơ sở nhỏ nhất bằng 1 > 0 nên nghiệm duy nhất.
- Câu hỏi của người phản biện: (chờ Khang hỏi trong PR)

## 6. Kết quả và diễn giải

f* = 700 nghìn đồng. B2 nhận đủ 60 tấn; B1 thiếu 20 tấn và B3 thiếu 10 tấn vì tổng cung thiếu 30 tấn, mô hình dồn phần thiếu vào hai nơi này theo chi phí.

## 7. Test — GATE 4

`tests/test_van_tai_xi_mang.py`: f* và x khớp đáp án, ràng buộc kể cả hàng giả, thế vị khớp u, v tính tay và Δ ≥ 0.

## 8. Gỡ lỗi

Không phát sinh lỗi mới; hàm dùng chung của VD1 chạy đúng ngay cho trường hợp S < R.

## 9. Phản tư — GATE 5

(BẢN NHÁP — Hồ Bảo đọc lại và sửa bằng lời của mình trước khi chốt.) Bài này không phát sinh lỗi mới: hàm dùng chung viết từ VD1 chạy đúng ngay cho trường hợp S < R, chỉ cần thêm hàng phát giả. Bài học: viết hàm tổng quát một lần rồi dùng lại cho cả hai phía của bài toán mở (S > R và S < R) thì đổi phía điểm giả không cần sửa code; đáp án f* = 700 và phần thiếu (B1 thiếu 20, B3 thiếu 10) đã chốt bằng tính tay trước code nên test vẫn có mốc độc lập.
