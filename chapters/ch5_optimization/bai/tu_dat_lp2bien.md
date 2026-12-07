# Tự đặt cơ bản: LP 2 biến

- Chương: 5 · Loại bài: tự đặt đề (cơ bản)
- Người làm: Hồ Bảo · Người phản biện: Khang · Công cụ AI: Muse · Mã prompt: [Ch5-04]

## 1. Đề bài

Cực tiểu −3x − 2y với x + y ≤ 4, x ≤ 2, y ≤ 3, x, y ≥ 0. Vẽ vùng chấp nhận và tìm nghiệm tối ưu.

## 2. AI phân tích bài toán (T0) — GATE 1

Miền chấp nhận là đa giác lồi bị chặn; LP đạt tối ưu tại một đỉnh. Các đỉnh: (0,0), (2,0), (2,2), (1,3), (0,3).

## 3. Hướng giải (T0b) — GATE 2

Tính tay giá trị tại đỉnh: 0, −6, −10, −9, −6. Đáp án chốt: đỉnh (2, 2), giá trị −10. Giải lại bằng linprog để đối chiếu.

## 4. Code (T1)

Script `bai/tu_dat_lp2bien.py` giải bằng linprog, liệt kê đỉnh và lưu đồ thị `lp_vung_chap_nhan.png`.

## 5. Hiểu code — GATE 3

linprog nhận dạng chuẩn cực tiểu cᵀx với A_ub x ≤ b_ub; đồ thị tô đa giác đỉnh và đánh dấu nghiệm.
- Câu hỏi của người phản biện: (chờ Khang hỏi trong PR)

## 6. Kết quả và diễn giải

Nghiệm (2, 2), giá trị −10, khớp bảng đỉnh tính tay.

## 7. Test — GATE 4

Script tự đối chiếu linprog với bảng đỉnh; LP tổng quát được test qua các bài vận tải và cắt thanh.

## 8. Gỡ lỗi

Không phát sinh lỗi.

## 9. Phản tư — GATE 5

(BẢN NHÁP — Hồ Bảo đọc lại và sửa bằng lời của mình trước khi chốt.) Bài này không phát sinh lỗi: nghiệm (2, 2), giá trị −10, khớp bảng đỉnh tính tay ngay lần đầu. Bài học: vẽ miền chấp nhận giúp thấy ngay vì sao nghiệm LP nằm ở đỉnh — miền là đa giác lồi bị chặn nên LP đạt tối ưu tại một đỉnh, và tính tay giá trị tại 5 đỉnh (0, −6, −10, −9, −6) chốt đáp án trước khi giải lại bằng linprog để đối chiếu.
