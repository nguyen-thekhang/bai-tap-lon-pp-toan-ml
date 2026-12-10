# Kiểm tra tính lồi

- Chương: 5 · Loại bài: cài đặt bắt buộc (lồi)
- Người làm: Hồ Bảo · Người phản biện: Khang · Công cụ AI: Muse · Mã prompt: [Ch5-03]

## 1. Đề bài

Kiểm tra tính lồi bằng định nghĩa (lấy mẫu ngẫu nhiên các cặp điểm) và bằng Hessian (Sylvester/trị riêng), thử ít nhất 6 hàm gồm lồi, lồi chặt và không lồi.

## 2. AI phân tích bài toán (T0) — GATE 1

- Định nghĩa: f(tx + (1−t)y) ≤ t f(x) + (1−t) f(y). Lấy mẫu bác bỏ được tính lồi nhưng không chứng minh được.
- Hessian nửa xác định dương tại mọi điểm là điều kiện đủ cho hàm khả vi hai lần trên miền lồi; kiểm bằng trị riêng nhỏ nhất ≥ −tol. Sylvester của Chương 2 kiểm xác định dương (lồi chặt) là trường hợp riêng.
- Hàm kiểm tra nhận Hessian dạng callable vì `numerical_hessian` của Chương 3 chưa bàn giao; khi có hàm đó, truyền vào là dùng được ngay.

## 3. Hướng giải (T0b) — GATE 2

Sáu hàm và đáp án chốt: x²+y² lồi chặt; x² lồi không chặt; exp(x)+exp(y) lồi chặt; −x²−y² lõm; x²−y² yên ngựa; x³ không lồi toàn cục. Cả hai phương pháp phải cho cùng kết luận trên lưới điểm kiểm tra.

## 4. Code (T1)

`is_convex_sampling(f, points, n_pairs, seed, tol)` và `is_convex_hessian(hessian, points, tol)` trong `mlmath/ch5.py`; script `bai/kiem_tra_loi.py` in bảng kết quả.

## 5. Hiểu code — GATE 3

Lấy mẫu dùng seed cố định để tái lập; Hessian đối xứng hoá (H+Hᵀ)/2 trước khi lấy trị riêng để tránh sai số số học làm lệch kết luận.
- Câu hỏi của người phản biện (Khang, PR #14, 11/12/2026): `is_convex_hessian` gọi `np.linalg.eigvalsh`, trong khi RULES §4 chỉ cho dùng `np.linalg` trong test; có thay bằng `eigenvalues` của Ch2 được không? Chờ Hồ Bảo trả lời trong PR #14. Cập nhật 11/12/2026 ([C1-05], Khang cùng Claude Code): đã thay bằng `orthogonal_diagonalize` (Jacobi) của Ch2, kết quả không đổi; câu hỏi vẫn chờ Hồ Bảo giải thích vì sao lúc đầu dùng `np.linalg`.

## 6. Kết quả và diễn giải

Hai phương pháp khớp nhau trên cả 6 hàm. x³ bị bác bỏ ở cả hai vì Hessian 6x âm khi x < 0 và định nghĩa vi phạm trên đoạn qua gốc.

## 7. Test — GATE 4

`test_convexity_six_functions` khẳng định cả hai phương pháp cho đúng 6 kết luận đã chốt.

## 8. Gỡ lỗi

Không phát sinh lỗi.

## 9. Phản tư — GATE 5

Bài này không phát sinh lỗi: cả hai phương pháp khớp nhau trên cả 6 hàm, kể cả trường hợp x³ bị bác bỏ ở cả hai. Bài học: lấy mẫu là công cụ tìm phản ví dụ, Hessian mới là chứng cứ cấu trúc; hai cách bổ trợ nhau — lấy mẫu bác bỏ được tính lồi nhưng không chứng minh được, còn Hessian nửa xác định dương mới là điều kiện đủ.
