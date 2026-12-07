# VD1 — Vận tải nhà xuất bản (pilot lần 2)

- Chương: 5 (tối ưu hoá) · Loại bài: LP vận tải mở S > R
- Người làm: Hồ Bảo (baoho545-debug) · Người phản biện: Khang
- Công cụ AI: Muse · Mã prompt: [Pilot-02]

## 1. Đề bài

Kho C có 1000 cuốn, kho D có 800 cuốn. Tỉnh A cần 800 cuốn, tỉnh B cần 600 cuốn. Cước (nghìn đồng/cuốn): C→A 50, C→B 80, D→A 100, D→B 40. Lập kế hoạch chuyển sách với tổng cước nhỏ nhất. Giải cả mô hình mở 4 biến và mô hình đóng 6 biến, so với nghiệm tính tay.

## 2. AI phân tích bài toán (T0) — GATE 1

- Dạng toán: LP vận tải mở. S = 1800 > R = 1400 nên thêm điểm thu giả nhận 400 cuốn, cước 0.
- Biến x_ij: số sách kho i gửi tỉnh j; ma trận cước 2×2, cung (1000, 800), cầu (800, 600).
- Mô hình 4 biến: hàng ≤ cung, cột = cầu, x ≥ 0. Mô hình đóng: thêm cột giả để mọi ràng buộc thành đẳng thức.
- Điểm đặc biệt: sách là số nguyên nhưng LP cho biến liên tục; nghiệm nguyên nhờ cấu trúc vận tải với dữ kiện nguyên. Phân tích chưa kết luận nghiệm duy nhất.
- Đối chiếu của người làm: phân tích đúng dạng toán và phía điểm giả; phần tính nguyên/duy nhất để bước hướng giải kiểm bằng thế vị.

## 3. Hướng giải (T0b) — GATE 2

- Giải tay: A nhận từ C (50 < 100), B nhận từ D (40 < 80), cung đều đủ; dư C 200, D 200 vào điểm thu giả.
- Đáp án đối chiếu chốt trước code: x = (800, 0, 0, 600), f* = 64 000 nghìn đồng; thế vị u = (0, 0), v = (50, 40, 0), Δ ngoài cơ sở 40 và 50 dương nên nghiệm duy nhất.
- Hàm tự cài: `solve_transportation`, `transportation_potentials` trong `mlmath/ch5.py`; LP được dùng `scipy.optimize.linprog`.
- Biên kiểm tra: S = R không thêm điểm giả; S < R thêm điểm phát giả; đầu vào âm/sai shape ném ValueError.

## 4. Code (T1)

- `mlmath/ch5.py`: đóng bài toán, dựng ràng buộc hàng/cột, gọi linprog; hàm thế vị lan truyền u_i + v_j = c_ij từ u_0 = 0.
- Script: `bai/van_tai_nha_xuat_ban.py` giải mô hình mở và đóng, in thế vị và Δ.
- Sai lệch so với hướng giải: không có.

## 5. Hiểu code — GATE 3

- Khối đóng bài toán thêm cột cước 0 đúng lượng S − R để tổng cung bằng tổng cầu.
- Khối ràng buộc biến mỗi hàng/cột của x thành một đẳng thức cung/cầu cho linprog.
- Khối thế vị tính Δ = c − (u + v); Δ ≥ 0 khắp nơi chứng minh tối ưu.
- Câu hỏi của người phản biện: (chờ Khang hỏi trong PR)

## 6. Kết quả và diễn giải

C gửi A 800 cuốn, D gửi B 600 cuốn; mỗi kho dư 200 cuốn. f* = 64 000 nghìn đồng ở cả hai mô hình. Δ ngoài cơ sở dương (40, 50) nên nghiệm tối ưu duy nhất, không suy biến (4 ô dương = m + n − 1).

## 7. Test — GATE 4

`tests/test_van_tai_nha_xuat_ban.py`: f* và x khớp đáp án (abs=1e-6), ràng buộc kể cả điểm giả, thế vị Δ ≥ 0 và bằng 0 trên ô cơ sở, biên S = R và S < R, đầu vào sai ném ValueError. Toàn bộ test Chương 5 pass.

## 8. Gỡ lỗi

Test biên S = R lúc đầu chốt một nghiệm duy nhất nhưng bài chọn có hai nghiệm tối ưu cùng giá trị 50; test được sửa thành kiểm ràng buộc và giá trị tối ưu. Đây là lỗi AI ở bước viết test, ghi vào PROMPT_LOG [Pilot-02].

## 9. Phản tư — GATE 5

(BẢN NHÁP — Hồ Bảo đọc lại và sửa bằng lời của mình trước khi chốt.) Lỗi đáng nhớ nhất ở bài này là test biên S = R: AI giả định nghiệm LP duy nhất nên test chốt một nghiệm cụ thể, trong khi bài có hai nghiệm tối ưu cùng giá trị; đã sửa thành chỉ kiểm giá trị tối ưu và ràng buộc. Bài học: chốt đáp án tính tay trước code để test có mốc độc lập, và khi S ≠ R phải kiểm kỹ phía điểm giả vì thêm sai phía sẽ đổi cả bài toán.
