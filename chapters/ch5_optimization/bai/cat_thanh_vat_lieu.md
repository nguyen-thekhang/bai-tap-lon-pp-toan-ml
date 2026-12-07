# Cắt thanh vật liệu

- Chương: 5 · Loại bài: đề mẫu LP (mô hình hoá LP thực tế)
- Người làm: Hồ Bảo · Người phản biện: Khang · Công cụ AI: Muse · Mã prompt: [Ch5-04]

## 1. Đề bài

Cắt các thanh vật liệu dài 10 thành các đoạn cần dùng sao cho tổng phần dư nhỏ nhất. Repo không ghi số liệu, nên nhóm tự chọn số liệu minh hoạ: cần 2 đoạn dài 6 và 3 đoạn dài 4 (cần Khang xác nhận số liệu này trước khi nộp).

## 2. AI phân tích bài toán (T0) — GATE 1

Mỗi cách cắt một thanh là một mẫu (pattern) khả thi; biến nguyên là số thanh dùng mỗi mẫu. Ràng buộc: tổng đoạn sản xuất đúng nhu cầu từng loại. Cực tiểu số thanh tương đương cực tiểu phần dư vì tổng độ dài nhu cầu cố định.

## 3. Hướng giải (T0b) — GATE 2

Liệt kê mọi mẫu khả thi, chọn số lượng nguyên bằng `scipy.optimize.milp`. Đáp án tính tay: tổng nhu cầu dài 24 > 20 nên cần ít nhất 3 thanh; 3 thanh đạt được nên tối ưu là 3 thanh, phần dư 30 − 24 = 6.

## 4. Code (T1)

`solve_cutting_stock(stock_length, lengths, demands)` liệt kê mẫu đệ quy và giải MILP; script `bai/cat_thanh_vat_lieu.py`.

## 5. Hiểu code — GATE 3

Đệ quy sinh mẫu không vượt độ dài thanh; MILP chọn tổ hợp mẫu nguyên thỏa đúng nhu cầu với số thanh ít nhất. Nhiều tổ hợp cùng tối ưu là bình thường.
- Câu hỏi của người phản biện: (chờ Khang hỏi trong PR)

## 6. Kết quả và diễn giải

3 thanh, phần dư 6. Solver chọn mẫu (1,0), (1,1), (0,2) mỗi mẫu một thanh; tổ hợp tính tay (6+4)×2 và (4)×1 cũng tối ưu như nhau.

## 7. Test — GATE 4

`test_cutting_stock_minimum_waste`: số thanh 3, phần dư 6, sản lượng khớp nhu cầu; độ dài vượt thanh ném ValueError.

## 8. Gỡ lỗi

Không phát sinh lỗi; ghi nhận nghiệm không duy nhất nên test không chốt một tổ hợp mẫu cụ thể.

## 9. Phản tư — GATE 5

(BẢN NHÁP — Hồ Bảo đọc lại và sửa bằng lời của mình trước khi chốt.) Bài này không phát sinh lỗi: đáp án tính tay (tổng nhu cầu dài 24 > 20 nên cần ít nhất 3 thanh) khớp kết quả solver, 3 thanh, phần dư 6. Bài học: nghiệm tối ưu không duy nhất — tổ hợp solver chọn và tổ hợp tính tay cùng tối ưu như nhau — nên test chỉ chốt số thanh, phần dư và sản lượng khớp nhu cầu, không chốt một tổ hợp mẫu cụ thể. Số liệu là số liệu tự chọn, chưa có xác nhận của Khang.
