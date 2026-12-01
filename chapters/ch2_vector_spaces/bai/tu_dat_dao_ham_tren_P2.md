# Bài 8 – Tự đặt cơ bản: ánh xạ đạo hàm trên P₂[x]

> **Lưu ý hồ sơ bổ sung ngày 01/12/2026:** ZIP bàn giao không lưu transcript T0/T0b riêng cho từng bài. Phần phân tích và hướng giải dưới đây được dựng lại từ `phan-cong/Anh Hoàng.md`, `spec.md`, mã, test và demo hiện có; không được hiểu là transcript nguyên văn cũ. Tương tự, các đáp án đối chiếu được hệ thống hóa lại sau khi code đã tồn tại, nên lịch sử ZIP chưa chứng minh chúng đã được chốt trước commit code. Anh Hoàng cần đối chiếu slide gốc và xác nhận phần hiểu mã bằng lời của mình.

## 1. Đề bài
Trong không gian đa thức `P₂[x]` với cơ sở `{1,x,x²}`, xét ánh xạ đạo hàm `D(p)=p′`. Lập ma trận biểu diễn D, tìm Ker D và Im D, kiểm tra định lý hạng-không gian-kernel.

## 2. AI phân tích bài toán (T0) · GATE 1
Đạo hàm của `a+bx+cx²` là `b+2cx`. Viết hệ số theo thứ tự `[a,b,c]`, ảnh có vector hệ số `[b,2c,0]`. Vì thế D là ánh xạ tuyến tính từ P₂[x] về P₂[x], kernel gồm các đa thức hằng và image là các đa thức bậc không quá 1.

## 3. Hướng giải (T0b) · GATE 2
1. Áp dụng D lên các vector cơ sở `1,x,x²`.
2. Đặt kết quả làm các cột của ma trận D.
3. Giải `D c=0` để tìm Ker.
4. Lấy không gian cột để tìm Im.
5. Kiểm tra `dim Ker + dim Im = 3`.

**Hàm:** `linear_map_matrix`, `kernel_basis`, `image_basis`; oracle độc lập dùng tính tay và `scipy.linalg.null_space` trong test.

## 4. Code (T1)
`notebooks/ch2_demo.py` mục 7; hàm dùng chung trong `mlmath/ch2.py`; test `test_ch2_exam_apps_static.py::test_self_made_polynomials_p2`.

## 5. Hiểu code · GATE 3
Ma trận có cột là ảnh của 1, x, x². `D(1)=0`, `D(x)=1`, `D(x²)=2x`, nên cột lần lượt là `[0,0,0]`, `[1,0,0]`, `[0,2,0]`. Kernel có một chiều, image có hai chiều.

## 6. Kết quả
Demo cho ma trận `[[0,1,0],[0,0,2],[0,0,0]]`; cơ sở kernel là vector hệ số `[1,0,0]` (đa thức hằng); `dim Im D=2`. Do đó `dim Ker + dim Im = 1+2=3`.

## 7. Test kết quả · GATE 4
`test_ch2_exam_apps_static.py::test_self_made_polynomials_p2`; đồng thời các test chung của `kernel_basis`, `image_basis` và rank-nullity trong `test_ch2_gram_schmidt_maps.py`. Toàn repo: `129 passed` (01/12/2026).

## 8. Gỡ lỗi (nếu có)
Không có lỗi AI riêng được ghi cho bài tự đặt này. Bài hiện được thể hiện trong demo và test; chưa có hồ sơ bài riêng trong phiên bản ZIP cũ, nay đã bổ sung.

## 9. Phản tư · GATE 5
Đây là ví dụ cơ bản có mô hình toán rõ và đáp án tính tay ngắn. Khi bảo vệ, Anh Hoàng cần giải thích được vì sao đạo hàm của đa thức hằng bằng 0 và image không chứa thành phần x².
