# Bài: Phương trình ma trận (X − A)·Aᵀ = B và lũy thừa ma trận đường chéo

**Chương:** 1 · **Loại:** đề mẫu bài giảng
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07]

## 1. Đề bài

> Giải phương trình ma trận (X − A)·Aᵀ = B; tính Aᵏ của ma trận đường chéo.

Đề cương không cho số liệu, nhóm chọn (**Khang thay bằng số liệu slide nếu có**):

> (a) A = [[1, 2], [3, 5]], B = [[1, 0], [2, 1]]. (b) A là ma trận đề mẫu [[1, 2, −1], [1, 2, 1], [2, 3, 0]], B = I₃.
> (c) D = diag(2, −1, 3), tính D⁵.

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** phương trình ma trận tuyến tính và lũy thừa ma trận, Chương 1.
- **Biến đổi:** nếu A khả nghịch thì Aᵀ khả nghịch và (Aᵀ)⁻¹ = (A⁻¹)ᵀ. Nhân **bên phải** hai vế với (Aᵀ)⁻¹:
  (X − A)·Aᵀ·(Aᵀ)⁻¹ = B·(Aᵀ)⁻¹ ⇒ **X = A + B·(Aᵀ)⁻¹**.
- **Hay nhầm:** phép nhân ma trận không giao hoán, nên phải nhân (Aᵀ)⁻¹ **bên phải** (không phải bên trái) và giữ đúng
  thứ tự B·(Aᵀ)⁻¹. Viết thành (Aᵀ)⁻¹·B là sai.
- **Shape:** ~~A n×n; B và X cùng shape m×n (B không cần vuông).~~ **Sai, sửa ở bước 4 (xem mục 8):** X − A chỉ xác
  định khi X cùng cỡ với A, nên X là n×n và B = (X − A)·Aᵀ cũng **phải là n×n**. Nghiệm duy nhất khi A khả nghịch.
  A suy biến thì phương trình vô nghiệm hoặc vô số nghiệm; bài này chỉ xét trường hợp khả nghịch và báo lỗi nếu không.
- **Lũy thừa ma trận chéo:** D = diag(d₁, …, dₙ) thì Dᵏ = diag(d₁ᵏ, …, dₙᵏ) (chứng minh quy nạp: tích hai ma trận chéo
  là ma trận chéo của tích từng phần tử).

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| X = A + B·(Aᵀ)⁻¹ | Có | Thế lại vào phương trình (bảng đáp án) | ⏳ |
| (Aᵀ)⁻¹ = (A⁻¹)ᵀ | Có | (A⁻¹)ᵀ·Aᵀ = (A·A⁻¹)ᵀ = I | ⏳ |
| Dᵏ = diag(dᵢᵏ) | Có | Tính tay | ⏳ |

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Kiểm tra shape: A vuông n×n, B **cùng shape (n, n)** (sửa ở bước 4, ban đầu ghi “số cột của B bằng n”).
2. At = transpose(A); At_inv = inverse_gj(At) (A suy biến thì `inverse_gj` báo `ValueError`).
3. X = add(A, matmul(B, At_inv)).
4. Kiểm tra: R = matmul(add(X, −A), At) phải bằng B.
5. Dᵏ: `matrix_power(D, k)`, so với diag(dᵢᵏ) tính tay.

**Không cần hàm mới** trong `mlmath`; script [phuong_trinh_ma_tran.py](phuong_trinh_ma_tran.py) có hàm `solve_X(A, B)`.

**Tính tay (a):** Aᵀ = [[1, 3], [2, 5]], det Aᵀ = −1, (Aᵀ)⁻¹ = [[−5, 3], [2, −1]].
B·(Aᵀ)⁻¹ = [[−5, 3], [−8, 5]] ⇒ X = [[−4, 5], [−5, 10]].
Thế lại: X − A = [[−5, 3], [−8, 5]]; (X − A)·Aᵀ = [[−5 + 6, −15 + 15], [−8 + 10, −24 + 25]] = [[1, 0], [2, 1]] = B. ✓

**Tính tay (b):** B = I nên X = A + (A⁻¹)ᵀ. Từ bài nghịch đảo, A⁻¹ = ½·[[−3, −3, 4], [2, 2, −2], [−1, 1, 0]], nên
X = [[−0,5, 3, −1,5], [−0,5, 3, 1,5], [4, 2, 0]].

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**

| # | Nguồn | Input | Kết quả kỳ vọng |
|---|---|---|---|
| 1 | Tính tay | (a) | X = [[−4, 5], [−5, 10]] |
| 2 | Tính tay | (b) | X = [[−0,5, 3, −1,5], [−0,5, 3, 1,5], [4, 2, 0]] |
| 3 | Thư viện oracle | A 4×4 ngẫu nhiên, B 4×4 ngẫu nhiên *(ban đầu ghi B 3×4, sửa ở bước 4)* | X bằng A + B·`np.linalg.inv`(Aᵀ), sai số 1e-8 |
| 4 | Tính chất | mọi trường hợp | (X − A)·Aᵀ = B |
| 5 | Tính tay | D⁵ với D = diag(2, −1, 3) | diag(32, −1, 243) |
| 6 | Biên | D⁰; diag có phần tử 0 | I; phần tử 0 giữ 0 |
| 7 | Lỗi | A = [[1, 2], [2, 4]] (suy biến) | `ValueError` |
| 8 | Lỗi | B khác shape (n, n), ví dụ B 3×2 với A 2×2 *(sửa ở bước 4)* | `ValueError` |

## 4. Code (template T1)
_(điền sau khi có code)_

## 5. Hiểu code · GATE 3
_(điền sau khi có code)_

## 6. Kết quả
_(điền sau khi chạy)_

## 7. Test kết quả · GATE 4
_(điền sau khi có test)_

## 8. Gỡ lỗi
_(điền nếu có)_

## 9. Phản tư · GATE 5
_(điền cuối cùng)_
