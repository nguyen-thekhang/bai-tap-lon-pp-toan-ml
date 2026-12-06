# Bài: Nhận dạng các dạng ma trận đặc biệt

**Chương:** 1 · **Loại:** cài đặt bắt buộc
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07]

## 1. Đề bài

> Hàm nhận dạng dạng ma trận: bậc thang, tam giác trên/dưới, chéo, đối xứng, Hermitian.

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** kiểm tra định nghĩa các dạng ma trận đặc biệt, Chương 1. Mỗi hàm trả về đúng/sai.
- **Định nghĩa:**
  - **Bậc thang** (cho ma trận m×n bất kỳ): (i) các hàng 0 nằm dưới cùng; (ii) phần tử khác 0 đầu tiên của mỗi hàng
    (pivot) nằm ở cột lệch phải so với pivot của hàng trên. Không yêu cầu pivot bằng 1.
  - **Tam giác trên:** ma trận vuông, mọi phần tử dưới đường chéo bằng 0 (aᵢⱼ = 0 khi i > j). **Tam giác dưới:**
    aᵢⱼ = 0 khi i < j.
  - **Chéo:** ma trận vuông, mọi phần tử ngoài đường chéo bằng 0. Ma trận chéo vừa là tam giác trên vừa là tam giác dưới.
  - **Đối xứng:** A = Aᵀ. **Hermitian:** A = Aᴴ, kéo theo đường chéo phải là số thực. Ma trận thực đối xứng là Hermitian.
- **Hai điểm phải chốt:**
  1. **Ma trận không vuông** có là “tam giác”, “đối xứng” không? Theo bài giảng các dạng này thuộc nhóm ma trận vuông.
     Đây là câu hỏi đúng/sai nên trả `False`, không báo lỗi.
  2. **Số thực:** 1e-15 có được coi là 0 không? Dùng ngưỡng tương đối tol·max|aᵢⱼ| như các hàm khử Gauss, để kết quả
     không phụ thuộc đơn vị.
- **Hay nhầm:** ma trận phức đối xứng (A = Aᵀ) **không** nhất thiết Hermitian, và ngược lại.
  Ví dụ [[1, 2j], [2j, 1]] đối xứng nhưng không Hermitian.

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| Định nghĩa bậc thang không cần pivot = 1 | Có | Phân biệt bậc thang / bậc thang rút gọn | ⏳ |
| Tam giác, chéo, đối xứng chỉ cho ma trận vuông | Có | — | ⏳ |
| Hermitian: đường chéo thực | Có | aᵢᵢ = conj(aᵢᵢ) ⇔ aᵢᵢ thực | ⏳ |

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Mọi hàm: `A = _as_matrix(A)`; thr = tol·max|aᵢⱼ| (ma trận 0 thì thr = 0 và |0| ≤ 0 vẫn đúng).
2. Tam giác trên: A vuông; duyệt mọi (i, j) với i > j, có |aᵢⱼ| > thr thì `False`. Tam giác dưới: tương tự với i < j.
3. Chéo: là tam giác trên **và** tam giác dưới (dùng lại 2 hàm trên).
4. Đối xứng: A vuông; mọi i < j có |aᵢⱼ − aⱼᵢ| ≤ thr. Hermitian: A vuông; mọi i ≤ j có |aᵢⱼ − conj(aⱼᵢ)| ≤ thr
   (i = j kiểm tra phần ảo của đường chéo).
5. Bậc thang: với mỗi hàng tìm chỉ số pivot (cột đầu tiên |aᵢⱼ| > thr, hàng 0 thì không có). Duyệt từ trên xuống:
   đã gặp hàng 0 mà sau đó còn hàng khác 0 thì `False`; pivot hàng sau phải lớn hơn ngặt pivot hàng trước.

**Hàm:** `is_row_echelon`, `is_upper_triangular`, `is_lower_triangular`, `is_diagonal`, `is_symmetric`, `is_hermitian`,
tham số `tol=1e-12`. Spec: [spec.md](../spec.md). **Độ phức tạp:** O(m·n).

**Đáp án đối chiếu (chốt TRƯỚC khi có code)** — ký hiệu Đ = đúng, S = sai; cột theo thứ tự
bậc thang / tam giác trên / tam giác dưới / chéo / đối xứng / Hermitian:

| # | Ma trận | BT | TGT | TGD | Chéo | ĐX | Herm |
|---|---|---|---|---|---|---|---|
| 1 | I₃ | Đ | Đ | Đ | Đ | Đ | Đ |
| 2 | [[1, 2, 3], [0, 4, 5], [0, 0, 6]] | Đ | Đ | S | S | S | S |
| 3 | [[1, 0, 0], [2, 3, 0], [4, 5, 6]] | S | S | Đ | S | S | S |
| 4 | [[1, 2, 0, 1, 3], [0, 0, 1, 1, 1], [0, 0, 0, 0, 0]] (3×5) | Đ | S | S | S | S | S |
| 5 | [[0, 1], [1, 0]] | S | S | S | S | Đ | Đ |
| 6 | [[2, 1−1j], [1+1j, 3]] | S | S | S | S | S | Đ |
| 7 | [[1, 2j], [2j, 1]] | S | S | S | S | Đ | S |
| 8 | [[1j, 0], [0, 2]] | Đ | Đ | Đ | Đ | Đ | S |
| 9 | ma trận 0 shape (3, 3) | Đ | Đ | Đ | Đ | Đ | Đ |
| 10 | [[1, 2], [0, 0], [0, 3]] (hàng 0 nằm giữa) | S | — | — | — | — | — |
| 11 | [[1, 1e-15], [0, 1]] với `tol` mặc định / với `tol=0` | — | — | Đ / S | — | — | — |
| 12 | ma trận 0 shape (2, 3) | Đ | S | S | S | S | S |

Thêm: (13) oracle `np.allclose` với `np.triu`, `np.tril`, `np.diag`, `.T`, `.conj().T` trên ma trận ngẫu nhiên
có/không có cấu trúc; (14) vector 1 chiều → `ValueError`; (15) không sửa input.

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
