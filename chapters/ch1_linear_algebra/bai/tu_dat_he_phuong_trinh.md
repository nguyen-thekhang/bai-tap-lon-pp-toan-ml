# Bài tự đặt (cơ bản): Hệ phương trình có tham số – nghiệm duy nhất, vô nghiệm, vô số nghiệm

**Chương:** 1 · **Loại:** tự đặt đề, cơ bản
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07]

## 1. Đề bài (nhóm tự đặt)

> Biện luận theo m số nghiệm của hệ
>
>     m·x + y + z = 1
>     x + m·y + z = 1
>     x + y + m·z = 1
>
> và giải khi hệ có nghiệm duy nhất. Kiểm tra thêm trên hai hệ không vuông: 4 phương trình 3 ẩn và 2 phương trình 3 ẩn.

Đề nối tiếp bài [tim_m_kha_nghich.md](tim_m_kha_nghich.md): ma trận hệ số chính là A(m) của bài đó.

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** biện luận hệ phương trình tuyến tính, Chương 1 (hạng ma trận, định lý Kronecker–Capelli).
- **Định lý:** với r = rank A, r̄ = rank (A | b), n là số ẩn: r < r̄ thì vô nghiệm; r = r̄ = n thì nghiệm duy nhất;
  r = r̄ < n thì vô số nghiệm (n − r ẩn tự do).
- **Lời giải tay:** det A(m) = (m − 1)²(m + 2).
  - m ∉ {1, −2}: det ≠ 0, r = r̄ = 3, nghiệm duy nhất. Do tính đối xứng x = y = z, thay vào: (m + 2)x = 1 nên
    x = y = z = 1/(m + 2).
  - m = 1: ba phương trình đều là x + y + z = 1; r = r̄ = 1 < 3, **vô số nghiệm** (2 ẩn tự do).
  - m = −2: cộng ba phương trình được 0 = 3; r = 2, r̄ = 3, **vô nghiệm**.
- **Điểm phải chốt:** hàm phân loại chỉ phân loại (mỗi hàm một việc); việc giải nghiệm duy nhất làm bằng `inverse_gj`
  khi A vuông. `b` nhận cả shape (m,) và (m, 1).

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| Định lý Kronecker–Capelli | Có | — | ⏳ |
| m = −2 vô nghiệm | Có | Cộng ba phương trình: 0 = 3 | ⏳ |

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Hàm `classify_system(A, b, tol=1e-10)`: kiểm tra shape; ghép (A | b); r = rank(A, tol), r̄ = rank((A | b), tol);
   trả về `"vo_nghiem"`, `"duy_nhat"` hoặc `"vo_so_nghiem"` theo định lý.
2. Script: với m trong {−3, −2, 0, 1, 2, 5}: phân loại; nếu duy nhất thì x = inverse_gj(A)·b, so với 1/(m + 2).
3. Hai hệ không vuông (A 4×3 và 2×3) để kiểm tra hàm không giả định A vuông.

**Hàm mới:** `classify_system` trong `mlmath/ch1.py`. Spec: [spec.md – classify_system](../spec.md#spec-classify_system).

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**

| # | Nguồn | Input | Kết quả kỳ vọng |
|---|---|---|---|
| 1 | Tính tay | m = 0, 2, 5, −3 | duy nhất; x = y = z = 1/(m + 2) = 0,5; 0,25; 1/7; −1 |
| 2 | Tính tay | m = 1 | vô số nghiệm |
| 3 | Tính tay | m = −2 | vô nghiệm |
| 4 | Tính tay | A = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], b = (1, 2, 3, 6) | duy nhất (hệ thừa phương trình nhưng tương thích) |
| 5 | Tính tay | cùng A, b = (1, 2, 3, 7) | vô nghiệm |
| 6 | Tính tay | A = [[1, 1, 1], [0, 1, 2]], b = (3, 3) | vô số nghiệm |
| 7 | Thư viện oracle | hệ ngẫu nhiên (seed cố định) đủ ba loại | khớp phân loại theo `np.linalg.matrix_rank` của A và (A | b) |
| 8 | Biên | b shape (m, 1) | kết quả như b shape (m,) |
| 9 | Biên | A = 0 shape (2, 2), b = 0 | vô số nghiệm; b ≠ 0 thì vô nghiệm |
| 10 | Lỗi | b có số phần tử khác số hàng của A; A 1 chiều | `ValueError` |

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
