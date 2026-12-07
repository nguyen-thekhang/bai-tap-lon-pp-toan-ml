# Bài tự đặt (cơ bản): Hệ phương trình có tham số – nghiệm duy nhất, vô nghiệm, vô số nghiệm

**Chương:** 1 · **Loại:** tự đặt đề, cơ bản
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07], [Ch1-09]

## 1. Đề bài (nhóm tự đặt)

> Biện luận theo m số nghiệm của hệ
>
>     m·x + y + z = 1
>     x + m·y + z = 1
>     x + y + m·z = 1
>
> và giải khi hệ có nghiệm duy nhất. Kiểm tra thêm trên hai hệ không vuông: 4 phương trình 3 ẩn và 2 phương trình 3 ẩn.

Ma trận hệ số là A(m) = [[m, 1, 1], [1, m, 1], [1, 1, m]], ma trận nhóm dùng cho bài [tim_m_kha_nghich.md](tim_m_kha_nghich.md) trước khi GATE 1 thay bằng ma trận của slide.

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

| Ý | AI nói | Kiểm tra độc lập | Đối chiếu slide |
|---|---|---|---|
| Định lý Kronecker–Capelli | Có | — | Slide không có định lý này (đã tìm trong cả 3 file slide). Nguồn: giáo trình Đại số tuyến tính, cần ghi ở Tài liệu tham khảo. Các ý dùng kèm có trong slide: hạng (tr. 10–11), khả nghịch ⇔ rank = n (tr. 11) |
| m = −2 vô nghiệm | Có | Cộng ba phương trình: 0 = 3 | Bài tự đặt, slide không có; kiểm tra bằng tính tay ở cột bên |

*Cột “Đối chiếu slide” do Claude Code soát theo yêu cầu của Khang ngày 06/12/2026 ([Ch1-09]), nguồn
`Math_for_ML_chapter1,2.pdf`; Khang mở đúng trang ghi trong cột để xác nhận.*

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
- Prompt: [Ch1-07]. Hàm `mlmath/ch1.py::classify_system` (dùng `rank`). Script
  [tu_dat_he_phuong_trinh.py](tu_dat_he_phuong_trinh.py) dùng lại `A_of` của bài tìm m và giải nghiệm duy nhất bằng
  `inverse_gj`.
- So với hướng giải: đúng 3 bước.

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. Chuẩn hóa b | `if b.ndim == 2 and b.shape[1] == 1: b = b[:, 0]`; kiểm tra `b.shape[0] == m` |
| 1. Ma trận mở rộng | `Ab = np.hstack([A, b.reshape(m, 1)])` |
| 1. Định lý | `if r < r_ab: return "vo_nghiem"`; `return "duy_nhat" if r == n else "vo_so_nghiem"` |
| 2. Giải khi duy nhất | `x = matmul(inverse_gj(A), b.reshape(3, 1))` (trong script) |

Giải thích bằng lời:

Bài dùng định lý Kronecker–Capelli: hệ Ax = b có nghiệm khi và chỉ khi rank A = rank (A | b); có nghiệm duy nhất khi hai hạng này cùng bằng số ẩn n, vô số nghiệm khi cùng nhỏ hơn n. Hàm classify_system tính hai hạng bằng rank rồi so sánh, chỉ phân loại chứ không giải. Với A(m) = [[m, 1, 1], [1, m, 1], [1, 1, m]] và b = (1, 1, 1): m = −2 vô nghiệm (cộng ba phương trình được 0 = 3), m = 1 vô số nghiệm (ba phương trình trùng nhau), các giá trị khác có nghiệm duy nhất x = y = z = 1/(m + 2). Định lý này không có trong slide; các khái niệm hạng và khả nghịch dùng kèm thì có ở slide tr. 10–11.

Câu tự kiểm tra và trả lời:
- Vì sao phải xét `r < r_ab` **trước** `r == n`? Cho ví dụ hệ mà đổi thứ tự sẽ cho kết quả sai.
  Trả lời: Hệ nhiều phương trình hơn số ẩn có thể có rank A = n nhưng rank (A | b) = n + 1, ví dụ x = 1, y = 2, z = 3, x + y + z = 7. Nếu xét r == n trước thì sẽ kết luận sai là có nghiệm duy nhất. Lỗi giả đổi thứ tự này (M23) bị 4 test bắt.
- Hệ 4 phương trình 3 ẩn có thể có nghiệm duy nhất không? Điều kiện là gì?
  Trả lời: Có, khi rank A = rank (A | b) = 3. Ví dụ cùng ma trận đó với vế phải (1, 2, 3, 6) thì hệ có nghiệm duy nhất.
- Với m = 1, hệ có bao nhiêu ẩn tự do?
  Trả lời: Ba phương trình trùng nhau nên rank A = rank (A | b) = 1, số ẩn tự do là 3 − 1 = 2.

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.tu_dat_he_phuong_trinh
   m  loai           nghiem / doi chieu 1/(m+2)
  -3  duy_nhat       x = [-1.0, -1.0, -1.0]  | 1/(m+2) = -1.000000
  -2  vo_nghiem
   0  duy_nhat       x = [0.5, 0.5, 0.5]  | 1/(m+2) = 0.500000
   1  vo_so_nghiem
   2  duy_nhat       x = [0.25, 0.25, 0.25]  | 1/(m+2) = 0.250000
   5  duy_nhat       x = [0.142857, 0.142857, 0.142857]  | 1/(m+2) = 0.142857
4 PT 3 an, b = (1,2,3,6): duy_nhat
4 PT 3 an, b = (1,2,3,7): vo_nghiem
2 PT 3 an, b = (3,3)    : vo_so_nghiem
```
**Diễn giải:** đủ ba trường hợp đúng như biện luận tay: m = −2 vô nghiệm, m = 1 vô số nghiệm, còn lại nghiệm duy nhất
x = y = z = 1/(m + 2). Hai hệ không vuông cho thấy hàm không giả định A vuông.

## 7. Test kết quả · GATE 4
- File: [../tests/test_classify_system.py](../tests/test_classify_system.py), 22 test: tính tay (hệ có tham số, hệ
  không vuông), 6 hệ ngẫu nhiên so với oracle `np.linalg.matrix_rank`, b dạng cột, ma trận 0, lỗi shape, test tĩnh.
- Thử phá code: M23 (xét duy nhất trước vô nghiệm) bị 4 test bắt; M24 (dùng rank A cho cả (A | b)) bị 10 test bắt.

## 8. Gỡ lỗi
Không có lỗi ở bước này.

## 9. Phản tư
- Nối đề tự đặt với đề mẫu “tìm m” làm hai bài kiểm tra chéo nhau: m làm A suy biến chính là m làm hệ không có nghiệm
  duy nhất.
- Thứ tự hai điều kiện trong định lý là chỗ dễ sai (M23); có test hệ thừa phương trình không tương thích để bắt lỗi đó.
- **Còn chờ người:** GATE 3 (Quốc Trí phản biện trong PR). T0, T0b, T1 do cùng một phiên AI làm liên tiếp nên cổng này phải làm kỹ. GATE 1 đã đối chiếu slide ([Ch1-09]).
