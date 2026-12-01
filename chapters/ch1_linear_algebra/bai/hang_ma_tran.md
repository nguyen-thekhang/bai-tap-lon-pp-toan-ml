# Bài: Hạng của ma trận bằng biến đổi về dạng bậc thang

**Chương:** 1 · **Loại:** cài đặt bắt buộc + đề mẫu bài giảng
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-01], [Ch1-02], [Ch1-03]

## 1. Đề bài

> Cài đặt hàm tìm hạng của ma trận bất kỳ (m × n) bằng biến đổi sơ cấp hàng đưa về dạng bậc thang, không dùng
> `np.linalg.matrix_rank`.
>
> Đề mẫu bài giảng: “hạng của một ma trận 3×5 bằng biến đổi sơ cấp”. File phân công không ghi số liệu cụ thể, nên tạm
> dùng ma trận dưới đây. **Thay bằng ma trận trong slide nếu có.**
>
> A = [[1, 2, 0, 1, 3], [2, 4, 1, 3, 7], [3, 6, 1, 4, 10]]

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** tìm hạng ma trận, Chương 1.
- **Định nghĩa:** rank A = số hàng khác 0 trong dạng bậc thang của A = số pivot = số hàng (cột) độc lập tuyến tính
  tối đa. Biến đổi sơ cấp hàng **không làm đổi hạng**.
- **Dạng bậc thang:** hàng 0 (nếu có) nằm dưới cùng; phần tử khác 0 đầu tiên (pivot) của mỗi hàng nằm bên phải
  pivot của hàng trên.
- **Đại lượng:** A shape (m, n), **không cần vuông**; kết quả là số nguyên 0 ≤ r ≤ min(m, n).
- **Điểm đặc biệt:** khi một cột không có pivot thì **bỏ qua cột đó, sang cột kế, nhưng giữ nguyên hàng**. Đây là chỗ
  khác bài định thức. Với đề mẫu, cột 1 = 2 × cột 0 nên cột 1 không có pivot.
- **Suy đoán:** ngưỡng “bằng 0”. Với hạng, ngưỡng **quan trọng hơn** hai bài kia: ma trận gần suy biến có thể ra hạng
  khác nhau tùy ngưỡng. Chốt ở bước 3 và cho người dùng truyền `tol`.

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| Định nghĩa hạng qua dạng bậc thang | Có | — | ⏳ |
| Biến đổi sơ cấp không đổi hạng | Có | — | ⏳ |
| Hạng của ma trận ví dụ | (AI không tính ở bước này) | R1 − 2R0 = (0, 0, 1, 1, 1); R2 − 3R0 = (0, 0, 1, 1, 1); R2 − R1 = 0 ⇒ **rank = 2** | ⏳ (và thay đề nếu slide có số liệu) |

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Kiểm tra A là ma trận 2 chiều (m, n bất kỳ; m = 0 hoặc n = 0 thì hạng 0).
2. thr = tol · max|aᵢⱼ|; R = bản sao kiểu số thực/phức; r = 0 (số pivot đã tìm, cũng là hàng đang xét).
3. Với mỗi cột c = 0 … n − 1 (dừng sớm nếu r = m):
   - p = argmax_{i ≥ r} |R[i, c]|; nếu |R[p, c]| ≤ thr thì **bỏ qua cột c** (không tăng r);
   - đổi hàng r ↔ p; với mọi hàng i > r: Rᵢ ← Rᵢ − (R[i, c] / R[r, c])·R_r; r ← r + 1.
4. Trả về r.

**Hàm:** `mlmath.ch1.rank(A, tol=1e-10) -> int`. Mặc định `tol` lớn hơn hai bài kia (1e-10 so với 1e-12) vì sai số
làm tròn tích lũy qua các bước khử dễ làm một hàng “đáng lẽ bằng 0” còn sót lại cỡ 1e-15·max|A|.
**Spec:** [spec.md – Spec: rank](../spec.md#spec-rank). **Độ phức tạp:** O(m·n·min(m, n)).

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**

| # | Nguồn | Input | Kết quả kỳ vọng |
|---|---|---|---|
| 1 | Tính tay | ma trận ví dụ 3×5 ở trên | 2 |
| 2 | Tính tay | I₄; ma trận 0 shape (3, 4) | 4; 0 |
| 3 | Thư viện oracle | tích X·Y với X (m×k), Y (k×n) ngẫu nhiên, seed cố định (hạng = k) | bằng `np.linalg.matrix_rank` và bằng k |
| 4 | Tính chất | ma trận ngẫu nhiên không vuông | rank A = rank Aᵀ; rank A ≤ min(m, n) |
| 5 | Biên: gần suy biến | [[1, 1], [1, 1 + 1e-14]] | 1 với `tol` mặc định; 2 với `tol=1e-16` |
| 6 | Biên: cột đầu toàn 0 | [[0, 1], [0, 2]] | 1 |
| 7 | Biên: rỗng | shape (0, 3) | 0 |
| 8 | Biên: sai shape | vector 1 chiều | `ValueError` |
| 9 | Không sửa input | ma trận ví dụ | A giữ nguyên |

## 4. Code (template T1)
- Prompt: [Ch1-03]. Hàm `mlmath/ch1.py::rank`, dùng chung hàm phụ với hai bài kia.
- Script giải bài: [hang_ma_tran.py](hang_ma_tran.py).
- So với hướng giải: đúng 4 bước; cột không có pivot thì `continue` (giữ hàng `r`), đúng điểm đặc biệt ở mục 2.

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. Ma trận 2 chiều, rỗng thì hạng 0 | `A = _as_matrix(A, "A")`; `if A.size == 0: return 0` |
| 2. Bản sao, ngưỡng, r = 0 | `R = _working_copy(A)`; `thr = _threshold(A, tol)`; `r = 0` |
| 3a. Hết hàng thì dừng | `if r == m: break` |
| 3b. Cột không có pivot | `p = _pivot_row(R, c, r)`; `if abs(R[p, c]) <= thr: continue` |
| 3c. Đổi hàng, khử, tăng r | `R[[r, p]] = R[[p, r]]`; `for i in range(r + 1, m): ...`; `r += 1` |
| 4. Kết quả | `return r` |

**Khang tự viết lại bằng lời của mình** (⏳), rồi giải thích cho Quốc Trí khi review PR. Câu tự kiểm tra:
- Với ma trận ví dụ, cột nào bị bỏ qua? Lúc đó `r` bằng mấy?
- Vì sao `_pivot_row(R, c, r)` tìm từ hàng `r` chứ không từ hàng `c`?
- Vì sao `tol` mặc định của `rank` lớn hơn của `inverse_gj`? Cho ví dụ kết quả đổi theo `tol`.
- Nếu bỏ `if r == m: break` thì chuyện gì xảy ra với ma trận “thấp và rộng” (m < n)?

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.hang_ma_tran
A (3x5) =
[[ 1  2  0  1  3]
 [ 2  4  1  3  7]
 [ 3  6  1  4 10]]
rank A = 2
rank A^T = 2 (phai bang rank A)
Gan suy bien [[1, 1], [1, 1 + 1e-14]]:
  tol mac dinh (1e-10) -> rank = 1
  tol = 1e-16          -> rank = 2
```
**Diễn giải:** hạng 2 khớp tính tay; hàng 3 = hàng 1 + hàng 2 nên chỉ có 2 hàng độc lập. Ví dụ gần suy biến cho thấy
hạng **phụ thuộc ngưỡng**: về mặt số học, hai hàng “gần như” trùng nhau, nên chọn `tol` là một quyết định có chủ đích.

## 7. Test kết quả · GATE 4
_(điền sau bước 7)_

## 8. Gỡ lỗi
_(điền nếu có)_

## 9. Phản tư · GATE 5
_(điền cuối)_
