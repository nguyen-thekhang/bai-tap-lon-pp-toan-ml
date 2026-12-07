# Bài: Hạng của ma trận bằng biến đổi về dạng bậc thang

**Chương:** 1 · **Loại:** cài đặt bắt buộc + đề mẫu bài giảng
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-01], [Ch1-02], [Ch1-03], [Ch1-09]

## 1. Đề bài

> Cài đặt hàm tìm hạng của ma trận bất kỳ (m × n) bằng biến đổi sơ cấp hàng đưa về dạng bậc thang, không dùng
> `np.linalg.matrix_rank`.
>
> Đề mẫu bài giảng: “hạng của một ma trận 3×5 bằng biến đổi sơ cấp”. File phân công không ghi số liệu cụ thể, nên tạm
> dùng ma trận dưới đây:
>
> A = [[1, 2, 0, 1, 3], [2, 4, 1, 3, 7], [3, 6, 1, 4, 10]]
>
> Thêm sau GATE 1, hai ví dụ của slide Chương 1:
> - Vd 1 (tr. 10): A = [[1, 2, 3, 3], [5, 6, 7, 8], [4, 4, 4, 5]] (3×4).
> - Vd 2 (tr. 11): A = [[1, 2, 3, 1, 2], [2, 3, 1, 2, 3], [3, 1, 2, 3, 1], [3, 5, 4, 3, 5]] (4×5), slide giải ra hạng 3.
>
> Slide không có ma trận 3×5 nào; ma trận 3×5 ở trên giữ lại vì nó kiểm tra trường hợp cột bị bỏ qua.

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

| Ý | AI nói | Kiểm tra độc lập | Đối chiếu slide |
|---|---|---|---|
| Định nghĩa hạng qua dạng bậc thang | Có | — | ✘ **chưa chính xác.** Slide tr. 10, mục 1.3.1 *định nghĩa* hạng là cấp cao nhất của ma trận vuông con có định thức khác 0. “Hạng = số hàng khác 0 của dạng bậc thang” là *định lý* (tr. 10, Đ.lí (2)) và là *cách tìm* (tr. 11, mục b). Code làm theo cách tìm nên vẫn đúng; chỉ sửa cách gọi |
| Biến đổi sơ cấp không đổi hạng | Có | — | ✔ tr. 10, Đ.lí (1): đổi chỗ 2 hàng, nhân hàng với α ≠ 0, cộng bội hàng; cả phép chuyển vị |
| Dạng bậc thang | Hàng 0 ở dưới; pivot lệch phải | — | ✔ tr. 4, mục 1.1.2 a (2 điều kiện a, b) |
| rank ≤ min(m, n) | Có | — | ✔ tr. 10, mục 1.3.2 |
| Hạng của ma trận ví dụ | (AI không tính ở bước này) | R1 − 2R0 = (0, 0, 1, 1, 1); R2 − 3R0 = (0, 0, 1, 1, 1); R2 − R1 = 0 ⇒ **rank = 2** | Slide không có ma trận này; thêm Vd 1, Vd 2 của slide vào mục 1 |

*Cột “Đối chiếu slide” do Claude Code soát theo yêu cầu của Khang ngày 06/12/2026 ([Ch1-09]), nguồn
`Math_for_ML_chapter1,2.pdf`; Khang mở đúng trang ghi trong cột để xác nhận.*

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
| 10 | Biên: cột bị bỏ qua, pivot ở hàng giữa r và c *(bổ sung ở bước 8)* | [[1, 1, 0], [0, 0, 1], [0, 0, 0]] | 2 |
| 11 | Tính tay *(thêm sau GATE 1)* | slide Vd 1 (3×4) | R1 − 5R0 = (0, −4, −8, −7); R2 − 4R0 = (0, −4, −8, −7); R2 − R1 = 0 ⇒ **2** |
| 12 | Lời giải trong slide *(thêm sau GATE 1)* | slide Vd 2 (4×5) | R1 − 2R0, R2 − R0 − R1, R3 − R0 − R1 rồi R2 − 4R1 ⇒ bậc thang có 3 hàng khác 0 ⇒ **3** |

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

Giải thích bằng lời:

Hàm đưa ma trận về dạng bậc thang bằng biến đổi sơ cấp hàng rồi đếm số hàng khác 0, đúng cách tìm hạng ở slide tr. 11. Cần phân biệt: slide định nghĩa hạng là cấp cao nhất của các định thức con khác 0 (tr. 10), còn đếm hàng khác 0 của dạng bậc thang là định lý dùng để tính. Biến r vừa là số pivot đã tìm vừa là hàng đang xét. Với mỗi cột c, nếu từ hàng r trở xuống không còn số nào vượt ngưỡng thì bỏ qua cột đó nhưng giữ nguyên r; ngược lại thì đổi hàng, khử phía dưới và tăng r. Ma trận không cần vuông. Hai ví dụ của slide cho hạng 2 (Vd 1, 3×4) và 3 (Vd 2, 4×5).

Câu tự kiểm tra và trả lời:
- Với ma trận ví dụ, cột nào bị bỏ qua? Lúc đó `r` bằng mấy?
  Trả lời: Sau khi khử cột đầu (pivot là 3 ở hàng cuối), cột thứ hai toàn 0 từ hàng r = 1 trở xuống nên bị bỏ qua, lúc đó r = 1. Cột thứ ba có pivot 1/3 nên r tăng lên 2; cột thứ tư và thứ năm cũng bị bỏ qua. Kết quả hạng 2.
- Vì sao `_pivot_row(R, c, r)` tìm từ hàng `r` chứ không từ hàng `c`?
  Trả lời: Khi đã bỏ qua cột, r chạy chậm hơn c. Các hàng từ r đến c − 1 chưa có pivot nên vẫn có thể chứa pivot. Ví dụ [[1, 1, 0], [0, 0, 1], [0, 0, 0]]: ở cột thứ ba r = 1, nếu tìm từ hàng c = 2 thì bỏ sót số 1 ở hàng 1 và ra hạng 1. Lỗi giả M7 bị 2 test bắt, và chính lỗi này từng lọt qua bộ test đầu tiên ([Ch1-04]).
- Vì sao `tol` mặc định của `rank` lớn hơn của `inverse_gj`? Cho ví dụ kết quả đổi theo `tol`.
  Trả lời: Hạng là số nguyên nên chỉ cần một hàng đáng lẽ bằng 0 còn sót 10⁻¹⁵ do làm tròn là hạng tăng thêm 1, ngưỡng lớn hơn giúp tránh chuyện đó. Ví dụ [[1, 1], [1, 1 + 10⁻¹⁴]]: với tol mặc định hạng là 1, với tol = 10⁻¹⁶ hạng là 2.
- Nếu bỏ `if r == m: break` thì chuyện gì xảy ra với ma trận “thấp và rộng” (m < n)?
  Trả lời: Khi đã dùng hết hàng (r = m) mà vẫn còn cột, hàm tìm pivot phải chạy argmax trên một dãy rỗng và NumPy báo lỗi “attempt to get argmax of an empty sequence”, ví dụ với ma trận [[1, 2, 3]].

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.hang_ma_tran
A (3x5) =
[[ 1  2  0  1  3]
 [ 2  4  1  3  7]
 [ 3  6  1  4 10]]
rank A = 2
rank A^T = 2 (phai bang rank A)
Slide Vd 1 (3x4): rank = 2 (tinh tay: 2)
Slide Vd 2 (4x5): rank = 3 (slide: 3)
Gan suy bien [[1, 1], [1, 1 + 1e-14]]:
  tol mac dinh (1e-10) -> rank = 1
  tol = 1e-16          -> rank = 2
```
**Diễn giải:** hạng 2 khớp tính tay; hàng 3 = hàng 1 + hàng 2 nên chỉ có 2 hàng độc lập. Hai ví dụ của slide ra đúng
2 và 3 (Vd 2 khớp lời giải in trong slide). Ví dụ gần suy biến cho thấy hạng **phụ thuộc ngưỡng**: về mặt số học,
hai hàng “gần như” trùng nhau, nên chọn `tol` là một quyết định có chủ đích.

## 7. Test kết quả · GATE 4
- File: [../tests/test_rank.py](../tests/test_rank.py), 18 test, ứng với đáp án 1–12 ở mục 3 (đáp án 11–12 thêm sau
  GATE 1).
- `pytest` toàn repo: **74 passed**.
- Thử phá code ([../mutation_check.py](../mutation_check.py), 10 lỗi giả cho cả 3 hàm): **0/10 sống sót** sau khi
bổ sung 1 test ở bước 8 (lần chạy đầu: 1/10 sống sót, xem hồ sơ hạng ma trận).

## 8. Gỡ lỗi

| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| Lỗi giả M7 (tìm pivot từ hàng `c` thay vì hàng `r`) **không bị test nào bắt** | 7 (thử phá code) | Bảng đáp án ở bước 3 thiếu trường hợp: có cột bị bỏ qua (r < c) và pivot của cột sau nằm ở hàng giữa r và c | 3 (bổ sung đáp án) | Thêm đáp án 10 và `test_skipped_column_keeps_row`; chạy lại: 0/10 sống sót |

Đây là lỗi của **bộ test**, không phải của code: code `rank` vẫn đúng. Nhưng nếu sau này có ai sửa code thành
`_pivot_row(R, c, c)`, test cũ sẽ không báo gì. Ghi ở [Ch1-04].

## 9. Phản tư · GATE 5
- AI viết code đúng, nhưng **bảng đáp án ở bước hướng giải chưa đủ**: thiếu đúng trường hợp làm nên điểm khác biệt
  của thuật toán hạng (“bỏ cột, giữ hàng”). Dù bước phân tích đã nêu điểm này là điểm đặc biệt, bảng đáp án vẫn
  không có test nào nhắm vào nó.
- Bài học cho RULES: khi phân tích nêu một “điểm đặc biệt” thì bảng đáp án phải có ít nhất một dòng nhắm đúng vào nó.
- Thử phá code tìm ra lỗ hổng này. Test pass toàn bộ chưa đủ để kết luận bộ test mạnh.
- **Nếu bảo AI “viết hàm nghịch đảo” ngay từ đầu:** dễ ra code đúng trên ma trận ngẫu nhiên nhưng không ai để ý đề
  mẫu bắt buộc đổi hàng, và không có quyết định rõ về ngưỡng “bằng 0”. Bước T0 làm lộ cả hai điểm này.
- **Còn chờ người:** GATE 3 (Quốc Trí phản biện trong PR). GATE 1 đã đối chiếu slide ([Ch1-09]).
  Cả 3 bước T0, T0b, T1 do cùng một phiên AI làm liên tiếp, nên hai cổng này càng phải làm kỹ.
