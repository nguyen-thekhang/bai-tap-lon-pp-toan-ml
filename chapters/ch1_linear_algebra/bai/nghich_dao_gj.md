# Bài: Ma trận nghịch đảo bằng Gauss–Jordan

**Chương:** 1 · **Loại:** cài đặt bắt buộc + đề mẫu bài giảng
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-01], [Ch1-02], [Ch1-03], [Ch1-09]

## 1. Đề bài

> Cài đặt hàm tìm ma trận nghịch đảo bằng phương pháp Gauss–Jordan trên ma trận ghép (A | I), **có chọn pivot**,
> không dùng `np.linalg`. Báo “không khả nghịch” khi A suy biến.
>
> Đề mẫu bài giảng: A = [[1, 2, −1], [1, 2, 1], [2, 3, 0]]. Khảo sát tính khả nghịch và tìm A⁻¹.
> (slide Chương 1, tr. 9–10: ví dụ của T/c 11, giải bằng ma trận phụ hợp, det A = 2)
>
> Thêm sau GATE 1, Vd 1 mục 1.4 (slide tr. 12): khảo sát tính khả nghịch và tìm ma trận nghịch đảo (nếu có) của
> A₁ = [[−1, 0, 1, −1], [2, 1, −3, 4], [1, 2, −2, 8], [−2, 0, 2, 1]] và B₁ = [[1, 1, 1, 1], [2, 2, 3, 5], [3, 3, 4, 5], [1, 1, 1, 2]].

## 2. AI phân tích bài toán (template T0) · GATE 1

**Prompt:** [Ch1-01] trong `PROMPT_LOG.md`.

**AI trả lời (tóm tắt):**
- **Dạng toán:** tìm ma trận nghịch đảo của ma trận vuông, thuộc Chương 1 (ma trận – định thức), phần biến đổi sơ
  cấp hàng.
- **Định nghĩa:** A ∈ K^{n×n} khả nghịch nếu có X với A·X = X·A = I; khi đó X = A⁻¹ là duy nhất.
  A khả nghịch ⇔ det A ≠ 0 ⇔ rank A = n.
- **Công thức / phương pháp:** biến đổi sơ cấp hàng trên ma trận ghép M = (A | I), shape (n, 2n), tới khi nửa trái
  thành I; khi đó nửa phải là A⁻¹. Ba phép biến đổi sơ cấp: đổi hai hàng; nhân một hàng với số c ≠ 0; cộng vào một
  hàng bội của hàng khác. Mỗi phép tương đương nhân trái với một ma trận sơ cấp Eₖ, nên Eₘ…E₁·A = I ⇒ Eₘ…E₁ = A⁻¹.
- **Đại lượng:** A shape (n, n); I shape (n, n); M shape (n, 2n); kết quả shape (n, n).
- **Điểm đặc biệt của đề mẫu:** nếu khử **không chọn pivot** (luôn lấy phần tử trên đường chéo), sau khi khử cột 1
  hàng 2 thành (0, 0, 2): phần tử ở vị trí pivot cột 2 bằng 0, phép chia hỏng. Đây là lý do đề yêu cầu “có chọn
  pivot”. *(Ghi chú khi chạy tay ở bước 5: có chọn pivot từng phần thì thuật toán đổi R0 ↔ R2 ngay ở cột 0, vì
  |2| lớn nhất, và sang cột 2 pivot là ½ ≠ 0. Lỗi chia cho 0 không xảy ra, nhưng vẫn có đổi hàng.)*
- **Giả định:** A vuông, phần tử số thực (có thể phức). Đề không nói ngưỡng nào thì coi là “bằng 0”: đây là phần
  **suy đoán**, cần nhóm chốt (đề xuất: ngưỡng tương đối tol·max|aᵢⱼ|).

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Đối chiếu slide |
|---|---|---|---|
| Phương pháp | Gauss–Jordan trên (A \| I) | — | ✔ tr. 12, mục 1.4. Slide làm 2 pha: B1 đưa về (A* \| B*) với A* tam giác trên, B2 khử tiếp về (I \| B). Code làm 1 pha (tại mỗi cột khử cả trên lẫn dưới), cùng kết quả |
| Điều kiện khả nghịch | det A ≠ 0 ⇔ rank A = n | — | ✔ tr. 9, T/c 11; tr. 11, tính chất (4) |
| Báo không khả nghịch | Cột không còn pivot khác 0 | — | ✔ tr. 12, B1: A* có phần tử đường chéo bằng 0 thì A không khả nghịch. Code kiểm tra cùng điều đó ngay khi khử từng cột |
| Chọn pivot | Pivot từng phần (lớn nhất) | — | Slide không nói cách chọn pivot; yêu cầu “có chọn pivot” đến từ đề bài tập lớn |
| det của đề mẫu | (AI không tính ở bước này) | Khai triển theo hàng 1: 1·(0 − 3) − 2·(0 − 2) + (−1)·(3 − 4) = **2** ≠ 0 ⇒ khả nghịch | ✔ tr. 9: det A = 2; tr. 10: A⁻¹ = [[−3/2, −3/2, 2], [1, 1, −1], [−1/2, 1/2, 0]] |
| Pivot cột 2 của đề mẫu bằng 0 | Phải đổi hàng | Tính tay: R2 − R1 = (0, 0, 2) ✔ | Slide không nói (slide giải đề mẫu bằng phụ hợp) |
| Ngưỡng “bằng 0” | Đề không nói, là suy đoán | — | Slide không nói; nhóm chốt ngưỡng tương đối ở bước 3 |
| Ví dụ riêng của mục 1.4 | — | — | ✘ tr. 12, Vd 1 có A₁, B₁ 4×4 mà hồ sơ chưa dùng → thêm vào mục 1 và bảng đáp án |

*Cột “Đối chiếu slide” do Claude Code soát theo yêu cầu của Khang ngày 06/12/2026 ([Ch1-09]), nguồn
`Math_for_ML_chapter1,2.pdf`; Khang mở đúng trang ghi trong cột để xác nhận.*

**Phân tích đã chốt:** như trên. Ngưỡng chốt ở bước 3.

## 3. Hướng giải (template T0b) · GATE 2

**Prompt:** [Ch1-02].

**Các bước giải:**
1. Kiểm tra A là ma trận 2 chiều, vuông, n ≥ 1; nếu không thì `ValueError`.
2. Tính ngưỡng thr = tol · max|aᵢⱼ| (tương đối, để không phụ thuộc đơn vị đo của A).
3. Tạo M = (A | I) bằng **bản sao** kiểu số thực (hoặc phức), không sửa A.
4. Với mỗi cột k = 0 … n − 1:
   - chọn pivot từng phần: p = argmax_{i ≥ k} |M[i, k]|;
   - nếu |M[p, k]| ≤ thr thì A suy biến → `ValueError`;
   - đổi hàng k ↔ p (nếu p ≠ k);
   - chia hàng k cho M[k, k] (pivot thành 1);
   - với mọi hàng i ≠ k: Rᵢ ← Rᵢ − M[i, k]·Rₖ (khử cả phía trên lẫn phía dưới, đây là chỗ khác Gauss thường).
5. Trả về nửa phải M[:, n:].

**Hàm cần tự cài:** `mlmath.ch1.inverse_gj(A, tol=1e-12) -> np.ndarray` shape (n, n), cùng các hàm phụ dùng chung
cho cả 3 bài: `_as_square`, `_working_copy`, `_threshold`, `_pivot_row`.
**Thư viện:** chỉ tạo mảng, indexing, `np.argmax`, `np.abs`, `np.max`, `np.eye`, `np.hstack`, phép toán phần tử.
**Bị cấm:** `@`, `np.dot`, `np.matmul`, `np.einsum`, `np.linalg.*` ([flow/RULES.md](../../../flow/RULES.md) mục 4).
**Spec:** [spec.md – Spec: inverse_gj](../spec.md#spec-inverse_gj).

**Vì sao chọn pivot lớn nhất, không chỉ “khác 0”?** Chia cho số rất nhỏ làm sai số làm tròn bị khuếch đại. Chọn
|pivot| lớn nhất giữ các hệ số nhân |M[i, k]/M[k, k]| ≤ 1.

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**

| # | Nguồn | Input | Kết quả kỳ vọng | Sai số |
|---|---|---|---|---|
| 1 | Tính tay (công thức 2×2) | [[4, 7], [2, 6]] | det = 10, A⁻¹ = (1/10)·[[6, −7], [−2, 4]] | 1e-10 |
| 2 | Tính tay (adj/det) | đề mẫu [[1, 2, −1], [1, 2, 1], [2, 3, 0]] | A⁻¹ = ½·[[−3, −3, 4], [2, 2, −2], [−1, 1, 0]] | 1e-10 |
| 3 | Thư viện oracle | ngẫu nhiên n = 3, 5, 8, seed cố định, cộng n·I | bằng `np.linalg.inv` | 1e-8 |
| 4 | Thư viện oracle | ma trận phức 4×4 | bằng `np.linalg.inv` | 1e-8 |
| 5 | Tính chất | A ngẫu nhiên 4×4 | A·A⁻¹ = I và A⁻¹·A = I (dùng `matmul` tự cài) | 1e-8 |
| 6 | Biên: đổi hàng | [[0, 1], [1, 0]] | chính nó | 1e-10 |
| 7 | Biên: n = 1 | [[5]] | [[0.2]] | 1e-10 |
| 8 | Biên: thang đo rất nhỏ | 1e-14·I₃ | 1e14·I₃ (ngưỡng tương đối nên vẫn khả nghịch) | rtol 1e-12 |
| 9 | Biên: suy biến | [[1, 2], [2, 4]]; ma trận 0 | `ValueError` | |
| 10 | Biên: sai shape | 2×3; vector 1 chiều; 0×0 | `ValueError` | |
| 11 | Không sửa input | đề mẫu | A giữ nguyên | |

Cách tính tay đáp án 2: các phần bù đại số C₁₁ = −3, C₁₂ = 2, C₁₃ = −1, C₂₁ = −3, C₂₂ = 2, C₂₃ = 1, C₃₁ = 4,
C₃₂ = −2, C₃₃ = 0; adj A = Cᵀ = [[−3, −3, 4], [2, 2, −2], [−1, 1, 0]]; A⁻¹ = adj A / det A.
Slide tr. 10 cho đúng các phần bù này và cùng kết quả.

**Đáp án thêm sau GATE 1 (Vd 1, slide tr. 12), chốt trước khi chạy:**

| # | Nguồn | Input | Kết quả kỳ vọng | Sai số |
|---|---|---|---|---|
| 12 | Tính tay | A₁ | hàng 4 − 2·hàng 1 = (0, 0, 0, 3); khai triển theo hàng 4: det A₁ = 3·(−1) = −3 ≠ 0 ⇒ khả nghịch | |
| 13 | Thư viện oracle (SymPy, số hữu tỉ) | A₁ | A₁⁻¹ = [[−4/3, −2, 1, −4/3], [7/3, −1, 1, −5/3], [−1, −2, 1, −1], [−2/3, 0, 0, 1/3]] | 1e-12 |
| 14 | Tính chất | B₁ | cột 1 = cột 2 nên det B₁ = 0 (T/c 4) ⇒ `ValueError` | |

## 4. Code (template T1)
- Prompt: [Ch1-03]. Hàm `mlmath/ch1.py::inverse_gj` + 4 hàm phụ dùng chung `_as_square`, `_working_copy`,
  `_threshold`, `_pivot_row`.
- Script giải bài: [nghich_dao_gj.py](nghich_dao_gj.py).
- So với hướng giải: code làm đúng 5 bước, không thêm bước lạ, không gọi hàm bị cấm (test `ast` ở bước 7).

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. Kiểm tra vuông, n ≥ 1 | `A = _as_square(A, "A")` |
| 2. Ngưỡng tương đối | `thr = _threshold(A, tol)`, tức tol · max\|aᵢⱼ\| |
| 3. M = (A \| I), bản sao | `W = _working_copy(A)`; `M = np.hstack([W, np.eye(n, dtype=W.dtype)])` |
| 4a. Chọn pivot | `p = _pivot_row(M, k, k)`, tức k + argmax\|M[k:, k]\| |
| 4b. Suy biến | `if abs(M[p, k]) <= thr: raise ValueError(...)` |
| 4c. Đổi hàng | `M[[k, p]] = M[[p, k]]` (fancy indexing hoán đổi hai hàng) |
| 4d. Pivot thành 1 | `M[k] = M[k] / M[k, k]` |
| 4e. Khử trên và dưới | `for i in range(n): if i != k: M[i] = M[i] - M[i, k] * M[k]` |
| 5. Lấy nửa phải | `return M[:, n:]` |

Giải thích bằng lời:

Hàm tìm A⁻¹ bằng cách đặt A và I cạnh nhau thành (A | I) rồi dùng phép biến đổi sơ cấp hàng biến nửa trái thành I. Mỗi phép biến đổi hàng tương đương với nhân bên trái một ma trận sơ cấp, nên khi nửa trái thành I thì tích các ma trận đó chính là A⁻¹, và nửa phải (ban đầu là I) cũng biến thành A⁻¹. Ở mỗi cột k, code tìm hàng có phần tử lớn nhất về trị tuyệt đối từ hàng k trở xuống, đổi hàng đó lên, chia cho pivot để pivot bằng 1, rồi khử cột k ở tất cả các hàng còn lại. Nếu phần tử lớn nhất vẫn không vượt ngưỡng tol·max|aᵢⱼ| thì cột đó không còn pivot và hàm báo A suy biến. Slide (tr. 12) làm hai pha, đưa về tam giác trên rồi mới khử ngược lên; code gộp lại thành một pha nhưng kết quả như nhau. Với đề mẫu, ở cột đầu thuật toán đổi hàng 1 với hàng 3 vì 2 là số lớn nhất, và ra A⁻¹ = [[−3/2, −3/2, 2], [1, 1, −1], [−1/2, 1/2, 0]], trùng slide tr. 10.

Câu tự kiểm tra và trả lời:
- Bỏ dòng đổi hàng thì đề mẫu ra gì? (gợi ý: ở cột 2, M[1, 1] = 0 sau khi chia)
  Trả lời: Cột đầu vẫn chia cho M[0, 0] = 1 nên chưa sao. Sau khi khử, hàng 2 thành (0, 0, 2 | …), tức M[1, 1] = 0, và bước chia hàng 2 cho pivot là chia cho 0, kết quả toàn inf và nan. Khi thử phá code, lỗi giả này (M1) bị 4 test bắt.
- Vì sao `<= thr` mà không `== 0`? Vì sao ngưỡng nhân với max|a_ij|?
  Trả lời: Do làm tròn, một số đáng lẽ bằng 0 thường ra cỡ 10⁻¹⁶ chứ không đúng bằng 0, nên so == 0 gần như không bao giờ phát hiện được suy biến. Ngưỡng nhân với max|aᵢⱼ| để kết luận không phụ thuộc đơn vị: 10⁻¹⁴·I vẫn khả nghịch, và có test riêng cho trường hợp này.
- Vì sao `_working_copy` phải `copy=True` và đổi sang float?
  Trả lời: Quy tắc của nhóm là không sửa mảng đầu vào nên phải làm trên bản sao. Đổi sang số thực vì nếu giữ kiểu int thì kết quả phép chia gán ngược vào mảng sẽ bị cắt thành số nguyên.
- Vì sao bước 4e chạy cho mọi `i != k` chứ không chỉ `i > k`? Nếu chỉ `i > k` thì được ma trận gì?
  Trả lời: Khử cả phía trên lẫn phía dưới thì nửa trái thành I ngay khi hết vòng lặp. Nếu chỉ khử i > k thì mới được ma trận tam giác trên, tức mới xong pha B1 của slide, còn phải khử ngược lên. Lỗi giả chỉ khử phía dưới (M2) bị 23 test bắt.
- Độ phức tạp O(n³) đến từ ba vòng nào?
  Trả lời: Vòng k chạy n lần, trong đó vòng i chạy n lần, mỗi lần trừ một hàng dài 2n phần tử, tổng cộng khoảng 2n³ phép nhân.

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.nghich_dao_gj
det A = 2.0 (khac 0 nen A kha nghich)
A^-1 =
[[-1.5 -1.5  2. ]
 [ 1.   1.  -1. ]
 [-0.5  0.5 -0. ]]
2 * A^-1 (de so voi adj A) =
[[-3. -3.  4.]
 [ 2.  2. -2.]
 [-1.  1. -0.]]
Kiem tra A * A^-1 (lam tron 12 chu so):
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
Ma tran suy bien [[1, 2], [2, 4]] -> ValueError

Slide Vd 1: det A1 = -3.0
3 * A1^-1 (de so voi dap an huu ti) =
[[-4. -6.  3. -4.]
 [ 7. -3.  3. -5.]
 [-3. -6.  3. -3.]
 [-2. -0. -0.  1.]]
B1 (cot 1 = cot 2) -> ValueError : A suy biến (không khả nghịch): cột 1 không còn pivot khác 0
```
**Diễn giải:** det A = 2 ≠ 0 nên A khả nghịch. 2·A⁻¹ trùng adj A tính tay ở mục 3 (đáp án 2), và A·A⁻¹ = I. Ma trận
suy biến bị từ chối bằng `ValueError` như spec. (`-0.` là số 0 âm của dấu phẩy động, bằng 0.) Vd 1 của slide:
3·A₁⁻¹ ra đúng các số nguyên của đáp án SymPy (đáp án 13); B₁ có hai cột bằng nhau nên bị từ chối ngay ở cột thứ 2
(chỉ số 1), đúng với tiêu chí B1 của slide: A* có phần tử đường chéo bằng 0.

## 7. Test kết quả · GATE 4
- File: [../tests/test_inverse_gj.py](../tests/test_inverse_gj.py), 20 test (thêm 2 test Vd 1 của slide sau GATE 1).
  Mỗi test ghi rõ ứng với đáp án số mấy ở mục 3.
- Kiểm tra tĩnh dùng chung: [../tests/_static.py](../tests/_static.py) (cấm `@`, `np.linalg`, các hàm ở RULES mục 4),
  áp dụng cho cả `inverse_gj` và 4 hàm phụ.
- `pytest` toàn repo: **74 passed**.
- Thử phá code ([../mutation_check.py](../mutation_check.py), 10 lỗi giả cho cả 3 hàm): **0/10 sống sót** sau khi
bổ sung 1 test ở bước 8 (lần chạy đầu: 1/10 sống sót, xem hồ sơ hạng ma trận).
  - Bỏ dòng đổi hàng (M1) chỉ bị 2 test bắt: đổi hàng [[0, 1], [1, 0]] và đề mẫu. Ma trận ngẫu nhiên cộng n·I không
    bao giờ cần đổi hàng, nên test oracle không thấy lỗi này.
  - Lén gọi `np.linalg.inv` (M10) cho kết quả **đúng**; chỉ test tĩnh bắt được.

## 8. Gỡ lỗi
Không có lỗi ở code của bài này.

## 9. Phản tư · GATE 5
- AI đúng ở cả 3 bước (phân tích, hướng giải, code) với bài này.
- **Nếu bảo AI “viết hàm nghịch đảo” ngay từ đầu:** dễ ra code đúng trên ma trận ngẫu nhiên nhưng không ai để ý đề
  mẫu bắt buộc đổi hàng, và không có quyết định rõ về ngưỡng “bằng 0”. Bước T0 làm lộ cả hai điểm này.
- **Còn chờ người:** GATE 3 (Quốc Trí phản biện trong PR). GATE 1 đã đối chiếu slide ([Ch1-09]).
  Cả 3 bước T0, T0b, T1 do cùng một phiên AI làm liên tiếp, nên hai cổng này càng phải làm kỹ.
