# Bài: Định thức bằng biến đổi sơ cấp về dạng tam giác

**Chương:** 1 · **Loại:** cài đặt bắt buộc + đề mẫu bài giảng
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-01], [Ch1-02], [Ch1-03], [Ch1-09]

## 1. Đề bài

> Cài đặt hàm tính định thức bằng biến đổi sơ cấp đưa ma trận về dạng tam giác trên, **theo dõi dấu khi đổi hàng**,
> không dùng `np.linalg.det`.
>
> Áp dụng: tính det A với A = [[1, 2, −1], [1, 2, 1], [2, 3, 0]] (đề mẫu bài giảng, dùng chung với bài nghịch đảo).

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** tính định thức ma trận vuông, Chương 1.
- **Tính chất dùng đến** (tác động của biến đổi sơ cấp hàng lên định thức):
  1. Đổi chỗ hai hàng: det **đổi dấu**.
  2. Cộng vào một hàng bội của hàng khác: det **không đổi**.
  3. Nhân một hàng với c: det nhân c (thuật toán này không dùng phép này, nên không phải theo dõi).
  4. Ma trận tam giác: det = **tích các phần tử trên đường chéo**.
- **Công thức:** khử Gauss (chỉ dùng phép 1 và 2) đưa A về U tam giác trên; nếu đã đổi hàng s lần thì
  det A = (−1)ˢ · u₁₁ · u₂₂ ⋯ uₙₙ.
- **Đại lượng:** A shape (n, n); kết quả là một **số** (thực hoặc phức).
- **Điểm đặc biệt:** nếu một cột không còn pivot khác 0 thì A suy biến: det = 0. Đây **không phải lỗi**, nên trả về
  0 chứ không `raise`. Khác với bài nghịch đảo.
- **Suy đoán:** ngưỡng “bằng 0”, chốt ở bước 3 (dùng chung quy ước ngưỡng tương đối với bài nghịch đảo).

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Đối chiếu slide |
|---|---|---|---|
| Đổi hàng đổi dấu, cộng bội hàng giữ nguyên det | Có | det([[0, 1], [1, 0]]) = −1 = −det I ✔ | ✔ tr. 8, T/c 4 (đổi chỗ 2 hàng thì det đổi dấu) và T/c 8 (nhân 1 hàng với số rồi cộng vào hàng khác thì det không đổi) |
| det tam giác = tích đường chéo | Có | — | ✔ tr. 9, T/c 9. “Sơ đồ tính định thức” tr. 9, bước (3): biến đổi về ma trận tam giác rồi lấy tích đường chéo, đúng cách code làm |
| Suy biến thì trả 0, không báo lỗi | Có | det([[1, 2], [2, 4]]) = 4 − 4 = 0 ✔ | ✔ tr. 9, sơ đồ bước (2): có dấu hiệu của T/c 2, 6, 8 thì det A = 0, tức 0 là một đáp án hợp lệ |
| Không chia hàng cho pivot | — | — | ✔ tr. 8, T/c 5: nhân 1 hàng với r thì det nhân r, nên code chỉ dùng đổi hàng và cộng bội hàng |

*Cột “Đối chiếu slide” do Claude Code soát theo yêu cầu của Khang ngày 06/12/2026 ([Ch1-09]), nguồn
`Math_for_ML_chapter1,2.pdf`; Khang mở đúng trang ghi trong cột để xác nhận.*

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Kiểm tra A vuông, n ≥ 1; nếu không thì `ValueError`.
2. thr = tol · max|aᵢⱼ|; U = bản sao kiểu số thực/phức của A; sign = 1.
3. Với mỗi cột k = 0 … n − 1:
   - p = argmax_{i ≥ k} |U[i, k]|; nếu |U[p, k]| ≤ thr thì **trả về 0**;
   - nếu p ≠ k: đổi hàng k ↔ p và sign ← −sign;
   - với mọi hàng i > k: Rᵢ ← Rᵢ − (U[i, k] / U[k, k])·Rₖ.
4. Trả về sign · Π U[k, k].

**Hàm:** `mlmath.ch1.det_triangular(A, tol=1e-12) -> float | complex`, dùng chung hàm phụ với bài nghịch đảo.
**Spec:** [spec.md – Spec: det_triangular](../spec.md#spec-det_triangular). **Độ phức tạp:** O(n³) (≈ 2n³/3 phép nhân).

**Chạy tay đề mẫu theo đúng các bước trên** (để đối chiếu với code):

| Bước | Ma trận | sign |
|---|---|---|
| Ban đầu | [[1, 2, −1], [1, 2, 1], [2, 3, 0]] | +1 |
| Cột 0: pivot lớn nhất ở hàng 2 (giá trị 2), đổi R0 ↔ R2 | [[2, 3, 0], [1, 2, 1], [1, 2, −1]] | −1 |
| Khử: R1 − ½R0, R2 − ½R0 | [[2, 3, 0], [0, ½, 1], [0, ½, −1]] | −1 |
| Cột 1: hai ứng viên bằng nhau (½), giữ hàng 1; khử R2 − R1 | [[2, 3, 0], [0, ½, 1], [0, 0, −2]] | −1 |
| det = sign · 2 · ½ · (−2) | | **2** |

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**

| # | Nguồn | Input | Kết quả kỳ vọng | Sai số |
|---|---|---|---|---|
| 1 | Tính tay | [[4, 7], [2, 6]] | 10 | 1e-10 |
| 2 | Tính tay (khai triển + chạy tay ở trên) | đề mẫu | 2 | 1e-10 |
| 3 | Thư viện oracle | ngẫu nhiên thực n = 1 … 6, phức 4×4 | bằng `np.linalg.det` | rtol 1e-9 |
| 4 | Tính chất | A, B ngẫu nhiên 4×4 | det(AB) = det A · det B (dùng `matmul`); det Aᵀ = det A | rtol 1e-9 |
| 5 | Tính chất | ma trận tam giác trên | tích đường chéo | 1e-12 |
| 6 | Biên: đổi hàng | [[0, 1], [1, 0]] | −1 | 1e-12 |
| 7 | Biên: suy biến | [[1, 2], [2, 4]]; hàng 0; ma trận 0 | 0.0 (không báo lỗi) | |
| 8 | Biên: n = 1 | [[−3]] | −3 | 1e-12 |
| 9 | Biên: sai shape | 2×3; vector 1 chiều; 0×0 | `ValueError` | |
| 10 | Không sửa input | đề mẫu | A giữ nguyên | |

## 4. Code (template T1)
- Prompt: [Ch1-03]. Hàm `mlmath/ch1.py::det_triangular`, dùng chung hàm phụ với bài nghịch đảo.
- Script giải bài: [dinh_thuc_tam_giac.py](dinh_thuc_tam_giac.py).
- So với hướng giải: đúng 4 bước; suy biến trả `0` (không `raise`) đúng như phân tích.

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. Kiểm tra vuông | `A = _as_square(A, "A")` |
| 2. Bản sao, ngưỡng, dấu | `U = _working_copy(A)`; `thr = _threshold(A, tol)`; `sign = 1.0` |
| 3a. Chọn pivot / suy biến | `p = _pivot_row(U, k, k)`; `if abs(U[p, k]) <= thr: return U.dtype.type(0)` |
| 3b. Đổi hàng, đổi dấu | `U[[k, p]] = U[[p, k]]`; `sign = -sign` |
| 3c. Khử phía dưới | `for i in range(k + 1, n): U[i] = U[i] - (U[i, k] / U[k, k]) * U[k]` |
| 4. Tích đường chéo | `det = U.dtype.type(sign)`; `for k: det = det * U[k, k]` |

Giải thích bằng lời:

Hàm đưa A về ma trận tam giác trên bằng hai loại biến đổi: đổi chỗ hai hàng, làm định thức đổi dấu (T/c 4, slide tr. 8), và cộng vào một hàng bội của hàng khác, không làm đổi định thức (T/c 8). Khi đã là tam giác trên thì định thức bằng tích các phần tử đường chéo (T/c 9), nhân với dấu sign đã theo dõi. Pivot vẫn chọn phần tử lớn nhất trong cột để hạn chế sai số. Nếu một cột không còn pivot khác 0 thì ma trận suy biến và hàm trả về 0. Đề mẫu chỉ đổi hàng một lần ở cột đầu và cho det = (−1)·2·½·(−2) = 2.

Câu tự kiểm tra và trả lời:
- Vì sao bài này **không** chia hàng k cho pivot như Gauss–Jordan? (gợi ý: phép nhân hàng với c làm det nhân c)
  Trả lời: Nhân một hàng với số r thì định thức cũng bị nhân r (T/c 5), nên nếu chia hàng cho pivot thì phải nhớ nhân bù lại. Không chia thì chỉ cần theo dõi dấu của các lần đổi hàng.
- Bỏ dòng `sign = -sign` thì đề mẫu ra bao nhiêu? (xem bảng chạy tay ở mục 3)
  Trả lời: Đề mẫu đổi hàng đúng một lần nên bỏ dòng đó thì ra −2 thay vì 2. Lỗi giả này (M4) bị 17 test bắt.
- Vì sao suy biến thì `return 0` mà bài nghịch đảo lại `raise`?
  Trả lời: det A = 0 là một câu trả lời đúng cho ma trận suy biến. Còn A⁻¹ của ma trận suy biến không tồn tại, nên hàm nghịch đảo phải báo lỗi chứ không thể trả về ma trận nào.
- So với khai triển Laplace O(n!), cách này O(n³). Với n = 10, chênh nhau cỡ bao nhiêu phép tính?
  Trả lời: 10! = 3 628 800, trong khi khử Gauss chỉ cần khoảng 2n³/3 ≈ 670 phép nhân. Laplace tốn cỡ vài triệu phép nhân, chênh hàng nghìn lần.

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.dinh_thuc_tam_giac
det de mau [[1, 2, -1], [1, 2, 1], [2, 3, 0]] = 2.0
det 2x2 [[4, 7], [2, 6]] = 10.0
det doi hang [[0, 1], [1, 0]] = -1.0
det suy bien [[1, 2], [2, 4]] = 0.0
```
**Diễn giải:** khớp đáp án 1, 2, 6, 7 ở mục 3. Ma trận hoán vị cho −1 cho thấy dấu được theo dõi đúng khi đổi hàng.

## 7. Test kết quả · GATE 4
- File: [../tests/test_det_triangular.py](../tests/test_det_triangular.py), 21 test, ứng với đáp án 1–10 ở mục 3.
- `pytest` toàn repo: **74 passed**.
- Thử phá code ([../mutation_check.py](../mutation_check.py), 10 lỗi giả cho cả 3 hàm): **0/10 sống sót** sau khi
bổ sung 1 test ở bước 8 (lần chạy đầu: 1/10 sống sót, xem hồ sơ hạng ma trận).
  - Quên đổi dấu (M4) bị 7 test bắt. Suy biến trả 1 thay vì 0 (M5) bị 3 test bắt.

## 8. Gỡ lỗi
Không có lỗi ở code của bài này.

## 9. Phản tư · GATE 5
- AI đúng ở cả 3 bước. Điểm đáng ghi: ở bước phân tích AI tự phân biệt “suy biến là kết quả hợp lệ” (det = 0) với
  bài nghịch đảo (suy biến là lỗi). Nếu dùng chung một hàm khử cho cả hai mà không phân tích trước, rất dễ làm sai.
- **Nếu bảo AI “viết hàm nghịch đảo” ngay từ đầu:** dễ ra code đúng trên ma trận ngẫu nhiên nhưng không ai để ý đề
  mẫu bắt buộc đổi hàng, và không có quyết định rõ về ngưỡng “bằng 0”. Bước T0 làm lộ cả hai điểm này.
- **Còn chờ người:** GATE 3 (Quốc Trí phản biện trong PR). GATE 1 đã đối chiếu slide ([Ch1-09]).
  Cả 3 bước T0, T0b, T1 do cùng một phiên AI làm liên tiếp, nên hai cổng này càng phải làm kỹ.
