# Bài: Ma trận nghịch đảo bằng ma trận phụ hợp A⁻¹ = adj(A) / det(A)

**Chương:** 1 · **Loại:** cài đặt bắt buộc + đề mẫu bài giảng
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07], [Ch1-09]

## 1. Đề bài

> Ma trận nghịch đảo bằng Gauss–Jordan trên (A | I) có chọn pivot, và bằng công thức A⁻¹ = adj(A)/det(A). Báo “không
> khả nghịch” đúng khi det(A) = 0.
>
> Đề mẫu: A = [[1, 2, −1], [1, 2, 1], [2, 3, 0]] (det A = 2).

Cách Gauss–Jordan đã làm ở [nghich_dao_gj.md](nghich_dao_gj.md). Bài này làm cách phụ hợp và so sánh hai cách.

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** nghịch đảo ma trận qua phần phụ đại số, Chương 1.
- **Công thức:** Cᵢⱼ = (−1)^{i+j}·det Mᵢⱼ; adj(A) = Cᵀ (**chuyển vị** của ma trận phần phụ đại số: hàng i của C thành
  cột i của adj); A⁻¹ = adj(A) / det A, chỉ khi det A ≠ 0. Với n = 1, M₀₀ là ma trận rỗng có định thức 1 nên adj = [[1]].
- **Hay nhầm:** quên chuyển vị (dùng C thay cho Cᵀ). Với ma trận đối xứng thì C = Cᵀ nên lỗi này bị che; phải test bằng
  ma trận **không đối xứng**, ví dụ đề mẫu.
- **Điểm phải chốt — “det(A) = 0” với số thực:** det có thang đo max|aᵢⱼ|ⁿ (ma trận 10⁻³·I₁₀ có det = 10⁻³⁰ nhưng
  khả nghịch hoàn toàn), nên so |det| với một ngưỡng cố định là sai. Đề xuất: kiểm tra khả nghịch bằng rank A = n,
  dùng cùng `tol` với `inverse_gj`, để hai cách tính luôn kết luận giống nhau.
- **Độ phức tạp:** n² định thức con cỡ (n−1)×(n−1). Nếu tính bằng `det_triangular` thì O(n⁵), bằng Laplace thì O(n²·n!).
  Chọn `det_triangular`. Cách này chỉ để học; thực tế dùng Gauss–Jordan O(n³).

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Đối chiếu slide |
|---|---|---|---|
| adj(A) = Cᵀ | Có | Tính tay đề mẫu ở bảng đáp án | ✔ tr. 9, T/c 11: A⁻¹ = (1/det A)·ma trận có phần tử hàng i, cột j là A_ji (phần phụ đại số chuyển vị). Tr. 10 giải đề mẫu: A₁₁ = −3, A₁₂ = 2, …, A⁻¹ = ½·[[−3, −3, 4], [2, 2, −2], [−1, 1, 0]], khớp bảng đáp án |
| A khả nghịch ⇔ det A ≠ 0 ⇔ rank A = n | Có | Định lý trong chương | ✔ tr. 9, T/c 11; tr. 11, tính chất (4) |

*Cột “Đối chiếu slide” do Claude Code soát theo yêu cầu của Khang ngày 06/12/2026 ([Ch1-09]), nguồn
`Math_for_ML_chapter1,2.pdf`; Khang mở đúng trang ghi trong cột để xác nhận.*

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Kiểm tra A vuông n×n, n ≥ 1.
2. Nếu `rank(A, tol) < n` thì `ValueError("A không khả nghịch …")`.
3. d = det_triangular(A, tol). Nếu n = 1 thì adj = [[1]].
4. Với mọi (i, j): Cᵢⱼ = (−1)^{i+j}·det_triangular(Mᵢⱼ); gán adj[j, i] = Cᵢⱼ (chuyển vị ngay khi gán).
5. Trả về adj / d.

**Hàm:** `inverse_adjugate(A, tol=1e-12)`, dùng chung `_minor` với `det_laplace`. Spec:
[spec.md – inverse_adjugate](../spec.md#spec-inverse_adjugate).

**Tính tay đề mẫu** (các phần phụ đại số):
C₀₀ = +(2·0 − 1·3) = −3, C₀₁ = −(1·0 − 1·2) = 2, C₀₂ = +(1·3 − 2·2) = −1,
C₁₀ = −(2·0 − (−1)·3) = −3, C₁₁ = +(1·0 − (−1)·2) = 2, C₁₂ = −(1·3 − 2·2) = 1,
C₂₀ = +(2·1 − (−1)·2) = 4, C₂₁ = −(1·1 − (−1)·1) = −2, C₂₂ = +(1·2 − 2·1) = 0.
adj A = Cᵀ = [[−3, −3, 4], [2, 2, −2], [−1, 1, 0]].

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**

| # | Nguồn | Input | Kết quả kỳ vọng |
|---|---|---|---|
| 1 | Tính tay | đề mẫu | ½·[[−3, −3, 4], [2, 2, −2], [−1, 1, 0]] |
| 2 | Tính tay | [[4, 7], [2, 6]] | (1/10)·[[6, −7], [−2, 4]] |
| 3 | Thư viện oracle | ngẫu nhiên n = 1…6, thực và phức | bằng `np.linalg.inv`, sai số 1e-8 |
| 4 | Tính chất | ngẫu nhiên | bằng `inverse_gj(A)`; A·A⁻¹ = I |
| 5 | Biên | [[5]]; [[1j, 0], [0, 2]] | [[0,2]]; [[−1j, 0], [0, 0,5]] |
| 6 | Biên | 10⁻³·I₄ (det = 10⁻¹², vẫn khả nghịch) | 1000·I₄ |
| 7 | Lỗi | [[1, 2], [2, 4]]; [[1, 2, 3], [4, 5, 6], [7, 8, 9]] | `ValueError` có chữ “không khả nghịch” |
| 8 | Nhất quán | [[1, 1], [1, 1 + 1e-14]] | cả `inverse_adjugate` và `inverse_gj` cùng báo `ValueError` |
| 9 | Lỗi | ma trận 2×3 | `ValueError` |
| 10 | Không sửa input | đề mẫu | A giữ nguyên |

## 4. Code (template T1)
- Prompt: [Ch1-07]. Hàm `mlmath/ch1.py::inverse_adjugate`, dùng `rank`, `det_triangular`, `_minor`.
- Script: [nghich_dao_phu_hop.py](nghich_dao_phu_hop.py).
- So với hướng giải: đúng 5 bước. Chuyển vị được làm ngay khi gán (`adj[j, i] = C_ij`).

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. Kiểm tra vuông | `A = _as_square(A, "A")` |
| 2. Khả nghịch | `if rank(A, tol) < n: raise ValueError("A không khả nghịch ...")` |
| 3. Định thức | `d = det_triangular(W, tol)`; `adj = np.ones((n, n))` (n = 1 thì adj = [[1]]) |
| 4. Phần phụ đại số | `adj[j, i] = sign * det_triangular(_minor(W, i, j), tol)` |
| 5. Kết quả | `return adj / d` |

Giải thích bằng lời:

Hàm dùng công thức A⁻¹ = adj(A)/det A của T/c 11 (slide tr. 9). Phần tử hàng i, cột j của ma trận phụ hợp là phần phụ đại số A_ji = (−1)^(i+j)·det M_ji, tức là ma trận các phần phụ đại số rồi chuyển vị. Code ghi thẳng vào vị trí chuyển vị bằng dòng adj[j, i] = …, các định thức con tính bằng det_triangular. Trước khi tính, hàm kiểm tra rank A < n để báo không khả nghịch, dùng cùng ngưỡng với inverse_gj. Với đề mẫu, các phần phụ đại số A₁₁ = −3, A₁₂ = 2, …, A₃₃ = 0 trùng slide tr. 10, và kết quả trùng tuyệt đối với inverse_gj.

Câu tự kiểm tra và trả lời:
- Vì sao kiểm tra khả nghịch bằng `rank` mà không so `abs(det) < tol`? Cho ví dụ ma trận khả nghịch có det rất nhỏ.
  Trả lời: Định thức co giãn theo lũy thừa n của thang đo: 0,1·I₂₀ có det = 10⁻²⁰ nhưng nghịch đảo rất dễ (bằng 10·I₂₀). So |det| với một ngưỡng cố định sẽ báo nhầm là suy biến, còn rank dùng ngưỡng tương đối cho từng pivot nên không bị đánh lừa.
- Nếu viết `adj[i, j] = ...` thì test nào đỏ? Vì sao ma trận đối xứng không phát hiện được lỗi đó?
  Trả lời: Viết adj[i, j] thì ra ma trận phần phụ đại số chưa chuyển vị. Khi thử phá code, lỗi này (M21) bị 10 test bắt, trong đó có test đề mẫu và test 2×2 [[4, 7], [2, 6]]. Ma trận đối xứng có ma trận phần phụ đại số cũng đối xứng, chuyển vị hay không như nhau, nên test chỉ dùng ma trận đối xứng sẽ không phát hiện được.
- Vì sao dùng `det_triangular` cho định thức con chứ không dùng `det_laplace`?
  Trả lời: Có n² định thức con cấp n − 1. Dùng Laplace thì mỗi cái tốn O((n − 1)!), dùng khử Gauss thì mỗi cái chỉ O(n³), tổng cộng O(n⁵).

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.nghich_dao_phu_hop
det A (Laplace, chinh xac) = 2
2 * A^-1 (= adj A) =
 [[-3. -3.  4.]
 [ 2.  2. -2.]
 [-1.  1.  0.]]
A * A^-1 =
 [[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
max |adjugate - Gauss-Jordan| = 0.0
[[1, 2], [2, 4]] -> adjugate: A không khả nghịch (rank A < n, tức det A = 0)
   Gauss-Jordan cung bao suy bien (nhat quan)
[[1, 2, 3], [4, 5, 6], [7, 8, 9]] -> adjugate: A không khả nghịch (rank A < n, tức det A = 0)
   Gauss-Jordan cung bao suy bien (nhat quan)
[[1, 1], [1, 1.00000000000001]] -> adjugate: A không khả nghịch (rank A < n, tức det A = 0)
   Gauss-Jordan cung bao suy bien (nhat quan)
```
**Diễn giải:** adj A trùng ma trận tính tay ở mục 3; hai cách tính nghịch đảo cho kết quả trùng nhau tuyệt đối trên đề
mẫu. Với ba ma trận suy biến hoặc gần suy biến, hai cách **luôn kết luận giống nhau**, đúng mục tiêu dùng cùng `tol`.

## 7. Test kết quả · GATE 4
- File: [../tests/test_inverse_adjugate.py](../tests/test_inverse_adjugate.py), 19 test ứng với đáp án 1–10 và test tĩnh.
- Thử phá code: M21 (quên chuyển vị) bị 10 test bắt; M22 (bỏ kiểm tra khả nghịch) bị 3 test bắt.

## 8. Gỡ lỗi
Không có lỗi ở bước này.

## 9. Phản tư
- Bước phân tích phát hiện “det(A) = 0” không thể kiểm tra trực tiếp với số thực (det của 10⁻³·I₄ là 10⁻¹²). Đáp án 6
  được thêm vào để giữ quyết định này.
- Cách phụ hợp tốn O(n⁵) nên chỉ dùng để học và để đối chiếu với Gauss–Jordan.
- **Còn chờ người:** GATE 3 (Quốc Trí phản biện trong PR). T0, T0b, T1 do cùng một phiên AI làm liên tiếp nên cổng này phải làm kỹ. GATE 1 đã đối chiếu slide ([Ch1-09]).
