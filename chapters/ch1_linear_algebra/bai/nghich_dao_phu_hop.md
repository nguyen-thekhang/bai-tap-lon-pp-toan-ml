# Bài: Ma trận nghịch đảo bằng ma trận phụ hợp A⁻¹ = adj(A) / det(A)

**Chương:** 1 · **Loại:** cài đặt bắt buộc + đề mẫu bài giảng
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07]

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

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| adj(A) = Cᵀ | Có | Tính tay đề mẫu ở bảng đáp án | ⏳ |
| A khả nghịch ⇔ det A ≠ 0 ⇔ rank A = n | Có | Định lý trong chương | ⏳ |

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
