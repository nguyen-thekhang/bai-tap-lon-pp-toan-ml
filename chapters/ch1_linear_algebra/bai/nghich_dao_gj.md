# Bài: Ma trận nghịch đảo bằng Gauss–Jordan

**Chương:** 1 · **Loại:** cài đặt bắt buộc + đề mẫu bài giảng
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-01], [Ch1-02], [Ch1-03]

## 1. Đề bài

> Cài đặt hàm tìm ma trận nghịch đảo bằng phương pháp Gauss–Jordan trên ma trận ghép (A | I), **có chọn pivot**,
> không dùng `np.linalg`. Báo “không khả nghịch” khi A suy biến.
>
> Đề mẫu bài giảng: A = [[1, 2, −1], [1, 2, 1], [2, 3, 0]]. Khảo sát tính khả nghịch và tìm A⁻¹.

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
- **Điểm đặc biệt của đề mẫu:** sau khi khử cột 1, hàng 2 thành (0, 0, 2): phần tử ở vị trí pivot cột 2 bằng 0,
  nên **bắt buộc đổi hàng**. Đây là lý do đề yêu cầu “có chọn pivot”.
- **Giả định:** A vuông, phần tử số thực (có thể phức). Đề không nói ngưỡng nào thì coi là “bằng 0”: đây là phần
  **suy đoán**, cần nhóm chốt (đề xuất: ngưỡng tương đối tol·max|aᵢⱼ|).

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| Phương pháp | Gauss–Jordan trên (A \| I) | — | ⏳ |
| Điều kiện khả nghịch | det A ≠ 0 ⇔ rank A = n | — | ⏳ |
| det của đề mẫu | (AI không tính ở bước này) | Khai triển theo hàng 1: 1·(0 − 3) − 2·(0 − 2) + (−1)·(3 − 4) = **2** ≠ 0 ⇒ khả nghịch | ⏳ |
| Pivot cột 2 của đề mẫu bằng 0 | Phải đổi hàng | Tính tay: R2 − R1 = (0, 0, 2) ✔ | ⏳ |
| Ngưỡng “bằng 0” | Đề không nói, là suy đoán | — | ⏳ chốt ở bước 3 |

**Phân tích đã chốt:** như trên. Ngưỡng chốt ở bước 3. *(Chờ Khang xác nhận với slide Chương 1.)*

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

## 4. Code (template T1)
_(điền sau bước 4)_

## 5. Hiểu code · GATE 3
_(điền sau bước 5)_

## 6. Kết quả
_(điền sau bước 6)_

## 7. Test kết quả · GATE 4
_(điền sau bước 7)_

## 8. Gỡ lỗi
_(điền nếu có)_

## 9. Phản tư · GATE 5
_(điền cuối)_
