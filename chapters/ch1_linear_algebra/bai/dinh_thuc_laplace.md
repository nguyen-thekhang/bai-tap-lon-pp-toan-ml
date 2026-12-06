# Bài: Định thức bằng khai triển Laplace và so sánh thời gian với khử Gauss

**Chương:** 1 · **Loại:** cài đặt bắt buộc
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07]

## 1. Đề bài

> Định thức bằng hai cách: khai triển Laplace đệ quy và đưa về dạng tam giác bằng biến đổi sơ cấp (theo dõi dấu khi
> đổi chỗ hai hàng). Đo thời gian chạy để thấy khác biệt giữa O(n!) và O(n³).

Cách đưa về tam giác (`det_triangular`) đã làm ở [dinh_thuc_tam_giac.md](dinh_thuc_tam_giac.md). Bài này làm khai
triển Laplace và phần đo thời gian.

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** định thức, Chương 1: khai triển theo hàng, phần phụ đại số.
- **Công thức:** khai triển theo hàng 0: det A = Σⱼ a₀ⱼ·C₀ⱼ, với C₀ⱼ = (−1)^{0+j}·det M₀ⱼ, M₀ⱼ là ma trận (n−1)×(n−1)
  bỏ hàng 0 và cột j. Điểm dừng: det [a] = a.
- **Độ phức tạp:** T(n) = n·T(n−1) + O(n²) ⇒ T(n) = O(n!). So với khử Gauss O(n³): n = 10 thì 10! ≈ 3,6·10⁶ lời gọi
  đệ quy, trong khi n³ = 1000 phép cập nhật.
- **Ưu điểm duy nhất của Laplace:** chỉ dùng cộng, trừ, nhân, không chia, nên với ma trận số nguyên kết quả **chính
  xác tuyệt đối** (giữ kiểu int). Khử Gauss phải chia nên luôn ra số thực có sai số làm tròn.
- **Suy đoán:** đề không nói đo đến n bằng bao nhiêu. Ước lượng: mỗi lời gọi tạo một ma trận con mất vài micro giây,
  n = 9 khoảng 10⁶ lời gọi, tức vài giây. Chọn n = 1…9 cho Laplace; khử Gauss đo đến n = 200 để thấy dạng n³.

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| Khai triển theo hàng, dấu (−1)^{i+j} | Có | Tính tay đề mẫu ở bảng đáp án | ⏳ |
| O(n!) | Có | Đệ quy T(n) = n·T(n−1) | ⏳ |

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Kiểm tra A vuông n×n, n ≥ 1 (dùng `_as_square`).
2. n = 1: trả về a₀₀.
3. n ≥ 2: s = 0; với j = 0 … n − 1: s += (−1)ʲ · a₀ⱼ · det_laplace(M₀ⱼ). Ma trận con lấy bằng chỉ số
   (hàm phụ `_minor(A, i, j)`, dùng lại cho bài nghịch đảo bằng phần phụ hợp).
4. Đo thời gian: với mỗi n, sinh ma trận ngẫu nhiên (seed cố định), lấy thời gian nhỏ nhất của vài lần chạy
   (`time.perf_counter`), vẽ hai đường trên trục log; vẽ thêm đường tham chiếu tỷ lệ với n! và n³.

**Hàm:** `det_laplace(A)` trong `mlmath/ch1.py`; script đo [dinh_thuc_laplace.py](dinh_thuc_laplace.py) lưu hình
`do_thoi_gian_dinh_thuc.png`. Cấm `np.linalg.det`. Spec: [spec.md – det_laplace](../spec.md#spec-det_laplace).

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**

| # | Nguồn | Input | Kết quả kỳ vọng |
|---|---|---|---|
| 1 | Tính tay | đề mẫu [[1, 2, −1], [1, 2, 1], [2, 3, 0]] | 1·(0 − 3) − 2·(0 − 2) + (−1)·(3 − 4) = **2** |
| 2 | Tính tay | [[3, 8], [4, 6]] | 18 − 32 = −14 |
| 3 | Tính tay | [[1, 2, 3], [4, 5, 6], [7, 8, 10]] (số nguyên) | 1·2 − 2·(−2) + 3·(−3) = **−3**, kiểu int, đúng tuyệt đối |
| 4 | Tính tay | tam giác trên [[2, 1, 3, 4], [0, −1, 5, 6], [0, 0, 3, 7], [0, 0, 0, 0.5]] | 2·(−1)·3·0,5 = −3 |
| 5 | Tính tay | [[1j, 2], [3, 4]] | 4j − 6 |
| 6 | Thư viện oracle | ma trận ngẫu nhiên n = 2…6 | bằng `np.linalg.det`, sai số tương đối 1e-9 |
| 7 | Tính chất | ngẫu nhiên | bằng `det_triangular`; det Aᵀ = det A; đổi 2 hàng đổi dấu; det(AB) = det A·det B |
| 8 | Biên | [[5]] | 5 |
| 9 | Biên | suy biến [[1, 2], [2, 4]] (số nguyên) | 0 đúng tuyệt đối |
| 10 | Lỗi | ma trận 2×3; ma trận rỗng 0×0; vector | `ValueError` |
| 11 | Không sửa input | đề mẫu | A giữ nguyên |
| 12 | Thời gian | n = 1…9 | thời gian Laplace tăng khoảng n lần mỗi khi n tăng 1; khử Gauss tăng chậm, dạng đa thức |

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
