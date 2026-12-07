# Bài: Định thức bằng khai triển Laplace và so sánh thời gian với khử Gauss

**Chương:** 1 · **Loại:** cài đặt bắt buộc
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07], [Ch1-09]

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

| Ý | AI nói | Kiểm tra độc lập | Đối chiếu slide |
|---|---|---|---|
| Khai triển theo hàng, dấu (−1)^{i+j} | Có | Tính tay đề mẫu ở bảng đáp án | ✔ tr. 7, mục 1.2.2: phần phụ đại số A_ij = (−1)^{i+j}·det(M_ij), định nghĩa det A = a₁₁A₁₁ + … + a₁ₙA₁ₙ (công thức 1.2, đúng là khai triển theo hàng đầu như code); tr. 8, T/c 1: khai triển theo hàng/cột bất kỳ |
| det cấp 1, 2, 3 | — | — | ✔ tr. 7, mục 1.2.1: det(a) = a là điểm dừng đệ quy của code |
| O(n!) | Có | Đệ quy T(n) = n·T(n−1) | Slide không nói về độ phức tạp. Slide khuyên tính det bằng cách đưa về tam giác (tr. 9), phù hợp với kết luận Laplace chỉ dùng cho n nhỏ |

*Cột “Đối chiếu slide” do Claude Code soát theo yêu cầu của Khang ngày 06/12/2026 ([Ch1-09]), nguồn
`Math_for_ML_chapter1,2.pdf`; Khang mở đúng trang ghi trong cột để xác nhận.*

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
- Prompt: [Ch1-07]. Hàm trong `mlmath/ch1.py`: `det_laplace`, phần đệ quy `_det_laplace_rec`, hàm phụ `_minor` (dùng
  chung với `inverse_adjugate`).
- Script: [dinh_thuc_laplace.py](dinh_thuc_laplace.py), lưu hình [do_thoi_gian_dinh_thuc.png](do_thoi_gian_dinh_thuc.png).
- So với hướng giải: đúng 4 bước. Tách phần đệ quy ra hàm riêng để không kiểm tra lại input ở mỗi lời gọi.

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. Kiểm tra vuông | `A = _as_square(A, "A")` |
| 2. Điểm dừng | `if n == 1: return A[0, 0]` |
| 3. Khai triển hàng 0 | `sign = 1 if j % 2 == 0 else -1`; `s = s + sign * A[0, j] * _det_laplace_rec(_minor(A, 0, j))` |
| 4. Đo thời gian | `best_time` lấy thời gian nhỏ nhất của vài lần chạy; `semilogy` |

Giải thích bằng lời:

Hàm tính định thức theo đúng định nghĩa ở slide tr. 7, công thức (1.2): det A = a₁₁A₁₁ + a₁₂A₁₂ + … + a₁ₙA₁ₙ, trong đó A₁ⱼ = (−1)^(1+j)·det M₁ⱼ và M₁ⱼ là ma trận bỏ hàng 1, cột j. Mỗi det M₁ⱼ lại được tính bằng chính hàm này (đệ quy) cho tới khi còn ma trận 1×1, khi đó det(a) = a. Vì code đếm cột từ 0 nên dấu được viết là (−1)^j. Với đề mẫu, det A = 1·(0 − 3) − 2·(0 − 2) + (−1)·(3 − 4) = 2. Cách này rất chậm khi n lớn: n = 9 đã mất 9,1 giây.

Câu tự kiểm tra và trả lời:
- Vì sao kết quả với ma trận số nguyên vẫn là số nguyên, còn `det_triangular` luôn ra số thực?
  Trả lời: Khai triển Laplace chỉ có cộng, trừ và nhân, không có phép chia, nên ma trận số nguyên cho kết quả số nguyên chính xác. det_triangular phải chia cho pivot khi khử nên kết quả luôn là số thực.
- Với n = 4, hàm `_det_laplace_rec` được gọi bao nhiêu lần? (1 + 4 + 4·3 + 4·3·2 = 41.)
  Trả lời: 1 lần cho ma trận 4×4, 4 lần cho các ma trận 3×3, 4·3 = 12 lần cho 2×2 và 4·3·2 = 24 lần cho 1×1, tổng cộng 41 lần.
- Vì sao với n ≤ 3 Laplace lại nhanh hơn khử Gauss trên hình?
  Trả lời: Với n nhỏ, n! còn nhỏ hơn n³ (3! = 6 trong khi 3³ = 27), và khử Gauss tốn thêm chi phí cố định cho việc sao chép ma trận, tính ngưỡng và tìm pivot. Từ khoảng n = 5 trở đi n! tăng vượt hẳn nên Laplace chậm hơn rất nhiều.

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.dinh_thuc_laplace
De mau: det_laplace = 2 | det_triangular = 2.0
[[1,2,3],[4,5,6],[7,8,10]]: det_laplace = -3 (kieu int, chinh xac)
   n   Laplace (s)  tam giac (s)    ti le
   1      7.00e-07      3.12e-05      0.0
   2      1.36e-05      4.18e-05      0.3
   3      4.94e-05      5.67e-05      0.9
   4      2.15e-04      1.07e-04      2.0
   5      1.13e-03      1.48e-04      7.7
   6      7.28e-03      1.77e-04     41.0
   7      5.03e-02      2.40e-04    209.1
   8      4.65e-01      2.72e-04   1708.1
   9      9.10e+00      3.65e-04  24950.3
  10             -      3.89e-04
  20             -      9.29e-04
  50             -      6.44e-03
 100             -      2.60e-02
 200             -      8.27e-02
Uoc luong Laplace n = 20: 1.9e+06 nam
```
![Thời gian tính định thức](do_thoi_gian_dinh_thuc.png)

**Diễn giải:**
- Từ n = 4 đến n = 8, thời gian Laplace tăng khoảng 5–9 lần mỗi khi n tăng 1, bám sát đường tỷ lệ với n!. Điểm n = 9
  tăng khoảng 20 lần, cao hơn đường n! (chỉ đo 1 lần nên có nhiễu của máy). Khử Gauss n = 200 vẫn chỉ mất 0,08 giây.
- Với n ≤ 3, Laplace nhanh hơn vì khử Gauss tốn chi phí cố định (sao chép, tìm pivot) lớn hơn vài phép nhân.
- Ngoại suy theo n!: Laplace với n = 20 cần khoảng 1,9 triệu năm. Đây là câu trả lời có số liệu cho câu phản biện
  “vì sao Laplace không dùng được khi n lớn”.

## 7. Test kết quả · GATE 4
- File: [../tests/test_det_laplace.py](../tests/test_det_laplace.py), 20 test ứng với đáp án 1–11 và test tĩnh.
- Thử phá code: M19 (quên dấu (−1)ʲ) và M20 (bỏ nhầm hàng khi lấy ma trận con) đều bị 16 test bắt.

## 8. Gỡ lỗi
Không có lỗi ở bước này. Ước lượng ở bước phân tích (n = 9 mất vài giây) khớp thực tế (9,1 giây), nên không phải dừng
script giữa chừng.

## 9. Phản tư
- Laplace chỉ có hai giá trị: (1) bám đúng định nghĩa trong bài giảng; (2) chính xác tuyệt đối với số nguyên. Khi cần
  định thức của ma trận lớn hơn khoảng 8×8 thì luôn dùng khử Gauss.
- Đo thời gian nên lấy giá trị nhỏ nhất của nhiều lần chạy; điểm n = 9 chỉ đo 1 lần là điểm lệch nhất trên hình.
- **Còn chờ người:** GATE 3 (Quốc Trí phản biện trong PR). T0, T0b, T1 do cùng một phiên AI làm liên tiếp nên cổng này phải làm kỹ. GATE 1 đã đối chiếu slide ([Ch1-09]).
