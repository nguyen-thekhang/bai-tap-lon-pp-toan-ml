# Bài tự đặt (ứng dụng ML): Hồi quy tuyến tính bằng hệ phương trình chuẩn và Gauss–Jordan tự cài

**Chương:** 1 · **Loại:** tự đặt đề, ứng dụng ML
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07], [Ch1-09]

## 1. Đề bài (nhóm tự đặt)

> Sinh dữ liệu y = 3 + 2x₁ − 1,5x₂ + nhiễu (n = 50 mẫu, x₁ ∈ [0, 10], x₂ ∈ [0, 5], nhiễu chuẩn độ lệch 0,5, seed 0).
> Ước lượng w = (w₀, w₁, w₂) bằng cách giải hệ phương trình chuẩn (XᵀX)w = Xᵀy với `transpose`, `matmul`,
> `inverse_gj` do nhóm tự cài; đối chiếu `np.linalg.lstsq`. Sau đó thêm một đặc trưng gần cộng tuyến
> x₃ = x₁ + δ·ε và khảo sát sai số theo số điều kiện khi δ giảm dần.

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** bình phương bé nhất, dùng kiến thức Chương 1 (nhân, chuyển vị, nghịch đảo ma trận). Đạo hàm của
  ‖Xw − y‖² (Chương 3) bằng 0 cho hệ phương trình chuẩn XᵀXw = Xᵀy.
- **Shape:** X (n, p) với cột đầu toàn 1 (hệ số chặn), p = 3; y (n,); XᵀX (p, p) đối xứng; Xᵀy (p,); w (p,).
- **Giả định:** XᵀX khả nghịch ⇔ các cột của X độc lập tuyến tính (rank X = p); cần n ≥ p.
- **Rủi ro số học (điểm chính của bài):** số điều kiện κ(XᵀX) = κ(X)². Giải bằng hệ phương trình chuẩn làm **bình
  phương** số điều kiện, nên khi các cột gần cộng tuyến, sai số tương đối của w có thể cỡ κ(X)²·10⁻¹⁶. `np.linalg.lstsq`
  giải trực tiếp trên X (phân tích SVD) nên chỉ chịu κ(X). Vì vậy khi δ nhỏ, hai nghiệm sẽ lệch nhau.
- **Kỳ vọng:** với dữ liệu điều kiện tốt, hai cách khớp nhau đến cỡ 10⁻¹⁰; ước lượng gần w thật (3, 2, −1,5), lệch
  do nhiễu chứ không do thuật toán.
- **Suy đoán:** đề tự đặt nên mọi lựa chọn (n, nhiễu, δ) là của nhóm.

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Đối chiếu slide |
|---|---|---|---|
| Hệ phương trình chuẩn XᵀXw = Xᵀy | Có | ∇‖Xw − y‖² = 2Xᵀ(Xw − y) (Chương 3) | ✔ về ý: slide Chương 5–6, tr. 22–23, mục 5.3.1 (OLS): cực tiểu tổng bình phương sai số bằng cách giải ∂F/∂aₖ = 0. Slide làm cho f(x) = a + bx; XᵀXw = Xᵀy là cách viết ma trận của cùng hệ đó |
| κ(XᵀX) = κ(X)² | Có | Trị kỳ dị của XᵀX là bình phương trị kỳ dị của X | Slide không có số điều kiện và trị kỳ dị; nguồn: giáo trình giải tích số, cần ghi ở Tài liệu tham khảo |

*Cột “Đối chiếu slide” do Claude Code soát theo yêu cầu của Khang ngày 06/12/2026 ([Ch1-09]), nguồn
`Math_for_ML_chapter1,2.pdf` và `Math_for_ML_chapter5,6.pdf`; Khang mở đúng trang ghi trong cột để xác nhận.*

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Sinh dữ liệu bằng `np.random.default_rng(0)`; X = [1, x₁, x₂].
2. Xt = transpose(X); G = matmul(Xt, X); h = matmul(Xt, y[:, None]); w = matmul(inverse_gj(G), h).
3. Đối chiếu `np.linalg.lstsq(X, y)` (chỉ để đối chiếu); kiểm tra phần dư trực giao với các cột: Xᵀ(y − Xw) ≈ 0.
4. Gần cộng tuyến: với δ ∈ {10⁻¹, 10⁻², …, 10⁻⁷}: X₃ = [1, x₁, x₂, x₁ + δ·ε]; giải bằng hệ chuẩn (nếu `inverse_gj`
   báo suy biến thì ghi nhận); so với `lstsq`; vẽ sai số tương đối theo κ(X₃ᵀX₃) trên thang log
   (hình `hoi_quy_dieu_kien.png`).

**Không cần hàm mới**; script [tu_dat_hoi_quy_tuyen_tinh.py](tu_dat_hoi_quy_tuyen_tinh.py) có hàm `fit_normal_equation(X, y)`.

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**

| # | Nguồn | Input | Kết quả kỳ vọng |
|---|---|---|---|
| 1 | Công thức đóng | y = 3 + 2x₁ − 1,5x₂ **không nhiễu** | w = (3, 2, −1,5) chính xác đến 1e-10 |
| 2 | Thư viện oracle | dữ liệu có nhiễu, seed 0 | w bằng `np.linalg.lstsq`, sai số 1e-8 |
| 3 | Tính chất | dữ liệu có nhiễu | Xᵀ(y − Xw) ≈ 0 (1e-8 so với ‖Xᵀy‖) |
| 4 | Thống kê (lỏng) | dữ liệu có nhiễu | ‖w − (3, 2, −1,5)‖∞ < 0,5 |
| 5 | Tính tay | X = [[1, 0], [1, 1], [1, 2]], y = (1, 3, 5) | đường thẳng y = 1 + 2x đi qua đúng 3 điểm ⇒ w = (1, 2) |
| 6 | Biên | n = 2 mẫu, p = 3 đặc trưng | XᵀX suy biến ⇒ `ValueError` |
| 7 | Biên (số học) | gần cộng tuyến, δ giảm | sai số tương đối so với `lstsq` tăng xấp xỉ tỷ lệ với κ(XᵀX); δ đủ nhỏ thì `inverse_gj` báo suy biến |

## 4. Code (template T1)
- Prompt: [Ch1-07]. Không thêm hàm vào `mlmath`. Script [tu_dat_hoi_quy_tuyen_tinh.py](tu_dat_hoi_quy_tuyen_tinh.py)
  có `fit_normal_equation`, `make_data`, `collinearity_study`; lưu hình [hoi_quy_dieu_kien.png](hoi_quy_dieu_kien.png).
- So với hướng giải: đúng 4 bước. `np.linalg.lstsq` và `np.linalg.cond` chỉ dùng để đối chiếu và phân tích, không nằm
  trong phần tính w.

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. Dữ liệu | `make_data`: `rng = np.random.default_rng(seed)`; `X = [1, x1, x2]` |
| 2. Hệ phương trình chuẩn | `G = matmul(Xt, X)`; `h = matmul(Xt, y)`; `w = matmul(inverse_gj(G), h)` |
| 3. Đối chiếu | `np.linalg.lstsq(X, y)`; `X.T @ (y − Xw) ≈ 0` |
| 4. Gần cộng tuyến | `X3 = [X, x1 + δ·ε]`; `inverse_gj` báo suy biến thì ghi `None` |

Giải thích bằng lời:

Hồi quy tuyến tính tìm w làm tổng bình phương sai số ‖Xw − y‖² nhỏ nhất. Cho gradient 2Xᵀ(Xw − y) bằng 0 được hệ phương trình chuẩn XᵀXw = Xᵀy; đây là dạng ma trận của cách làm OLS ở slide Chương 5, tr. 22–23. Code tính XᵀX và Xᵀy bằng matmul, giải bằng inverse_gj và so với np.linalg.lstsq (chỉ dùng trong test). Trên dữ liệu 50 mẫu, nghiệm lệch lstsq 6·10⁻¹⁴. Khi thêm đặc trưng gần cộng tuyến, sai số tăng gần đúng tỷ lệ với số điều kiện κ(XᵀX), và khi κ khoảng 10¹⁴ thì inverse_gj báo suy biến.

Câu tự kiểm tra và trả lời:
- Vì sao w tính được lệch w thật (3, 2, −1,5) tới 0,22 mà vẫn coi là đúng? Thế nào mới là sai?
  Trả lời: Độ lệch 0,22 đến từ nhiễu của 50 mẫu, không phải từ thuật toán. Bằng chứng là nghiệm trùng lstsq tới 6·10⁻¹⁴, phần dư vuông góc với các cột của X, và khi bỏ nhiễu thì ra đúng (3, 2, −1,5). Sai thật là khi nghiệm lệch lstsq nhiều hơn sai số làm tròn.
- Vì sao κ(XᵀX) = κ(X)²? Điều này nói gì về việc giải bằng hệ phương trình chuẩn?
  Trả lời: Trị kỳ dị của XᵀX là bình phương trị kỳ dị của X, nên số điều kiện cũng bị bình phương. Giải bằng hệ phương trình chuẩn vì vậy mất gấp đôi số chữ số so với cách làm trực tiếp trên X như lstsq.
- Vì sao với δ ≤ 10⁻⁶ `inverse_gj` báo suy biến, còn `lstsq` vẫn trả về nghiệm?
  Trả lời: Với δ ≤ 10⁻⁶, κ khoảng 10¹⁴ và pivot rơi xuống dưới ngưỡng tương đối 10⁻¹², nên inverse_gj từ chối trả kết quả. lstsq dùng phân tích SVD, coi các trị kỳ dị quá nhỏ là 0 và trả về nghiệm có chuẩn nhỏ nhất.

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.tu_dat_hoi_quy_tuyen_tinh
w (he chuan + Gauss-Jordan tu cai) = [3.217459, 1.975116, -1.536198]
w (np.linalg.lstsq, doi chieu)     = [3.217459, 1.975116, -1.536198]
max |w - w_lstsq| = 6.31e-14
w that = [3.0, 2.0, -1.5] | max |w - w_that| = 0.217
max |X^T (y - Xw)| = 6.30e-13 (phan du truc giao voi cac cot)
Khong nhieu: [3.0, 2.0, -1.5]

   delta   cond(XtX)  sai so tuong doi
   1e-01    1.71e+04          4.01e-13
   1e-02    1.71e+06          3.73e-11
   1e-03    1.71e+08          6.96e-09
   1e-04    1.71e+10          2.45e-06
   1e-05    1.71e+12          2.69e-04
   1e-06    1.74e+14          suy bien
   1e-07    1.83e+16          suy bien
   1e-08    1.17e+16          suy bien
```
![Sai số theo số điều kiện](hoi_quy_dieu_kien.png)

**Diễn giải:**
- Với dữ liệu điều kiện tốt, nghiệm tự cài trùng `lstsq` tới 6·10⁻¹⁴; không nhiễu thì ra đúng (3, 2, −1,5). Độ lệch
  0,22 so với w thật là do nhiễu của 50 mẫu, không phải do thuật toán.
- Khi thêm đặc trưng gần cộng tuyến, sai số tương đối tăng **tỷ lệ với κ(XᵀX)**, mỗi lần δ giảm 10 lần thì κ tăng
  100 lần và sai số tăng khoảng 100 lần, nằm quanh đường κ·10⁻¹⁶. Đây là bằng chứng cho “sai số theo số điều kiện”.
- Từ δ = 10⁻⁶ (κ ≈ 10¹⁴), pivot rơi xuống dưới ngưỡng tương đối 10⁻¹² nên `inverse_gj` báo suy biến: hàm từ chối trả
  kết quả không tin được, thay vì trả về số sai.

## 7. Test kết quả · GATE 4
- File: [../tests/test_bai_ch1.py](../tests/test_bai_ch1.py), 4 test cho bài này: không nhiễu ra đúng w thật; khớp
  `lstsq` và phần dư trực giao; 3 điểm thẳng hàng; n < p báo lỗi.

## 8. Gỡ lỗi
Không có lỗi ở bước này.

## 9. Phản tư
- Bước phân tích dự đoán đúng hiện tượng (κ(XᵀX) = κ(X)²) trước khi chạy, nên thí nghiệm chỉ còn là kiểm chứng. Hình cho
  thấy dự đoán khớp định lượng.
- Hệ phương trình chuẩn đủ dùng khi dữ liệu điều kiện tốt; khi đặc trưng gần cộng tuyến thì nên dùng QR/SVD (`lstsq`)
  hoặc thêm chính quy hóa (ridge). Đây là cầu nối sang Chương 3 (gradient của ‖Xw − y‖²) và Chương 5.
- **Còn chờ người:** GATE 3 (Quốc Trí phản biện trong PR). T0, T0b, T1 do cùng một phiên AI làm liên tiếp nên cổng này phải làm kỹ. GATE 1 đã đối chiếu slide ([Ch1-09]).
