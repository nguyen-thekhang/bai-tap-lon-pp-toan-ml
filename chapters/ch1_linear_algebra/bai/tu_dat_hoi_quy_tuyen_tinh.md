# Bài tự đặt (ứng dụng ML): Hồi quy tuyến tính bằng hệ phương trình chuẩn và Gauss–Jordan tự cài

**Chương:** 1 · **Loại:** tự đặt đề, ứng dụng ML
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07]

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

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| Hệ phương trình chuẩn XᵀXw = Xᵀy | Có | ∇‖Xw − y‖² = 2Xᵀ(Xw − y) (Chương 3) | ⏳ |
| κ(XᵀX) = κ(X)² | Có | Trị kỳ dị của XᵀX là bình phương trị kỳ dị của X | ⏳ |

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
