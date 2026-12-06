# Bài: Tìm tham số m để ma trận khả nghịch

**Chương:** 1 · **Loại:** đề mẫu bài giảng
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07]

## 1. Đề bài

> Tìm tham số m để ma trận 3×3 chứa m khả nghịch.

Đề cương chỉ ghi dạng bài, không cho ma trận cụ thể, nên nhóm chọn ma trận dưới đây (dạng kinh điển của chương).
**Khang thay bằng ma trận trong slide nếu có** và chạy lại script.

> A(m) = [[m, 1, 1], [1, m, 1], [1, 1, m]]

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** điều kiện khả nghịch của ma trận có tham số, Chương 1. A khả nghịch ⇔ det A ≠ 0.
- **Lời giải tay:** khai triển theo hàng 1:
  det A(m) = m(m² − 1) − 1·(m − 1) + 1·(1 − m) = m³ − 3m + 2 = (m − 1)²(m + 2).
  Vậy A(m) khả nghịch ⇔ **m ≠ 1 và m ≠ −2**.
- **Kiểm tra cấu trúc:** m = 1 thì ba hàng bằng nhau, rank 1; m = −2 thì tổng ba hàng bằng 0, rank 2.
- **Làm bằng máy thế nào (không có tính toán ký hiệu trong phần tự cài):** mỗi phần tử của A(m) là hàm bậc 1 theo m,
  nên det A(m) là **đa thức bậc ≤ 3** theo m. Tính det tại 4 giá trị m khác nhau rồi giải hệ Vandermonde 4×4 sẽ ra đúng
  4 hệ số (nội suy). Dùng `det_laplace` vì ma trận nguyên cho định thức đúng tuyệt đối. Nghiệm của đa thức hệ số nguyên
  tìm bằng định lý nghiệm hữu tỉ: nghiệm nguyên phải là ước của hệ số tự do.
- **Suy đoán:** ma trận cụ thể (đã nêu ở mục 1).

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| det A(m) = (m − 1)²(m + 2) | Có | Khai triển tay ở trên; SymPy làm oracle trong test | ⏳ |
| Khả nghịch ⇔ det ≠ 0 | Có | Định lý trong chương | ⏳ |
| Ma trận đề bài | Nhóm tự chọn | — | ⏳ thay bằng số liệu slide nếu có |

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Với m ∈ {0, 1, 2, 3}: dₖ = det_laplace(A(m)) (đúng tuyệt đối vì ma trận nguyên).
2. Lập ma trận Vandermonde V với Vₖⱼ = mₖʲ (j = 0…3); giải V·c = d bằng c = inverse_gj(V)·d (dùng `matmul`).
   Làm tròn c về số nguyên gần nhất và kiểm tra |c − round(c)| < 1e-9.
3. Nghiệm nguyên: thử mọi ước r của c₀ (±1, ±2); p(r) = 0 thì r là nghiệm. Bội của nghiệm: kiểm tra p′(r) = 0.
4. Kết luận khả nghịch ⇔ m ∉ {nghiệm}. Kiểm tra lại bằng `rank` và `inverse_gj` tại các giá trị m đặc biệt.

**Không cần hàm mới** trong `mlmath`; script [tim_m_kha_nghich.py](tim_m_kha_nghich.py) ghép các hàm Chương 1.

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**

| # | Nguồn | Input | Kết quả kỳ vọng |
|---|---|---|---|
| 1 | Tính tay | det A(0), A(1), A(2), A(3) | 2, 0, 4, 20 |
| 2 | Tính tay | hệ số c₀…c₃ của det A(m) | (2, −3, 0, 1), tức m³ − 3m + 2 |
| 3 | Thư viện oracle | `sympy.factor(det A(m))` (chỉ trong test) | (m − 1)²(m + 2) |
| 4 | Tính tay | nghiệm | m = 1 (kép, p′(1) = 0), m = −2 (đơn, p′(−2) = 9 ≠ 0) |
| 5 | Tính chất | rank A(1), rank A(−2), rank A(0) | 1, 2, 3 |
| 6 | Tính chất | `inverse_gj(A(1))`, `inverse_gj(A(−2))` | `ValueError`; còn A(0) thì A(0)·A(0)⁻¹ = I |
| 7 | Biên (số học) | m = 1 + 10⁻⁹ | về toán khả nghịch, det ≈ 3·10⁻¹⁸; `det_triangular` ≈ 3·10⁻¹⁸ (sai số tương đối cỡ 10⁻⁵) |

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
