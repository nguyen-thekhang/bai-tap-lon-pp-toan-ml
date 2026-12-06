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
- Prompt: [Ch1-07]. Không thêm hàm vào `mlmath`. Script [tim_m_kha_nghich.py](tim_m_kha_nghich.py) có `A_of(m)`,
  `det_poly_coeffs` (nội suy Vandermonde bằng `inverse_gj`), `poly_eval`, `poly_deriv`, `integer_roots`.
- So với hướng giải: đúng 4 bước. Bội của nghiệm tính bằng cách lấy đạo hàm liên tiếp cho tới khi khác 0.

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. det tại 4 điểm | `d = [[float(det_laplace(A_of(m)))] for m in ms]` |
| 2. Nội suy | `V[k][j] = m_k ** j`; `c = matmul(inverse_gj(V), d)`; kiểm tra gần số nguyên |
| 3. Nghiệm nguyên và bội | thử ước của hệ số tự do; `while poly_eval(cc, r) == 0: mult += 1; cc = poly_deriv(cc)` |
| 4. Kiểm tra lại | `rank(A_of(m))`, `inverse_gj(A_of(m))` tại m = 1, −2, 0 |

**Khang tự viết lại bằng lời của mình** (⏳), rồi giải thích cho Quốc Trí khi review PR. Câu tự kiểm tra:
- Vì sao cần đúng 4 giá trị m để nội suy? Nếu ma trận 4×4 chứa m ở mọi phần tử đường chéo thì cần bao nhiêu?
- Vì sao so sánh `poly_eval(c, r) == 0` ở đây không vi phạm quy tắc “không so số thực bằng ==”?
- Với m = 1 + 10⁻⁹, ma trận có khả nghịch không? Vì sao `inverse_gj` vẫn chạy được?

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.tim_m_kha_nghich
det A(0) = 2
det A(1) = 0
det A(2) = 4
det A(3) = 20
He so c0..c3 = [2, -3, 0, 1] => det A(m) = m^3 - 3m + 2
Nghiem (gia tri, boi): [(-2, 1), (1, 2)]
=> A(m) kha nghich khi m khong thuoc [-2, 1]
rank A(1) = 1
rank A(-2) = 2
rank A(0) = 3
inverse_gj(A(1)) bao suy bien (dung)
inverse_gj(A(-2)) bao suy bien (dung)
m = 1 + 1e-9: det_triangular = 3.000000499442247e-18 (ly thuyet ~ 3e-18)
```
**Diễn giải:** A(m) khả nghịch ⇔ m ≠ 1 và m ≠ −2, khớp lời giải tay. m = 1 là nghiệm kép (ba hàng trùng nhau, rank 1);
m = −2 là nghiệm đơn (rank 2). Dòng cuối: về toán học A(1 + 10⁻⁹) khả nghịch, det ≈ 3·10⁻¹⁸ với sai số tương đối
1,7·10⁻⁷. Ma trận khả nghịch nhưng điều kiện rất xấu.

## 7. Test kết quả · GATE 4
- File: [../tests/test_bai_ch1.py](../tests/test_bai_ch1.py), 4 test cho bài này: det tại 4 điểm, hệ số khớp SymPy
  (`factor` ra (m − 1)²(m + 2)), nghiệm kèm bội, trường hợp m = 1 + 10⁻⁹.

## 8. Gỡ lỗi
Không có lỗi ở bước này.

## 9. Phản tư
- Bài “tìm m” thường giải bằng tay hoặc SymPy. Bước phân tích đề xuất cách làm chỉ bằng hàm tự cài (nội suy + định lý
  nghiệm hữu tỉ), dùng lại được `det_laplace` (chính xác với số nguyên) và `inverse_gj`.
- Đề cương không có số liệu nên ma trận do nhóm chọn. **Khang cần đối chiếu slide** và thay nếu có ma trận khác.
- **Còn chờ người:** GATE 1 (Khang đối chiếu slide), GATE 3 (Khang tự giải thích, Quốc Trí phản biện). T0, T0b, T1 do cùng một phiên AI làm liên tiếp nên hai cổng này phải làm kỹ.
