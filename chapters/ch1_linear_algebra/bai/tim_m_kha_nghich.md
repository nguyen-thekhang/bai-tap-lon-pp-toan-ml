# Bài: Tìm tham số m để ma trận khả nghịch

**Chương:** 1 · **Loại:** đề mẫu bài giảng (slide Chương 1, tr. 12, Vd 6)
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07], [Ch1-09]

## 1. Đề bài

> Vd 6 (Bt): Tìm điều kiện cho m để ma trận A = [[m + 1, 1, 3], [2, m + 2, 0], [2m, 1, 3]] khả nghịch.
> (slide `Math_for_ML_chapter1,2.pdf`, tr. 12)

Lúc đầu đề cương chỉ ghi dạng bài nên nhóm tạm dùng A(m) = [[m, 1, 1], [1, m, 1], [1, 1, m]]. Ở GATE 1, đối chiếu
slide thấy Vd 6 có ma trận cụ thể nên đã thay. Ma trận cũ chuyển sang bài tự đặt
[tu_dat_he_phuong_trinh.md](tu_dat_he_phuong_trinh.md).

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt, làm trên ma trận nhóm chọn ban đầu [[m, 1, 1], [1, m, 1], [1, 1, m]]):**
- **Dạng toán:** điều kiện khả nghịch của ma trận có tham số, Chương 1. A khả nghịch ⇔ det A ≠ 0.
- **Lời giải tay:** khai triển theo hàng 1: det A(m) = m³ − 3m + 2 = (m − 1)²(m + 2), khả nghịch ⇔ m ≠ 1 và m ≠ −2.
- **Làm bằng máy thế nào (không có tính toán ký hiệu trong phần tự cài):** mỗi phần tử của A(m) có bậc ≤ 1 theo m,
  nên det A(m) là **đa thức bậc ≤ 3** theo m. Tính det tại 4 giá trị m khác nhau rồi giải hệ Vandermonde 4×4 sẽ ra đúng
  4 hệ số (nội suy). Dùng `det_laplace` vì ma trận nguyên cho định thức đúng tuyệt đối. Nghiệm của đa thức hệ số nguyên
  tìm bằng định lý nghiệm hữu tỉ: nghiệm nguyên phải là ước của hệ số tự do.
- **Suy đoán:** ma trận cụ thể (đề cương không cho số liệu).

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Đối chiếu slide |
|---|---|---|---|
| Khả nghịch ⇔ det ≠ 0 | Có | Định lý trong chương | ✔ tr. 9, T/c 11; tr. 11, tính chất (4) |
| Định thức khai triển theo hàng 1 | Có | Tính tay ở dưới | ✔ tr. 7, công thức (1.2) |
| Ma trận đề bài | Nhóm tự chọn | — | ✘ **tr. 12, Vd 6 cho ma trận khác** → đã thay ở mục 1 |
| Cách làm bằng nội suy + nghiệm hữu tỉ | Có | — | Slide không có (slide chỉ giải tay). Vẫn dùng được cho ma trận mới vì mỗi phần tử vẫn bậc ≤ 1 theo m |

*Cột “Đối chiếu slide” do Claude Code soát theo yêu cầu của Khang ngày 06/12/2026 ([Ch1-09]), nguồn
`Math_for_ML_chapter1,2.pdf`; Khang mở đúng trang ghi trong cột để xác nhận.*

**Lời giải tay cho ma trận của slide** (làm sau GATE 1, chốt trước khi sửa code). Khai triển theo hàng 1, công
thức (1.2):

det A(m) = (m + 1)·det[[m + 2, 0], [1, 3]] − 1·det[[2, 0], [2m, 3]] + 3·det[[2, m + 2], [2m, 1]]
= 3(m + 1)(m + 2) − 6 + 3(2 − 2m(m + 2))
= 3(m + 2)[(m + 1) − 2m] = 3(m + 2)(1 − m) = **−3m² − 3m + 6 = −3(m − 1)(m + 2)**.

Vậy A(m) khả nghịch ⇔ **m ≠ 1 và m ≠ −2**.
- m = 1: hàng 1 và hàng 3 cùng bằng (2, 1, 3), nên det = 0 theo T/c 4 (tr. 8); rank = 2.
- m = −2: hàng 1 − hàng 3 = (3, 0, 0) = 3/2 · hàng 2, một hàng là tổ hợp tuyến tính của các hàng khác, nên det = 0
  theo T/c 8; rank = 2.
- Khác ma trận cũ: det chỉ bậc 2 (m ở vị trí (1, 1) và (3, 1) cùng cột nên không bao giờ nhân với nhau) và cả hai
  nghiệm đều đơn.

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Với m ∈ {0, 1, 2, 3}: dₖ = det_laplace(A(m)) (đúng tuyệt đối vì ma trận nguyên).
2. Lập ma trận Vandermonde V với Vₖⱼ = mₖʲ (j = 0…3); giải V·c = d bằng c = inverse_gj(V)·d (dùng `matmul`).
   Làm tròn c về số nguyên gần nhất và kiểm tra |c − round(c)| < 1e-9.
3. Nghiệm nguyên: thử mọi ước r của hệ số khác 0 thấp nhất; p(r) = 0 thì r là nghiệm. Bội của nghiệm: lấy đạo hàm
   liên tiếp cho tới khi khác 0.
4. **Kiểm tra đủ nghiệm** (thêm sau GATE 1): tổng bội phải bằng bậc thật của đa thức. Nếu thiếu thì đa thức còn
   nghiệm không nguyên và chương trình phải báo, không được kết luận.
5. Kết luận khả nghịch ⇔ m ∉ {nghiệm}. Kiểm tra lại bằng `rank` và `inverse_gj` tại các giá trị m đặc biệt.

**Không cần hàm mới** trong `mlmath`; script [tim_m_kha_nghich.py](tim_m_kha_nghich.py) ghép các hàm Chương 1.

**Đáp án đối chiếu cho ma trận slide (chốt sau GATE 1, TRƯỚC khi sửa code):**

| # | Nguồn | Input | Kết quả kỳ vọng |
|---|---|---|---|
| 1 | Tính tay | det A(0), A(1), A(2), A(3) | 6, 0, −12, −30 |
| 2 | Tính tay | hệ số c₀…c₃ của det A(m) | (6, −3, −3, 0), tức −3m² − 3m + 6 |
| 3 | Thư viện oracle | `sympy.factor(det A(m))` (chỉ trong test) | −3(m − 1)(m + 2) |
| 4 | Tính tay | nghiệm | m = 1 (đơn, p′(1) = −9 ≠ 0), m = −2 (đơn, p′(−2) = 9 ≠ 0); tổng bội 2 = bậc |
| 5 | Tính chất | rank A(1), rank A(−2), rank A(0) | 2, 2, 3 |
| 6 | Tính chất | `inverse_gj(A(1))`, `inverse_gj(A(−2))` | `ValueError`; còn A(0) thì A(0)·A(0)⁻¹ = I |
| 7 | Biên (số học) | m = 1 + 10⁻⁹ | về toán khả nghịch, det = −3·10⁻⁹·(3 + 10⁻⁹) ≈ −9·10⁻⁹ |

Bảng đáp án cho ma trận cũ (det tại 0…3 là 2, 0, 4, 20; nghiệm kép m = 1) xem commit `b809aa7`; ma trận đó vẫn được
kiểm tra trong bài tự đặt về hệ phương trình.

## 4. Code (template T1)
- Prompt: [Ch1-07]. Không thêm hàm vào `mlmath`. Script [tim_m_kha_nghich.py](tim_m_kha_nghich.py) có `A_of(m)`,
  `det_poly_coeffs` (nội suy Vandermonde bằng `inverse_gj`), `poly_eval`, `poly_deriv`, `integer_roots`.
- So với hướng giải: đúng các bước. Bội của nghiệm tính bằng cách lấy đạo hàm liên tiếp cho tới khi khác 0.
- Sau GATE 1 ([Ch1-09]): `A_of` đổi theo slide, thêm `poly_degree` và bước kiểm tra đủ nghiệm; các hàm khác giữ nguyên.

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. det tại 4 điểm | `d = [[float(det_laplace(A_of(m)))] for m in ms]` |
| 2. Nội suy | `V[k][j] = m_k ** j`; `c = matmul(inverse_gj(V), d)`; kiểm tra gần số nguyên |
| 3. Nghiệm nguyên và bội | thử ước của hệ số khác 0 thấp nhất; `while poly_eval(cc, r) == 0: mult += 1; cc = poly_deriv(cc)` |
| 4. Đủ nghiệm | `sum(bội) == poly_degree(c)` |
| 5. Kiểm tra lại | `rank(A_of(m))`, `inverse_gj(A_of(m))` tại m = 1, −2, 0 |

Giải thích bằng lời:

Theo T/c 11 (slide tr. 9), A(m) khả nghịch khi và chỉ khi det A(m) ≠ 0, nên bài quy về tìm nghiệm của đa thức det A(m). Phần tự cài không có tính toán ký hiệu nên code dùng nội suy: mỗi phần tử của A(m) có bậc không quá 1 theo m, nên det A(m) là đa thức bậc không quá 3; tính det tại m = 0, 1, 2, 3 bằng det_laplace (chính xác với số nguyên) rồi giải hệ Vandermonde 4×4 để ra 4 hệ số. Kết quả là −3m² − 3m + 6 = −3(m − 1)(m + 2), trùng lời giải tay. Nghiệm nguyên được tìm bằng cách thử các ước của hệ số tự do, sau đó kiểm tra tổng bội bằng bậc để chắc không bỏ sót nghiệm phân số. Kết luận A(m) khả nghịch khi m ≠ 1 và m ≠ −2.

Câu tự kiểm tra và trả lời:
- Vì sao cần đúng 4 giá trị m để nội suy? Nếu ma trận 4×4 chứa m ở mọi phần tử đường chéo thì cần bao nhiêu?
  Trả lời: Mỗi số hạng của định thức là tích 3 phần tử, mỗi phần tử bậc không quá 1 theo m, nên định thức có bậc không quá 3, tức 4 hệ số và cần 4 điểm. Ma trận 4×4 có m ở cả 4 phần tử đường chéo thì định thức bậc không quá 4, cần 5 điểm.
- Vì sao so sánh `poly_eval(c, r) == 0` ở đây không vi phạm quy tắc “không so số thực bằng ==”?
  Trả lời: Hệ số c đã được làm tròn và kiểm tra là số nguyên, r cũng là số nguyên, nên poly_eval tính hoàn toàn bằng số nguyên của Python, không có sai số làm tròn.
- Với m = 1 + 10⁻⁹, ma trận có khả nghịch không? Vì sao `inverse_gj` vẫn chạy được?
  Trả lời: Có, vì det ≈ −9·10⁻⁹ ≠ 0. inverse_gj vẫn chạy vì các pivot là 2, 2 và khoảng 2,25·10⁻⁹, đều lớn hơn ngưỡng 3·10⁻¹². Tuy vậy A⁻¹ có phần tử cỡ 10⁹ và A·A⁻¹ lệch I khoảng 2·10⁻⁷, tức mất khoảng 9 chữ số chính xác.
- Vì sao định thức của ma trận slide chỉ bậc 2 dù m xuất hiện ở 3 phần tử?
  Trả lời: m nằm ở các vị trí (1, 1), (2, 2) và (3, 1). Mỗi số hạng của định thức lấy đúng một phần tử ở mỗi hàng và mỗi cột, mà (1, 1) và (3, 1) cùng cột 1 nên không bao giờ xuất hiện chung; một số hạng có nhiều nhất 2 thừa số chứa m.

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.tim_m_kha_nghich
det A(0) = 6
det A(1) = 0
det A(2) = -12
det A(3) = -30
He so c0..c3 = [6, -3, -3, 0] => det A(m) = -3m^2 - 3m + 6 = -3(m - 1)(m + 2)
Nghiem (gia tri, boi): [(-2, 1), (1, 1)]
Tong boi = 2, bac = 2: du nghiem
=> A(m) kha nghich khi m khong thuoc [-2, 1]
rank A(1) = 2
rank A(-2) = 2
rank A(0) = 3
inverse_gj(A(1)) bao suy bien (dung)
inverse_gj(A(-2)) bao suy bien (dung)
m = 1 + 1e-9: det_triangular = -9.00000075666334e-09 (ly thuyet -9.000000003e-09)
```
**Diễn giải:** A(m) khả nghịch ⇔ m ≠ 1 và m ≠ −2, khớp lời giải tay ở mục 2 và bảng đáp án. Hệ số c₃ = 0: nội suy
với 4 điểm vẫn đúng khi bậc thật nhỏ hơn 3. Tổng bội bằng bậc nên không còn nghiệm nào bị bỏ sót. Dòng cuối: về toán
học A(1 + 10⁻⁹) khả nghịch, det ≈ −9·10⁻⁹, sai số tương đối so với lý thuyết khoảng 8·10⁻⁸.

## 7. Test kết quả · GATE 4
- File: [../tests/test_bai_ch1.py](../tests/test_bai_ch1.py), 8 test cho bài này: đúng ma trận slide; det tại 4 điểm;
  hệ số khớp SymPy (`factor_list` ra −3·(m − 1)·(m + 2)); nghiệm kèm bội và tổng bội = bậc; rank và `inverse_gj` tại
  m = 1, −2, 0; m = 1 + 10⁻⁹; hàm tìm nghiệm báo thiếu khi có nghiệm 1/3; ma trận cũ vẫn ra nghiệm kép m = 1.
- `pytest chapters/ch1_linear_algebra`: **222 passed**; thử phá code: 0/25 sống sót.

## 8. Gỡ lỗi

| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| Test `assert sp.factor(d) == -3 * (m - 1) * (m + 2)` đỏ dù hai vế bằng nhau về toán | 7 (chạy test sau GATE 1) | SymPy tự nhân hằng số vào tổng: −3·(m − 1) thành 3 − 3m, nên vế phải không còn dạng tích để so cấu trúc với kết quả `factor` | 7 | So bằng `sp.factor_list(d) == (-3, [(m - 1, 1), (m + 2, 1)])`. Lỗi ở test (AI viết), không ở code |

## 9. Phản tư
- Bài “tìm m” thường giải bằng tay hoặc SymPy. Bước phân tích đề xuất cách làm chỉ bằng hàm tự cài (nội suy + định lý
  nghiệm hữu tỉ), dùng lại được `det_laplace` (chính xác với số nguyên) và `inverse_gj`.
- GATE 1 phát hiện đề bài dùng sai số liệu: đề cương không cho ma trận nên nhóm tự chọn, trong khi slide tr. 12 có
  ma trận cụ thể. Bài học: luôn đối chiếu slide trước khi chốt đề, không chỉ dựa vào đề cương.
- Định lý nghiệm hữu tỉ chỉ tìm được nghiệm nguyên khi chỉ thử ước của hệ số tự do. Với ma trận slide hệ số bậc cao
  nhất là −3, nghiệm có thể là phân số (p/3). Vì vậy thêm bước kiểm tra tổng bội bằng bậc để chương trình không kết
  luận thiếu nghiệm.
- **Còn chờ người:** GATE 3 (Quốc Trí phản biện trong PR).
