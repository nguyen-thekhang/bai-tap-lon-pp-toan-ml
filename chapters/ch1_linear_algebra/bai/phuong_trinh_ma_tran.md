# Bài: Phương trình ma trận (X − A)·Aᵀ = B và lũy thừa ma trận đường chéo

**Chương:** 1 · **Loại:** đề mẫu bài giảng (slide Chương 1, tr. 12, Vd 2 và Vd 4)
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07], [Ch1-09]

## 1. Đề bài

> Vd 2 (Bt): Với ma trận A, B trong Vd 1, hãy tìm ma trận X sao cho (X − A)·Aᵀ = B, trong đó
> A = [[−1, 0, 1, −1], [2, 1, −3, 4], [1, 2, −2, 8], [−2, 0, 2, 1]], B = [[1, 1, 1, 1], [2, 2, 3, 5], [3, 3, 4, 5], [1, 1, 1, 2]].
> Vd 4 (Bt): Cho A là ma trận đường chéo. Tìm Aᵏ.
> (slide `Math_for_ML_chapter1,2.pdf`, tr. 12)

Lúc đầu đề cương không cho số liệu nên nhóm dùng các ví dụ nhỏ (a), (b), (c) dưới đây. GATE 1 đối chiếu slide thấy
Vd 2 có số liệu cụ thể nên thêm câu (s) theo slide làm đề chính; (a), (b) giữ lại vì tính tay được để kiểm tra,
(c) là một trường hợp cụ thể của Vd 4 (slide không cho số).

> (s) A, B của Vd 1 (4×4). (a) A = [[1, 2], [3, 5]], B = [[1, 0], [2, 1]].
> (b) A là ma trận đề mẫu [[1, 2, −1], [1, 2, 1], [2, 3, 0]], B = I₃. (c) D = diag(2, −1, 3), tính D⁵.

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** phương trình ma trận tuyến tính và lũy thừa ma trận, Chương 1.
- **Biến đổi:** nếu A khả nghịch thì Aᵀ khả nghịch và (Aᵀ)⁻¹ = (A⁻¹)ᵀ. Nhân **bên phải** hai vế với (Aᵀ)⁻¹:
  (X − A)·Aᵀ·(Aᵀ)⁻¹ = B·(Aᵀ)⁻¹ ⇒ **X = A + B·(Aᵀ)⁻¹**.
- **Hay nhầm:** phép nhân ma trận không giao hoán, nên phải nhân (Aᵀ)⁻¹ **bên phải** (không phải bên trái) và giữ đúng
  thứ tự B·(Aᵀ)⁻¹. Viết thành (Aᵀ)⁻¹·B là sai.
- **Shape:** ~~A n×n; B và X cùng shape m×n (B không cần vuông).~~ **Sai, sửa ở bước 4 (xem mục 8):** X − A chỉ xác
  định khi X cùng cỡ với A, nên X là n×n và B = (X − A)·Aᵀ cũng **phải là n×n**. Nghiệm duy nhất khi A khả nghịch.
  A suy biến thì phương trình vô nghiệm hoặc vô số nghiệm; bài này chỉ xét trường hợp khả nghịch và báo lỗi nếu không.
- **Lũy thừa ma trận chéo:** D = diag(d₁, …, dₙ) thì Dᵏ = diag(d₁ᵏ, …, dₙᵏ) (chứng minh quy nạp: tích hai ma trận chéo
  là ma trận chéo của tích từng phần tử).

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Đối chiếu slide |
|---|---|---|---|
| X = A + B·(Aᵀ)⁻¹ | Có | Thế lại vào phương trình (bảng đáp án) | Slide chỉ ra đề, không giải. Phép biến đổi dùng định nghĩa nghịch đảo (tr. 6, mục 1.1.4) và phép nhân không giao hoán (tr. 6, Chú ý b) |
| (Aᵀ)⁻¹ = (A⁻¹)ᵀ | Có | (A⁻¹)ᵀ·Aᵀ = (A·A⁻¹)ᵀ = I | ✔ suy từ tr. 6, T/c 3: (A·B)ᵀ = Bᵀ·Aᵀ |
| Dᵏ = diag(dᵢᵏ) | Có | Tính tay | ✔ tr. 12, Vd 4 (slide không cho số); Aᵏ là tích k nhân tử A (tr. 6, Chú ý c) |
| Số liệu đề | Nhóm tự chọn | — | ✘ **tr. 12, Vd 2 dùng A, B 4×4 của Vd 1** → thêm câu (s) |
| B phải n×n (sau khi sửa ở mục 8) | — | — | ✔ khớp: B của slide là 4×4, cùng cỡ A |

*Cột “Đối chiếu slide” do Claude Code soát theo yêu cầu của Khang ngày 06/12/2026 ([Ch1-09]), nguồn
`Math_for_ML_chapter1,2.pdf`; Khang mở đúng trang ghi trong cột để xác nhận.*

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Kiểm tra shape: A vuông n×n, B **cùng shape (n, n)** (sửa ở bước 4, ban đầu ghi “số cột của B bằng n”).
2. At = transpose(A); At_inv = inverse_gj(At) (A suy biến thì `inverse_gj` báo `ValueError`).
3. X = add(A, matmul(B, At_inv)).
4. Kiểm tra: R = matmul(add(X, −A), At) phải bằng B.
5. Dᵏ: `matrix_power(D, k)`, so với diag(dᵢᵏ) tính tay.

**Không cần hàm mới** trong `mlmath`; script [phuong_trinh_ma_tran.py](phuong_trinh_ma_tran.py) có hàm `solve_X(A, B)`.

**Tính tay (a):** Aᵀ = [[1, 3], [2, 5]], det Aᵀ = −1, (Aᵀ)⁻¹ = [[−5, 3], [2, −1]].
B·(Aᵀ)⁻¹ = [[−5, 3], [−8, 5]] ⇒ X = [[−4, 5], [−5, 10]].
Thế lại: X − A = [[−5, 3], [−8, 5]]; (X − A)·Aᵀ = [[−5 + 6, −15 + 15], [−8 + 10, −24 + 25]] = [[1, 0], [2, 1]] = B. ✓

**Tính tay (b):** B = I nên X = A + (A⁻¹)ᵀ. Từ bài nghịch đảo, A⁻¹ = ½·[[−3, −3, 4], [2, 2, −2], [−1, 1, 0]], nên
X = [[−0,5, 3, −1,5], [−0,5, 3, 1,5], [4, 2, 0]].

**Câu (s) theo slide (làm sau GATE 1, chốt trước khi chạy code):**
- A khả nghịch: hàng 4 − 2·hàng 1 = (0, 0, 0, 3) (det không đổi, T/c 8), khai triển theo hàng 4:
  det A = 3·det[[−1, 0, 1], [2, 1, −3], [1, 2, −2]] = 3·(−1) = **−3 ≠ 0**. Vậy phương trình có nghiệm duy nhất.
- B có cột 1 và cột 2 giống nhau nên det B = 0 (T/c 4). Điều này không ảnh hưởng: chỉ cần A khả nghịch. Hệ quả là
  X − A = B·(Aᵀ)⁻¹ cũng suy biến.
- Nghiệm (SymPy với số hữu tỉ, chỉ dùng làm oracle trong test):
  X = [[−14/3, 2/3, −2, −4/3], [−25/3, −5/3, −11, 13/3], [−35/3, 5/3, −12, 23/3], [−7, −1, −2, 1]].
  Kiểm tra bằng thế lại: (X − A)·Aᵀ = B đúng tuyệt đối với số hữu tỉ.

**Đáp án đối chiếu (chốt TRƯỚC khi có code; dòng 9–10 thêm sau GATE 1):**

| # | Nguồn | Input | Kết quả kỳ vọng |
|---|---|---|---|
| 1 | Tính tay | (a) | X = [[−4, 5], [−5, 10]] |
| 2 | Tính tay | (b) | X = [[−0,5, 3, −1,5], [−0,5, 3, 1,5], [4, 2, 0]] |
| 3 | Thư viện oracle | A 4×4 ngẫu nhiên, B 4×4 ngẫu nhiên *(ban đầu ghi B 3×4, sửa ở bước 4)* | X bằng A + B·`np.linalg.inv`(Aᵀ), sai số 1e-8 |
| 4 | Tính chất | mọi trường hợp | (X − A)·Aᵀ = B |
| 5 | Tính tay | D⁵ với D = diag(2, −1, 3) | diag(32, −1, 243) |
| 6 | Biên | D⁰; diag có phần tử 0 | I; phần tử 0 giữ 0 |
| 7 | Lỗi | A = [[1, 2], [2, 4]] (suy biến) | `ValueError` |
| 8 | Lỗi | B khác shape (n, n), ví dụ B 3×2 với A 2×2 *(sửa ở bước 4)* | `ValueError` |
| 9 | Tính tay + oracle SymPy | (s) A, B của slide | det A = −3; X như trên, sai số 1e-12; thế lại sai số < 1e-12 |
| 10 | Tính chất | (s) | det B = 0 nhưng vẫn giải được vì chỉ cần A khả nghịch |

## 4. Code (template T1)
- Prompt: [Ch1-07]. Không thêm hàm vào `mlmath`. Script [phuong_trinh_ma_tran.py](phuong_trinh_ma_tran.py) có
  `solve_X(A, B)` và `residual(X, A, B)`.
- Khi ghép `add(A, matmul(B, At_inv))` thì thấy `add` đòi hai ma trận cùng shape, tức B·(Aᵀ)⁻¹ phải là n×n, nên B phải
  là n×n. Phần phân tích ban đầu ghi sai (xem mục 8); đã sửa mục 2, 3 và kiểm tra shape trong `solve_X` theo B (n, n).

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. Kiểm tra shape | `A` vuông; `if B.shape != A.shape: raise ValueError(...)` |
| 2. (Aᵀ)⁻¹ | `At_inv = inverse_gj(transpose(A))` (suy biến thì `ValueError`) |
| 3. X | `return add(A, matmul(B, At_inv))`: nhân (Aᵀ)⁻¹ bên **phải** |
| 4. Thế lại | `residual`: `max |(X − A)·Aᵀ − B|` |
| 5. Dᵏ | `matrix_power(D, 5)` |

Giải thích bằng lời:

Nhân bên phải hai vế của (X − A)·Aᵀ = B với (Aᵀ)⁻¹ được X − A = B·(Aᵀ)⁻¹, suy ra X = A + B·(Aᵀ)⁻¹. Phải nhân bên phải vì phép nhân ma trận không giao hoán. Điều kiện là A khả nghịch, khi đó Aᵀ cũng khả nghịch và (Aᵀ)⁻¹ = (A⁻¹)ᵀ. Code tính (Aᵀ)⁻¹ bằng inverse_gj, nhân với B bằng matmul, cộng A bằng add, rồi thế ngược vào phương trình để kiểm tra. Với A, B của slide (tr. 12), det A = −3 nên phương trình có nghiệm duy nhất; B có hai cột bằng nhau nhưng không ảnh hưởng vì chỉ cần A khả nghịch. Phần Dᵏ dùng matrix_power và so với diag(dᵢᵏ).

Câu tự kiểm tra và trả lời:
- Vì sao X − A buộc X cùng cỡ A? Từ đó suy ra shape của B thế nào?
  Trả lời: Phép trừ X − A chỉ xác định khi X cùng cỡ A, tức X là n×n. Khi đó B = (X − A)·Aᵀ là tích hai ma trận n×n nên B cũng phải là n×n. B của slide là 4×4, khớp với điều này.
- Nếu viết `matmul(At_inv, B)` thì sai ở đâu? Với ma trận nào thì lỗi đó không lộ ra?
  Trả lời: Viết matmul(At_inv, B) là tính (Aᵀ)⁻¹·B, nói chung khác B·(Aᵀ)⁻¹. Lỗi này không lộ ra khi B giao hoán với (Aᵀ)⁻¹, chẳng hạn B = I như câu (b). Câu (a) và câu (s) theo slide sẽ bắt được.
- Vì sao Dᵏ của ma trận chéo chỉ là lũy thừa từng phần tử đường chéo?
  Trả lời: Tích hai ma trận chéo là ma trận chéo có phần tử đường chéo là tích từng cặp. Quy nạp theo k được Dᵏ = diag(d₁ᵏ, …, dₙᵏ).

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.phuong_trinh_ma_tran
(s) Slide Vd 2: det A = -3.0 | det B = 0.0 (B suy bien van giai duoc, chi can A kha nghich)
    X =
 [[ -4.6667   0.6667  -2.      -1.3333]
 [ -8.3333  -1.6667 -11.       4.3333]
 [-11.6667   1.6667 -12.       7.6667]
 [ -7.      -1.      -2.       1.    ]]
    3X =
 [[-14.   2.  -6.  -4.]
 [-25.  -5. -33.  13.]
 [-35.   5. -36.  23.]
 [-21.  -3.  -6.   3.]]
    sai so the lai = 3.552713678800501e-15
(a) X =
 [[-4.  5.]
 [-5. 10.]]
    sai so the lai = 0.0
(b) X =
 [[-0.5  3.  -1.5]
 [-0.5  3.   1.5]
 [ 4.   2.   0. ]]
    sai so the lai = 0.0
(c) D^5 =
 [[ 32   0   0]
 [  0  -1   0]
 [  0   0 243]]
A suy bien: A suy biến (không khả nghịch): cột 1 không còn pivot khác 0
```
**Diễn giải:** câu (s) của slide: 3X ra đúng các số nguyên của đáp án SymPy (X có mẫu số 3 vì det A = −3), sai số
thế lại 3,6·10⁻¹⁵. B suy biến nhưng vẫn giải được vì công thức chỉ cần (Aᵀ)⁻¹. (a), (b) khớp tính tay ở mục 3, sai
số thế lại bằng 0. D⁵ = diag(32, −1, 243). A suy biến thì `inverse_gj` báo lỗi, đúng với việc phương trình không có
nghiệm duy nhất.

## 7. Test kết quả · GATE 4
- File: [../tests/test_bai_ch1.py](../tests/test_bai_ch1.py), 8 test cho bài này: (s) theo slide so với SymPy (số
  hữu tỉ) và thế lại; (a), (b) tính tay; 3 cặp A, B ngẫu nhiên 4×4 so với `np.linalg.inv` và thế lại; lỗi suy biến và
  B sai shape; Dᵏ (k = 5, có phần tử 0, k = 0).
- `pytest chapters/ch1_linear_algebra`: **222 passed**.

## 8. Gỡ lỗi

| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| Phân tích ghi “B và X cùng shape m×n (B không cần vuông)”; bảng đáp án có dòng “A 4×4, B 3×4” | 4 (viết code), khi ghép `add(A, ·)` | Bước T0 suy shape từ vế phải B·(Aᵀ)⁻¹ mà quên vế trái X − A buộc X cùng cỡ A | 2 và 3 | Sửa mục 2, 3 (giữ dòng sai có gạch ngang và ghi chú); `solve_X` kiểm tra `B.shape == A.shape`; thêm test B 3×2 báo lỗi |

## 9. Phản tư
- **AI sai ở bước phân tích** về shape, một lỗi nhỏ nhưng đúng loại rủi ro R2 (nhầm chiều ma trận). Nếu không sửa, bảng
  đáp án sẽ có một test (B 3×4) không thể chạy, hoặc tệ hơn, code được “nới” cho khớp test sai.
- Lỗi được phát hiện vì code dùng `add` tự cài, vốn **từ chối broadcasting**. Với `A + ...` của NumPy, một số shape sai
  vẫn có thể chạy qua.
- Bài học cho RULES: khi phân tích shape, kiểm tra **mọi** phép toán trong phương trình (cả vế trái), không chỉ phép
  toán cuối cùng. Ghi ở [Ch1-07].
- GATE 1 phát hiện slide có số liệu cụ thể cho Vd 2 (A, B 4×4 của Vd 1); đã thêm câu (s). Shape của slide (B 4×4)
  xác nhận lại kết luận sửa ở mục 8: B phải n×n.
- **Còn chờ người:** GATE 3 (Quốc Trí phản biện trong PR). T0, T0b, T1 do cùng một phiên AI làm liên tiếp
  nên cổng này phải làm kỹ.
