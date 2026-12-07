# Bài: Nhận dạng các dạng ma trận đặc biệt

**Chương:** 1 · **Loại:** cài đặt bắt buộc
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07], [Ch1-09]

## 1. Đề bài

> Hàm nhận dạng dạng ma trận: bậc thang, tam giác trên/dưới, chéo, đối xứng, Hermitian.

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** kiểm tra định nghĩa các dạng ma trận đặc biệt, Chương 1. Mỗi hàm trả về đúng/sai.
- **Định nghĩa:**
  - **Bậc thang** (cho ma trận m×n bất kỳ): (i) các hàng 0 nằm dưới cùng; (ii) phần tử khác 0 đầu tiên của mỗi hàng
    (pivot) nằm ở cột lệch phải so với pivot của hàng trên. Không yêu cầu pivot bằng 1.
  - **Tam giác trên:** ma trận vuông, mọi phần tử dưới đường chéo bằng 0 (aᵢⱼ = 0 khi i > j). **Tam giác dưới:**
    aᵢⱼ = 0 khi i < j.
  - **Chéo:** ma trận vuông, mọi phần tử ngoài đường chéo bằng 0. Ma trận chéo vừa là tam giác trên vừa là tam giác dưới.
  - **Đối xứng:** A = Aᵀ. **Hermitian:** A = Aᴴ, kéo theo đường chéo phải là số thực. Ma trận thực đối xứng là Hermitian.
- **Hai điểm phải chốt:**
  1. **Ma trận không vuông** có là “tam giác”, “đối xứng” không? Theo bài giảng các dạng này thuộc nhóm ma trận vuông.
     Đây là câu hỏi đúng/sai nên trả `False`, không báo lỗi.
  2. **Số thực:** 1e-15 có được coi là 0 không? Dùng ngưỡng tương đối tol·max|aᵢⱼ| như các hàm khử Gauss, để kết quả
     không phụ thuộc đơn vị.
- **Hay nhầm:** ma trận phức đối xứng (A = Aᵀ) **không** nhất thiết Hermitian, và ngược lại.
  Ví dụ [[1, 2j], [2j, 1]] đối xứng nhưng không Hermitian.

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Đối chiếu slide |
|---|---|---|---|
| Định nghĩa bậc thang không cần pivot = 1 | Có | Phân biệt bậc thang / bậc thang rút gọn | ✔ tr. 4, mục 1.1.2 a: chỉ 2 điều kiện (hàng 0 ở dưới; phần tử khác 0 đầu tiên của hàng trên nằm bên trái của hàng dưới), không đòi pivot = 1 |
| Tam giác, chéo, đối xứng chỉ cho ma trận vuông | Có | — | ✔ tr. 4, b1–b2: “Ma trận vuông A được gọi là đối xứng / tam giác trên …”; tr. 5, b3: chéo = vừa tam giác trên vừa tam giác dưới (đúng cách code cài `is_diagonal`) |
| Hermitian: đường chéo thực | Có | aᵢᵢ = conj(aᵢᵢ) ⇔ aᵢᵢ thực | ✔ tr. 4, b1: Hermitian nếu Aᴴ = A; slide không nói riêng về đường chéo, đó là hệ quả (i = j) |
| Ví dụ của slide | — | — | ✘ tr. 4, VD 2 có 4 ma trận A, B, C, D mà hồ sơ chưa dùng → thêm dòng 16–19 vào bảng đáp án |

*Cột “Đối chiếu slide” do Claude Code soát theo yêu cầu của Khang ngày 06/12/2026 ([Ch1-09]), nguồn
`Math_for_ML_chapter1,2.pdf`; Khang mở đúng trang ghi trong cột để xác nhận.*

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. Mọi hàm: `A = _as_matrix(A)`; thr = tol·max|aᵢⱼ| (ma trận 0 thì thr = 0 và |0| ≤ 0 vẫn đúng).
2. Tam giác trên: A vuông; duyệt mọi (i, j) với i > j, có |aᵢⱼ| > thr thì `False`. Tam giác dưới: tương tự với i < j.
3. Chéo: là tam giác trên **và** tam giác dưới (dùng lại 2 hàm trên).
4. Đối xứng: A vuông; mọi i < j có |aᵢⱼ − aⱼᵢ| ≤ thr. Hermitian: A vuông; mọi i ≤ j có |aᵢⱼ − conj(aⱼᵢ)| ≤ thr
   (i = j kiểm tra phần ảo của đường chéo).
5. Bậc thang: với mỗi hàng tìm chỉ số pivot (cột đầu tiên |aᵢⱼ| > thr, hàng 0 thì không có). Duyệt từ trên xuống:
   đã gặp hàng 0 mà sau đó còn hàng khác 0 thì `False`; pivot hàng sau phải lớn hơn ngặt pivot hàng trước.

**Hàm:** `is_row_echelon`, `is_upper_triangular`, `is_lower_triangular`, `is_diagonal`, `is_symmetric`, `is_hermitian`,
tham số `tol=1e-12`. Spec: [spec.md](../spec.md). **Độ phức tạp:** O(m·n).

**Đáp án đối chiếu (chốt TRƯỚC khi có code)** — ký hiệu Đ = đúng, S = sai; cột theo thứ tự
bậc thang / tam giác trên / tam giác dưới / chéo / đối xứng / Hermitian:

| # | Ma trận | BT | TGT | TGD | Chéo | ĐX | Herm |
|---|---|---|---|---|---|---|---|
| 1 | I₃ | Đ | Đ | Đ | Đ | Đ | Đ |
| 2 | [[1, 2, 3], [0, 4, 5], [0, 0, 6]] | Đ | Đ | S | S | S | S |
| 3 | [[1, 0, 0], [2, 3, 0], [4, 5, 6]] | S | S | Đ | S | S | S |
| 4 | [[1, 2, 0, 1, 3], [0, 0, 1, 1, 1], [0, 0, 0, 0, 0]] (3×5) | Đ | S | S | S | S | S |
| 5 | [[0, 1], [1, 0]] | S | S | S | S | Đ | Đ |
| 6 | [[2, 1−1j], [1+1j, 3]] | S | S | S | S | S | Đ |
| 7 | [[1, 2j], [2j, 1]] | S | S | S | S | Đ | S |
| 8 | [[1j, 0], [0, 2]] | Đ | Đ | Đ | Đ | Đ | S |
| 9 | ma trận 0 shape (3, 3) | Đ | Đ | Đ | Đ | Đ | Đ |
| 10 | [[1, 2], [0, 0], [0, 3]] (hàng 0 nằm giữa) | S | — | — | — | — | — |
| 11 | [[1, 1e-15], [0, 1]] với `tol` mặc định / với `tol=0` | — | — | Đ / S | — | — | — |
| 12 | ma trận 0 shape (2, 3) | Đ | S | S | S | S | S |

Thêm: (13) oracle `np.allclose` với `np.triu`, `np.tril`, `np.diag`, `.T`, `.conj().T` trên ma trận ngẫu nhiên
có/không có cấu trúc; (14) vector 1 chiều → `ValueError`; (15) không sửa input.

**Thêm sau GATE 1: VD 2 của slide (tr. 4), chỉ xét cột bậc thang, đáp án suy trực tiếp từ 2 điều kiện của slide:**

| # | Ma trận | BT | Lý do |
|---|---|---|---|
| 16 | A = [[1, 2, 3, 0], [0, 3, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]] | S | hàng 3 có phần tử khác 0 đầu tiên ở cột 1, không nằm bên phải cột 2 của hàng 2 (sai điều kiện b) |
| 17 | B = [[1, 0, 0, 0], [0, 3, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]] | S | hàng 0 (hàng 3) nằm trên hàng khác 0 (hàng 4) (sai điều kiện a) |
| 18 | C = [[2, 0, 1], [0, −1, 9], [0, 0, 4], [0, 0, 0]] | Đ | cột đầu khác 0 lần lượt 1, 2, 3; hàng 0 ở cuối |
| 19 | D = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 5]] | Đ | cột đầu khác 0 lần lượt 1, 2, 4 |

## 4. Code (template T1)
- Prompt: [Ch1-07]. Hàm trong `mlmath/ch1.py`: `is_row_echelon`, `is_upper_triangular`, `is_lower_triangular`,
  `is_diagonal`, `is_symmetric`, `is_hermitian`, hàm phụ `_is_square`, `_leading_index`.
- Script: [nhan_dang_ma_tran.py](nhan_dang_ma_tran.py) in bảng 11 ma trận × 6 dạng.
- So với hướng giải: đúng 5 bước; `is_diagonal` dùng lại hai hàm tam giác.

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. Ngưỡng | `thr = _threshold(A, tol)` (dùng chung với các hàm khử Gauss) |
| 2. Tam giác | `if not _is_square(A): return False`; vòng `for j in range(i)` (dưới đường chéo) hoặc `range(i + 1, n)` (trên) |
| 3. Chéo | `return is_upper_triangular(A, tol) and is_lower_triangular(A, tol)` |
| 4. Đối xứng / Hermitian | `abs(A[i, j] - A[j, i]) > thr` / `abs(A[i, j] - np.conj(A[j, i])) > thr`, Hermitian duyệt cả j = i |
| 5. Bậc thang | `_leading_index` tìm pivot; `if seen_zero_row or lead <= prev: return False` |

Giải thích bằng lời:

Các hàm kiểm tra trực tiếp định nghĩa ở slide tr. 4–5, so với ngưỡng tương đối thay vì so bằng 0. Tam giác trên kiểm tra mọi phần tử dưới đường chéo, tam giác dưới kiểm tra phía trên, còn ma trận chéo là ma trận vừa tam giác trên vừa tam giác dưới, đúng như slide định nghĩa. Đối xứng so aᵢⱼ với aⱼᵢ, Hermitian so aᵢⱼ với liên hợp của aⱼᵢ. Các dạng này chỉ định nghĩa cho ma trận vuông nên ma trận không vuông trả về False. Bậc thang kiểm tra hai điều kiện của slide: hàng 0 phải nằm dưới cùng, và phần tử khác 0 đầu tiên của hàng dưới phải nằm bên phải của hàng trên. Bốn ma trận VD 2 của slide cho đúng kết quả: A và B không phải bậc thang, C và D là bậc thang.

Câu tự kiểm tra và trả lời:
- Vì sao `is_hermitian` duyệt `range(i, n)` (gồm đường chéo) còn `is_symmetric` chỉ cần `range(i + 1, n)`?
  Trả lời: Hermitian đòi aᵢᵢ bằng liên hợp của chính nó, tức đường chéo phải là số thực, nên phải xét cả i = j. Với đối xứng thì aᵢᵢ = aᵢᵢ luôn đúng nên chỉ cần xét j > i.
- Ma trận [[1, 2], [0, 0], [0, 3]] sai điều kiện nào của dạng bậc thang? Dòng code nào bắt điều đó?
  Trả lời: Hàng 0 nằm trên hàng khác 0, sai điều kiện thứ nhất của slide. Code bắt bằng biến seen_zero_row trong dòng if seen_zero_row or lead <= prev. Lỗi giả bỏ điều kiện này (M18) chỉ bị 1 test bắt, đây là chỗ nên thêm test.
- Ma trận 0 shape (2, 3) có phải bậc thang không? Có phải tam giác trên không? Vì sao?
  Trả lời: Là bậc thang, vì không có hàng nào khác 0 nên cả hai điều kiện đều thỏa. Không phải tam giác trên vì slide chỉ định nghĩa ma trận tam giác cho ma trận vuông.

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.nhan_dang_ma_tran
Ma tran             BT   TGT   TGD  Cheo    DX  Herm
I3                   D     D     D     D     D     D
tam giac tren        D     D     S     S     S     S
tam giac duoi        S     S     D     S     S     S
bac thang 3x5        D     S     S     S     S     S
[[0,1],[1,0]]        S     S     S     S     D     D
Hermitian            S     S     S     S     S     D
doi xung phuc        S     S     S     S     D     S
cheo phuc            D     D     D     D     D     S
0 (3x3)              D     D     D     D     D     D
hang 0 o giua        S     S     S     S     S     S
0 (2x3)              D     S     S     S     S     S
slide VD2 A          S     S     S     S     S     S
slide VD2 B          S     S     D     S     S     S
slide VD2 C          D     S     S     S     S     S
slide VD2 D          D     S     S     S     S     S
[[1, 1e-15], [0, 1]] tam giac duoi: tol mac dinh -> True | tol=0 -> False
```
Bốn ma trận VD 2 của slide: cột BT khớp đáp án 16–19 (A, B không bậc thang; C, D bậc thang). B của slide còn là tam
giác dưới (mọi phần tử phía trên đường chéo bằng 0), đúng theo định nghĩa ở tr. 4.
**Diễn giải:** bảng khớp từng ô với bảng đáp án mục 3. Hai cặp đáng chú ý: ma trận phức [[1, 2j], [2j, 1]] đối xứng
nhưng không Hermitian; ma trận chéo [[1j, 0], [0, 2]] là chéo, đối xứng nhưng không Hermitian vì đường chéo không thực.

## 7. Test kết quả · GATE 4
- File: [../tests/test_nhan_dang.py](../tests/test_nhan_dang.py), 32 test (thêm 4 test VD 2 của slide sau GATE 1):
  bảng tính tay (10 ma trận), biên, oracle
  `np.triu`/`np.tril`/`np.diag`/`.T`/`.conj().T`, dạng bậc thang của SymPy (`echelon_form`), lỗi, không sửa input, test tĩnh.
- Thử phá code: M15–M18 đều bị bắt. **Điểm yếu:** M18 (bỏ điều kiện “hàng 0 nằm giữa”) chỉ bị đúng 1 test bắt.

## 8. Gỡ lỗi
Không có lỗi ở bước này.

## 9. Phản tư
- Bước phân tích chốt sớm hai quyết định (ma trận không vuông trả `False`; ngưỡng tương đối), nên code và test không
  phải sửa lại.
- Bảng đáp án dạng “ma trận × dạng” buộc phải nghĩ tới các ô ít gặp (đối xứng nhưng không Hermitian), là chỗ dễ sai nhất
  khi làm với số phức.
- **Còn chờ người:** GATE 3 (Quốc Trí phản biện trong PR). T0, T0b, T1 do cùng một phiên AI làm liên tiếp nên cổng này phải làm kỹ. GATE 1 đã đối chiếu slide ([Ch1-09]).
