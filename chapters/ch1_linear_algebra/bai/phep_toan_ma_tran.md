# Bài: Phép toán ma trận tự viết (chuyển vị, chuyển vị liên hợp, cộng, lũy thừa)

**Chương:** 1 · **Loại:** cài đặt bắt buộc
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07], [Ch1-09]

## 1. Đề bài

> Phép toán ma trận tự viết (bản tự cài không dùng `@` hay `np.dot`, chỉ dùng để đối chiếu): chuyển vị, chuyển vị
> liên hợp, cộng, nhân theo công thức c_ij = Σ a_ik·b_kj, lũy thừa Aᵏ.

Phép nhân (`matmul`) đã làm ở pilot. Bài này làm 4 phép còn lại.

## 2. AI phân tích bài toán (template T0) · GATE 1

**AI trả lời (tóm tắt):**
- **Dạng toán:** phép toán trên ma trận, Chương 1 (định nghĩa và tính chất).
- **Công thức và shape:**
  - Aᵀ: A shape (m, n) → Aᵀ shape (n, m), (Aᵀ)ⱼᵢ = aᵢⱼ.
  - Aᴴ = conj(Aᵀ), shape (n, m). Với ma trận thực, Aᴴ = Aᵀ.
  - A + B: chỉ định nghĩa khi A, B **cùng shape** (m, n); (A + B)ᵢⱼ = aᵢⱼ + bᵢⱼ.
  - Aᵏ: chỉ định nghĩa cho A **vuông**; A⁰ = I theo quy ước; Aᵏ = A·Aᵏ⁻¹.
- **Tính chất dùng để kiểm tra:** (Aᵀ)ᵀ = A; (AB)ᵀ = BᵀAᵀ (đảo thứ tự); (Aᴴ)ᴴ = A; A + B = B + A;
  A^{p+q} = A^p·A^q; Aᵏ của ma trận đường chéo là lũy thừa từng phần tử đường chéo.
- **Rủi ro:** NumPy tự **broadcasting** khi cộng hai mảng khác shape (ví dụ (2, 3) + (1, 3) vẫn chạy), trong khi về
  mặt toán học phép cộng không xác định. Hàm tự viết phải chặn trường hợp này (rủi ro R2).
- **Suy đoán (đề không nói):** k âm có nhận không (cần A⁻¹)? k là số thực? Đề ghi “lũy thừa Aᵏ” nên chỉ nhận k nguyên
  ≥ 0, k âm báo lỗi. Kiểu dữ liệu đầu ra: giữ kiểu của input để ma trận nguyên cho kết quả chính xác.

**Nhóm đối chiếu với bài giảng:**

| Ý | AI nói | Kiểm tra độc lập | Đối chiếu slide |
|---|---|---|---|
| Aᵀ, Aᴴ: shape n×m, bⱼᵢ = aᵢⱼ (liên hợp với Aᴴ) | Có | — | ✔ tr. 3, mục 1.1.1; tr. 4, Chú ý (2): A thực thì Aᴴ = Aᵀ |
| (AB)ᵀ = BᵀAᵀ | Có | Tính tay 2×2 ở bảng đáp án | ✔ tr. 6, T/c 3 (cùng (Aᵀ)ᵀ = A, (A + B)ᵀ = Aᵀ + Bᵀ) |
| A⁰ = I | Quy ước | Chuẩn trong giáo trình đại số tuyến tính | Slide chỉ định nghĩa Aᵏ là tích k nhân tử A (tr. 6, Chú ý c), không nói k = 0. A⁰ = I là quy ước nhóm chọn |
| Cộng chỉ khi cùng cỡ | Có | Định nghĩa | ✔ tr. 5, mục 1.1.3 a: “phép cộng và phép trừ các ma trận cùng cấp” |
| Ví dụ của slide | — | — | ✘ tr. 3 vd 1 (chuyển vị, chuyển vị liên hợp) và tr. 5 VD 3 (3A − 2B) chưa dùng → thêm dòng 13–15 |

*Cột “Đối chiếu slide” do Claude Code soát theo yêu cầu của Khang ngày 06/12/2026 ([Ch1-09]), nguồn
`Math_for_ML_chapter1,2.pdf`; Khang mở đúng trang ghi trong cột để xác nhận.*

## 3. Hướng giải (template T0b) · GATE 2

**Các bước giải:**
1. `transpose`: kiểm tra 2 chiều; tạo B shape (n, m) cùng dtype; hai vòng lặp gán B[j, i] = A[i, j].
2. `conj_transpose`: B = transpose(A), rồi lấy liên hợp từng phần tử (`np.conj`, phép toán phần tử được phép).
3. `add`: kiểm tra 2 chiều và **cùng shape**, nếu khác thì `ValueError`; hai vòng lặp c_ij = a_ij + b_ij.
4. `matrix_power`: kiểm tra vuông và k nguyên ≥ 0; R = I, P = A; trong khi k > 0: nếu k lẻ thì R = R·P;
   P = P·P; k = k // 2 (bình phương liên tiếp, mọi phép nhân dùng `matmul`).

**Hàm:** `transpose(A)`, `conj_transpose(A)`, `add(A, B)`, `matrix_power(A, k)` trong `mlmath/ch1.py`.
Không dùng `.T`, `np.transpose`, `@`, `np.linalg.matrix_power`. Spec: [spec.md](../spec.md#spec-transpose-conj_transpose-add-matrix_power).
**Độ phức tạp:** chuyển vị, cộng O(m·n); lũy thừa O(n³·log k) thay vì O(n³·k).

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**

| # | Nguồn | Input | Kết quả kỳ vọng |
|---|---|---|---|
| 1 | Tính tay | transpose([[1, 2, 3], [4, 5, 6]]) | [[1, 4], [2, 5], [3, 6]] |
| 2 | Tính tay | conj_transpose([[1+2j, 3], [4j, 5−1j]]) | [[1−2j, −4j], [3, 5+1j]] |
| 3 | Tính tay | add([[1, 2], [3, 4]], [[10, 20], [30, 40]]) | [[11, 22], [33, 44]] |
| 4 | Tính tay | matrix_power([[1, 1], [1, 0]], 10) | [[89, 55], [55, 34]] (số Fibonacci F₁₁, F₁₀, F₉) |
| 5 | Thư viện oracle | ma trận ngẫu nhiên, k = 0…7 | bằng `np.linalg.matrix_power`; transpose bằng `.T` |
| 6 | Tính chất | ma trận ngẫu nhiên | (Aᵀ)ᵀ = A; (AB)ᵀ = BᵀAᵀ; (Aᴴ)ᴴ = A; A + B = B + A; A⁵ = A²·A³ |
| 7 | Biên | matrix_power(A, 0); matrix_power(A, 1) | I; A |
| 8 | Biên | transpose của ma trận rỗng shape (0, 3) | shape (3, 0) |
| 9 | Biên | matrix_power([[2]], 40) với số nguyên | 2⁴⁰ = 1 099 511 627 776, đúng tuyệt đối, kiểu int |
| 10 | Lỗi | add((2, 3), (3, 2)); add((2, 3), (1, 3)) | `ValueError` (không broadcasting) |
| 11 | Lỗi | matrix_power ma trận 2×3; k = −1; k = 2.5; transpose vector 1 chiều | `ValueError` |
| 12 | Không sửa input | mọi hàm | A, B giữ nguyên |
| 13 | Slide tr. 3, vd 1 *(thêm sau GATE 1)* | transpose([[−1, 0], [3, −6], [4, 9]]) | [[−1, 3, 4], [0, −6, 9]] (đáp án in trong slide) |
| 14 | Slide tr. 3, vd 1 *(thêm sau GATE 1)* | conj_transpose([[−1+2i, 0], [3, 6−3i], [4+i, 9−4i]]) | [[−1−2i, 3, 4−i], [0, 6+3i, 9+4i]] (đáp án in trong slide) |
| 15 | Tính tay, slide tr. 5, VD 3 *(thêm sau GATE 1)* | 3·[[1, 0, −2], [2, 3, −1]] − 2·[[3, −4, 2], [−5, 1, 5]] bằng `add` | [[3, 0, −6], [6, 9, −3]] + [[−6, 8, −4], [10, −2, −10]] = [[−3, 8, −10], [16, 7, −13]] |

## 4. Code (template T1)
- Prompt: [Ch1-07]. Hàm trong `mlmath/ch1.py`: `transpose`, `conj_transpose`, `add`, `matrix_power`.
- Script giải bài: [phep_toan_ma_tran.py](phep_toan_ma_tran.py).
- So với hướng giải: đúng 4 bước. Thêm một chi tiết lúc viết code: chỉ bình phương P **khi còn bit** (`if e > 0`).
  Nếu bình phương cả ở bước cuối thì kết quả vẫn đúng, nhưng có một phép nhân thừa và với số nguyên có thể tràn
  int64 (ví dụ [[2]]⁶² thì P thừa bằng 2⁶⁴).

## 5. Hiểu code · GATE 3

| Bước hướng giải | Dòng code |
|---|---|
| 1. Chuyển vị | `B = np.empty((n, m), dtype=A.dtype)`; hai vòng `B[j, i] = A[i, j]` |
| 2. Chuyển vị liên hợp | `return np.conj(transpose(A))` |
| 3. Cộng, chặn broadcasting | `if A.shape != B.shape: raise ValueError(...)`; hai vòng `C[i, j] = A[i, j] + B[i, j]` |
| 4. Lũy thừa | kiểm tra `k` nguyên ≥ 0; `R = I`, `P = A`; vòng `while e > 0`: bit lẻ thì `R = matmul(R, P)`; `e //= 2`; còn bit thì `P = matmul(P, P)` |

Giải thích bằng lời:

transpose tạo ma trận n×m mới và gán B[j, i] = A[i, j] bằng hai vòng lặp; conj_transpose lấy liên hợp từng phần tử của kết quả đó (slide tr. 3). add kiểm tra hai ma trận cùng cấp trước khi cộng từng phần tử, vì slide tr. 5 chỉ định nghĩa phép cộng cho ma trận cùng cấp. matrix_power dùng bình phương liên tiếp: viết k ở dạng nhị phân, P lần lượt là A, A², A⁴, …, và bit nào bằng 1 thì nhân P vào kết quả R. Nhờ vậy chỉ cần khoảng log₂k phép nhân ma trận thay vì k − 1. Hai ví dụ của slide (chuyển vị ở tr. 3 và 3A − 2B ở tr. 5) cho đúng đáp án in trong slide.

Câu tự kiểm tra và trả lời:
- Với k = 10 (nhị phân 1010), R được nhân với những lũy thừa nào của A? (A² rồi A⁸.)
  Trả lời: 10 viết ở dạng nhị phân là 1010, bit bằng 1 ở các vị trí ứng với 2 và 8, nên R = A²·A⁸.
- Bỏ `if e > 0` thì kết quả có đổi không? Vì sao `test_power_large_int_exact_without_overflow` vẫn đỏ?
  Trả lời: Kết quả R không đổi vì lần bình phương cuối không được dùng tới. Nhưng lần bình phương thừa đó với [[2]]⁶² tính ra 2⁶⁴, tràn số int64; NumPy phát cảnh báo tràn số và test biến cảnh báo thành lỗi. Lỗi giả này (M14) chỉ bị đúng 1 test bắt.
- Vì sao `add` phải tự kiểm tra shape trong khi `A + B` của NumPy vẫn chạy với (2, 3) + (1, 3)?
  Trả lời: NumPy tự broadcasting nên (2, 3) + (1, 3) vẫn chạy và ra ma trận (2, 3), trong khi về toán học phép cộng này không xác định. Hàm tự viết phải báo lỗi để không che mất lỗi shape ở chỗ khác.

## 6. Kết quả
```text
$ python -m chapters.ch1_linear_algebra.bai.phep_toan_ma_tran
A^T =
 [[1 4]
 [2 5]
 [3 6]]
Z^H =
 [[1.-2.j 0.-4.j]
 [3.-0.j 5.+1.j]]
[[1, 2], [3, 4]] + [[10, 20], [30, 40]] =
 [[11 22]
 [33 44]]
Slide vd 1: A^T =
 [[-1  3  4]
 [ 0 -6  9]]
  B^H =
 [[-1.-2.j  3.-0.j  4.-1.j]
 [ 0.-0.j  6.+3.j  9.+4.j]]
Slide VD 3: 3P - 2Q =
 [[ -3   8 -10]
 [ 16   7 -13]]
[[1, 1], [1, 0]]^10 =
 [[89 55]
 [55 34]] (F11, F10, F9 = 89, 55, 34)
[[2]]^40 = 1099511627776 (2^40 = 1099511627776)
(BC)^T == C^T B^T: True
NumPy tu broadcasting (2,3) + (1,3): (2, 3)
add bao loi: Không cộng được: A có shape (2, 3), B có shape (1, 3) (phải cùng cỡ)
```
**Diễn giải:** mọi giá trị khớp bảng đáp án. Dòng cuối cho thấy vì sao phải tự kiểm tra shape: NumPy âm thầm trả về
ma trận (2, 3) cho một phép cộng không xác định về mặt toán học.

## 7. Test kết quả · GATE 4
- Hai ví dụ của slide (đáp án 13–15) khớp đáp án in trong slide và phép tính tay.
- File: [../tests/test_phep_toan.py](../tests/test_phep_toan.py), 31 test, ứng với đáp án 1–15, cộng test tĩnh (cấm cả
  `.T`, `np.transpose`) và một test kiểm tra chính bộ kiểm tra tĩnh.
- Thử phá code: M11 (quên liên hợp), M12 (bỏ kiểm tra shape), M13 (xét sai bit), M14 (bình phương thừa), M25 (lén dùng
  `np.matmul`) đều bị bắt. M14 chỉ bị đúng 1 test bắt (test tràn số), M25 chỉ bị test tĩnh bắt.

## 8. Gỡ lỗi

| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| Test tĩnh báo `matrix_power: gọi matmul` dù đó là `matmul` **tự cài** của nhóm | 7 (chạy test) | Hàm kiểm tra tĩnh `_static.py` cấm theo **tên**, không phân biệt `np.matmul` với `matmul` của `mlmath.ch1` | Bộ test (code đúng) | Chỉ cho phép gọi tên trần của hàm định nghĩa trong `mlmath.ch1`; gọi qua thuộc tính (`np.matmul`, `A.dot`, `np.linalg.inv`) vẫn bị cấm. Thêm `test_static_checker_still_catches_violations` để chắc bộ kiểm tra vẫn bắt được vi phạm |

## 9. Phản tư · GATE 5
- Từ Chương 1 trở đi các hàm dùng lại nhau (`matrix_power` gọi `matmul`), nên bộ kiểm tra tĩnh viết cho pilot (một hàm
  đơn lẻ) phải sửa. Đây là lỗi của **công cụ kiểm tra**, phát hiện nhờ test đỏ, không phải nhờ đọc code.
- Sau khi nới bộ kiểm tra, phải chứng minh nó **vẫn bắt được** vi phạm; nếu không, việc sửa test cho xanh có thể vô tình
  làm test mất tác dụng.
- **Còn chờ người:** GATE 3 (Quốc Trí phản biện trong PR). T0, T0b, T1 do cùng một phiên AI làm liên tiếp nên cổng này phải làm kỹ. GATE 1 đã đối chiếu slide ([Ch1-09]).
