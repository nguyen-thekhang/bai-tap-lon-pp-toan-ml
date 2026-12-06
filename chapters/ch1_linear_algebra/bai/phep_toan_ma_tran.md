# Bài: Phép toán ma trận tự viết (chuyển vị, chuyển vị liên hợp, cộng, lũy thừa)

**Chương:** 1 · **Loại:** cài đặt bắt buộc
**Người làm:** Khang · **Người phản biện:** Quốc Trí · **Công cụ AI:** Claude Code (Claude Opus 5.5) ·
**Mã prompt:** [Ch1-05], [Ch1-06], [Ch1-07]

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

| Ý | AI nói | Kiểm tra độc lập | Khang đối chiếu slide |
|---|---|---|---|
| (AB)ᵀ = BᵀAᵀ | Có | Tính tay 2×2 ở bảng đáp án | ⏳ |
| A⁰ = I | Quy ước | Chuẩn trong giáo trình đại số tuyến tính | ⏳ |
| Cộng chỉ khi cùng cỡ | Có | Định nghĩa | ⏳ |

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
