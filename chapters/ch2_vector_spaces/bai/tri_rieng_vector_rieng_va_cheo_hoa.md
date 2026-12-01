# Bài 6 – Trị riêng, vector riêng và chéo hóa trực giao

> **Lưu ý hồ sơ bổ sung ngày 01/12/2026:** ZIP bàn giao không lưu transcript T0/T0b riêng cho từng bài. Phần phân tích và hướng giải dưới đây được dựng lại từ `phan-cong/Anh Hoàng.md`, `spec.md`, mã, test và demo hiện có; không được hiểu là transcript nguyên văn cũ. Tương tự, các đáp án đối chiếu được hệ thống hóa lại sau khi code đã tồn tại, nên lịch sử ZIP chưa chứng minh chúng đã được chốt trước commit code. Anh Hoàng cần đối chiếu slide gốc và xác nhận phần hiểu mã bằng lời của mình.

## 1. Đề bài
Với ma trận đối xứng `B=[[3,-2,0],[-2,3,0],[0,0,5]]`, tìm đa thức đặc trưng, trị riêng, không gian riêng và chéo hóa trực giao. Kiểm tra thêm biểu diễn lũy thừa `B^k=P D^k Pᵀ`.

## 2. AI phân tích bài toán (T0) · GATE 1
Trị riêng là nghiệm của `det(λI−B)=0`; không gian riêng ứng với λ là `Ker(B−λI)`. Vì B là ma trận đối xứng thực, có cơ sở trực chuẩn gồm vector riêng và `B=PDPᵀ`. Trong dự án, `char_poly` dùng Faddeev–LeVerrier; ma trận đối xứng dùng thuật toán Jacobi tự cài.

## 3. Hướng giải (T0b) · GATE 2
1. Lập hệ số đa thức đặc trưng theo quy ước `det(λI−A)`.
2. Tìm trị riêng; với ma trận đối xứng, dùng Jacobi.
3. Tìm cơ sở của từng `Ker(B−λI)`.
4. Chuẩn hóa, sắp trị riêng và kiểm tra `PᵀP=I`, `B=PDPᵀ`.
5. Kiểm tra lũy thừa qua phân rã.

**Hàm:** `char_poly`, `poly_roots`, `eigenvalues`, `eigenspace`, `orthogonal_diagonalize`, `matrix_power_diag`. Cấm `np.linalg.eig/eigh/eigvals` trong mã cài.

## 4. Code (T1)
`mlmath/ch2.py`; test `test_ch2_eigen_pd.py`; demo mục 5.

## 5. Hiểu code · GATE 3
Faddeev–LeVerrier tạo hệ số đa thức bằng vết của các ma trận phụ. Jacobi lần lượt triệt phần tử ngoài đường chéo bằng phép quay trực giao, đồng thời cập nhật các vector riêng. `eigenspace` quy bài toán về tìm kernel. Anh Hoàng cần tự giải thích ý nghĩa bội đại số và bội hình học cho trị riêng 5.

## 6. Kết quả
Demo cho `char_poly=[1,-11,35,-25]`, tức `λ³−11λ²+35λ−25=(λ−1)(λ−5)²`; trị riêng `[1,5,5]`; `dim N₁=1`, `dim N₅=2`; `max|PᵀBP−D|=2.2371143170757382e-17`; sai khác kiểm tra lũy thừa bậc 5 là `1.5916157281026244e-12`.

## 7. Test kết quả · GATE 4
`test_ch2_eigen_pd.py`: `test_char_poly_hand`, `test_char_poly_vs_numpy_poly`, `test_char_poly_edge_cases`, `test_poly_roots_simple_and_complex`, `test_poly_roots_multiple_root`, `test_eigenvalues_vs_numpy_and_trace_det`, `test_eigenvalues_rotation_complex`, `test_eigenspace_lecture_hand`, `test_eigenspace_av_equals_lam_v_and_non_eigenvalue`, `test_od_lecture_hand`, `test_od_vs_eigh_and_properties`, các test biên và Raises. Toàn repo: `129 passed` (01/12/2026).

## 8. Gỡ lỗi (nếu có)
`spec.md` từng ghi hướng “chỉnh Newton” nhưng phiên bản mã không dùng bước Newton; nội dung đã được sửa thành Durand–Kerner. Đây là mismatch spec–mã được ghi trong Ch2-01. Hạn chế nghiệm bội của Durand–Kerner được nêu trong spec; test dùng tolerance rộng hơn cho nghiệm bội.

## 9. Phản tư · GATE 5
Bài này cần trình bày rõ lựa chọn thuật toán số khác với giải đa thức bằng tay. Với ma trận đối xứng, Jacobi tránh phải dựa vào nghiệm đa thức số tổng quát.
