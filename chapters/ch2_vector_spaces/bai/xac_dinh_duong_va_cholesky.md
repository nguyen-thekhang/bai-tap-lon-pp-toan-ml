# Bài 7 – Tiêu chuẩn Sylvester và phân tích Cholesky

> **Lưu ý hồ sơ bổ sung ngày 01/12/2026:** ZIP bàn giao không lưu transcript T0/T0b riêng cho từng bài. Phần phân tích và hướng giải dưới đây được dựng lại từ `phan-cong/Anh Hoàng.md`, `spec.md`, mã, test và demo hiện có; không được hiểu là transcript nguyên văn cũ. Tương tự, các đáp án đối chiếu được hệ thống hóa lại sau khi code đã tồn tại, nên lịch sử ZIP chưa chứng minh chúng đã được chốt trước commit code. Anh Hoàng cần đối chiếu slide gốc và xác nhận phần hiểu mã bằng lời của mình.

## 1. Đề bài
Xét tính xác định dương của một số ma trận đối xứng 2×2 và 3×3 bằng tiêu chuẩn Sylvester; tự cài phân tích Cholesky `A=LLᵀ` cho ma trận xác định dương.

## 2. AI phân tích bài toán (T0) · GATE 1
Với ma trận đối xứng thực, tiêu chuẩn Sylvester yêu cầu mọi định thức con chính đầu đều dương. Cholesky xây dựng ma trận tam giác dưới L sao cho `A=LLᵀ`; nếu tại bước pivot phần tử dưới căn không dương (trong ngưỡng số) thì ma trận không xác định dương và phải báo lỗi.

## 3. Hướng giải (T0b) · GATE 2
1. Kiểm tra đối xứng.
2. Tính các định thức con chính đầu bằng hàm định thức tự cài.
3. `sylvester_positive_definite` trả True khi mọi định thức con đều dương theo ngưỡng.
4. Nếu SPD, tính từng phần tử L theo công thức Cholesky.
5. Kiểm tra `LLᵀ≈A`.

**Hàm:** `leading_principal_minors`, `sylvester_positive_definite`, `cholesky`. Oracle `np.linalg.cholesky/eigvalsh` chỉ dùng trong test.

## 4. Code (T1)
`mlmath/ch2.py`; test `test_ch2_eigen_pd.py`; demo mục 6.

## 5. Hiểu code · GATE 3
Tiêu chuẩn Sylvester kiểm tra lần lượt các định thức con chính đầu, không chỉ định thức toàn ma trận. Trong Cholesky, phần tử đường chéo L là căn bậc hai của phần còn lại sau khi trừ tổng bình phương các phần tử trước đó; các phần tử dưới đường chéo được tính bằng phép chia cho pivot.

## 6. Kết quả
Demo cho thấy: `[[2,-1],[-1,2]]` có minors `[2,3]` và SPD; `[[1,2],[2,1]]` có `[1,-3]` và không SPD; ma trận 3×3 tam-diagonal có minors `[2,3,4]` và SPD; ví dụ suy biến có `[1,0,0]` và không SPD. Với ma trận `[[4,2,0.6],[2,5,1],[0.6,1,3]]`, `LLᵀ−A` có max tuyệt đối bằng 0 và khớp `np.linalg.cholesky` ở 0.

## 7. Test kết quả · GATE 4
`test_ch2_eigen_pd.py`: `test_sylvester_hand`, `test_sylvester_minor1_positive_minor2_negative`, `test_sylvester_3x3_hand`, `test_sylvester_agrees_with_eigvalsh_100_random`, `test_sylvester_raises`, `test_cholesky_hand`, `test_cholesky_vs_numpy`, `test_cholesky_complex_hermitian`, `test_cholesky_hilbert_5`, `test_cholesky_raises`, `test_sylvester_iff_cholesky_runs`. Toàn repo: `129 passed` (01/12/2026).

## 8. Gỡ lỗi (nếu có)
Không có lỗi AI cụ thể của Sylvester/Cholesky được ghi trong PROMPT_LOG. M24–M27 là mutant thử quên liên hợp phức, bỏ kiểm tra xác định dương, chỉ xét định thức cuối hoặc bỏ kiểm tra đối xứng; chúng không phải lỗi AI quan sát được.

## 9. Phản tư · GATE 5
Cần nhớ tiêu chuẩn Sylvester áp dụng cho ma trận đối xứng/Hermitian. Anh Hoàng nên bổ sung một câu giải thích trường hợp Cholesky thất bại và tự kiểm tra lại trên ví dụ không xác định dương.
