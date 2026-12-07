# Bài 1 – Độc lập tuyến tính, hạng và trích cơ sở

> **Lưu ý hồ sơ bổ sung ngày 01/12/2026:** ZIP bàn giao không lưu transcript T0/T0b riêng cho từng bài. Phần phân tích và hướng giải dưới đây được dựng lại từ `phan-cong/Anh Hoàng.md`, `spec.md`, mã, test và demo hiện có; không được hiểu là transcript nguyên văn cũ. Tương tự, các đáp án đối chiếu được hệ thống hóa lại sau khi code đã tồn tại, nên lịch sử ZIP chưa chứng minh chúng đã được chốt trước commit code. Anh Hoàng cần đối chiếu slide gốc và xác nhận phần hiểu mã bằng lời của mình.

## 1. Đề bài
Từ một hệ vector cho dưới dạng các cột của ma trận `V`, hãy kiểm tra độc lập tuyến tính, tìm hạng và trích một cơ sở của không gian sinh. Hai ca đối chiếu được ghi trong `spec.md`: `[(1,1,1), (1,1,0), (0,1,1)]` và `[(1,2), (2,4), (0,1)]`.

## 2. AI phân tích bài toán (T0) · GATE 1
Đây là bài toán đại số tuyến tính: hạng bằng số cột pivot của dạng bậc thang rút gọn; hệ độc lập khi hạng bằng số vector. Một cơ sở của span có thể lấy từ **các cột gốc** ứng với vị trí pivot, không lấy cột đã biến đổi của ma trận RREF. Ma trận lưu vector theo cột, shape `(n, k)`.

**Đối chiếu bài giảng:** chưa có slide/giáo trình gốc trong hai ZIP; Anh Hoàng cần thêm số slide hoặc trang đã dùng.

## 3. Hướng giải (T0b) · GATE 2
1. Kiểm tra `V` là ma trận 2 chiều.
2. Dùng khử Gauss–Jordan tự cài để xác định pivot và hạng.
3. Độc lập khi `rank == k`.
4. Trả các cột gốc tại vị trí pivot.

**Hàm:** `rank_of_vectors`, `is_linearly_independent`, `extract_basis` trong `mlmath/ch2.py`. **Oracle:** `np.linalg.matrix_rank` chỉ trong test; cấm `np.linalg.matrix_rank` trong phần cài đặt.

## 4. Code (T1)
`mlmath/ch2.py`: `rank_of_vectors`, `is_linearly_independent`, `extract_basis`; test: `chapters/ch2_vector_spaces/tests/test_ch2_basis_norms.py`. Không có script giải riêng cho bài này; dữ liệu và expected values được đưa vào test.

## 5. Hiểu code · GATE 3
Khử hàng chỉ xác định vị trí cột pivot. Khi trả cơ sở, cần dùng lại cột tương ứng của ma trận đầu vào để giữ đúng vector thuộc hệ sinh ban đầu. Anh Hoàng cần tự giải thích một ví dụ khử hàng trên giấy và ghi lại câu hỏi GATE 3 của Thái Tuấn.

## 6. Kết quả
- Hệ ba vector trong R³ ở ca thứ nhất có hạng 3 nên độc lập.
- Hệ `[(1,2), (2,4), (0,1)]` có hạng 2; cơ sở được chọn từ cột 0 và 2 theo thứ tự chỉ số trong spec.
- Các ca rỗng, vector 0, vector trùng, nhiều vector hơn số chiều và gần suy biến có test riêng.

## 7. Test kết quả · GATE 4
`test_ch2_basis_norms.py`: `test_hand_independent_lecture_example`, `test_hand_dependent_and_basis_indices`, `test_rank_vs_numpy_low_rank`, `test_extract_basis_is_independent_and_spans`, `test_empty_system`, `test_zero_vector_and_duplicate_are_dependent`, `test_more_vectors_than_dimension_is_dependent`, `test_nearly_singular_treated_as_dependent`, `test_rank_inputs_not_mutated_and_ndim_checked`. Kiểm tra toàn repo: `129 passed` (01/12/2026).

## 8. Gỡ lỗi (nếu có)
Không có lỗi AI cụ thể của bài hạng được ghi trong `PROMPT_LOG.md`. Bộ mutation có mutant M01 (bỏ ngưỡng `tol`) và M02 (lấy cột RREF thay cột gốc), nhưng đây là **lỗi giả được chủ động cấy**, không phải lỗi AI thực tế đã xảy ra.

## 9. Phản tư · GATE 5
Bài này kiểm tra được ranh giới giữa biến đổi hàng và không gian cột: RREF dùng tìm pivot, còn cơ sở của span phải lấy từ ma trận gốc. Phần tự phản tư và lời giải tay cần Anh Hoàng xác nhận trước khi nộp.
