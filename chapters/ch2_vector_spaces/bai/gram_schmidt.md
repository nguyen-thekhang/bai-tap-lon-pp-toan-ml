# Bài 4 – Trực chuẩn hóa bằng Gram–Schmidt

> **Lưu ý hồ sơ bổ sung ngày 01/12/2026:** ZIP bàn giao không lưu transcript T0/T0b riêng cho từng bài. Phần phân tích và hướng giải dưới đây được dựng lại từ `phan-cong/Anh Hoàng.md`, `spec.md`, mã, test và demo hiện có; không được hiểu là transcript nguyên văn cũ. Tương tự, các đáp án đối chiếu được hệ thống hóa lại sau khi code đã tồn tại, nên lịch sử ZIP chưa chứng minh chúng đã được chốt trước commit code. Anh Hoàng cần đối chiếu slide gốc và xác nhận phần hiểu mã bằng lời của mình.

## 1. Đề bài
Trực chuẩn hóa hệ `{(1,1,1), (1,1,0), (0,1,1)}` bằng Gram–Schmidt; kiểm tra trực giao chuẩn hóa và không gian sinh không đổi. So sánh biến thể cổ điển (CGS) với modified (MGS) trên ma trận Hilbert 8×8.

## 2. AI phân tích bài toán (T0) · GATE 1
Mỗi vector được lưu thành một cột. Với từng cột `vⱼ`, lấy đi các hình chiếu lên những vector q trước đó rồi chuẩn hóa phần dư. CGS dùng vector gốc trong các tích vô hướng; MGS dùng vector đã cập nhật sau mỗi lần trừ. Khi các cột gần phụ thuộc, sai số làm tròn có thể làm CGS mất trực giao.

## 3. Hướng giải (T0b) · GATE 2
1. Duyệt các cột của V.
2. Trừ các hình chiếu.
3. Nếu chuẩn phần dư nhỏ hơn ngưỡng thì báo hệ phụ thuộc.
4. Chuẩn hóa để tạo cột Q.
5. Kiểm tra `QᵀQ≈I` và span(Q)=span(V).

**Hàm:** `gram_schmidt(V, modified=False/True)`. **Oracle:** `np.linalg.qr` chỉ trong test.

## 4. Code (T1)
`mlmath/ch2.py::gram_schmidt`; test `test_ch2_gram_schmidt_maps.py`; demo mục 2 và 9.

## 5. Hiểu code · GATE 3
`Q[:,j]` là vector trực chuẩn thứ j. Phép chiếu loại thành phần song song với các q trước; chuẩn hóa giữ hướng nhưng đưa độ dài về 1. Trong CGS, mọi phép chiếu dùng cột v gốc; trong MGS, vector làm việc được cập nhật sau từng phép chiếu. Anh Hoàng cần tự làm tay ít nhất cột thứ hai.

## 6. Kết quả
Chạy `python notebooks/ch2_demo.py`: với ví dụ bài giảng, `max|QᵀQ−I| = 7.481443942860603e-16`; độ lệch so với `np.linalg.qr` (so trị tuyệt đối do khác dấu cột) là `9.308821246287645e-16`. Trên Hilbert 8×8: CGS `1.000e+00`, MGS `5.038e-07` theo `max|QᵀQ−I|`.

## 7. Test kết quả · GATE 4
`test_ch2_gram_schmidt_maps.py`: `test_gs_lecture_example_by_hand`, `test_gs_orthonormal_and_same_span`, `test_gs_vs_numpy_qr_up_to_sign`, `test_gs_complex`, `test_gs_already_orthogonal_and_single`, `test_gs_dependent_or_bad_shape_raises`, `test_gs_classical_loses_orthogonality_more_than_modified`, `test_gs_not_mutating_input`. Toàn repo: `129 passed` (01/12/2026).

## 8. Gỡ lỗi (nếu có)
Không có lỗi AI Gram–Schmidt cụ thể được ghi trong PROMPT_LOG. Mutant M09 (bỏ chuẩn hóa) và M10 (làm CGS thành MGS) là lỗi giả trong mutation test, không phải lỗi đã quan sát ở đầu ra AI.

## 9. Phản tư · GATE 5
Kết quả Hilbert cho thấy nên dùng MGS khi cần độ ổn định số tốt hơn. Tuy nhiên, bài nộp phải nêu đúng giới hạn: MGS cũng có thể mất trực giao trên ma trận điều kiện xấu, chỉ là thường tốt hơn CGS.
