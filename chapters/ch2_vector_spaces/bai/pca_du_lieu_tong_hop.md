# Bài 9 – Tự đặt ứng dụng ML: PCA từ đầu trên dữ liệu 4 chiều

> **Lưu ý hồ sơ bổ sung ngày 01/12/2026:** ZIP bàn giao không lưu transcript T0/T0b riêng cho từng bài. Phần phân tích và hướng giải dưới đây được dựng lại từ `phan-cong/Anh Hoàng.md`, `spec.md`, mã, test và demo hiện có; không được hiểu là transcript nguyên văn cũ. Tương tự, các đáp án đối chiếu được hệ thống hóa lại sau khi code đã tồn tại, nên lịch sử ZIP chưa chứng minh chúng đã được chốt trước commit code. Anh Hoàng cần đối chiếu slide gốc và xác nhận phần hiểu mã bằng lời của mình.

## 1. Đề bài
Sinh 200 quan sát 4 chiều từ hai nhân tố ẩn, thêm nhiễu nhỏ (seed 0), rồi cài PCA tự dùng các hàm Chương 2 để giữ lại k=2 thành phần chính. So sánh tỷ lệ phương sai giải thích với `sklearn.decomposition.PCA`.

## 2. AI phân tích bài toán (T0) · GATE 1
PCA tâm hóa dữ liệu, tạo ma trận hiệp phương sai mẫu, chéo hóa trực giao ma trận này rồi lấy k vector riêng ứng với k trị riêng lớn nhất. Tỷ lệ phương sai giải thích bằng tổng trị riêng được giữ lại chia tổng tất cả trị riêng. Cần nêu rõ quy ước dùng mẫu số N−1 trong hiệp phương sai mẫu.

## 3. Hướng giải (T0b) · GATE 2
1. Tâm hóa X bằng trung bình từng cột.
2. Tính `C=XcᵀXc/(N−1)`.
3. Dùng `orthogonal_diagonalize(C)`, chọn k trị riêng lớn nhất.
4. Chiếu dữ liệu lên các vector riêng đã chọn.
5. Tính explained variance và explained ratio.
6. So kết quả với sklearn bằng không gian chiếu (tránh so dấu riêng từng vector).

**Hàm:** `pca`, `orthogonal_diagonalize`, `matmul`; oracle `sklearn.decomposition.PCA` chỉ dùng trong test/demo.

## 4. Code (T1)
`mlmath/ch2.py::pca`; `notebooks/ch2_demo.py` mục 8; `chapters/ch2_vector_spaces/tests/test_ch2_exam_apps_static.py`.

## 5. Hiểu code · GATE 3
PCA là tổ hợp của tâm hóa, hiệp phương sai và chéo hóa trực giao. Khi so hai kết quả PCA, vector riêng có thể đổi dấu hoặc quay trong không gian riêng nếu trị riêng lặp; vì vậy test so ma trận chiếu/không gian con và tỷ lệ phương sai là ổn định hơn so sánh từng vector thô. Anh Hoàng cần tự giải thích ý nghĩa hai thành phần chính trong bối cảnh giảm chiều.

## 6. Kết quả
Chạy demo (seed 0): explained variance `[11.533567, 1.085913]`; explained ratio `[0.913618, 0.086019]`; tổng tỷ lệ `0.9996374057488584` (xấp xỉ 99.9637%). Sai khác ma trận chiếu so sklearn `1.887379141862766e-15`; sai khác tỷ lệ `3.3306690738754696e-16`. Ý nghĩa: giảm từ 4 chiều xuống 2 chiều nhưng giữ khoảng 99.96% phương sai của tập dữ liệu tổng hợp này.

## 7. Test kết quả · GATE 4
`test_ch2_exam_apps_static.py`: `test_pca_vs_sklearn`, `test_pca_properties`, `test_pca_two_clusters_rank_one_data`, `test_pca_raises`, `test_no_forbidden_operations_in_ch2_source`. Toàn repo: `129 passed` (01/12/2026).

## 8. Gỡ lỗi (nếu có)
Lưu ý đối chiếu phản tư cũ: mutant M28 trong `mutation_check.py` là chia N thay vì N−1; M29 là không trừ trung bình; M30 là chọn trị riêng nhỏ nhất. Đây là các lỗi giả để kiểm tra sức mạnh test, không có bằng chứng chúng đã xuất hiện trong câu trả lời AI thực tế. Không được ghi chúng là “lỗi AI” nếu không có prompt/log tương ứng.

## 9. Phản tư · GATE 5
PCA minh họa ứng dụng trực tiếp của trị riêng và chéo hóa trong học máy. Tỷ lệ phương sai cao ở hai thành phần đầu chỉ đúng với dữ liệu tổng hợp và seed này, không phải kết luận chung cho mọi bộ dữ liệu.
