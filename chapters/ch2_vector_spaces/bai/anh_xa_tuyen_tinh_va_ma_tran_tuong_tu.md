# Bài 5 – Ánh xạ tuyến tính, Ker, Im và ma trận tương tự

> **Lưu ý hồ sơ bổ sung ngày 01/12/2026:** ZIP bàn giao không lưu transcript T0/T0b riêng cho từng bài. Phần phân tích và hướng giải dưới đây được dựng lại từ `phan-cong/Anh Hoàng.md`, `spec.md`, mã, test và demo hiện có; không được hiểu là transcript nguyên văn cũ. Tương tự, các đáp án đối chiếu được hệ thống hóa lại sau khi code đã tồn tại, nên lịch sử ZIP chưa chứng minh chúng đã được chốt trước commit code. Anh Hoàng cần đối chiếu slide gốc và xác nhận phần hiểu mã bằng lời của mình.

## 1. Đề bài
Cho `f:R³→R⁴`, `f(x,y,z)=(2x, x+y, x−y, x+z)`. Lập ma trận của f trong cơ sở chính tắc, tìm Ker và Im, kiểm tra `dim Im f + dim Ker f = 3`. Đồng thời xét ma trận của toán tử khi đổi cơ sở với `A=diag(2,3)`, `P=[[1,1],[0,1]]`.

## 2. AI phân tích bài toán (T0) · GATE 1
Ma trận của ánh xạ có cột thứ j bằng `f(eⱼ)`. Ker là nghiệm của `Ax=0`; Im là không gian sinh bởi các cột pivot gốc của A. Định lý hạng-không gian-kernel cho `dim Im + dim Ker = n`. Ma trận trong cơ sở mới theo quy ước spec là `A′=P⁻¹AP`, với cột P là vector cơ sở mới viết trong cơ sở cũ.

## 3. Hướng giải (T0b) · GATE 2
1. Tính f trên các vector cơ sở để lập A.
2. Khử hàng để lấy cơ sở Ker và chỉ số cột pivot cho Im.
3. Kiểm tra `A K=0` và rank-nullity.
4. Với đổi cơ sở, giải `P X=A P` hoặc dùng các phép giải hệ tự cài để tạo `P⁻¹AP`.

**Hàm:** `linear_map_matrix`, `is_linear_map`, `kernel_basis`, `image_basis`, `similar_matrix`. Oracle `scipy.linalg.null_space` chỉ trong test.

## 4. Code (T1)
`mlmath/ch2.py`: `linear_map_matrix`, `is_linear_map`, `kernel_basis`, `image_basis`, `similar_matrix`; test `test_ch2_gram_schmidt_maps.py`; demo mục 4.

## 5. Hiểu code · GATE 3
`linear_map_matrix` ghép các vector `f(eⱼ)` thành cột. `kernel_basis` đặt biến tự do lần lượt bằng 1 và tính biến pivot. `image_basis` lấy cột gốc tại vị trí pivot. `similar_matrix` dùng hai phép biến đổi tương đương với `P⁻¹AP`. Anh Hoàng cần giải thích được vì sao cột gốc dùng cho Im, không dùng RREF.

## 6. Kết quả
Demo mục 4 cho ma trận:

```text
[[2,  0, 0],
 [1,  1, 0],
 [1, -1, 0],
 [1,  0, 1]]
```

`f` được nhận diện là tuyến tính; `dim Ker=0`, `dim Im=3`, tổng bằng 3. Với `A=diag(2,3)`, `P=[[1,1],[0,1]]`, kết quả đúng `P⁻¹AP=[[2,-1],[0,3]]`. Ch2-02 ghi nhận AI từng đưa dấu `+1` sai trong đáp án test; người làm sửa expected value trước lần chạy test.

## 7. Test kết quả · GATE 4
`test_ch2_gram_schmidt_maps.py`: `test_linear_map_matrix_lecture_by_hand`, `test_is_linear_map_rejects_affine_and_nonlinear`, `test_kernel_image_vs_scipy_and_rank_nullity`, `test_rank_nullity_50_random_matrices`, `test_kernel_zero_matrix_and_full_row_rank`, `test_similar_matrix_hand_and_trace`, `test_maps_raise`. Toàn repo: `129 passed` (01/12/2026).

## 8. Gỡ lỗi (nếu có)
Ch2-02: lỗi nằm ở giá trị kỳ vọng trong test, không phải ở hàm `similar_matrix`; test được sửa thành `[[2,-1],[0,3]]`. Không được mô tả nhầm thành sửa code sang `P·A·P⁻¹`: hàm hiện tại và spec đều dùng `P⁻¹AP`.

## 9. Phản tư · GATE 5
Case này minh họa vì sao phải so đáp án tính tay với oracle độc lập. Người viết phải kiểm tra dấu của cột biến đổi trước khi khẳng định code sai.
