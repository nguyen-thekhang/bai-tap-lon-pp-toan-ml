# Bài 2 – Các chuẩn vector, chuẩn Frobenius và hình cầu đơn vị

> **Lưu ý hồ sơ bổ sung ngày 01/12/2026:** ZIP bàn giao không lưu transcript T0/T0b riêng cho từng bài. Phần phân tích và hướng giải dưới đây được dựng lại từ `phan-cong/Anh Hoàng.md`, `spec.md`, mã, test và demo hiện có; không được hiểu là transcript nguyên văn cũ. Tương tự, các đáp án đối chiếu được hệ thống hóa lại sau khi code đã tồn tại, nên lịch sử ZIP chưa chứng minh chúng đã được chốt trước commit code. Anh Hoàng cần đối chiếu slide gốc và xác nhận phần hiểu mã bằng lời của mình.

## 1. Đề bài
Cài đặt `||x||₂`, `||x||∞`, `||x||ₚ` với `p ≥ 1`, chuẩn Frobenius `||A||F`; vẽ hình cầu đơn vị trong R² với một số chuẩn khác nhau. Dữ liệu tính tay gồm `x=(3,-4)` và `x=(1,-2,3)`.

## 2. AI phân tích bài toán (T0) · GATE 1
Đây là bài tính chuẩn. Với vector, `||x||ₚ = (Σ|xᵢ|ᵖ)^(1/p)`; chuẩn vô cùng là `max |xᵢ|`; Frobenius là chuẩn Euclid của toàn bộ phần tử ma trận. Cần xử lý vector rỗng, vector 0, phần tử rất lớn và số phức. Với `p<1`, biểu thức không thỏa đầy đủ các tiên đề của chuẩn.

**Đối chiếu bài giảng:** cần Anh Hoàng ghi số slide có định nghĩa các chuẩn và hình cầu đơn vị.

## 3. Hướng giải (T0b) · GATE 2
Dùng NumPy cơ bản, ổn định số bằng cách chia cho `m=max|xᵢ|` trước khi lũy thừa, rồi nhân lại với `m`. Sinh các hướng đều trên đường tròn, chuẩn hóa từng hướng theo chuẩn p để có biên hình cầu đơn vị. **Oracle:** `np.linalg.norm` chỉ trong test. Cấm `np.linalg.norm` trong mã cài đặt.

## 4. Code (T1)
`norm_2`, `norm_inf`, `norm_p`, `norm_frobenius`, `unit_ball_points`, `plot_unit_balls` trong `mlmath/ch2.py`; hình lưu tại `docs/ch2_unit_balls.png`. Test trong `test_ch2_basis_norms.py`.

## 5. Hiểu code · GATE 3
Điểm chính cần giải thích: phép chia theo giá trị lớn nhất tránh tràn số mà không đổi kết quả toán học; với mỗi hướng `d`, điểm biên là `d / ||d||p`, vì vậy chuẩn của điểm mới bằng 1. Anh Hoàng cần tự giải thích vì sao `p≥1` là điều kiện cần.

## 6. Kết quả
- `||(3,-4)||₂ = 5`.
- `||(1,-2,3)||₁ = 6`, `||·||∞ = 3`.
- Demo sinh `docs/ch2_unit_balls.png`; test kiểm tra các điểm đã sinh có chuẩn bằng 1.
- Kiểm tra thêm `1e200`, vector 0/rỗng và đầu vào phức trong test.

## 7. Test kết quả · GATE 4
`test_ch2_basis_norms.py`: `test_norm_hand`, `test_norm_p_vs_numpy`, `test_norm_vs_numpy_misc`, `test_norm_properties`, `test_norm_edge_cases`, `test_norm_raises`, `test_unit_ball_points_have_unit_norm`, `test_unit_ball_hand_extremes`. Kiểm tra toàn repo: `129 passed` (01/12/2026).

## 8. Gỡ lỗi (nếu có)
Không có lỗi AI riêng của bài chuẩn được ghi trong PROMPT_LOG. Mutant M03–M06 và M32 trong `mutation_check.py` là các lỗi giả về tràn số, điều kiện p, chuẩn Frobenius, chuẩn hóa điểm và lén gọi `np.linalg.norm`; không được đưa chúng vào danh sách lỗi AI thực tế.

## 9. Phản tư · GATE 5
Bộ test không chỉ so với thư viện mà còn kiểm tra các tính chất của chuẩn và biên hình cầu. Cần Anh Hoàng kiểm tra hình PNG và tự viết nhận xét trực quan về khác biệt giữa các hình cầu p=1,2,∞.
