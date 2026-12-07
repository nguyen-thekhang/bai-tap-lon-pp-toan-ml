# Bài 3 – Ma trận chuyển cơ sở và tọa độ vector

> **Lưu ý hồ sơ bổ sung ngày 01/12/2026:** ZIP bàn giao không lưu transcript T0/T0b riêng cho từng bài. Phần phân tích và hướng giải dưới đây được dựng lại từ `phan-cong/Anh Hoàng.md`, `spec.md`, mã, test và demo hiện có; không được hiểu là transcript nguyên văn cũ. Tương tự, các đáp án đối chiếu được hệ thống hóa lại sau khi code đã tồn tại, nên lịch sử ZIP chưa chứng minh chúng đã được chốt trước commit code. Anh Hoàng cần đối chiếu slide gốc và xác nhận phần hiểu mã bằng lời của mình.

## 1. Đề bài
Trong R³, lấy cơ sở B có các vector `(1,1,0)`, `(0,1,1)`, `(1,0,1)` và cơ sở S chính tắc. Tìm ma trận chuyển theo quy ước của dự án và tọa độ của `u=(2,3,5)` trong B.

## 2. AI phân tích bài toán (T0) · GATE 1
Nếu B* và S* chứa các vector cơ sở theo cột, `coordinates(B,u)` giải `B*[u]B=u`. Quy ước dự án ở `spec.md` §0 là `P(B→S)=B*⁻¹S*` và `[u]B=P(B→S)[u]S`. Tên gọi chiều chuyển cơ sở có thể khác giữa giáo trình, nên phải đọc quan hệ tọa độ, không chỉ dựa vào tên P.

**Đối chiếu bài giảng:** chưa có slide gốc trong ZIP; cần xác nhận quy ước này có trùng ký hiệu giảng viên sử dụng.

## 3. Hướng giải (T0b) · GATE 2
1. Xếp vector cơ sở thành cột.
2. Giải hệ `B* c = u` để có `[u]B`.
3. Giải `B* P = S*` để có P.
4. Kiểm tra `B*[u]B=u` và `[u]B=P[u]S`.

**Hàm:** `coordinates`, `change_of_basis_matrix`; oracle `np.linalg.solve` chỉ trong test.

## 4. Code (T1)
`mlmath/ch2.py::coordinates`, `mlmath/ch2.py::change_of_basis_matrix`; `test_ch2_basis_norms.py` và `notebooks/ch2_demo.py` mục 3.

## 5. Hiểu code · GATE 3
`coordinates` giải hệ để đổi vector hình học thành tọa độ. `change_of_basis_matrix` giải nhiều vế phải cùng lúc để tạo các cột của P. Quan hệ cần nhớ là `[u]B=P[u]S`; nếu đảo P thì quan hệ sẽ đảo theo. Anh Hoàng cần tự nhân kiểm tra một vector trên giấy.

## 6. Kết quả
Lệnh `python notebooks/ch2_demo.py` cho: 

```text
P(B→S) = [[ 0.5,  0.5, -0.5],
          [-0.5,  0.5,  0.5],
          [ 0.5, -0.5,  0.5]]
[u]B = [0, 3, 2]
max|B·[u]B - u| = 0
```

Tính tay: 0·(1,1,0) + 3·(0,1,1) + 2·(1,0,1) = (2,3,5).

**Sửa ngày 08/12/2026:** bản trước ghi `[u]B = [2, 0, 3]` vì demo nhập B theo hàng (mỗi hàng một vector), trong khi
`coordinates` và `change_of_basis_matrix` coi mỗi **cột** là một vector cơ sở. Kết quả cũ là tọa độ theo thứ tự cơ sở
(1,0,1), (1,1,0), (0,1,1), không đúng thứ tự trong đề. Demo đã đổi thành `B = np.array([...]).T`.

**Lỗi AI đã ghi:** ở Ch2-03, khi prompt không nêu quy ước, AI trả `S⁻¹B` thay vì `B⁻¹S` theo spec dự án. Tọa độ `[u]B` mà AI tính độc lập vẫn đúng; ma trận P của AI không đúng theo quy ước dự án.

## 7. Test kết quả · GATE 4
`test_ch2_basis_norms.py`: `test_change_of_basis_hand_r2`, `test_change_of_basis_properties_and_solve`, `test_change_of_basis_identity_cases`, `test_change_of_basis_raises`; `test_ch2_exam_apps_static.py::test_exam_change_of_basis_r4`. Kiểm tra toàn repo: `129 passed` (01/12/2026).

## 8. Gỡ lỗi (nếu có)
Ch2-03 là lỗi quy ước được ghi trong PROMPT_LOG: AI chọn ma trận chiều ngược với spec. Cần giữ rõ sự phân biệt: đáp án tọa độ `[u]B` không sai; ma trận P gắn nhãn `P(B→S)` mới sai theo quy ước nội bộ. Mutant M07 chỉ là một phép thử cấy lỗi chiều ngược, không phải chính lỗi AI.

## 9. Phản tư · GATE 5
Bài học là luôn định nghĩa P bằng phương trình tọa độ. Khi hai tài liệu gọi tên chiều khác nhau, kiểm tra phép nhân tọa độ mới là tiêu chí quyết định. Đây là case nên đưa vào phần phản tư Chương 2.
