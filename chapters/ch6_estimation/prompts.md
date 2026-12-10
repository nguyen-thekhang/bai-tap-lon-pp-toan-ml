# Chương 6 – Prompt tiêu biểu

Trích từ `PROMPT_LOG.md` ít nhất 2 prompt, **trong đó ít nhất 1 prompt AI trả lời sai hoặc chưa tốt**.

## [Ch6-__] (AI trả lời sai / chưa tốt)
Prompt:
  Cài đặt hàm `map_bernoulli` ước lượng MAP cho tham số xác suất thành công của phân phối Bernoulli với phân phối tiên nghiệm Beta, kèm kiểm chứng trường hợp biên.
- AI trả lời:
  Đặt điều kiện chặn lỗi quá chặt (`m + α <= 1`), khiến trường hợp `m = 0` thành công trên 7 lần thử với tiên nghiệm `Beta(1, 1)` bị từ chối, làm sai lệch kết quả trùng với MLE khi `α = β = 1`.
- Phát hiện sai ở bước nào của flow:
  Bước kiểm chứng lý thuyết, miền giá trị tham số và đối chiếu trường hợp biên.
- Sửa thế nào:
  Chỉ chặn lỗi khi `m + α < 1` hoặc `n - m + β < 1`, đồng thời bổ sung test kiểm tra trường hợp biên `m = 0` và `α = β = 1` (MAP trùng MLE).
- Bài học:
  Biện luận miền hợp lệ của công thức toán học trước khi đặt điều kiện kiểm tra đầu vào; không nhầm lẫn mode nội điểm với giá trị tại biên.

- Prompt:

Vai trò: trợ giảng ML.

Hãy cài đặt OLS bằng phương trình chuẩn:

w = (X^T X)^(-1) X^T y

Chỉ dùng NumPy, có type hint, docstring và đề xuất 5 test case.

- Vì sao hiệu quả:

Prompt mô tả rõ công thức toán học, ràng buộc thư viện và yêu cầu kiểm thử nên kết quả chính xác ngay từ lần đầu.