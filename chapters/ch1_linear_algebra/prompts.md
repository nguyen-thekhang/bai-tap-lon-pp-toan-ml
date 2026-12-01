# Chương 1 – Prompt tiêu biểu

Trích từ `PROMPT_LOG.md` ít nhất 2 prompt, **trong đó ít nhất 1 prompt AI trả lời sai hoặc chưa tốt**.

## [Ch1-04] (AI trả lời chưa tốt): bảng đáp án của `rank` thiếu đúng trường hợp quan trọng nhất
- Prompt: T0b cho bài hạng ma trận (bước hướng giải), yêu cầu AI nêu cách kiểm tra kết quả từ nguồn độc lập.
- AI trả lời: bảng 9 đáp án (tính tay, `np.linalg.matrix_rank`, rank A = rank Aᵀ, gần suy biến, cột đầu toàn 0,
  rỗng, sai shape, không sửa input). Code viết sau đó đúng, 74 test xanh.
- Phát hiện sai ở bước nào của flow: bước 7, khi **thử phá code**. Lỗi giả “tìm pivot từ hàng `c` thay vì hàng `r`”
  không bị test nào bắt, vì không có ma trận nào mà một cột bị bỏ qua làm r < c.
- Sửa thế nào: quay về bước 3, thêm đáp án [[1, 1, 0], [0, 0, 1], [0, 0, 0]] → hạng 2 và một test tương ứng.
  Chạy lại: 0/10 lỗi giả sống sót.
- Bài học: ở bước phân tích, AI đã tự nêu “bỏ cột, giữ hàng” là điểm đặc biệt, nhưng đến bước hướng giải lại không
  đưa vào bảng đáp án. Mỗi điểm đặc biệt nêu ở bước phân tích phải có ít nhất một đáp án đối chiếu nhắm vào nó.

## [Ch1-01] (prompt hiệu quả): T0 – phân tích trước khi viết code
- Prompt: T0 cho 3 bài nghịch đảo, định thức, hạng: chỉ phân tích dạng toán, công thức, shape, giả định; tách phần
  đọc được từ đề với phần suy đoán; **cấm viết code**.
- Vì sao hiệu quả: làm lộ 3 quyết định mà nếu bảo AI “viết hàm” sẽ bị bỏ qua hoặc AI tự quyết thay:
  1. đề mẫu **bắt buộc** đổi hàng ở cột 2 (pivot bằng 0 sau khi khử cột 1);
  2. suy biến với `det` là kết quả hợp lệ (trả 0), còn với `inverse` là lỗi (`ValueError`);
  3. ngưỡng “bằng 0” không có trong đề, phải chốt (nhóm chọn ngưỡng tương đối tol·max|aᵢⱼ|).
  Mỗi quyết định trở thành một dòng spec và một test.
