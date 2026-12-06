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

## [Ch1-07] (AI trả lời sai): phân tích sai shape trong phương trình (X − A)·Aᵀ = B
- Prompt: T0 cho đề mẫu “giải phương trình ma trận (X − A)·Aᵀ = B” (trong [Ch1-05]).
- AI trả lời: biến đổi đúng X = A + B·(Aᵀ)⁻¹ và nhắc đúng phải nhân (Aᵀ)⁻¹ bên phải, nhưng ghi “B và X cùng shape
  m×n (B không cần vuông)”. Bảng đáp án ở bước hướng giải có dòng “A 4×4, B 3×4”.
- Phát hiện sai ở bước nào của flow: bước 4 (viết code). Khi ghép `add(A, matmul(B, At_inv))`, hàm `add` tự cài
  (không broadcasting) đòi hai ma trận cùng shape. Từ đó thấy X − A buộc X cùng cỡ A nên B phải là n×n.
- Sửa thế nào: quay về bước 2, 3 của hồ sơ; giữ dòng sai có gạch ngang và ghi chú; đổi dòng đáp án thành B 4×4, thêm
  dòng “B 3×2 phải báo lỗi”; `solve_X` kiểm tra `B.shape == A.shape`.
- Bài học: khi phân tích shape phải kiểm tra mọi phép toán trong phương trình, kể cả vế trái. Hàm tự cài chặn
  broadcasting giúp lộ lỗi mà `A + B` của NumPy có thể che.

## [Ch1-01] (prompt hiệu quả): T0 – phân tích trước khi viết code
- Prompt: T0 cho 3 bài nghịch đảo, định thức, hạng: chỉ phân tích dạng toán, công thức, shape, giả định; tách phần
  đọc được từ đề với phần suy đoán; **cấm viết code**.
- Vì sao hiệu quả: làm lộ 3 quyết định mà nếu bảo AI “viết hàm” sẽ bị bỏ qua hoặc AI tự quyết thay:
  1. đề mẫu **bắt buộc** đổi hàng ở cột 2 (pivot bằng 0 sau khi khử cột 1);
  2. suy biến với `det` là kết quả hợp lệ (trả 0), còn với `inverse` là lỗi (`ValueError`);
  3. ngưỡng “bằng 0” không có trong đề, phải chốt (nhóm chọn ngưỡng tương đối tol·max|aᵢⱼ|).
  Mỗi quyết định trở thành một dòng spec và một test.
