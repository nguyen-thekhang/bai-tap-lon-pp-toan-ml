# A4. Checklist "Definition of Done"

Copy checklist vào cuối mục prompt log (hoặc vào PR/commit) và tick từng ô. **Thiếu một ô là chưa xong.**

## 1. Cho một hàm

**Phân tích + hướng giải (GATE 1, GATE 2)**
- [ ] Hàm này nằm trong hồ sơ một bài toán ([bai_toan_template.md](bai_toan_template.md)) đã qua bước AI phân tích (T0) và hướng giải (T0b)
- [ ] Nhóm đã đối chiếu phân tích của AI với bài giảng, ghi rõ chỗ AI đúng/sai
- [ ] Có mục spec trong `chapters/chN/spec.md` theo [spec_template.md](spec_template.md)
- [ ] Spec nêu công thức, input (shape, dtype), output, Raises, ≥ 2 trường hợp biên
- [ ] Spec nêu rõ hàm thư viện bị cấm và oracle sẽ dùng

**Test (GATE 4)**
- [ ] Đáp án đối chiếu được **chốt ở bước hướng giải, trước khi có code**, từ nguồn độc lập
- [ ] ≥ 1 test so với **giá trị tính tay** hoặc công thức đóng
- [ ] ≥ 1 test so với **thư viện oracle** (NumPy/SciPy/SymPy/sklearn)
- [ ] ≥ 1 test kiểm tra **tính chất toán học** (ví dụ A·A⁻¹ = I, det(AB) = det A · det B, QᵀQ = I)
- [ ] ≥ 2 test **trường hợp biên** (suy biến, gần suy biến, n = 1, cần đổi hàng, shape sai → `ValueError`, ...)
- [ ] Không có test nào dùng chính hàm đang kiểm tra để sinh đáp án
- [ ] Ngẫu nhiên có seed cố định; so sánh số thực có `atol`/`rtol` rõ ràng
- [ ] `pytest` pass toàn bộ (kể cả test của các chương trước)

**Mã**
- [ ] Không dùng hàm bị cấm (có test tĩnh `ast`, quy tắc [Pilot-01])
- [ ] Type hint + docstring có công thức, shape, Raises, độ phức tạp
- [ ] Không sửa mảng đầu vào; so sánh số thực dùng ngưỡng, không dùng `== 0`

**Hiểu (GATE 3)**
- [ ] Người làm tự giải thích được từng khối mã bằng lời của mình (ghi vào docstring hoặc `analysis.md`)
- [ ] Một thành viên khác đã nghe giải thích và hỏi ít nhất 1 câu
- [ ] Trả lời được: “nếu bỏ dòng X thì chuyện gì xảy ra?” cho dòng quan trọng nhất

**Bằng chứng**
- [ ] Có mục trong `PROMPT_LOG.md` (prompt, kết quả, kiểm chứng, lỗi nếu có, bài học)
- [ ] Đã commit với thông điệp rõ ràng

## 2. Cho một bài tập (đề mẫu hoặc tự đặt)

- [ ] Có hồ sơ `chapters/chN/bai/<ten_bai>.md` điền đủ 9 mục theo [bai_toan_template.md](bai_toan_template.md)
- [ ] Có kết quả chạy trên số liệu đề và phần diễn giải ý nghĩa
- [ ] Đề có dữ liệu/đầu vào cụ thể
- [ ] Có đáp án đối chiếu được (giải tay **và** thư viện)
- [ ] Mã giải dùng hàm tự cài trong `mlmath/`, không dùng thư viện thay thế
- [ ] Kết quả trình bày kèm sai số so với oracle
- [ ] Bài ứng dụng ML: nêu rõ ý nghĩa ML của kết quả (ví dụ hệ số hồi quy, phần trăm phương sai giữ lại)

## 3. Cho một chương

- [ ] Đủ mọi mục “Cài đặt bắt buộc” của chương
- [ ] Đủ đề mẫu từ bài giảng + ≥ 2 bài tự đặt (1 cơ bản, 1 ứng dụng ML)
- [ ] `spec.md`, `tests/`, `prompts.md` (≥ 2 prompt, trong đó ≥ 1 prompt AI trả lời sai hoặc chưa tốt), `analysis.md` (1 trang)
- [ ] Trả lời đủ câu hỏi phản biện trong `analysis.md`
- [ ] (Chương 4) có `selfstudy.md`: tóm lược 1–2 trang tự viết + 3–5 câu hỏi tự đặt kèm trả lời
