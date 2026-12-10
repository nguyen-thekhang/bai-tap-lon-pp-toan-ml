# Chương 4 – Prompt tiêu biểu

Trích từ `PROMPT_LOG.md` ít nhất 2 prompt, **trong đó ít nhất 1 prompt AI trả lời sai hoặc chưa tốt**.

## [Ch4-__] (AI trả lời sai / chưa tốt)
### [Ch4-02] LỖI AI: khẳng định sai trong test Bayes (prompt AI làm sai)
- Mục tiêu: test bài ba phân xưởng với tỷ lệ phế phẩm 1%, 2%, 3%.
- Kết quả AI: viết assert `argmax(post) == 0` kèm chú thích tự mâu thuẫn; thực tế hậu nghiệm = [0,294; 0,353; 0,353] (hai phân xưởng HÒA).
- Kiểm chứng: tính tay lại 0,005/0,017, 0,006/0,017, 0,006/0,017 trước khi chạy → phát hiện hòa, đáp án “phân xưởng nào” không duy nhất.
- Nguyên nhân: AI chọn số liệu “cho nhanh” mà không tính trước đáp án (vi phạm bước 2 của flow: oracle trước mã).
- Sửa: đổi tỷ lệ phế thành 1%, 2%, 4% → [5/19, 6/19, 8/19], phân xưởng C cao nhất, không hòa.
- Bài học: tính tay đáp án trước khi viết assert; test dùng dữ liệu có đáp án duy nhất.

### [Ch4-03] LỖI AI: gọi sai API scipy
- Kết quả AI: `stats.kstest(g, "norm", args=(1, 2))` → TypeError (ndtr nhận tối đa 2 đối số).
- Sửa: truyền hàm cdf đã đóng tham số `stats.norm(1, 2).cdf`.
- Bài học: API “nghe có vẻ đúng” vẫn phải chạy thử; lỗi thuộc loại “bịa/nhầm API”.

