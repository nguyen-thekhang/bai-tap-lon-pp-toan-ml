# Chương 2 – Prompt tiêu biểu

Trích từ `PROMPT_LOG.md` ít nhất 2 prompt, **trong đó ít nhất 1 prompt AI trả lời sai hoặc chưa tốt**.

## [Ch2-02] (AI trả lời sai / chưa tốt)
- Prompt: (cùng phiên với Ch2-01) viết test trước, rồi cài hàm `similar_matrix`.
- AI trả lời: trong test viết kỳ vọng `similar_matrix([[2,0],[0,3]], P=[[1,1],[0,1]]) = [[2, 1],[0, 3]]`.
- Phát hiện sai ở bước nào của flow: bước viết mã, khi tự tính lại tay trước lần chạy đầu (không phải do test đỏ).
- Sửa thế nào: A·(1,1) = (2,3) = −1·(1,0) + 3·(1,1) nên cột 2 của A′ là (−1, 3); đáp án đúng `[[2, −1],[0, 3]]`.
- Bài học: AI viết đáp án “tính tay” vẫn có thể sai dấu; đáp án tính tay phải được **người** kiểm lại hoặc đối chiếu
  thêm bằng oracle độc lập (ở đây có thêm test `trace(P⁻¹AP) = trace(A)` và so với `np.linalg.solve`).

## [Ch2-03] (P(B→S) trong không gian R³)
- Người thực hiện: Claude Sonnet 5.5 – claude.ai
- Prompt: "Trong R³ cho hai cơ sở B = {(1,1,0),(0,1,1),(1,0,1)} và S = {(1,0,0),(0,1,0),(0,0,1)}. Hãy tìm ma trận chuyển cơ sở P(B→S) và tọa độ [u]_B của u = (2,3,4). Viết code Python tự cài, không dùng np.linalg."
- Kết quả AI: AI không nêu quy ước nhưng dùng cột = vector B theo cơ sở S (cơ sở phổ biến nhất). Kết quả: P(B→S) = [[1,0,1],[1,1,0],[0,1,1]], [u]_B = (0.5, 2.5, 1.5). Kiểm chứng B @ [u]_B = (2,3,4) ✓.
- Nguyên nhân: prompt cố ý không ghi rõ quy ước P(B→S), nhưng AI tự chọn "cột là B theo S" là phổ biến nhất.
- Bài học: khi prompt thiếu quy ước, AI dễ có thể chọn khác với kỳ vọng; nên luôn chốt quy ước trong spec trước khi viết mã.

## [Ch2-01] (prompt hiệu quả)
- Prompt: `làm phần của anh hoàng` (kèm repo ZIP: `phan-cong/Anh Hoàng.md`, `flow/RULES.md`, `chapters/ch2_vector_spaces/`).
- Vì sao hiệu quả: AI đọc file phân công và RULES trước, **chốt quy ước trong `spec.md` §0 trước khi viết mã** (cột = vector,
  P(B→S), det(λI − A), cách tìm nghiệm đa thức đặc trưng), viết test trước (thấy đỏ: 4 file `ImportError`), rồi mới cài mã,
  rồi kiểm tra sức mạnh test bằng 32 lỗi giả (0 lọt). Prompt ngắn nhưng kết quả tốt vì repo đã có sẵn quy tắc.
- Hạn chế (ghi trung thực): cả chương được sinh trong **một phiên**, trái tinh thần RULES §3 “không sinh cả chương một lần”.
  Vì vậy Hoàng phải tự đọc và giải thích được từng hàm trước khi nộp (GATE 3).
