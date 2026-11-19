# Chương 2 – Prompt tiêu biểu

Trích từ `PROMPT_LOG.md` ít nhất 2 prompt, **trong đó ít nhất 1 prompt AI trả lời sai hoặc chưa tốt**.

## [Ch2-02] (AI trả lời sai / chưa tốt)
- Prompt: (cùng phiên với Ch2-01) viết test trước, rồi cài hàm `similar_matrix`.
- AI trả lời: trong test viết kỳ vọng `similar_matrix([[2,0],[0,3]], P=[[1,1],[0,1]]) = [[2, 1],[0, 3]]`.
- Phát hiện sai ở bước nào của flow: bước viết mã, khi tự tính lại tay trước lần chạy đầu (không phải do test đỏ).
- Sửa thế nào: A·(1,1) = (2,3) = −1·(1,0) + 3·(1,1) nên cột 2 của A′ là (−1, 3); đáp án đúng `[[2, −1],[0, 3]]`.
- Bài học: AI viết đáp án “tính tay” vẫn có thể sai dấu; đáp án tính tay phải được **người** kiểm lại hoặc đối chiếu
  thêm bằng oracle độc lập (ở đây có thêm test `trace(P⁻¹AP) = trace(A)` và so với `np.linalg.solve`).

## [Ch2-01] (prompt hiệu quả)
- Prompt: `làm phần của anh hoàng` (kèm repo ZIP: `phan-cong/Anh Hoàng.md`, `flow/RULES.md`, `chapters/ch2_vector_spaces/`).
- Vì sao hiệu quả: AI đọc file phân công và RULES trước, **chốt quy ước trong `spec.md` §0 trước khi viết mã** (cột = vector,
  P(B→S), det(λI − A), cách tìm nghiệm đa thức đặc trưng), viết test trước (thấy đỏ: 4 file `ImportError`), rồi mới cài mã,
  rồi kiểm tra sức mạnh test bằng 32 lỗi giả (0 lọt). Prompt ngắn nhưng kết quả tốt vì repo đã có sẵn quy tắc.
- Hạn chế (ghi trung thực): cả chương được sinh trong **một phiên**, trái tinh thần RULES §3 “không sinh cả chương một lần”.
  Vì vậy Hoàng phải tự đọc và giải thích được từng hàm trước khi nộp (GATE 3).

## [Ch2-03] (kiểm tra quy ước chuyển cơ sở khi không nêu quy ước)
- Prompt: `Cho hai cơ sở B, S của R⁴. Ma trận chuyển cơ sở P(B→S) là gì? Viết công thức và tính với
  B = [[1,0,0,1],[0,1,0,1],[0,0,1,1],[1,1,1,0]], S = [[1,1,0,0],[0,1,1,0],[0,0,1,1],[0,0,0,1]].`
- Kết quả AI: AI tự chọn quy ước **cột là tọa độ các vector B theo cơ sở S** và tính được ma trận
  C = [[1,0,1],[1,1,0],[0,1,1]], cùng tọa độ [u]_B = (0.5, 2.5, 1.5). Kiểm tra C @ [u]_B = (2,3,4) cho kết quả đúng.
- Đối chiếu với spec: Theo quy ước tại `spec.md` §0, **P(B→S) = B*⁻¹S* = C⁻¹**, không phải C. Vì vậy, AI tính đúng ma trận cơ sở và tọa độ nhưng **chưa thống nhất tên gọi, chiều chuyển cơ sở** với quy ước của dự án.
- Bài học: Không chỉ kiểm tra kết quả số học; cần kiểm tra cả **định nghĩa, chiều ánh xạ và quy ước ký hiệu**. Khi prompt không nêu quy ước, AI có thể chọn một quy ước khác với dự án.
