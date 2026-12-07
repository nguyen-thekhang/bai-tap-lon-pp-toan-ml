# Chương 2 – Prompt tiêu biểu

Các prompt dưới đây được trích/tóm tắt từ `PROMPT_LOG.md`. ZIP không lưu toàn bộ hội thoại, nên chỗ nào không có nguyên văn được ghi rõ là tóm tắt.

<<<<<<< HEAD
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
=======
## [Ch2-02] AI tính tay sai dấu trong expected value của `similar_matrix`

- Prompt được ghi trong log: trong cùng phiên Ch2-01, yêu cầu viết test trước rồi cài `similar_matrix`.
- AI trả lời: expected matrix ban đầu `[[2,1],[0,3]]` với `A=diag(2,3)`, `P=[[1,1],[0,1]]`.
- Phát hiện: tính tay lại `P⁻¹AP` cho kết quả `[[2,-1],[0,3]]`; sai ở expected value, không phải hàm.
- Sửa: đổi expected value trước lần chạy test đầu. Code hiện tại vẫn cài `P⁻¹AP`.
- Bài học: kiểm tra đáp án tính tay do AI tạo bằng phép tính độc lập hoặc oracle.

## [Ch2-03] AI chọn sai quy ước ma trận chuyển cơ sở khi prompt không nêu chiều

- Prompt nguyên văn theo log: “Trong R³ cho hai cơ sở B = {(1,1,0),(0,1,1),(1,0,1)} và S = {(1,0,0),(0,1,0),(0,0,1)}. Hãy tìm ma trận chuyển cơ sở P(B→S) và tọa độ [u]_B của u = (2,3,4). Viết code Python tự cài, không dùng np.linalg.”
- Quy ước của dự án (`spec.md` §0): `P(B→S)=B⁻¹S`, `[u]_B=P[u]_S`.
- AI trả `S⁻¹B` (đối với S chính tắc thì bằng B), là chiều ngược so với quy ước dự án. AI đồng thời tính `[u]_B` bằng cách giải `B c=u`; phần tọa độ này đúng.
- Kết luận: ma trận P AI gắn nhãn không dùng trực tiếp trong dự án; phải ghi rõ phương trình tọa độ trong prompt.

## [Ch2-01] Prompt tổng thể “làm phần của anh hoàng”

- Người thực hiện/công cụ: Đào Phúc Anh Hoàng / Claude Sonnet 5.5 – claude.ai.
- Mục tiêu: triển khai Chương 2 theo phân công, từ spec/test đến `mlmath/ch2.py`, prompt, analysis và demo.
- Kết quả được ghi: 4 file test, mã Chương 2, mutation script, demo và hình.
- Vấn đề ghi nhận: spec có mô tả “chỉnh Newton” nhưng code không thực hiện bước đó; sau đó spec được sửa thành Durand–Kerner. Môi trường chạy ban đầu không có pytest, nên cần xác nhận bằng pytest thật trên máy nhóm.
- Hạn chế: prompt tổng thể không thay cho T0/T0b riêng từng bài theo flow mới. Các hồ sơ trong `bai/` hiện là bản bổ sung, không phải transcript nguyên văn của lần làm ban đầu.

## [Ch2-04] Rà soát Chương 2 theo yêu cầu hồ sơ 9 mục

- Người thực hiện/công cụ: Anh Hoàng / ChatGPT GPT-6, đợt rà soát ngày 01/12/2026.
- Prompt: “Nhóm trưởng mới update thêm các yêu cầu xem lại yêu cầu của nhóm rồi giúp update phần của Anh Hoàng”, kèm ZIP mã Chương 2 và ZIP tài liệu phân công mới.
- Kết quả: đối chiếu `phan-cong/Anh Hoàng.md`, `flow/flow.md`, `flow/checklist.md`; bổ sung 9 hồ sơ bài trong `bai/`; sửa mâu thuẫn Ch2-02/03 trong `analysis.md`, `prompts.md` và phản tư; không thay thuật toán trong `mlmath/ch2.py`.
- Kiểm chứng: `python -m pytest` → 129 passed; `python notebooks/ch2_demo.py` chạy thành công. Mutation script không hoàn tất trong lần rà soát này, nên không công bố kết quả 32/32 mới.
- Bài học: tài liệu phải phân biệt lỗi AI thật với mutant cố ý cấy, và phân biệt lỗi expected value với lỗi trong hàm cài đặt.
>>>>>>> origin/main
