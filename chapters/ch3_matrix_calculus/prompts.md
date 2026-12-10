# Chương 3 – Prompt tiêu biểu

Trích từ `PROMPT_LOG.md` ít nhất 2 prompt, **trong đó ít nhất 1 prompt AI trả lời sai hoặc chưa tốt**.

## [Ch3-03] (AI trả lời sai / chưa tốt)
- Prompt: "thực hiện như yêu cầu trong phân công" (kèm ảnh khung `ch3.py` của nhóm).
- AI trả lời: `ch3.py` 24 hàm, đúng toán nhưng `grad_det` gọi `np.linalg.det` và `np.linalg.inv` (bị cấm theo `RULES.md` §4); hàm bảng đạo hàm thiếu docstring đầy đủ và kiểm tra shape; ban đầu đặt tên `taylor_order1/2` lệch khung nhóm (`taylor_1/2`).
- Phát hiện sai ở bước nào của flow: bước **Kiểm chứng** (đối chiếu `RULES.md` khi nhóm cho xem; sau đó test tĩnh `ast` bắt đúng `np.linalg.det`, `np.linalg.inv`). Test so giá trị **không** phát hiện được lỗi này vì kết quả vẫn đúng.
- Sửa thế nào: dán nguyên `RULES.md`, `spec_template.md`, `checklist.md` vào prompt ([Ch3-04]); `grad_det` đổi sang ma trận phụ hợp với định thức con tự cài (khử Gauss), thêm `ValueError`, docstring NumPy, test `ast` kèm test đối chứng.
- Bài học: luôn đưa quy tắc nhóm cho AI ngay đầu phiên; mọi hàm tự cài cần một test tĩnh `ast` vì test giá trị không thấy được thư viện bị cấm.

## [Ch3-04] (prompt hiệu quả)
- Prompt: dán nguyên nội dung `flow/spec_template.md`, `flow/RULES.md`, `flow/checklist.md` cùng khung `prompts.md`, `analysis.md` của chương.
- Vì sao hiệu quả: AI có đủ ràng buộc (hàm bị cấm, định dạng docstring, khuôn spec, danh sách test bắt buộc) nên cho kết quả đúng ngay: `200 passed` trên máy Trí, không còn vi phạm §4.

## [Ch3-06] (AI chẩn đoán sai khi gỡ lỗi môi trường)
- Prompt: dán lỗi `ModuleNotFoundError: No module named 'cvxopt'` và nói đã cài nhưng vẫn lỗi.
- AI trả lời: đoán `pytest` chạy bằng Python khác `.venv`.
- Phát hiện sai ở bước nào của flow: bước **Gỡ lỗi**: `which python`, `which pytest` đều trỏ vào `.venv`, loại bỏ giả thuyết của AI.
- Sửa thế nào: `python -m pip show cvxopt` rồi chạy lại `python -m pytest` → 147 passed.
- Bài học: gỡ lỗi theo bằng chứng (`which`, `pip show`) trước khi kết luận; dùng `python -m pytest`.
