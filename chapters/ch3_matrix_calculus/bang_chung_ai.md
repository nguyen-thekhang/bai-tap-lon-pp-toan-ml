# Bằng chứng sử dụng AI – Chương 3 (Quốc Trí)

## 1. Công cụ AI
- Claude Sonnet 5.5 (giao diện claude.ai), dùng trong một cuộc trò chuyện ngày 04/12/2026. Nếu đã đổi model giữa chừng, sửa lại cho đúng.
- Không dùng công cụ AI khác cho Chương 3 (Trí xác nhận lại mục này trước khi nộp).

## 2. Nơi lưu bằng chứng trong repo
| Bằng chứng | Vị trí |
|---|---|
| Nhật ký prompt đầy đủ (mục `[Ch3-01]` đến `[Ch3-08]`) | `PROMPT_LOG.md` |
| Prompt tiêu biểu (1 AI sai, 1 hiệu quả, 1 gỡ lỗi) | `chapters/ch3_matrix_calculus/prompts.md` |
| AI phân tích, hướng giải, gỡ lỗi, phản tư theo từng bài | `chapters/ch3_matrix_calculus/bai/*.md` (mục 2, 3, 8, 9) |
| Ví dụ rủi ro R1, R3 rút ra từ lần hỏi AI | `flow/risks.md` |
| Quy tắc mới rút ra | `flow/RULES.md` mục 7 |
| "AI sai ở đâu" | `chapters/ch3_matrix_calculus/analysis.md` |
| Lịch sử commit | `git log` (nhánh `tri/ch3-test-spec`) |

## 3. Ai làm gì
| AI (Claude) | Trí (người) |
|---|---|
| Sinh `mlmath/ch3.py`, test, `spec.md`, script và hồ sơ `bai/`, bản nháp phân tích | Chạy `pytest` và từng script trên máy, đối chiếu kết quả |
| Giải thích công thức và đề xuất cách gỡ lỗi | Đối chiếu với `RULES.md`, `spec_template.md`, `checklist.md` của nhóm, phát hiện vi phạm §4 |
| | Commit, push, mở Pull Request; gỡ lỗi môi trường (`cvxopt`) |
| | Đọc và giải thích lại mã bằng lời của mình (xem mục 5 các hồ sơ `bai/`; Trí tự điền) |

## 4. Lỗi của AI đã phát hiện
| # | Lỗi | Loại | Phát hiện ở bước | Sửa |
|---|---|---|---|---|
| 1 | `grad_det` dùng `np.linalg.det/inv`, vi phạm `RULES.md` §4 | Vi phạm quy tắc nhóm | Kiểm chứng: đối chiếu RULES; test tĩnh `ast` | Ma trận phụ hợp + định thức tự cài |
| 2 | Tên hàm `taylor_order1/2` lệch khung nhóm (`taylor_1/2`) | Sai giao diện | Đọc khung `ch3.py` | Đổi tên trước khi commit |
| 3 | Hàm bảng đạo hàm thiếu docstring NumPy đầy đủ và `ValueError` (RULES §3) | Thiếu theo quy tắc | Đối chiếu `RULES.md` | Viết lại docstring, kiểm tra shape |
| 4 | Nói "khoảng 30 hàm", thực tế 24 | Số liệu sai | `grep -c "^def "` | Đính chính |
| 5 | Đoán sai nguyên nhân lỗi `cvxopt` (nghi chạy nhầm Python) | Chẩn đoán sai | Gỡ lỗi: `which python`, `pip show` | Chạy lại `python -m pytest` |

Thống kê (theo test): 24/24 hàm đúng về toán ở lần sinh đầu; 1/24 hàm vi phạm hàm bị cấm; 0 lỗi toán/số học. Số prompt tổng cộng: Trí đếm số tin nhắn trong giao diện rồi điền vào đây: ____.

## 5. Điểm chưa đúng GATE cần nêu thật
- `ch3.py` được sinh trước khi có test và spec, nên đáp án đối chiếu được hệ thống hóa **sau** khi có code (GATE 2 không đúng thứ tự). Các hồ sơ `bai/` ghi chú điều này ở đầu.
- Bài hồi quy tuyến tính chưa dùng `sylvester_positive_definite` của Ch2 (đang dùng định thức con chính tự cài, có `TODO`).
