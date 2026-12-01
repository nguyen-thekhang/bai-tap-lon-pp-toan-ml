# Mẫu hồ sơ một bài toán

Mỗi bài (đề mẫu bài giảng, đề tự đặt, hoặc một mục “Cài đặt bắt buộc”) có một file
`chapters/chN/bai/<ten_bai>.md`, ví dụ `chapters/ch5_optimization/bai/van_tai_nha_xuat_ban.md`.
Copy khối dưới, điền **đủ 9 mục** theo đúng thứ tự của [flow.md](flow.md). Mã giải bài nằm cạnh hồ sơ:
`chapters/chN/bai/<ten_bai>.py`, hàm dùng chung nằm trong `mlmath/chN.py`, test nằm trong `chapters/chN/tests/`.

```markdown
# <Tên bài>

**Chương:** N · **Loại:** đề mẫu | tự đặt (cơ bản) | tự đặt (ứng dụng ML) | cài đặt bắt buộc
**Người làm:** ... · **Người phản biện:** ... · **Công cụ AI:** ... · **Mã prompt:** [ChN-xx], [ChN-yy]

## 1. Đề bài
<chép nguyên văn đề, số liệu, yêu cầu đầu ra>

## 2. AI phân tích bài toán (template T0) · GATE 1
**Prompt:** xem [ChN-xx] trong PROMPT_LOG.md

**AI trả lời (tóm tắt các ý chính):**
- Dạng toán / kiến thức:
- Đại lượng, ký hiệu, shape:
- Mô hình / công thức:
- Giả định, điểm đặc biệt của đề:

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide số mấy) |
|---|---|---|---|
| | | | |

**Phân tích đã chốt:** <bản đã sửa, dùng cho bước 3>

## 3. Hướng giải (template T0b) · GATE 2
**Các bước giải:**
1. ...
2. ...

**Hàm cần tự cài:** `mlmath.chN.<ten_ham>(...)` – input/shape → output · dùng lại: `mlmath.chK.<...>`
**Thư viện:** được dùng ... · bị cấm ...

**Spec chốt:** <hoặc trỏ tới mục trong chapters/chN/spec.md>

**Đáp án đối chiếu (chốt TRƯỚC khi có code):**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | | | |
| 2 | Thư viện oracle | | | |
| 3 | Tính chất toán học | | | |
| 4 | Trường hợp biên | | | |

## 4. Code (template T1)
- Hàm: `mlmath/chN.py::<ten_ham>` (commit ...)
- Script giải bài: `chapters/chN/bai/<ten_bai>.py`
- AI có sai lệch so với hướng giải không? <ghi rõ>

## 5. Hiểu code · GATE 3
<giải thích bằng lời của mình: khối nào ứng với bước nào của hướng giải; chạy tay ví dụ nhỏ>
- Người phản biện đã hỏi: ... → trả lời: ...

## 6. Kết quả
<output khi chạy script trên số liệu đề>

**Diễn giải:** <ý nghĩa thực tế / ý nghĩa ML của kết quả>

## 7. Test kết quả · GATE 4
- File: `chapters/chN/tests/test_<...>.py`
- Mỗi đáp án đối chiếu ở mục 3 ↔ một test: ...
- Kết quả `pytest`: `... passed`

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào** của quy trình (phân tích / hướng giải / code)?
- Prompt nào hiệu quả, prompt nào không?
- Nếu bảo AI “giải bài này” ngay từ đầu thì sẽ bỏ sót điều gì?
- Cần thêm quy tắc vào RULES.md không?
```
