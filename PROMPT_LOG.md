# PROMPT_LOG – Nhật ký prompt đầy đủ

> Bắt buộc. Thiếu thì bị trừ 30% điểm chương. Mỗi lần dùng AI thì thêm một mục, **kể cả khi AI trả lời sai**
> (những mục này có giá trị nhất cho báo cáo phản tư).
> Mã mục: `[ChN-xx]` hoặc `[Pilot-xx]`. Template prompt: xem `flow/prompt_templates.md`.

## Thống kê (cập nhật dần, dùng cho Phần C2)

| Chương | Số prompt | Đúng ngay lần đầu | Lỗi toán | Lỗi số học | Lỗi API | Lỗi khác |
|---|---|---|---|---|---|---|
| Pilot | 1 | 1 | 0 | 0 | 0 | 2 (công cụ, xem flow/pilot.md) |
| Ch1 | | | | | | |
| Ch2 | | | | | | |
| Ch3 | | | | | | |
| Ch4 | | | | | | |
| Ch5 | | | | | | |
| Ch6 | | | | | | |

---

## Mẫu một mục (copy khi thêm mới)

```markdown
### [ChN-xx] <tiêu đề ngắn>
- Người thực hiện / công cụ: <tên> / <công cụ + phiên bản>
- Template: T1 | T2 | T3 | T4 | T5 | T6 | T7
- Mục tiêu: <...>
- Prompt: "<dán nguyên văn>"
- Kết quả AI: <tóm tắt / đoạn mã / link commit>
- Kiểm chứng: <test nào, sai số bao nhiêu> → ĐÚNG | SAI
- Nguyên nhân (nếu sai): <...>
- Prompt sửa lỗi: "<...>"
- Kết quả cuối: <...>
- Bài học: <...>
```

---

### [Pilot-01] Sinh hàm `matmul` theo định nghĩa
- Người thực hiện / công cụ: (dựng khung) / Claude Code – Claude Opus 5.5
- Template: T1
- Mục tiêu: sinh `mlmath.ch1.matmul` pass 19 test đã viết trước trong `chapters/ch1_linear_algebra/tests/test_matmul.py`
- Prompt:
  ```text
  Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ RULES.md.
  Bối cảnh: tôi đang cài đặt phép nhân ma trận từ đầu trong mlmath/ch1.py, chỉ dùng NumPy cơ bản.
  KHÔNG dùng: @, np.dot, np.matmul, np.einsum, np.tensordot, np.inner, np.vdot.
  Spec (đã chốt): [nội dung "Spec: matmul" trong chapters/ch1_linear_algebra/spec.md]
  Test đã có: [chapters/ch1_linear_algebra/tests/test_matmul.py – hiện đang FAIL vì chưa có hàm]
  Yêu cầu:
  1. Trước khi viết mã: nhắc lại công thức + shape, giả định, các bước.
  2. Viết duy nhất hàm matmul (và hàm phụ private nếu cần).
  3. Type hint, docstring nêu công thức, xử lý shape sai / không 2 chiều / n = 0, độ phức tạp.
  4. Sau khi viết mã: chỉ ra dòng nào ứng với bước nào.
  ```
- Kết quả AI: `_as_matrix` (ép về ndarray 2 chiều, raise nếu ndim ≠ 2) + `matmul` 3 vòng lặp `i, j, k`,
  bộ cộng dồn khởi tạo bằng `C.dtype.type(0)`, `C` có dtype `np.result_type(A, B)`.
- Kiểm chứng: `pytest` → 19 passed. Kiểm tra bằng lỗi giả → 0/6 mutant sống sót → ĐÚNG
- Nguyên nhân (nếu sai): —
- Kết quả cuối: đúng ngay lần đầu
- Bài học: test so với `np.matmul` không bắt được việc lén dùng `@`; cần test tĩnh bằng `ast`. Xem `flow/pilot.md` §1.1.
