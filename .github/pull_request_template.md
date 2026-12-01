## Việc gì

<!-- Ví dụ: ch1: inverse_gj (Gauss–Jordan, pivot từng phần). PR tài liệu thì xoá các mục không áp dụng. -->

- Chương / phần:
- Hàm / bài tập:
- Mục `PROMPT_LOG.md` liên quan: [ChN-xx]

## Kiểm chứng

<!-- Dán dòng cuối khi chạy `pytest` cho TOÀN BỘ repo, ví dụ: 30 passed in 1.2s -->

```text

```

## Definition of Done ([flow/checklist.md](https://github.com/nguyen-thekhang/bai-tap-lon-pp-toan-ml/blob/main/flow/checklist.md))

- [ ] Hồ sơ bài toán `chapters/chN/bai/<ten_bai>.md` có đủ: đề, AI phân tích (T0) + nhận xét, hướng giải (T0b), kết quả, test, phản tư
- [ ] Spec: công thức, shape, Raises, ≥ 2 trường hợp biên, hàm bị cấm
- [ ] Đáp án đối chiếu được chốt ở bước hướng giải, **trước** khi có code
- [ ] Có test tính tay, test oracle thư viện, test tính chất toán học, ≥ 2 test biên
- [ ] Có test tĩnh `ast` cấm hàm bị cấm
- [ ] `pytest` xanh toàn bộ (kể cả chương khác)
- [ ] Type hint, docstring (công thức, shape, Raises, độ phức tạp); không sửa input; so sánh số thực bằng ngưỡng
- [ ] Đã ghi `PROMPT_LOG.md`

## Dành cho người phản biện (GATE 3)

- [ ] Đã chạy `pytest` trên máy mình
- [ ] Đã đọc phần AI phân tích và hướng giải: nhóm có kiểm tra lại với bài giảng không?
- [ ] Đã nghe người viết giải thích và tự giải thích lại được hàm chính
- Câu hỏi đã hỏi và câu trả lời:
  -

## Ghi chú

<!-- Chỗ nào còn băn khoăn, quyết định nào cần cả nhóm xem -->
