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

- [ ] Spec trong `chapters/chN/spec.md`: công thức, shape, Raises, ≥ 2 trường hợp biên, oracle, hàm bị cấm
- [ ] Test được commit **trước** mã và đã thấy đỏ
- [ ] Có test tính tay, test oracle thư viện, test tính chất toán học, ≥ 2 test biên
- [ ] Có test tĩnh `ast` cấm hàm bị cấm
- [ ] `pytest` xanh toàn bộ (kể cả chương khác)
- [ ] Type hint, docstring (công thức, shape, Raises, độ phức tạp); không sửa input; so sánh số thực bằng ngưỡng
- [ ] Đã ghi `PROMPT_LOG.md`

## Dành cho người phản biện (GATE 3)

- [ ] Đã chạy `pytest` trên máy mình
- [ ] Commit test đứng trước commit mã (`git log --oneline main..HEAD`)
- [ ] Đã nghe người viết giải thích và tự giải thích lại được hàm chính
- Câu hỏi đã hỏi và câu trả lời:
  -

## Ghi chú

<!-- Chỗ nào còn băn khoăn, quyết định nào cần cả nhóm xem -->
