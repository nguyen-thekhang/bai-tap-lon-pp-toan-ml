# Hướng dẫn nội bộ cho nhóm

> ⚠ **THƯ MỤC NỘI BỘ – XOÁ TRƯỚC KHI NỘP.** Cách xoá xem [07-truoc-khi-nop.md](07-truoc-khi-nop.md) mục 3.
> Mọi phần chính thức của bài (flow, spec, test, prompt log, báo cáo) nằm **ngoài** thư mục này. Xoá thư mục này
> không làm mất gì của bài nộp.

Ba nơi, ba việc khác nhau:

| Muốn biết | Xem |
|---|---|
| **Làm việc gì, hạn khi nào, ai phản biện** | [phan-cong/](../phan-cong/README.md) |
| **Luật** cho AI và cho mã (hàm bị cấm, phong cách, test) | [flow/RULES.md](../flow/RULES.md), [flow/checklist.md](../flow/checklist.md) |
| **Cách làm**: bấm gì, gõ lệnh gì, gặp lỗi thì sửa sao | thư mục này |

## Người mới: đọc theo thứ tự này (khoảng 1 giờ)

| # | File | Đọc khi nào |
|---|---|---|
| 1 | [01-cai-dat-lan-dau.md](01-cai-dat-lan-dau.md) | Ngày đầu: cài Git, Python, nhận lời mời, clone repo, chạy được `pytest` |
| 2 | [02-git-va-nhanh.md](02-git-va-nhanh.md) | Trước commit đầu tiên: các kiểu nhánh, vòng đời một nhánh, xử lý conflict, sửa khi lỡ tay |
| 3 | [03-giai-mot-bai-toan-tu-a-den-z.md](03-giai-mot-bai-toan-tu-a-den-z.md) | Trước bài đầu tiên của chương mình: ví dụ đủ 9 bước flow (phân tích → hướng giải → code → kết quả → test), có file test mẫu đã chạy thử |
| 4 | [04-dung-ai-dung-cach.md](04-dung-ai-dung-cach.md) | Trước khi mở AI: chọn template, ghi `PROMPT_LOG.md`, nhận ra AI sai |
| 5 | [05-pull-request-va-review.md](05-pull-request-va-review.md) | Khi xong một việc, hoặc khi được gán phản biện |
| 6 | [06-loi-thuong-gap.md](06-loi-thuong-gap.md) | Khi gặp lỗi |
| 7 | [07-truoc-khi-nop.md](07-truoc-khi-nop.md) | Tuần 7–8 |
| 8 | [08-viet-bao-cao.md](08-viet-bao-cao.md) | Khi chương mình xong: viết phần báo cáo Word, ai viết phần nào, cách ghép file |

## Tra nhanh: “Tôi muốn…”

| Tôi muốn… | Xem |
|---|---|
| bắt đầu một việc mới | 02, mục 3 |
| biết nhánh đặt tên kiểu gì | 02, mục 2 |
| bắt AI phân tích bài toán, hướng giải | 03, bước 2–3 và template T0, T0b |
| hỏi AI viết hàm | 04, mục 2–3 và template T1 trong [flow/prompt_templates.md](../flow/prompt_templates.md) |
| AI viết sai, cần sửa | 04, mục 5–6 và template T3 |
| dùng hàm của bạn khác nhưng họ chưa xong | 02, mục 7 |
| lỡ commit thẳng vào `main` | 02, mục 6 |
| bị conflict khi merge | 02, mục 5 |
| phản biện PR của bạn | 05, mục 5 |
| `pytest` báo lỗi lạ, in tiếng Việt bị lỗi | 06 |
| viết phần của mình trong báo cáo | 08, mục 2–5 |

## Tóm tắt 1 trang (in ra dán cạnh máy)

```text
BẮT ĐẦU VIỆC    git switch main && git pull
                git switch -c <ten>/chN-<viec>             # ví dụ: tri/ch3-gradient

LÀM             đề → AI phân tích (T0) → AI hướng giải (T0b) + chốt đáp án đối chiếu
                → AI viết code (T1) → tự hiểu code → chạy ra kết quả → test (pytest XANH)
                mỗi lần dùng AI → ghi PROMPT_LOG.md NGAY, kể cả khi AI sai

COMMIT NHỎ      git status
                git add <file> && git commit -m "chN: <động từ> <nội dung>"

ĐẨY + PR        git push -u origin <nhánh>
                gh pr create --base main --reviewer <username người phản biện>

SAU KHI MERGE   git switch main && git pull && git branch -d <nhánh>

KHÔNG BAO GIỜ   push thẳng lên main · git push --force lên main · commit mã mình chưa hiểu
```
