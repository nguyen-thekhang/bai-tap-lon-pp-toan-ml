# 04. Dùng AI đúng cách

> ⚠ Nội bộ – xoá trước khi nộp.

## 1. Năm nguyên tắc

1. **AI phân tích trước, viết code sau.** Mỗi bài đi qua T0 (phân tích) → T0b (hướng giải) → T1 (code). Người kiểm tra
   phân tích với bài giảng và chốt đáp án đối chiếu từ nguồn độc lập (tính tay, công thức đóng, thư viện oracle,
   tính chất toán học) **trước** khi có code. Không bao giờ bảo AI “giải bài này” ngay từ đầu.
2. **Mỗi lần một hàm nhỏ.** Không bao giờ “viết cả Chương 3 giúp tôi”.
3. **Luôn đưa luật cho AI.** Phiên nào cũng phải có [flow/RULES.md](../flow/RULES.md) (mục 2 bên dưới).
4. **Ghi `PROMPT_LOG.md` ngay**, kể cả khi AI sai. Thiếu log thì **trừ 30% điểm chương**.
5. **Không commit mã mình chưa giải thích được.** Vấn đáp chiếm 50% điểm, và ai cũng có thể bị hỏi bất kỳ đoạn nào.

## 2. Mở một phiên AI

| Công cụ | Cách đưa luật cho AI |
|---|---|
| **Claude Code** | Mở terminal ở thư mục repo, gõ `claude`. Claude Code tự đọc `CLAUDE.md`, file này trỏ tới `flow/RULES.md` |
| **Cursor** | Tạo file `.cursorrules` ở thư mục gốc, chép nội dung `flow/RULES.md` vào (không cần commit file này) |
| **ChatGPT / Gemini / Copilot Chat (web)** | Tin nhắn **đầu tiên** của mỗi cuộc trò chuyện: dán toàn bộ `flow/RULES.md`, kèm câu “Tuân thủ các quy tắc này trong cả cuộc trò chuyện” |

Dùng công cụ nào thì **thêm một dòng** vào bảng “Khai báo công cụ AI” trong [README.md](../README.md) mục 2: tên công
cụ, phiên bản hoặc model, dùng cho việc gì, người dùng. Đề bài bắt buộc khai báo.

## 3. Chọn template

Các template nằm trong [flow/prompt_templates.md](../flow/prompt_templates.md).

| Tình huống | Template | Bước flow |
|---|---|---|
| Có đề bài, cần AI phân tích: dạng toán, kiến thức, công thức (**chưa** code) | **T0** Phân tích bài toán | 2 |
| Phân tích đã chốt, cần AI nêu các bước giải và cách kiểm tra (**chưa** code) | **T0b** Hướng giải | 3 |
| Hướng giải và đáp án đối chiếu đã chốt, cần AI viết một hàm | **T1** Sinh hàm mới | 4 |
| Đọc mã AI viết mà chưa hiểu một đoạn | **T2** Giải thích mã | 5 |
| Test đỏ hoặc kết quả lệch đáp án đối chiếu | **T3** Gỡ lỗi | 8 |
| Mã đúng rồi, cần làm sạch, thêm docstring | **T4** Tái cấu trúc | 9 |
| Muốn biết bộ test / bảng đáp án đối chiếu còn thiếu gì | **T5** Phản biện bộ test | 3 hoặc 7 |
| Kiểm tra lời giải tay, hoặc soạn đề tự đặt có đáp án | **T6** | bài tập |
| Tự học Chương 4 | **T7** Gia sư (AI hỏi lại mình, không giảng hết) | — |

Prompt tốt luôn có: **vai trò**, **bối cảnh** (file nào, chương nào), **phân tích và hướng giải đã chốt**, **đáp án đối chiếu**, **hàm bị
cấm**, **yêu cầu định dạng trả lời** (công thức → mã → giải thích → đề xuất test → hạn chế).

## 4. Ghi `PROMPT_LOG.md`

### 4a. Khi nào ghi

- Ghi **sau mỗi lượt hỏi có liên quan tới bài**: sinh mã, giải thích, gỡ lỗi, soạn đề, phản biện test.
- Vài câu hỏi vặt liên tiếp về cùng một việc thì gộp vào **một** mục.
- Ghi **ngay**, đừng để cuối tuần, vì lúc đó không nhớ nguyên văn prompt.

### 4b. Ghi ở đâu, đánh số thế nào

- Thêm vào **cuối phần chương của mình** (tiêu đề `## Chương N`) để tránh conflict khi merge.
- Mã mục `[ChN-xx]`: xem mục cuối cùng của chương đó rồi cộng 1. Ví dụ đã có `[Ch3-04]` thì mục mới là `[Ch3-05]`.
- Copy khung trong phần “Mẫu một mục” ở đầu `PROMPT_LOG.md`, điền **đủ mọi dòng**.
- Dán **nguyên văn** prompt, không tóm tắt. Đoạn mã dài thì ghi mã commit thay vì dán cả đoạn.
- Dòng “Kiểm chứng” phải có **bằng chứng**: test nào, sai số bao nhiêu, kết quả `pytest`. Rồi mới ghi ĐÚNG hoặc SAI.
- Cập nhật bảng **Thống kê** ở đầu file trong buổi họp cuối tuần (một người sửa để tránh conflict).

### 4c. Ví dụ một mục AI sai

> Ví dụ **minh hoạ** để thấy mức chi tiết cần có. **Không** chép vào log.

```markdown
### [Ch1-03] Sinh inverse_gj – AI lén dùng np.linalg.inv
- Người thực hiện / công cụ: Khang / ChatGPT (GPT-x)
- Template: T1
- Mục tiêu: sinh inverse_gj pass 11 test trong test_inverse_gj.py
- Prompt: "<dán nguyên văn>"
- Kết quả AI: hàm Gauss–Jordan đúng, nhưng cuối hàm thêm `assert np.allclose(M[:, n:], np.linalg.inv(A))` "để tự kiểm tra"
- Kiểm chứng: pytest → 10 passed, 1 failed (test_no_forbidden_operations_in_source: gọi hàm bị cấm: inv) → SAI
- Nguyên nhân: AI coi np.linalg.inv là "kiểm tra" chứ không phải "cài đặt", nên tưởng không vi phạm
- Prompt sửa lỗi: "Bỏ mọi lời gọi np.linalg.* trong hàm, kể cả để kiểm tra. Việc kiểm tra nằm trong test."
- Kết quả cuối: 11 passed (commit a1b2c3d)
- Bài học: test so giá trị không phát hiện được lỗi này; test ast bắt được. Prompt phải nói "cấm cả khi dùng để kiểm tra".
```

### 4d. `PROMPT_LOG.md` khác `chapters/chN/prompts.md` thế nào

| | `PROMPT_LOG.md` | `chapters/chN/prompts.md` |
|---|---|---|
| Chứa gì | **Mọi** lần dùng AI | **Chọn lọc** ≥ 2 prompt tiêu biểu, trong đó ≥ 1 prompt AI sai hoặc chưa tốt |
| Khi nào viết | Ngay sau mỗi lần dùng AI | Cuối chương |
| Mục đích | Bằng chứng đầy đủ, thiếu bị trừ 30% | Phân tích: vì sao sai, phát hiện ở bước nào, bài học |

## 5. Dấu hiệu AI sai

Thấy một trong các dấu hiệu dưới thì **dừng lại kiểm tra**, đừng tin chỉ vì test xanh hay AI nói “đã kiểm tra”.

| Dấu hiệu | Cách phát hiện |
|---|---|
| Dùng hàm bị cấm, kể cả “chỉ để kiểm tra” | Test `ast` (file 03, bước 7) |
| Tự đổi spec: đổi tên hàm, thứ tự tham số, trả về `None` thay vì `raise ValueError` | Đọc `git diff`, so với spec |
| **Sửa test** cho pass | `git diff chapters/` phải trống sau bước sinh mã |
| Bịa hàm không tồn tại (vd. `np.linalg.gram_schmidt`) | `python -c "import numpy as np; print(np.linalg.gram_schmidt)"` báo `AttributeError` là bịa |
| Nhầm quy ước: gradient cột hay hàng, `ddof` = 0 hay 1, P(B→S) hay P(S→B), S² chia n hay n − 1 | Spec phải ghi rõ quy ước; test bằng ví dụ tính tay |
| So sánh số thực bằng `== 0` | Đọc mã, tìm `== 0` |
| Test sinh đáp án bằng chính hàm đang kiểm tra | Đọc test: đáp án phải đến từ nguồn khác |
| Test xᵀAx chỉ dùng A đối xứng, nên lỗi `2Ax` thay vì `(A + Aᵀ)x` không lộ | Luôn có một test với A **không** đối xứng |
| Giải thích trôi chảy nhưng công thức khác bài giảng | Đối chiếu slide; hỏi lại “công thức này lấy từ đâu?” |
| Nói “đã chạy test, tất cả pass” | AI trên web **không chạy** được repo của bạn. Luôn tự chạy `pytest` |

## 6. Khi AI sai

1. **Đừng** chỉ gõ “sai rồi, sửa lại”. Dùng **T3**: dán thông báo lỗi, input nhỏ nhất tái hiện, kết quả mong đợi.
2. Tự đoán nguyên nhân trước khi hỏi. Đoán đúng hay sai đều ghi vào log, vì đó là chất liệu cho phản tư.
3. Sau 3 lần sửa vẫn sai: dừng lại, xem spec có mơ hồ không (quy tắc dừng trong [flow/flow.md](../flow/flow.md)).
   Có thể tự viết đoạn khó rồi chỉ nhờ AI review.
4. AI lặp lại cùng một lỗi ở nhiều hàm: đề xuất thêm quy tắc vào `flow/RULES.md` mục 7, kèm mã prompt log.

## 7. Chuẩn bị vấn đáp ngay khi làm

- Xong mỗi hàm, **đóng AI**, giải thích cho người phản biện bằng lời của mình (GATE 3).
- Với dòng quan trọng nhất, trả lời được câu “bỏ dòng này thì chuyện gì xảy ra?”.
- Đọc hiểu ít nhất 2 chương ngoài phần của mình (đã ghi trong file công việc).

## 8. Không làm

- Không để AI viết thay `analysis.md`, `selfstudy.md`, phần phản tư. Những phần này phải **bằng lời của mình**,
  AI chỉ góp ý.
- Không dán mật khẩu, token, thông tin cá nhân (MSSV, số điện thoại) vào prompt.
- Không dán cả chương, cả repo cho AI. Chỉ đưa spec, test và đoạn mã liên quan.
- Không xoá mục log của lần AI sai cho “đẹp”. Những mục đó được điểm.
