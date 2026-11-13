# A1. Flow Vibe Coding của nhóm

> Nguyên tắc: **AI sinh mã, con người chịu trách nhiệm về đặc tả, kiểm chứng và hiểu mã.**

## 1. Sơ đồ

Mã nguồn sơ đồ: [flow.mmd](flow.mmd) (xem trên GitHub, hoặc dán vào https://mermaid.live để xuất `flow.png`).

```mermaid
flowchart TD
    S["1. Đặc tả<br/>spec.md"] --> G1{"GATE 1<br/>Spec đủ input/output,<br/>shape, biên?"}
    G1 -- "chưa" --> S
    G1 -- "đủ" --> O["2. Oracle + test case<br/>(viết TRƯỚC khi sinh mã)"]
    O --> G2{"GATE 2<br/>Test chạy và FAIL<br/>đúng lý do? (red)"}
    G2 -- "không" --> O
    G2 -- "có" --> P["3. Prompt có ngữ cảnh<br/>(template + RULES.md)"]
    P --> C["4. Sinh mã<br/>từng hàm nhỏ"]
    C --> U["5. Đọc – hiểu – giải thích<br/>đối chiếu công thức"]
    U --> G3{"GATE 3<br/>Tự giải thích được<br/>từng dòng?"}
    G3 -- "không" --> P
    G3 -- "được" --> V["6. Kiểm chứng<br/>pytest, oracle độc lập,<br/>biên, sai số số học"]
    V --> G4{"GATE 4<br/>Toàn bộ test pass?"}
    G4 -- "fail" --> D["7. Gỡ lỗi<br/>tái hiện tối thiểu,<br/>nguyên nhân gốc"]
    D -- "lỗi do mã" --> P
    D -- "lỗi do spec/oracle" --> S
    G4 -- "pass" --> R["8. Tái cấu trúc<br/>docstring, README"]
    R --> G5{"GATE 5<br/>Definition of Done<br/>(checklist.md)"}
    G5 -- "thiếu" --> R
    G5 -- "đủ" --> F["9. Phản tư<br/>PROMPT_LOG, analysis.md"]
    F -. "cải tiến flow / RULES" .-> S
```

## 2. Các bước và sản phẩm

| # | Bước | Ai làm chính | Việc cụ thể | Sản phẩm |
|---|---|---|---|---|
| 1 | Đặc tả | **Người** | Viết input/output, ký hiệu, shape, dtype, ràng buộc thư viện, trường hợp biên theo [spec_template.md](spec_template.md) | `chapters/chN/spec.md` |
| 2 | Oracle + test | **Người** (AI chỉ gợi ý) | Chọn cách biết kết quả đúng: tính tay, công thức đóng, hàm thư viện, tính chất toán học. Viết test **trước**, chạy để thấy fail | `chapters/chN/tests/test_*.py` |
| 3 | Prompt | Người | Dùng [prompt_templates.md](prompt_templates.md), dán spec, nêu hàm bị cấm | Mục trong `PROMPT_LOG.md` |
| 4 | Sinh mã | AI | Mỗi lần **một hàm nhỏ**, không sinh cả chương | Commit nhỏ trong `mlmath/chN.py` |
| 5 | Hiểu mã | **Người** | Đọc từng dòng, nhờ AI giải thích (template T2), tự viết lại lời giải thích, đối chiếu công thức | Ghi chú trong docstring / `analysis.md` |
| 6 | Kiểm chứng | Máy + người | `pytest`, so với NumPy/SciPy, kiểm tra tính chất, biên, sai số theo số điều kiện | Kết quả `pytest` dán vào log |
| 7 | Gỡ lỗi | Người + AI | Đưa AI: thông báo lỗi, input tối thiểu tái hiện, kết quả kỳ vọng (template T3). Ghi nguyên nhân gốc | Mục “Nhật ký lỗi” trong `PROMPT_LOG.md` |
| 8 | Tái cấu trúc | AI + người | Làm sạch, docstring, ví dụ chạy (template T4). **Chạy lại test sau khi sửa** | Mã cuối + README |
| 9 | Phản tư | **Người** | AI sai ở đâu, prompt nào hiệu quả, có cần sửa RULES/flow không | `analysis.md`, `PROMPT_LOG.md` |

## 3. Vì sao thứ tự như vậy

1. **Spec trước mọi thứ**: nếu chưa nói rõ shape, dtype, cách xử lý ma trận suy biến thì AI sẽ tự đoán.
   Mỗi lần chạy, nó có thể đoán khác nhau.
2. **Oracle và test trước khi sinh mã** (nhóm cải tiến so với khung tham chiếu: chuyển *viết test* lên bước 2).
   Nếu để AI viết mã rồi mới viết test, rất dễ rơi vào kiểu test **vòng tròn**: lấy chính output của hàm làm
   đáp án, hoặc chỉ kiểm tra điều hiển nhiên như shape. Viết test trước, từ một nguồn độc lập, buộc đáp án
   phải có trước khi có mã.
3. **Hiểu mã trước khi kiểm chứng**: test pass chưa chứng minh mã đúng, vì có thể bộ test còn thiếu. Đọc
   hiểu trước giúp phát hiện các nhánh test chưa phủ (ví dụ pivot bằng 0), và khi test fail thì biết ngay
   phải nhìn vào đâu.
4. **Gỡ lỗi quay về Prompt hoặc về Spec**: không phải lỗi nào cũng do mã. Nếu nguyên nhân gốc là spec mơ hồ
   hoặc oracle sai, phải sửa từ gốc. Chỉ đổi prompt thì lỗi sẽ quay lại.
5. **Phản tư cuối mỗi vòng**: bài học được ghi vào `RULES.md` (ví dụ “luôn yêu cầu nêu quy ước gradient cột
   hay hàng”), nên các vòng sau ít lặp lại lỗi cũ.

## 4. Cổng chất lượng (không được bỏ qua)

| Cổng | Điều kiện để đi tiếp | Nếu bỏ qua thì sao |
|---|---|---|
| **GATE 1** Spec | Có đủ: công thức, input (shape, dtype), output, ràng buộc thư viện, ≥ 2 trường hợp biên, oracle | AI tự quyết định cách xử lý biên, mỗi lần sinh lại mỗi khác |
| **GATE 2** Test đỏ | Test đã viết, chạy và **fail vì chưa có hàm** (không phải fail vì test sai cú pháp) | Không chứng minh được test có khả năng bắt lỗi |
| **GATE 3** Hiểu mã | Một thành viên **không phải người prompt** giải thích được mã cho người còn lại | Mất 50% điểm khi vấn đáp |
| **GATE 4** Test xanh | `pytest` pass toàn bộ, có ít nhất một oracle độc lập với hàm đang kiểm tra | Bị trừ điểm vì “test cho có” |
| **GATE 5** DoD | Đủ mọi mục trong [checklist.md](checklist.md) | Hàm chưa xong nhưng bị coi là xong |

## 5. Quy tắc dừng vòng lặp

- Cùng một lỗi mà sửa bằng AI quá **3 lần** vẫn không được: dừng prompt, tự giải tay trên ví dụ nhỏ nhất,
  rồi viết lại prompt kèm lời giải tay đó.
- Nếu AI liên tục đề xuất dùng hàm bị cấm: nhắc lại ràng buộc ngay ở đầu prompt và đưa vào `RULES.md`.
