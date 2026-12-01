# A1. Flow Vibe Coding của nhóm

> Nguyên tắc: **mỗi bài toán đi qua đủ trình tự phân tích → hướng giải → code → kết quả → test.**
> AI được dùng ở cả bước phân tích và bước viết code. Con người chịu trách nhiệm **kiểm tra phân tích**, **chốt đáp án
> đối chiếu** và **hiểu code**. Giá trị của bài nằm ở việc nhóm trình bày được quy trình này, không phải ở việc bảo AI
> “giải bài này”.

Đơn vị làm việc là **một bài toán**: đề mẫu bài giảng, đề tự đặt, hoặc một mục “Cài đặt bắt buộc” của chương. Mỗi bài
có một hồ sơ theo [bai_toan_template.md](bai_toan_template.md). Các hàm dùng chung sinh ra trong lúc giải bài nằm
trong `mlmath/chN.py`.

## 1. Sơ đồ

Mã nguồn sơ đồ: [flow.mmd](flow.mmd) (xem trên GitHub, hoặc dán vào https://mermaid.live để xuất `flow.png`).
Ô màu xanh là bước AI làm chính, ô màu vàng là cổng chất lượng do người kiểm tra.

```mermaid
flowchart TD
    E["1. Đề bài<br/>chép đề + số liệu<br/>vào hồ sơ bài toán"] --> A["2. AI phân tích bài toán<br/>dạng toán, kiến thức, công thức<br/>(template T0, CHƯA viết code)"]
    A --> G1{"GATE 1<br/>Phân tích đúng<br/>so với bài giảng?"}
    G1 -- "sai / thiếu" --> A
    G1 -- "đúng" --> H["3. AI phân tích hướng giải<br/>các bước, hàm cần cài,<br/>cách kiểm tra kết quả (T0b)"]
    H --> G2{"GATE 2<br/>Hướng giải khả thi,<br/>không dùng hàm cấm,<br/>đã có đáp án đối chiếu?"}
    G2 -- "chưa" --> H
    G2 -- "đủ" --> C["4. AI viết code giải<br/>từng hàm nhỏ (T1)"]
    C --> U["5. Đọc – hiểu code<br/>đối chiếu hướng giải (T2)"]
    U --> G3{"GATE 3<br/>Tự giải thích được<br/>từng khối?"}
    G3 -- "không" --> C
    G3 -- "được" --> K["6. Chạy ra kết quả<br/>trên số liệu đề,<br/>diễn giải ý nghĩa"]
    K --> T["7. Test kết quả<br/>so đáp án đối chiếu,<br/>tính chất, trường hợp biên"]
    T --> G4{"GATE 4<br/>Toàn bộ test pass?"}
    G4 -- "fail" --> D["8. Gỡ lỗi<br/>tìm nguyên nhân gốc (T3)"]
    D -- "lỗi code" --> C
    D -- "lỗi hướng giải" --> H
    D -- "lỗi phân tích" --> A
    G4 -- "pass" --> F["9. Phản tư + hoàn thiện<br/>AI đúng/sai ở bước nào"]
    F --> G5{"GATE 5<br/>Definition of Done<br/>(checklist.md)"}
    G5 -- "thiếu" --> F
    G5 -. "cải tiến flow / RULES" .-> E

    classDef gate fill:#fde68a,stroke:#b45309,color:#000;
    classDef ai fill:#dbeafe,stroke:#1d4ed8,color:#000;
    class G1,G2,G3,G4,G5 gate;
    class A,H,C ai;
```

## 2. Các bước và sản phẩm

| # | Bước | Ai làm chính | Việc cụ thể | Sản phẩm (mục trong hồ sơ bài toán) |
|---|---|---|---|---|
| 1 | Đề bài | Người | Chép đề, số liệu, yêu cầu đầu ra. Không tóm tắt lại theo ý mình | Mục 1 – Đề bài |
| 2 | **Phân tích bài toán** | **AI** (template **T0**) | AI xác định: dạng toán, thuộc chương/kiến thức nào, công thức, ký hiệu và shape, giả định. **Cấm viết code** ở bước này | Mục 2 – AI phân tích (dán nguyên văn) + nhận xét của người |
| 3 | **Phân tích hướng giải** | **AI** (template **T0b**), người chốt | AI đề xuất các bước giải, hàm cần tự cài (dùng lại hàm chương trước), hàm thư viện bị cấm/được phép, **cách kiểm tra kết quả**. Người chốt spec và **đáp án đối chiếu** (tính tay, công thức đóng, thư viện oracle, tính chất) **trước khi có code** | Mục 3 – Hướng giải, spec, đáp án đối chiếu |
| 4 | Viết code | AI (template **T1**) | Mỗi lần **một hàm nhỏ**, bám hướng giải đã chốt | `mlmath/chN.py`, script giải bài |
| 5 | Hiểu code | **Người** (AI hỗ trợ, **T2**) | Đọc từng khối, đối chiếu với hướng giải, chạy tay ví dụ nhỏ, tự viết lời giải thích | Mục 5 – Giải thích code |
| 6 | Chạy ra kết quả | Máy + người | Chạy lời giải trên số liệu đề, ghi kết quả, **diễn giải ý nghĩa** (vd. kho nào còn dư, công trình nào thiếu hàng) | Mục 6 – Kết quả |
| 7 | Test kết quả | Máy + người | Viết test dùng **đáp án đối chiếu đã chốt ở bước 3**, thêm tính chất và trường hợp biên; chạy `pytest` | `chapters/chN/tests/test_*.py`, mục 7 |
| 8 | Gỡ lỗi | Người + AI (**T3**) | Tìm nguyên nhân gốc: lỗi code → bước 4; lỗi hướng giải → bước 3; lỗi phân tích → bước 2 | Mục 8, `PROMPT_LOG.md` |
| 9 | Phản tư | **Người** | AI đúng/sai ở bước nào, prompt nào hiệu quả, có cần sửa RULES/flow không | Mục 9, `analysis.md`, `PROMPT_LOG.md` |

## 3. Vì sao thứ tự như vậy

1. **Phân tích trước khi code.** Nếu đưa đề rồi bảo AI giải ngay, AI chọn công thức thay cho mình, và nhóm không có
   gì để kiểm tra hay trình bày. Tách bước phân tích ra giúp thấy rõ AI hiểu đề đúng hay sai: chọn đúng dạng toán
   chưa (vận tải mở hay đóng?), công thức có khớp bài giảng không (gradient dạng cột hay hàng?). Lỗi ở bước này rẻ
   nhất để sửa.
2. **Hướng giải trước khi code.** Hướng giải buộc AI và nhóm thống nhất các bước, hàm nào phải tự cài, hàm nào bị
   cấm. Code sinh ra sau đó có thể đối chiếu từng khối với từng bước.
3. **Đáp án đối chiếu được chốt ở bước 3, test chạy ở bước 7.** Trình tự vẫn là code → kết quả → test, nhưng đáp án
   kỳ vọng phải có **trước** khi nhìn thấy kết quả của code, và phải lấy từ nguồn độc lập. Nếu viết test sau khi đã
   thấy kết quả, rất dễ rơi vào test **vòng tròn** (lấy chính output của code làm đáp án).
4. **Hiểu code trước khi chạy kết quả.** Test pass chưa chứng minh code đúng, vì bộ test có thể còn thiếu. Đọc hiểu
   trước giúp phát hiện trường hợp chưa xử lý (pivot bằng 0, bài vận tải không cân bằng).
5. **Gỡ lỗi quay về đúng bước gây lỗi.** Không phải lỗi nào cũng do code. Nếu AI phân tích sai dạng toán thì sửa code
   bao nhiêu lần cũng không đúng.
6. **Phản tư cuối mỗi bài.** Ghi lại AI đúng/sai ở **bước nào** của quy trình. Đây là nội dung chính của báo cáo.

## 4. Cổng chất lượng (không được bỏ qua)

| Cổng | Điều kiện để đi tiếp | Nếu bỏ qua thì sao |
|---|---|---|
| **GATE 1** Phân tích | Người đối chiếu phân tích của AI với bài giảng: đúng dạng toán, đúng công thức, đủ giả định. Ghi rõ chỗ AI sai/thiếu | Code đúng cho một bài toán khác |
| **GATE 2** Hướng giải | Các bước khả thi; không dùng hàm bị cấm; có spec (input/output, shape, ≥ 2 trường hợp biên); **đã có đáp án đối chiếu từ nguồn độc lập** | Không có gì để kiểm tra kết quả, test dễ thành vòng tròn |
| **GATE 3** Hiểu code | Người làm giải thích được từng khối; một thành viên khác nghe và hỏi ít nhất 1 câu | Mất 50% điểm khi vấn đáp |
| **GATE 4** Test xanh | `pytest` pass toàn bộ; kết quả khớp đáp án đối chiếu trong sai số đã nêu | Bị trừ điểm vì “test cho có” |
| **GATE 5** DoD | Đủ mọi mục trong [checklist.md](checklist.md), hồ sơ bài toán điền đủ 9 mục | Bài chưa xong nhưng bị coi là xong |

## 5. Quy tắc dừng vòng lặp

- Cùng một lỗi mà sửa bằng AI quá **3 lần** vẫn không được: dừng prompt, tự giải tay trên ví dụ nhỏ nhất,
  rồi viết lại prompt kèm lời giải tay đó.
- AI phân tích sai dạng toán hai lần liên tiếp: đưa thêm trích đoạn bài giảng (định nghĩa, công thức) vào prompt T0.
- Nếu AI liên tục đề xuất dùng hàm bị cấm: nhắc lại ràng buộc ngay ở đầu prompt và đưa vào `RULES.md`.

## 6. Thay đổi so với phiên bản đầu

Phiên bản đầu (dùng cho pilot lần 1 với `matmul`) bắt đầu bằng việc người tự viết spec, và lấy **hàm** làm đơn vị.
Sau khi giảng viên nhấn mạnh quy trình “đưa bài toán cho AI phân tích → phân tích hướng giải → code → kết quả →
test”, nhóm sửa lại:

| Trước | Sau |
|---|---|
| Đơn vị là một hàm | Đơn vị là một **bài toán**, hàm là sản phẩm phụ |
| Người tự viết spec, AI chỉ nhắc lại công thức ngay trước khi code | Thêm 2 bước AI **phân tích bài toán** và **phân tích hướng giải**, có cổng kiểm tra riêng |
| Viết và chạy test (thấy đỏ) trước khi code | **Chốt đáp án đối chiếu** trước khi code, **chạy test sau** khi có kết quả |
| Không có bước “chạy ra kết quả” riêng | Bước 6 riêng: chạy trên số liệu đề và diễn giải ý nghĩa |
