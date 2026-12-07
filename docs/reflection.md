# Reflection Report (C2) – Bản cập nhật

> **Trạng thái: bản dự thảo cần nhóm hoàn thiện.** ZIP mới chỉ có prompt log của Pilot, Chương 2 và một mục Chương 5; các chương 1, 3, 4, 6 chưa có dữ liệu prompt. Vì vậy đây chưa phải thống kê cuối cùng của cả nhóm.

## 1. Tổng hợp thống kê theo PROMPT_LOG hiện có

Tính theo các mục đã ghi trong `PROMPT_LOG.md` sau cập nhật:

| Phần | Số prompt được ghi | Ghi chú |
|---|---:|---|
| Pilot | 1 | Có một mục Pilot-01 |
| Chương 2 | 4 | Ch2-01 đến Ch2-04 |
| Chương 5 | 1 | Ch5-01 |
| Chương 1, 3, 4, 6 | 0 | Chưa có mục trong ZIP |
| **Tổng đã ghi** | **6** | Chưa đại diện đầy đủ cho hoạt động AI toàn nhóm |

Theo phân loại hiện có, Pilot 1/1, Chương 2 có 1 prompt được đánh dấu đúng ngay lần đầu; Chương 5 1/1. Cách chấm “đúng ngay lần đầu” cần cả nhóm thống nhất lại khi bổ sung nhật ký của các chương. Chương 2 ghi nhận ít nhất một lỗi số học (expected value sai dấu) và một lỗi quy ước toán (ma trận chuyển cơ sở sai chiều theo quy ước repo); chưa ghi nhận lỗi API.

**Lưu ý kiểm chứng:** `python -m pytest` vừa chạy lại thành công: **129 passed**. `python notebooks/ch2_demo.py` cũng chạy thành công. Script mutation testing không hoàn tất trong lần rà soát này (timeout khi chạy mutant M11; lần chạy cũng báo bỏ qua M08), do đó báo cáo này không khẳng định đã tái xác nhận 32/32 mutant ở đợt hiện tại.

## 2. Các lỗi / vấn đề AI đáng nhớ có bằng chứng

Hiện prompt log chỉ đủ căn cứ để phân loại **4 vấn đề** dưới đây; trong đó có lỗi AI trực tiếp và vấn đề do chất lượng đầu vào. Chưa đủ bằng chứng để tự điền lỗi thử năm. Các thành viên phụ trách Chương 1, 3, 4, 5, 6 cần bổ sung case có prompt, câu trả lời, cách phát hiện và cách sửa.

| # | Vấn đề có bằng chứng | Nguyên nhân / nơi phát hiện | Cách xử lý và bài học |
|---|---|---|---|
| 1 | **Ch2-02: expected matrix của `similar_matrix` sai dấu**, AI đưa `[[2,1],[0,3]]` thay vì `[[2,-1],[0,3]]`. | Tính tay lại bằng định nghĩa P⁻¹AP, đáp án đúng là `[[2,-1],[0,3]]`; không có câu trả lời đúng nào khác. | Người làm tự kiểm đáp án tính tay bằng oracle độc lập (trace, `solve`) trước khi dùng. Không có bằng chứng cho lỗi ở code. |
| 2 | **Ch2-03: ma trận chuyển cơ sở sai chiều theo quy ước dự án.** | Prompt không nêu định nghĩa P; AI chọn hướng ngược spec §0 (P = S⁻¹B thay vì P = B⁻¹). | Ghi quy ước của spec §0 trong prompt; thử ví dụ nhỏ để kiểm tra P trước khi dùng. |
| 3 | **Ch2-01: spec và code không khớp về bước Newton.** | Spec ban đầu mô tả “chỉnh Newton”, nhưng implementation giải trực tiếp bằng công thức. | Sửa spec cho khớp implementation và ghi rõ vào prompt log (Ch2-01). |
| 4 | **Ch5-01: AI không đọc chắc ký hiệu trên ảnh slide mờ và phải đoán nội dung.** | Nhật ký ghi lần đầu AI chỉ đọc được nội dung chung vì ảnh mờ; phải gửi ảnh rõ và bắt AI tách phần đọc được với phần suy đoán. | Gửi ảnh rõ cho AI; bắt AI tách phần “đọc được” với phần “đoán”, đồng thời kiểm chứng đáp án bằng tính tay trước khi dùng. |
| 5 | **Chưa có bằng chứng trong ZIP – chờ nhóm bổ sung.** | Không tự chuyển các mutant M07/M28/M29/M30 thành lỗi AI đã quan sát; không tự kết luận lỗi API. | Thành viên phụ trách từng chương bổ sung case có bằng chứng khi sẵn sàng. |

### Phân biệt lỗi AI và mutation testing

M07 (đảo chiều P), M28 (chia N thay N−1), M29 (không trừ trung bình), M30 (chọn trị riêng nhỏ nhất) là **lỗi giả có chủ đích**, không phải lỗi AI đã quan sát. Không nên chuyển chúng thành lỗi AI trong C2 nếu không có prompt và câu trả lời của AI.

## 3. Prompt hiệu quả và điều cần thay đổi

- **Ch2-01:** prompt tổng thể có hiệu quả vì đi kèm repository, RULES và phân công, giúp AI triển khai được spec, mã, test và tài liệu mà không cần đoán. Điều cần làm rõ hơn: mỗi bài có hồ sơ đủ 9 mục và mỗi hàm có spec riêng; trước đó chưa có phần này nên AI gom toàn bộ Chương 2 vào một lần sinh.
- **Ch2-02:** yêu cầu viết test trước giúp lộ lỗi expected value, nhưng người làm vẫn phải tự kiểm đáp án bằng tính tay.
- **Ch2-03:** prompt cố ý không nêu quy ước giúp phát hiện rủi ro AI tự chọn hướng ma trận khác với quy ước dự án.
- **Ch2-04:** dùng tài liệu phân công mới làm nguồn đối chiếu, phát hiện mâu thuẫn giữa hồ sơ cũ và yêu cầu mới, đồng thời sửa các kết luận phản tư sai.

Flow mới yêu cầu đơn vị làm việc là **một bài toán**, mỗi bài có hồ sơ đủ 9 mục: đề; AI phân tích; hướng giải và đáp án đối chiếu; code; hiểu code (GATE 3); chạy ra kết quả; test; gỡ lỗi; phản tư (GATE 5).

## 4. Ranh giới: việc nên tự làm và việc có thể giao AI

| Hoạt động | Người học cần chịu trách nhiệm | AI có thể hỗ trợ |
|---|---|---|
| Chọn quy ước, giả định, định nghĩa | Đọc bài giảng, chốt công thức và shape | Nêu các cách hiểu có thể |
| Hướng giải và đáp án đối chiếu | Chốt đáp án từ tính tay / nguồn độc lập trước code | Đề xuất bước giải |
| Code | Đọc hiểu code, tự giải thích (GATE 3) | Viết code theo spec |
| Chạy ra kết quả | Diễn giải kết quả và kiểm tra tính hợp lý | Tính toán và vẽ |
| Test | Viết test từ đáp án đối chiếu, kiểm chứng | Đề xuất test case |
| Gỡ lỗi | Hiểu nguyên nhân và sửa | Gợi ý nguyên nhân |
| Phản tư (GATE 5) | Tự viết bằng lời của mình | Gợi ý câu hỏi phản tư |

## 5. Việc cần hoàn tất để chốt C2

1. Mỗi chương cần có prompt log riêng với mục lục và thống kê theo PROMPT_LOG.
2. Bổ sung ít nhất một lỗi AI có bằng chứng để thay dòng số 5 đang chờ.
3. Xác nhận cá nhân của Anh Hoàng về độ chính xác của báo cáo Chương 2: đối chiếu slide, câu trả lời GATE 3 và tự kiểm phần của mình trước khi báo cáo được coi là cuối.
4. Giữ các trích dẫn và con số trong báo cáo khớp với nhật ký thực tế (129 test đã chạy lại thành công; không khẳng định 32/32 mutant đã được tái xác nhận trong đợt này).

**Kết luận tạm thời:** code Chương 2 hiện vượt qua 129 test của repository và demo chạy được. Hồ sơ Chương 2 đã được mở rộng theo flow 9 mục, đồng thời sửa các kết luận phản tư sai trước đây. Tuy vậy, C2 chưa thể coi là bản cuối của cả nhóm cho đến khi có số liệu các chương còn lại và xác nhận cá nhân của Anh Hoàng.

## 6. Phản tư Chương 5
Chương 5 để lại hai lỗi đáng nhớ, cả hai đều lộ ra nhờ có đáp án đối chiếu chốt trước khi viết code.

Lỗi thứ nhất nằm ở test biên S = R trong [Pilot-02]: AI giả định nghiệm LP là duy nhất nên test chốt một nghiệm cụ thể, trong khi bài toán có hai nghiệm tối ưu cùng giá trị. Test biên được sửa lại để chỉ kiểm giá trị tối ưu và các ràng buộc, không chốt một nghiệm cụ thể nào. Bài học rút ra là phải phân biệt giá trị tối ưu duy nhất với nghiệm tối ưu duy nhất khi viết test: chốt đáp án là chốt giá trị, không phải chốt nghiệm.

Lỗi thứ hai là cấu hình test decay ở [Ch5-03]: decay = 0.99 tắt bước quá nhanh nên gradient descent không hội tụ; đổi sang decay = 0.999 thì hội tụ. Bài học là bước giảm dần phải giảm đủ chậm để tổng quãng đường không bị chặn trước khi tới đích, và tiêu chí hội tụ phải kiểm bằng chuẩn gradient chứ không chỉ đếm số vòng lặp.

Bài học chung xuyên suốt chương là chốt đáp án tính tay trước khi viết code. Đáp án f* = 64 000 (VD1) và f* = 700 (VD2) đều được chốt trước khi có code, nhờ đó test có chuẩn độc lập để đối chiếu thay vì biến đầu ra của thư viện thành đáp án.
