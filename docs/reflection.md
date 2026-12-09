# Reflection Report (C2) – Bản cập nhật

> **Trạng thái: bản dự thảo cần nhóm hoàn thiện.** ZIP mới chỉ có prompt log của Pilot, Chương 2 và một mục Chương 5; các chương 1, 3, 4, 6 chưa có dữ liệu prompt. Vì vậy đây chưa phải thống kê cuối cùng của cả nhóm.

## 1. Tổng hợp thống kê theo PROMPT_LOG hiện có

Tính theo các mục đã ghi trong `PROMPT_LOG.md` sau cập nhật:

| Phần | Số prompt được ghi | Ghi chú |
|---|---:|---|
| Pilot | 2 | Có một mục Pilot-01 |
| Chương 2 | 4 | Ch2-01 đến Ch2-04 |
| Chương 5 | 4 | Ch5-01 |
| Chương 1, 3, 4, 6 | 10 | Chưa có mục trong ZIP |
| **Tổng đã ghi** | **20** | Chưa đại diện đầy đủ cho hoạt động AI toàn nhóm |

Theo phân loại hiện có, Pilot 1/1, Chương 2 có 1 prompt được đánh dấu đúng ngay lần đầu; Chương 5 1/1. Cách chấm “đúng ngay lần đầu” cần cả nhóm thống nhất lại khi bổ sung nhật ký của các chương. Chương 2 ghi nhận ít nhất một lỗi số học (expected value sai dấu) và một lỗi quy ước toán (ma trận chuyển cơ sở sai chiều theo quy ước repo); chưa ghi nhận lỗi API.

**Lưu ý kiểm chứng:** `python -m pytest` vừa chạy lại thành công: **129 passed**. `python notebooks/ch2_demo.py` cũng chạy thành công. Script mutation testing không hoàn tất trong lần rà soát này (timeout khi chạy mutant M11; lần chạy cũng báo bỏ qua M08), do đó báo cáo này không khẳng định đã tái xác nhận 32/32 mutant ở đợt hiện tại.

## 2. Các lỗi / vấn đề AI đáng nhớ có bằng chứng

Hiện prompt log đủ căn cứ để phân loại **5 vấn đề** dưới đây; trong đó có lỗi AI trực tiếp và vấn đề do chất lượng đầu vào. Dòng 5 do Khang bổ sung từ Chương 1 (09/12/2026). Các thành viên phụ trách Chương 3, 4, 6 cần bổ sung case có prompt, câu trả lời, cách phát hiện và cách sửa.

| # | Vấn đề có bằng chứng | Nguyên nhân / nơi phát hiện | Cách xử lý và bài học |
|---|---|---|---|
| 1 | **Ch2-02: expected matrix của `similar_matrix` sai dấu**, AI đưa `[[2,1],[0,3]]` thay vì `[[2,-1],[0,3]]`. | AI tính tay nhầm dấu ở cột biến đổi; người làm kiểm tra lại trước lần chạy test. | Sửa expected value, không sửa hàm. Luôn kiểm đáp án tính tay bằng phép biến đổi độc lập hoặc oracle. |
| 2 | **Ch2-03: ma trận chuyển cơ sở sai chiều theo quy ước dự án.** | Prompt không nêu định nghĩa P; AI trả `S⁻¹B`, trong khi `spec.md` quy định `P(B→S)=B⁻¹S`. Tọa độ `[u]B` AI tính riêng vẫn đúng. | Viết quan hệ `[u]B=P[u]S` trong spec và prompt; kiểm tra bằng một vector cụ thể. |
| 3 | **Ch2-01: spec và code không khớp về bước Newton.** | Spec ban đầu mô tả “chỉnh Newton”, nhưng implementation dùng Durand–Kerner. | Sửa spec cho đúng thuật toán thật, đồng thời ghi rõ hạn chế hội tụ với nghiệm bội. |
| 4 | **Ch5-01: AI không đọc chắc ký hiệu trên ảnh slide mờ và phải đoán nội dung.** | Nhật ký ghi lần đầu chỉ đọc được nội dung chung; ảnh rõ hơn mới phân biệt được ký hiệu. | Gửi ảnh rõ, yêu cầu AI tách phần đọc được khỏi phần suy đoán; chưa xác nhận cách hiểu “2 bài VD” với giảng viên thì không coi là yêu cầu đã chốt. |
| 5 | **Ch1-07: phân tích bài (X − A)·Aᵀ = B ghi sai shape**, AI viết “B không cần vuông” và bảng đáp án có dòng A 4×4, B 3×4. | AI suy shape từ vế phải B·(Aᵀ)⁻¹ mà bỏ qua phép trừ X − A ở vế trái, phép trừ này buộc X cùng cỡ A nên B phải là n×n. Lỗi lộ ra ở bước viết code, khi hàm `add` tự cài (không broadcasting) từ chối hai ma trận khác cỡ. | Giữ dòng sai có gạch ngang trong hồ sơ, sửa bảng đáp án (B 4×4, thêm dòng B 3×2 phải báo lỗi), `solve_X` kiểm tra `B.shape == A.shape`. Bài học: kiểm tra shape cho mọi phép toán trong phương trình, kể cả vế trái. |

### Phân biệt lỗi AI và mutation testing

M07 (đảo chiều P), M28 (chia N thay N−1), M29 (không trừ trung bình), M30 (chọn trị riêng nhỏ nhất) là các **mutant** trong `mutation_check.py`. Chúng chứng minh bộ test có thể bắt một số lỗi giả, nhưng không chứng minh AI đã từng sinh đúng các lỗi đó. Tương tự, mutant Gram–Schmidt bỏ chuẩn hóa không phải là lỗi AI được ghi trong prompt log.

## 3. Prompt hiệu quả và điều cần thay đổi

- **Ch2-01:** prompt tổng thể có hiệu quả vì đi kèm repository, RULES và phân công, giúp AI triển khai được nhiều phần của Chương 2. Tuy nhiên nó quá rộng, sinh phần lớn chương trong một lượt và không lưu T0/T0b riêng cho từng bài; vì vậy không đáp ứng đầy đủ flow mới.
- **Ch2-02:** yêu cầu viết test trước giúp lộ lỗi expected value, nhưng người làm vẫn phải tự kiểm đáp án trước khi chạy test.
- **Ch2-03:** prompt cố ý không nêu quy ước giúp phát hiện rủi ro AI tự chọn hướng ma trận khác với quy ước nhóm. Bài học là phải nêu phương trình tọa độ, không chỉ tên P.
- **Ch2-04:** dùng tài liệu phân công mới làm nguồn đối chiếu, phát hiện mâu thuẫn giữa hồ sơ cũ và yêu cầu 9 mục.

Flow mới yêu cầu đơn vị làm việc là **một bài toán**, mỗi bài có hồ sơ đủ 9 mục: đề; AI phân tích; hướng giải và đáp án đối chiếu; code; hiểu code; kết quả; test; gỡ lỗi; phản tư. Các hồ sơ Chương 2 mới được thêm trong `chapters/ch2_vector_spaces/bai/`. Transcript T0/T0b lịch sử không có trong ZIP nên bản cập nhật ghi rõ đây là nội dung bổ sung, không giả làm hội thoại cũ.

## 4. Ranh giới: việc nên tự làm và việc có thể giao AI

| Hoạt động | Người học cần chịu trách nhiệm | AI có thể hỗ trợ |
|---|---|---|
| Chọn quy ước, giả định, định nghĩa | Đọc bài giảng, chốt công thức và shape | Nêu các cách hiểu có thể có, chỉ ra điểm mơ hồ |
| Hướng giải và đáp án đối chiếu | Chốt đáp án từ tính tay / nguồn độc lập trước code | Đề xuất bước giải, tính thử và nêu oracle |
| Viết hàm và test | Đọc, sửa, hiểu và chịu trách nhiệm mã | Sinh bản nháp hàm, test biên, test tính chất |
| Kiểm chứng | Chạy pytest, xem kết quả, kiểm tra độ ổn định | Gợi ý test, đọc log lỗi, đề xuất nguyên nhân |
| Phản tư và vấn đáp | Viết bằng trải nghiệm thật, tự giải thích được | Gợi ý cấu trúc và phát hiện chỗ thiếu |

## 5. Việc cần hoàn tất để chốt C2

1. Các thành viên bổ sung prompt log của Chương 1, 3, 4, 6 và các vấn đề AI đáng nhớ; điền lại thống kê chung.
2. ~~Bổ sung ít nhất một lỗi AI có bằng chứng để thay dòng số 5 đang chờ.~~ Đã có: [Ch1-07], Khang bổ sung ngày 09/12/2026.
3. Anh Hoàng đối chiếu 9 hồ sơ Chương 2 với slide gốc; điền số trang/slide và viết lại phần GATE 3, GATE 5 bằng lời của mình.
4. Xác nhận số liệu mutation testing trên môi trường nhóm; không dùng kết quả 32/32 cũ khi chưa tái chạy thành công trong đợt này.
5. Sau khi đủ dữ liệu, cập nhật báo cáo PDF tổng hợp và xuất `docs/reflection.pdf`.

**Kết luận tạm thời:** code Chương 2 hiện vượt qua 129 test của repository và demo chạy được. Hồ sơ Chương 2 đã được mở rộng theo flow 9 mục, đồng thời sửa các kết luận phản tư sai trước đây. Tuy vậy, C2 chưa thể coi là bản cuối của cả nhóm cho đến khi có số liệu các chương còn lại và xác nhận cá nhân của Anh Hoàng.

## 6. Phản tư Chương 5
Chương 5 để lại hai lỗi đáng nhớ, cả hai đều lộ ra nhờ có đáp án đối chiếu chốt trước khi viết code.

Lỗi thứ nhất nằm ở test biên S = R trong [Pilot-02]: AI giả định nghiệm LP là duy nhất nên test chốt một nghiệm cụ thể, trong khi bài toán có hai nghiệm tối ưu cùng giá trị. Test biên được sửa lại để chỉ kiểm giá trị tối ưu và các ràng buộc, không chốt một nghiệm cụ thể nào. Bài học rút ra là phải phân biệt giá trị tối ưu duy nhất với nghiệm tối ưu duy nhất khi viết test: chốt đáp án là chốt giá trị, không phải chốt nghiệm.

Lỗi thứ hai là cấu hình test decay ở [Ch5-03]: decay = 0.99 tắt bước quá nhanh nên gradient descent không hội tụ; đổi sang decay = 0.999 thì hội tụ. Bài học là bước giảm dần phải giảm đủ chậm để tổng quãng đường không bị chặn trước khi tới đích, và tiêu chí hội tụ phải kiểm bằng chuẩn gradient chứ không chỉ đếm số vòng lặp.

Bài học chung xuyên suốt chương là chốt đáp án tính tay trước khi viết code. Đáp án f* = 64 000 (VD1) và f* = 700 (VD2) đều được chốt trước khi có code, nhờ đó test có chuẩn độc lập để đối chiếu thay vì biến đầu ra của thư viện thành đáp án.

## 7. Phản tư Chương 1 và Phần C1 (Khang)
Chương 1 là chương đầu tiên chạy hết flow chín bước, nên phần lớn lỗi ở đây là lỗi của quy trình chứ chưa phải lỗi toán khó. Nhật ký có 10 prompt cho Chương 1, trong đó 6 prompt cho kết quả dùng được ngay. Bốn lần còn lại đều có ghi cách phát hiện.

Lỗi em nhớ nhất là lỗi shape ở bài (X − A)·Aᵀ = B ([Ch1-07]). Ở bước phân tích, AI ghi B không cần vuông, bảng đáp án còn có dòng A 4×4, B 3×4. AI chỉ nhìn vế phải B·(Aᵀ)⁻¹ mà quên phép trừ X − A ở vế trái, trong khi phép trừ này buộc X cùng cỡ với A. Lỗi không lộ ra ở bước phân tích hay bước chốt đáp án mà lộ ra lúc ghép code, vì hàm `add` tự cài không cho broadcasting. Nếu dùng `A + B` của NumPy thì rất có thể nhóm em đã không thấy. Từ đó em kiểm tra shape cho mọi phép toán trong phương trình, kể cả vế trái.

Lỗi thứ hai cho em thấy test xanh chưa đủ. Lần đầu thử phá code với 10 lỗi giả ([Ch1-04]), có 1 lỗi sống sót: `rank` tìm pivot từ hàng c thay vì hàng r. Không test nào có ma trận phải bỏ qua một cột, dù chính bước phân tích đã nêu “bỏ cột, giữ hàng” là điểm đặc biệt. Thêm ma trận [[1, 1, 0], [0, 0, 1], [0, 0, 0]] (hạng 2) thì lỗi bị bắt. Về sau nhóm em mở rộng lên 25 lỗi giả và không lỗi nào sống sót.

Lỗi thứ ba đến muộn nhất. Khi đối chiếu với slide ở GATE 1 ([Ch1-09]), em thấy phân tích của AI gọi “hạng là số hàng khác 0 của dạng bậc thang” là định nghĩa, trong khi slide tr. 10 định nghĩa hạng qua định thức con. Code không sai, nhưng nói như vậy khi vấn đáp là sai khái niệm. Lần đối chiếu này cũng cho thấy hai đề mẫu đang dùng số liệu nhóm tự chọn trong khi slide có số liệu cụ thể. Lỗi lọt qua lâu như vậy vì GATE 1 được làm sau khi đã có code, ngược với thứ tự của flow.

Phần C1 có một lỗi khác loại ([C1-02]). Ở bước hướng giải, AI đặt đáp án “độ chính xác trên tập test > 0,75” mà không tính gì. Pipeline chạy ra 0,7333 và scikit-learn cũng ra đúng 0,7333, nên code không sai mà đáp án sai. Giới hạn Bayes của dữ liệu tính bằng Monte Carlo là 0,832, sai số chuẩn với 90 mẫu test là 0,039, nên 0,7333 vẫn nằm trong khoảng ba sai số chuẩn quanh giới hạn Bayes. Bài học là ngưỡng của một kiểm tra thống kê phải được tính từ mô hình, và khi kết quả lệch đáp án thì phải xem oracle trước khi sửa code.

Em cho rằng chốt đáp án trước khi viết code là bước đáng giữ nhất trong flow. Cả bốn lỗi trên đều được phát hiện nhờ có một nguồn độc lập để so: tính tay, slide, thử phá code hoặc thư viện oracle. Hạn chế lớn nhất của cách nhóm em làm Chương 1 là T0, T0b và T1 chạy trong cùng một phiên AI, nên AI dễ tự xác nhận lại phân tích của chính nó; tách phiên hoặc để một bạn khác đọc phân tích trước sẽ khách quan hơn. Hạn chế thứ hai là GATE 3 chưa có câu hỏi của người phản biện trong PR, nên phần hiểu code của Chương 1 hiện chỉ có lời tự giải thích ở mục 5 của 11 hồ sơ.
