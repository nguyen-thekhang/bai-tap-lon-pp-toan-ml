# Báo cáo phản tư (C2) – Vibe coding cho Phương pháp toán trong Máy học

Người viết: Anh Hoàng · Cập nhật: 10/12/2026 · Nguồn số liệu: `PROMPT_LOG.md`, các `prompts.md` của từng chương.
Bản rút gọn của báo cáo này là mục C.2 trong báo cáo tổng hợp.

## 1. Thống kê sử dụng AI

| Phần | Số prompt | Đúng ngay lần đầu | Lỗi toán | Lỗi số học | Lỗi API | Lỗi khác |
|---|---:|---:|---:|---:|---:|---|
| Pilot | 2 | 1 | 0 | 0 | 0 | 2 (công cụ) |
| Ch1 | 11 | 7 | 2 | 0 | 1 | 2 (bảng đáp án thiếu; bộ kiểm tra tĩnh) |
| Ch2 | 6 | 1 | 1 | 1 | 0 | 4 (spec và mã lệch; môi trường; demo nhập cơ sở theo hàng; lỗi giả tương đương) |
| Ch3 | 8 | 5 | 0 | 0 | 0 | 4 (grad_det dùng hàm bị cấm; tên hàm Taylor lệch khung; chẩn đoán sai lỗi cvxopt; chèn nhầm mục nhật ký) |
| Ch4 | – | – | – | – | – | chưa ghi nhật ký |
| Ch5 | 4 | 2 | 1 | 0 | 0 | 1 (cấu hình decay 0,99) |
| Ch6 | – | – | – | – | – | chưa ghi nhật ký |
| C1 | 3 | 2 | 0 | 0 | 0 | 1 (ngưỡng thống kê) |
| **Tổng** | **34** | **18** | **4** | **1** | **1** | **14** |

Tổng tính trên các dòng đã có số liệu (Pilot, Ch1, Ch2, Ch3, Ch5, C1); tỷ lệ đúng ngay lần đầu là 18/34 ≈ 53%.
Không tính mục [C2-01] (phiên khôi phục kho mã, không sinh nội dung toán). Chương 4 và Chương 6 cần ghi nhật ký
prompt trước khi chốt.

Phần lớn lỗi nằm ở cột "lỗi khác" (14/20 lỗi): spec và mã lệch nhau, cấu hình môi trường, quy ước của nhóm, AI dùng
hàm bị cấm. Đây là những lỗi không làm sai kết quả số nên test so giá trị không thấy được. Trong năm lỗi ở mục 2,
ba lỗi ([Ch2-02], [Ch2-03], [C1-02]) được phát hiện nhờ đối chiếu với một nguồn độc lập với AI: đáp án tính lại
bằng cách khác, quy ước đã chốt trong spec, kết quả của scikit-learn. Điều này ủng hộ việc chốt đáp án đối chiếu
trước khi có code (mục A.8): nếu không có nguồn độc lập thì cả ba lỗi đều có thể bị bỏ qua.

## 2. Năm lỗi đáng nhớ nhất của AI

| # | Lỗi | Nguyên nhân | Phát hiện ở bước | Cách sửa |
|---|---|---|---|---|
| 1 | Bảng đáp án của `rank` thiếu trường hợp "bỏ cột, giữ hàng" [Ch1-04] | Điểm đặc biệt nêu ở bước phân tích không được đưa vào bảng đáp án | Test (thử phá code) | Bổ sung đáp án và test |
| 2 | Ma trận chuyển cơ sở theo chiều ngược với spec [Ch2-03] | Prompt không nêu quy ước, AI tự chọn | Đối chiếu với spec | Ghi quy ước vào prompt, thử ví dụ nhỏ |
| 3 | Sai dấu khi tính tay đáp án `similar_matrix` [Ch2-02] | Tính tay sai | Kiểm tra lại đáp án | Thêm đáp án độc lập (vết, giải hệ) |
| 4 | Phân tích sai shape trong (X − A)·Aᵀ = B [Ch1-07] | Suy shape từ vế phải, bỏ qua phép trừ ở vế trái | Viết code (hàm `add` không broadcasting) | Sửa phân tích và bảng đáp án, kiểm tra shape |
| 5 | Ngưỡng độ chính xác đặt theo cảm tính [C1-02] | Không tính giới hạn Bayes và sai số chuẩn | Chạy ra kết quả, so với oracle | Ngưỡng = Bayes ± 3 sai số chuẩn |

Bổ sung từ nhật ký Chương 3: ở [Ch3-03], AI viết `grad_det` đúng toán nhưng gọi `np.linalg.det` và `np.linalg.inv`,
là hai hàm bị cấm theo `RULES.md` §4. Test so giá trị không phát hiện được vì kết quả vẫn đúng; chỉ test tĩnh bằng
`ast` bắt được. Lỗi này củng cố quy tắc [Pilot-01]: mọi hàm tự cài cần một test tĩnh.

Phân biệt lỗi AI với thử phá code: các lỗi giả M07, M09, M28–M30 trong `mutation_check.py` là lỗi được cố ý cấy
vào để đánh giá độ mạnh của bộ test, không phải bằng chứng AI từng sinh các lỗi đó, nên không được tính ở bảng trên.

## 3. Những prompt hiệu quả nhất

**Prompt phân tích trước khi viết code (mẫu T0, [Ch1-01]).** Prompt yêu cầu AI chỉ phân tích bài toán: dạng bài,
công thức, shape, giả định, tách phần đọc được từ đề với phần tự suy đoán, và không viết mã. Prompt này hiệu quả vì
làm lộ ngay hai quyết định mà lệnh "viết hàm nghịch đảo" sẽ bỏ qua: đề mẫu bắt buộc phải đổi hàng (pivot ở cột thứ
hai bằng 0 sau khi khử) và đề không nói ngưỡng nào coi là bằng 0 nên nhóm phải tự chốt.

**Prompt viết code theo spec và test đã chốt trước (mẫu T1, [Pilot-01]).** Prompt đưa vào spec đã chốt cùng 19 test
viết trước, bắt AI nhắc lại công thức và shape trước khi viết mã, rồi chỉ ra dòng nào ứng với bước nào. Hàm `matmul`
qua test ngay lần đầu. Điểm cần nhớ là test so giá trị với `np.matmul` không bắt được một số lỗi giả (M3 đến M6), nên
nhóm bổ sung bước thử phá code và test tĩnh bằng `ast`.

**Prompt đối chiếu hồ sơ với slide (GATE 1, [Ch1-09]).** Prompt yêu cầu điền cột "Đối chiếu slide" kèm số trang cho
mọi dòng của 11 hồ sơ. Kết quả là phát hiện hai đề nhóm tự chọn số liệu trong khi slide đã có số liệu riêng (bài tìm m
ở tr. 12 và bài (X − A)·Aᵀ = B). Bài học là đề cương không có số liệu không có nghĩa là slide không có, phải mở slide
trước khi chốt đề.

**Dán nguyên quy tắc nhóm vào prompt ([Ch3-04]).** Sau lỗi [Ch3-03], Chương 3 dán nguyên `RULES.md`,
`spec_template.md` và `checklist.md` vào prompt; kết quả không còn vi phạm hàm bị cấm.

## 4. Thay đổi của quy trình sau khi thực hành

Thay đổi lớn nhất đã trình bày ở mục A.8: đơn vị làm việc chuyển từ một hàm sang một bài toán, thêm hai bước AI phân
tích bài toán và phân tích hướng giải có cổng kiểm tra riêng, và chốt đáp án đối chiếu trước khi có code thay cho
việc viết test trước.

Trong lúc làm, bộ quy tắc cho AI (`RULES.md`, mục 7) được bổ sung quy tắc [Pilot-01]: mỗi hàm tự cài có một test tĩnh
bằng `ast` để cấm các hàm và toán tử bị cấm, vì test so giá trị không phát hiện được lệnh `return A @ B` khi kết quả
vẫn đúng. Sau lần chạy thử đầu tiên, nhóm cũng thêm bước thử phá code bằng lỗi giả cho các hàm nền tảng, và rút ra hai
bài học về công cụ: script kiểm chứng cũng phải được kiểm chứng (lỗi đổi kiểu xuống dòng khi khôi phục file ở pilot),
và phải đối chiếu slide trước khi chốt đề ([Ch1-09]).

Phản biện chéo cũng có tác dụng thật: khi phản biện Chương 3 (issue #22), thử phá code cho thấy đổi mẫu số sai phân
tiến từ δ thành 2δ mà 53 test vẫn qua. Chương 3 đã bổ sung test giá trị cho sai phân tiến, test biên và test đối chiếu
`sympy`; kiểm tra lại ngày 10/12/2026 thì lỗi giả này bị bắt và Chương 3 có 57 test.

## 5. Ranh giới giữa việc tự làm và việc giao cho AI

Theo kinh nghiệm của nhóm, những việc phải tự làm là đối chiếu bài giảng, chốt quy ước và đáp án, hiểu code và trả
lời phản biện. Ví dụ ở Chương 2, AI tính tay sai dấu ma trận kỳ vọng của `similar_matrix` ([Ch2-02]) và trả ma trận
chuyển cơ sở theo chiều ngược với quy ước của nhóm ([Ch2-03]); cả hai lỗi chỉ lộ ra khi người làm tự kiểm bằng nguồn
độc lập. Ở mini-pipeline, ngưỡng độ chính xác 0,75 do AI đề xuất không có căn cứ ([C1-02]), nhóm phải tự tính giới hạn
Bayes mới sửa được.

Những việc giao cho AI có hiệu quả là soạn code theo hướng giải đã chốt, gợi ý trường hợp biên và giải thích đoạn
code. Điều kiện đi kèm là người làm đã có đáp án đối chiếu từ trước và đọc hiểu được mã AI sinh ra, vì chính họ là
người trả lời phản biện và vấn đáp.

| Hoạt động | Người học cần chịu trách nhiệm | AI có thể hỗ trợ |
|---|---|---|
| Chọn quy ước, giả định, định nghĩa | Đọc bài giảng, chốt công thức và shape | Nêu các cách hiểu có thể có, chỉ ra điểm mơ hồ |
| Hướng giải và đáp án đối chiếu | Chốt đáp án từ tính tay / nguồn độc lập trước code | Đề xuất bước giải, tính thử và nêu oracle |
| Viết hàm và test | Đọc, sửa, hiểu và chịu trách nhiệm mã | Sinh bản nháp hàm, test biên, test tính chất |
| Kiểm chứng | Chạy pytest, xem kết quả, kiểm tra độ ổn định | Gợi ý test, đọc log lỗi, đề xuất nguyên nhân |
| Phản tư và vấn đáp | Viết bằng trải nghiệm thật, tự giải thích được | Gợi ý cấu trúc và phát hiện chỗ thiếu |

## 6. Việc còn lại trước khi chốt C2

1. Thái Tuấn ghi nhật ký prompt Chương 4 và Chương 6 vào `PROMPT_LOG.md`, điền hai dòng còn trống ở mục 1.
2. Chạy lại `pytest` và thử phá code sau lần merge mã cuối, cập nhật số liệu ở mục 1 và mục 4.

## 7. Phản tư Chương 5 (Hồ Bảo)
Chương 5 để lại hai lỗi đáng nhớ, cả hai đều lộ ra nhờ có đáp án đối chiếu chốt trước khi viết code.

Lỗi thứ nhất nằm ở test biên S = R trong [Pilot-02]: AI giả định nghiệm LP là duy nhất nên test chốt một nghiệm cụ thể, trong khi bài toán có hai nghiệm tối ưu cùng giá trị. Test biên được sửa lại để chỉ kiểm giá trị tối ưu và các ràng buộc, không chốt một nghiệm cụ thể nào. Bài học rút ra là phải phân biệt giá trị tối ưu duy nhất với nghiệm tối ưu duy nhất khi viết test: chốt đáp án là chốt giá trị, không phải chốt nghiệm.

Lỗi thứ hai là cấu hình test decay ở [Ch5-03]: decay = 0.99 tắt bước quá nhanh nên gradient descent không hội tụ; đổi sang decay = 0.999 thì hội tụ. Bài học là bước giảm dần phải giảm đủ chậm để tổng quãng đường không bị chặn trước khi tới đích, và tiêu chí hội tụ phải kiểm bằng chuẩn gradient chứ không chỉ đếm số vòng lặp.

Bài học chung xuyên suốt chương là chốt đáp án tính tay trước khi viết code. Đáp án f* = 64 000 (VD1) và f* = 700 (VD2) đều được chốt trước khi có code, nhờ đó test có chuẩn độc lập để đối chiếu thay vì biến đầu ra của thư viện thành đáp án.

## 8. Phản tư Chương 1 và Phần C1 (Khang)
Chương 1 là chương đầu tiên chạy hết flow chín bước, nên phần lớn lỗi ở đây là lỗi của quy trình chứ chưa phải lỗi toán khó. Nhật ký có 11 mục cho Chương 1, trong đó 7 mục cho kết quả dùng được ngay; mục cuối [Ch1-11] là phiên viết phần phản tư này. Bốn lần còn lại đều có ghi cách phát hiện.

Lỗi em nhớ nhất là lỗi shape ở bài (X − A)·Aᵀ = B ([Ch1-07]). Ở bước phân tích, AI ghi B không cần vuông, bảng đáp án còn có dòng A 4×4, B 3×4. AI chỉ nhìn vế phải B·(Aᵀ)⁻¹ mà quên phép trừ X − A ở vế trái, trong khi phép trừ này buộc X cùng cỡ với A. Lỗi không lộ ra ở bước phân tích hay bước chốt đáp án mà lộ ra lúc ghép code, vì hàm `add` tự cài không cho broadcasting. Nếu dùng `A + B` của NumPy thì rất có thể nhóm em đã không thấy. Từ đó em kiểm tra shape cho mọi phép toán trong phương trình, kể cả vế trái.

Lỗi thứ hai cho em thấy test xanh chưa đủ. Lần đầu thử phá code với 10 lỗi giả ([Ch1-04]), có 1 lỗi sống sót: `rank` tìm pivot từ hàng c thay vì hàng r. Không test nào có ma trận phải bỏ qua một cột, dù chính bước phân tích đã nêu “bỏ cột, giữ hàng” là điểm đặc biệt. Thêm ma trận [[1, 1, 0], [0, 0, 1], [0, 0, 0]] (hạng 2) thì lỗi bị bắt. Về sau nhóm em mở rộng lên 25 lỗi giả và không lỗi nào sống sót.

Lỗi thứ ba đến muộn nhất. Khi đối chiếu với slide ở GATE 1 ([Ch1-09]), em thấy phân tích của AI gọi “hạng là số hàng khác 0 của dạng bậc thang” là định nghĩa, trong khi slide tr. 10 định nghĩa hạng qua định thức con. Code không sai, nhưng nói như vậy khi vấn đáp là sai khái niệm. Lần đối chiếu này cũng cho thấy hai đề mẫu đang dùng số liệu nhóm tự chọn trong khi slide có số liệu cụ thể. Lỗi lọt qua lâu như vậy vì GATE 1 được làm sau khi đã có code, ngược với thứ tự của flow.

Phần C1 có một lỗi khác loại ([C1-02]). Ở bước hướng giải, AI đặt đáp án “độ chính xác trên tập test > 0,75” mà không tính gì. Pipeline chạy ra 0,7333 và scikit-learn cũng ra đúng 0,7333, nên code không sai mà đáp án sai. Giới hạn Bayes của dữ liệu tính bằng Monte Carlo là 0,832, sai số chuẩn với 90 mẫu test là 0,039, nên 0,7333 vẫn nằm trong khoảng ba sai số chuẩn quanh giới hạn Bayes. Bài học là ngưỡng của một kiểm tra thống kê phải được tính từ mô hình, và khi kết quả lệch đáp án thì phải xem oracle trước khi sửa code.

Em cho rằng chốt đáp án trước khi viết code là bước đáng giữ nhất trong flow. Cả bốn lỗi trên đều được phát hiện nhờ có một nguồn độc lập để so: tính tay, slide, thử phá code hoặc thư viện oracle. Hạn chế lớn nhất của cách nhóm em làm Chương 1 là T0, T0b và T1 chạy trong cùng một phiên AI, nên AI dễ tự xác nhận lại phân tích của chính nó; tách phiên hoặc để một bạn khác đọc phân tích trước sẽ khách quan hơn. Hạn chế thứ hai là GATE 3 chưa có câu hỏi của người phản biện trong PR, nên phần hiểu code của Chương 1 hiện chỉ có lời tự giải thích ở mục 5 của 11 hồ sơ.
