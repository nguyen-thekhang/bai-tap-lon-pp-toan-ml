# Analysis — Chương 5

## Lỗi AI đã quan sát

1. Test biên vận tải S = R chốt một nghiệm duy nhất, trong khi bài có hai nghiệm tối ưu cùng giá trị 50 (bước test, [Pilot-02]).
2. Cấu hình GD bước giảm dần với decay = 0.99 không hội tụ vì bước tắt trước khi gradient đủ nhỏ (bước test, [Ch5-03]).

## Lỗi AI ở bước nào của quy trình

Cả hai lỗi nằm ở bước kiểm chứng, không ở bước phân tích: phân tích VD1 nhận đúng bài mở S > R và điểm thu giả ngay từ T0. Flow tách phân tích → hướng giải → code giúp lỗi test bị phát hiện bởi đáp án chốt trước, thay vì bị coi là đáp án đúng.

## Prompt hiệu quả / không hiệu quả

Prompt hiệu quả là prompt ép thứ tự flow và cấm viết code ở bước phân tích. Prompt kém hiệu quả là prompt yêu cầu "viết test cho trường hợp biên" mà không nhắc kiểm tính duy nhất của nghiệm.

## Trả lời các câu gợi ý của spec

- Vận tải mở khác cân bằng ở chỗ tổng cung và tổng cầu lệch nhau; điểm giả phải đặt đúng phía thừa: S > R thêm điểm thu giả, S < R thêm điểm phát giả.
- Cước giả 0 khiến mô hình chọn phần thiếu theo chi phí; muốn ưu tiên một điểm thu phải dùng cước phạt lớn cho điểm giả hoặc ràng buộc cứng.
- Dữ liệu nguyên cho nghiệm nguyên vì ma trận ràng buộc vận tải hoàn toàn đơn mô-đun: mọi đỉnh của đa diện đều nguyên khi cung/cầu nguyên.

## So sánh với cách làm truyền thống

Tính tay bằng thế vị cho đáp án độc lập trước code; code chỉ còn nhiệm vụ tái lập đáp án đó. Cách làm truyền thống giải thẳng bằng thư viện dễ biến đầu ra của thư viện thành "đáp án" không ai kiểm.

## Bài học cho chương sau

Luôn hỏi nghiệm có duy nhất không trước khi chốt test theo nghiệm; luôn ghi chuẩn gradient cuối kèm số vòng lặp; hàm dùng chung nên tổng quát hoá ngay từ bài đầu tiên.
