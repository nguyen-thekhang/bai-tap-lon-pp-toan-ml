# Prompts — Chương 5

Nhật ký đầy đủ nằm ở `PROMPT_LOG.md` gốc repo. Dưới đây là các prompt chính của chương.

## [Pilot-02] Pilot lần 2 trên VD1 vận tải nhà xuất bản

- Người thực hiện / công cụ: Hồ Bảo / Muse
- Template: T0 → T0b → T1 theo `flow/flow.md`
- Mục tiêu: chạy pilot lần 2 đúng flow mới, ghi lại chỗ AI sai hoặc thiếu.
- Prompt: "Làm pilot VD1 theo flow: phân tích trước chưa code, chốt đáp án đối chiếu, rồi mới code và test."
- Kết quả AI: phân tích nhận ra bài mở S > R và điểm thu giả 400; đáp án chốt f* = 64 000; code và test hoàn thành.
- Kiểm chứng: test biên S = R ban đầu SAI vì chốt một nghiệm duy nhất trong khi bài có hai nghiệm tối ưu cùng giá trị 50.
- Nguyên nhân: AI giả định nghiệm LP duy nhất khi viết test.
- Prompt sửa lỗi: "Test biên chỉ kiểm giá trị tối ưu và ràng buộc, không chốt nghiệm khi nghiệm không duy nhất."
- Kết quả cuối: 6 test VD1 pass; bài học ghi vào hồ sơ VD1 mục 8.
- Bài học: đáp án đối chiếu phải phân biệt giá trị tối ưu duy nhất với nghiệm tối ưu duy nhất.

## [Ch5-02] VD2 vận tải xi măng

- Người thực hiện / công cụ: Hồ Bảo / Muse
- Template: T0 → T0b → T1
- Mục tiêu: hồ sơ VD2 đủ 9 mục dùng lại hàm vận tải tổng quát.
- Prompt: "Làm VD2 theo cùng flow, đáp án chốt f* = 700 trước khi code."
- Kết quả AI: nghiệm và thế vị khớp tính tay, B1 thiếu 20, B3 thiếu 10.
- Kiểm chứng: ĐÚNG, 3 test VD2 pass.

## [Ch5-03] GD, Newton, lồi, Lagrange

- Người thực hiện / công cụ: Hồ Bảo / Muse
- Template: T0 → T0b → T1
- Mục tiêu: cài đặt bắt buộc GD/Newton/lồi/Lagrange kèm test đáp án giải tích.
- Prompt: "Cài các hàm Chương 5 còn lại, cấm scipy.optimize.minimize trong phần tự cài, test bằng đáp án giải tích."
- Kết quả AI: các hàm hoàn thành; test decay ban đầu không hội tụ vì decay = 0.99 tắt bước quá nhanh.
- Kiểm chứng: SAI ở cấu hình test decay; sửa decay = 0.999 thì hội tụ.
- Bài học: bước giảm dần phải giảm đủ chậm để tổng quãng đường không bị chặn trước khi tới đích.

## [Ch5-04] Cắt thanh, QP thuyền tới đảo, hai bài tự đặt

- Người thực hiện / công cụ: Hồ Bảo / Muse
- Template: T0 → T0b → T1
- Mục tiêu: hoàn thành đề mẫu còn lại và hai bài tự đặt.
- Prompt: "Làm bài cắt thanh, QP điểm gần nhất và hai bài tự đặt; repo không có số liệu cho hai đề mẫu nên tự chọn số liệu minh hoạ và ghi rõ."
- Kết quả AI: cắt thanh 3 thanh dư 6; QP cho điểm (2, 1); LP 2 biến nghiệm (2, 2); logistic GD/Newton khớp oracle.
- Kiểm chứng: ĐÚNG theo đáp án tính tay của từng bài.
