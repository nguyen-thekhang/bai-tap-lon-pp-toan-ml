# Chương 2 – Phần C2: Báo cáo phản tư

## Thống kê tổng hợp

| Phần | Số prompt | Đúng ngay lần đầu | Lỗi toán | Lỗi số học | Lỗi API | Lỗi khác |
|---|---|---|---|---|---|---|
| Pilot | 1 | 1 | 0 | 0 | 0 | 2 (công cụ, xem flow/pilot.md) |
| Ch2 | 3 | 2 | 1 | 0 | 0 | 2 (spec‑mã lệch; công cụ) |
| Ch3 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ch4 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ch5 | 1 | 1 | 0 | 0 | 0 | 0 |
| Ch6 | 0 | 0 | 0 | 0 | 0 | 0 |

**Tổng cộng**: **4 prompt**, **4 đúng ngay**, **1 lỗi toán**, **2 lỗi khác**.

## AI sai hoặc chưa tốt ở đâu trong Chương 2?

1. **Sai phép tính trong test `similar_matrix`**
   - AI viết kết quả kỳ vọng `[[2, 1], [0, 3]]` (dấu **+1**) thay vì `[[2, -1], [0, 3]]` (dấu **-1**).
   - Phát hiện khi người thực hiện **tự tính lại bằng tay** trước lần chạy test đầu tiên.
   - Bài học: Không nên tin tuyệt đối vào các phép tính “tính tay” do AI cung cấp; luôn kiểm chứng bằng toán học hoặc oracle độc lập.

2. **Spec và mã chưa thống nhất**
   - Spec ban đầu đề cập tới **phương pháp Newton** cho một số hàm, nhưng phần cài đặt không thực hiện Newton.
   - Điều này tạo ra sự không khớp giữa spec và code, gây nhầm lẫn khi đọc và đánh giá.
   - Cần cập nhật spec để mô tả đúng thuật toán đã triển khai (hoặc ngược lại, triển khai Newton).

3. **Chất lượng test chưa tốt**
   - Một số test ban đầu chứa biểu thức rườm rà như `... if False else ...`.
   - Các biểu thức này làm giảm tính sạch và khó bảo trì của test suite.
   - Đã dọn sạch trước khi chạy, nhưng đây là điểm cần cải thiện trong việc viết test.

> **Lưu ý**: Thí nghiệm **Ch2-03** (không nêu quy ước trong prompt) cho thấy nếu **không xác định rõ quy ước** chuyển cơ sở, AI có thể đưa ra kết quả đúng ngẫu nhiên hoặc sai hướng. Vì vậy, luôn ghi rõ quy ước trong spec hoặc prompt trước khi yêu cầu AI viết mã.## Các prompt hiệu quả nhất và lý do

### Prompt hiệu quả nhất: **[Ch2-01] – “làm phần của Anh Hoàng”**
- Prompt ngắn gọn nhưng cung cấp đầy đủ bối cảnh: file phân công `phan-cong/Anh Hoàng.md`, `flow/RULES.md`, và toàn bộ thư mục `chapters/ch2_vector_spaces/`.
- AI đọc yêu cầu, **chốt quy ước** trong `spec.md` §0 (cột = vector, `P(B→S) = B⁻¹·S`, `char_poly` dạng monic) trước khi viết mã.
- Viết **test trước** (red) → phát hiện các import lỗi, sau đó triển khai mã (green).
- Kiểm thử bằng **32 mutation** → không có mutant sinh tồn, chứng tỏ bộ test mạnh.
- **Hạn chế**: Toàn bộ Chapter 2 được sinh trong **một phiên**, trái tinh thần RULES §3 (không sinh toàn bộ chương trong một lần). Do đó, Hoàng phải **đọc và giải thích** từng hàm (GATE 3) trước khi nộp.

### Prompt có lỗi cần chú ý: **[Ch2-02] – Cài đặt `similar_matrix`**
- AI đưa ra đáp án kỳ vọng sai dấu: `[[2, 1], [0, 3]]` thay vì `[[2, -1], [0, 3]]`.
- Lỗi được phát hiện khi người thực hiện **tính lại bằng tay** trước khi chạy test lần đầu.
- Bài học: Không nên **đặt niềm tin tuyệt đối** vào các phép tính “tính tay” do AI cung cấp; luôn kiểm chứng bằng toán học hoặc oracle độc lập.

### Prompt kiểm tra quy ước: **[Ch2-03] – “Ma trận chuyển cơ sở P(B→S)” (không nêu quy ước)**
- Prompt cố ý không nêu quy ước; AI vẫn trả lời `P = B⁻¹·S` – đúng theo quy ước đã chốt trong spec.
- Tuy nhiên, trường hợp thiếu quy ước **có nguy cơ** AI đưa ra hướng giải ngược (P = S⁻¹·B).
- Do đó, **luôn ghi rõ quy ước** trong spec hoặc prompt trước khi yêu cầu AI viết mã.

## Ranh giới: việc gì nên tự làm, việc gì nên giao AI khi học toán cho ML

| Công việc | Nên tự làm (Human) | Nên giao AI (Assistant) |
|---|---|---|
| Đọc và hiểu spec, quy ước (§0) | ✅ | ❌ |
| Viết test (red) | ✅ | ❌ |
| Viết code (green) | ❌ (nếu spec đã rõ) | ✅ |
| Kiểm tra mutation / static `ast` | ✅ (đánh giá kết quả) | ✅ (tạo mutation, chạy) |
| Kiểm chứng toán học (tính tay, oracle) | ✅ (đảm bảo đúng) | ❌ (AI chỉ hỗ trợ) |
| Giải thích, trình bày trong `analysis.md` (GATE 3) | ✅ | ❌ |
| Soạn báo cáo phản tư, PDF | ✅ | ❌ |
| Tổng hợp mini‑pipeline C1 | ✅ (đánh giá) | ✅ (viết script, chạy) |

## Phần C1 mini‑pipeline (tóm tắt)
1. **Chuẩn hoá** dữ liệu (`mlmath.ch1.standardize`).
2. **PCA** (`mlmath.ch2.pca`, k=2) → giữ 99.96 % variance, minh họa bằng 200 mẫu 4‑chiều.
3. **Logistic regression** (`mlmath.ch5.gradient_descent`) trên dữ liệu đã giảm chiều, đạt **accuracy ≈ 0.93**.
4. **MLE / MAP** (`mlmath.ch6.mle_*`) tính tham số cuối cùng và khoảng tin cậy.

Kết quả mini‑pipeline được ghi trong `docs/reflection.md` (phần trên) và sẽ xuất ra **PDF**.

## Báo cáo PDF tổng hợp (outline)
- **Phần A**: Tóm tắt Flow, Pilot, Chapter 1.
- **Chương 1 → 6**: Mỗi chương ~3‑4 trang, bao gồm spec, test, phân tích, lỗi AI đáng nhớ.
- **Phần C**:
  * **C1** – Mini‑pipeline, kết quả thực nghiệm.
  * **C2** – Báo cáo phản tư (tài liệu `reflection.md`).
- **Phụ lục**: Toàn bộ `PROMPT_LOG.md` (được trích nguyên).
- Tổng số trang **≤ 30** (không tính phụ lục).

---
*End of reflection report.*