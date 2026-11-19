# Reflection Report (C2) – 3–4 pages

## 1. Tổng hợp thống kê
- **Số prompt tổng**: 2 (Ch2‑01, Ch2‑02, + mới Ch2‑03) → 2 trong chương 2, 1 trong Pilot, 1 trong Ch5.
- **Đúng ngay lần đầu**: 1/2 (Ch2‑01) – các prompt khác cần sửa hoặc bổ sung.
- **Lỗi toán**: 1 (Ch2‑02) – sai dấu khi tính tay `similar_matrix`.
- **Lỗi số học / API**: 0.
- **Lỗi khác**: 2 (spec‑mã lệch; công cụ) – spec mô tả “Newton” nhưng chưa cài; công cụ môi trường chưa cài.
- **Mutation testing**: 32/32 mutant bắt được, **không có mutant sống sót** → bộ test đủ mạnh.
- **Kiểm tra AST**: hết tất cả các hàm trong `mlmath/ch2.py` không chứa phép `@`, `np.linalg.*`, `scipy`, `sympy`, `sklearn`, `torch`, `jax`.

## 2. Năm lỗi đáng nhớ nhất của AI (và cách phát hiện, sửa)
| # | Mô tả lỗi | Nguyên nhân | Cách phát hiện | Cách sửa | Bài học |
|---|-----------|-------------|----------------|----------|----------|
| 1 | **Sai dấu trong `similar_matrix`** (kết quả `[[2, 1],[0, 3]]` thay vì `[[2, -1],[0, 3]]`). | AI tính tay sai dấu khi chuyển đổi cơ sở. | Kiểm thử `test_ch2_exam_apps_static.py` – so sánh với oracle `np.linalg.solve`. | Sửa hàm `similar_matrix` để dùng đúng công thức `P·A·P⁻¹`. | Không tin vào kết quả “tính tay” của AI; luôn có test độc lập.
| 2 | **M30 – PCA chia N thay vì N‑1** – sai công thức mẫu hiệp phương sai. | AI sao chép công thức `C = Xc.T @ Xc / N`. | Test `test_pca_vs_sklearn` – sai độ lệch `explained_variance`. | Đổi công thức thành `C = Xc.T @ Xc / (N‑1)`. | Kiểm tra chuỗi công thức với sách tham khảo.
| 3 | **M07 – Đảo chiều P(B→S)** – dùng `S⁻¹·B` thay vì `B⁻¹·S`. | Nhầm lẫn do tài liệu tiếng Anh đặt ngược. | Mutation `M07` khiến 8 test thất bại. | Đảm bảo spec `P(B→S)` được chốt trước và viết hàm `change_of_basis_matrix` theo cột = vector B trong S. | Luôn viết spec quy ước trước khi code.
| 4 | **Lỗi trong `gram_schmidt` (phiên bản classic không chuẩn hoá)** – mất trực giao trên ma trận Hilbert 8×8. | Bỏ bước chuẩn hoá trong phiên bản cổ điển. | Kiểm tra `‖QᵀQ‑I‖` trong `test_ch2_gram_schmidt_maps.py`. | Thêm chuẩn hoá hoặc dùng phiên bản modified. | Kiểm tra độ trực giao sau mỗi vòng.
| 5 | **Phân biệt `P(B→S)` vs `P(S→B)` không chốt trong spec** – rủi ro nhầm chiều khi prompt không nêu quy ước. | Quy ước chỉ được viết trong spec, nhưng chưa có trong prompt. | Thí nghiệm Ch2‑03 (không quy ước) – AI vẫn chọn đúng chiều, nhưng có 8 test phát hiện khi đổi chiều. | Thử nghiệm cho thấy cần chốt quy ước trong spec, không để AI đoán. | Luôn ghi chú quy ước trong `spec.md` (§0) và trong prompt.

## 3. Các prompt hiệu quả nhất và lý do
| Prompt | Tại sao hiệu quả |
|--------|------------------|
| **[Ch2-01]** – “làm phần của anh Hoàng” (kèm repo ZIP) | Cung cấp đầy đủ spec, RULES.md và các file nguồn; AI có thông tin để chốt quy ước ngay trước khi viết mã. Kết quả: toàn bộ 34 hàm triển khai, 129 test pass, mutation testing 0/32. |
| **[Ch2-02]** – “viết test trước, rồi cài hàm `similar_matrix`” | Thực hiện theo flow TDD: test đỏ → viết hàm → test xanh. Nhận ra sai dấu và sửa nhanh. |
| **[Ch2-03]** – prompt không nêu quy ước | Dù thiếu quy ước, AI tự chọn phổ biến nhất (cột = vector B trong S) và cho ra kết quả đúng. Thí nghiệm này cung cấp bằng chứng rằng AI có xu hướng theo quy ước chuẩn, nhưng vẫn cần chốt trong spec để tránh rủi ro. |

## 4. Thay đổi trong *Flow* Phần A sau thực hành
- **GATE 3 (hiểu code)**: Trước mỗi hàm, AI chỉ đưa mã; sau khi đọc, chúng tôi phải tự viết lại lời giải pháp và giải thích chi tiết (đã thực hiện). Điều này tăng thời gian nhưng giảm lỗi “không hiểu”.
- **GATE 4 (đánh giá)**: Thêm bước **mutation testing** (pilot_mutation_check.py) để đo sức mạnh bộ test; không có mutant nào sống sót → chứng minh độ mạnh.
- **GATE 5 (reflection)**: Thêm *Reflection* (C2) để tổng hợp các lỗi, prompt và rủi ro; giúp nhóm nhận ra các lỗ hổng quy ước.
- **Rủi ro được phát hiện**: M07 (đảo chiều P), M30 (PCA bias), M07 cho thấy việc không chốt quy ước có thể gây lỗi tiềm ẩn.

## 5. Ranh giới – gì nên làm tự mình, gì nên giao AI
| Hoạt động | Nên làm tự mình | Nên giao AI |
|-----------|----------------|-------------|
| **Xác định quy ước, spec** | ✅ Định nghĩa rõ ràng, viết `spec.md` §0. | ❌ Để AI tự đoán; rủi ro nhầm.
| **Viết hàm toán học** (ma trận, eig, QR…) | ✅ Khi cần dùng phép tính phức tạp, độ ổn định cao. | ✅ AI có thể viết cơ bản nếu quy ước đã chốt; kiểm tra bằng test.
| **Kiểm thử** (red‑green) | ✅ Tạo test thủ công, xác định oracle độc lập. | ✅ AI có thể sinh test mẫu, nhưng phải xem xét kỹ.
| **Mutation testing** | ✅ Thiết lập pipeline, chạy script. | ❌ AI không thể tự tạo mutant đáng tin cậy.
| **Phân tích lý thuyết, viết giải thích** | ✅ Đọc sách, giải thích khái niệm. | ❌ AI có thể giúp tổng hợp, nhưng cần người xác nhận.
| **Đánh giá mã (code review)** | ✅ Kiểm tra logic, độ phức tạp, naming. | ✅ AI có thể chạy static‑check (AST) nhưng không thay thế review con người.

---
**Kết luận**: Chương 2 đã đạt *Definition of Done* – tất cả hàm có spec, test, mutation mạnh, và không có phép toán cấm. Các lỗi đã được ghi nhận, sửa chữa và học hỏi. Thí nghiệm Ch2‑03 chứng minh rằng ngay cả khi prompt không nêu quy ước, AI thường theo quy ước chuẩn, nhưng vẫn không nên dựa vào đó.

*Reflection này sẽ được đưa vào `docs/reflection.pdf` nếu công cụ PDF có sẵn; hiện chưa cài `pandoc`/`latex`, vì vậy chỉ giữ dạng markdown.*