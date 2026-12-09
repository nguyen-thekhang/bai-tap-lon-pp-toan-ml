# Công việc – Quốc Trí

**Vai trò:** Chương 3 · hỗ trợ C1 (hồi quy logistic) · video demo · phản biện Chương 1
**GitHub:** `phamquoctri-vsc` · **Nhánh gợi ý:** `tri/<viec>`

| Mình bàn giao | Hạn | Cho ai |
|---|---|---|
| `numerical_gradient`, `numerical_hessian` (Ch3) | cuối tuần 3 | `baoho545-debug` (Ch5: GD, Newton), Thái Tuấn (Ch6) |

| Mình cần nhận | Từ ai | Hạn |
|---|---|---|
| `sylvester_positive_definite` (bài tự đặt Ch3: xác nhận Hessian xác định dương) | Anh Hoàng | cuối tuần 3 |

> Chương 3 không phụ thuộc chương nào, nên **bắt đầu ngay từ tuần 2**.

---

## Việc ngay
- [x] Chấp nhận lời mời vào repo (email GitHub, hạn 7 ngày) → `git clone`, chạy được `pytest`

## Tuần 1 – Phần A
- [x] Đọc `flow/flow.md`, `flow/RULES.md`, `flow/risks.md`
- [x] Bổ sung vào `flow/risks.md` ít nhất 1 ví dụ cụ thể cho R1 (sai đạo hàm) hoặc R3 (ổn định số học), lấy từ
      kinh nghiệm hỏi AI về Ch3

## Tuần 2–3 – Chương 3: Giải tích ma trận
Mã: `mlmath/ch3.py` · Hồ sơ: `chapters/ch3_matrix_calculus/` · Cấm: `sympy.diff`, `jax.grad`, `torch.autograd` (chỉ làm oracle)

**Cài đặt bắt buộc**
- [x] `numerical_gradient` bằng sai phân tiến và sai phân trung tâm; **vẽ sai số theo δ trên thang log** để thấy bậc o(δ) và o(δ²)
- [x] Jacobian và Hessian bằng số cho hàm nhiều biến
- [x] Công thức giải tích cho **≥ 8 hàm**: aᵀx, Ax, xᵀAx, ‖Ax − b‖², trace(AX), trace(XᵀAX), aᵀXb, ‖X‖_F², det X.
      Gom thành “bảng đạo hàm” có test tự động (so với đạo hàm số)
- [x] Kiểm chứng quy tắc tích và quy tắc chuỗi trên các ví dụ đề mẫu
- [x] Khai triển Taylor bậc 1 và 2 của hàm 2 biến; vẽ sai số xấp xỉ khi điểm tiến gần tâm khai triển

**Đề mẫu bài giảng**
- [x] f(x₁, x₂) = x₁² − 2x₁x₂ + 2x₂²: gradient, Hessian, kiểm tra bằng số
- [x] f(x, y, z) = (y, z, x)ᵀ, g(x, y, z) = (x + z, y − z)ᵀ: ∇ₓg(f(x)) bằng quy tắc chuỗi
- [x] Quy tắc tích cho f(x)ᵀ·g(x) với f, g là hàm vector
- [x] ∇‖Ax − b‖² = 2Aᵀ(Ax − b) và ∇‖X‖_F² = 2X

**Tự đặt đề (≥ 2)**
- [x] Cơ bản: hàm của ma trận 3×3, hoặc hàm hợp nhiều lớp
- [x] Ứng dụng ML: gradient + Hessian của L(w) = ‖Xw − y‖² (có thể thêm chính quy hóa); xác nhận Hessian xác định
      dương bằng hàm Ch2; hoặc gradient của loss logistic/softmax

**Kiểm chứng:** sai số tương đối gradient giải tích – số < 1e-6 (sai phân trung tâm, δ ≈ 1e-5) · thử nhiều δ ·
đối chiếu SymPy · **dùng A không đối xứng** khi test xᵀAx (rủi ro R1)

**Câu phản biện:** vì sao quy tắc tích cho hàm ma trận không giao hoán được? AI có nhầm gradient dạng cột/hàng không?
Vì sao δ quá nhỏ làm sai số tăng trở lại?

**Nộp:** `bai/` (hồ sơ từng bài, đủ 9 mục) · `spec.md` · `tests/` · `prompts.md` (≥ 2 prompt, ≥ 1 prompt AI sai) · `analysis.md`

## Cuối tuần 2 – đầu tuần 3 – Phản biện Chương 1 (Khang)
> Làm sớm, vì Anh Hoàng và Thái Tuấn cần `inverse_gj` đã merge vào `main` mới dùng được.

- [ ] Chạy `pytest`, đọc spec/test của `inverse_gj`, `det_*`, `rank`
- [ ] Nghe giải thích, hỏi ≥ 1 câu trong PR (ví dụ: pivot bằng 0 xử lý ở đâu?), tự giải thích lại `inverse_gj`
- [ ] Đối chiếu [flow/checklist.md](../flow/checklist.md), chỉ approve khi đủ

## Tuần 3 – Bàn giao `numerical_gradient` cho Chương 5
- [ ] Sau khi merge, giải thích `numerical_gradient`, `numerical_hessian` cho `baoho545-debug` (người dùng lại ở Ch5):
      chữ ký hàm, quy ước gradient dạng cột hay hàng, chọn δ thế nào

## Tuần 4–7 – Video demo *(tùy chọn)*
- [ ] Kịch bản 5–7 phút: flow Phần A (nhấn vào bước AI phân tích → hướng giải) → chạy `pytest` → 1–2 kết quả nổi bật
      mỗi chương (gom từ hồ sơ bài của các bạn) → pipeline C1
- [ ] Tuần 7 quay và dựng; để link trong `README.md`

## Tuần 6–8
- [ ] Hỗ trợ Khang phần logistic trong pipeline C1
- [x] Viết phản tư Ch3 gửi Anh Hoàng; góp ≥ 1 “lỗi đáng nhớ của AI”
- [ ] Báo cáo: viết B.3 (Chương 3, khoảng 3 trang) theo khung của B.1, gửi Anh Hoàng file
      `docs/bao-cao/phan/tri.docx` (xem [huong-dan/08-viet-bao-cao.md](../huong-dan/08-viet-bao-cao.md))
- [ ] Góp 1 câu hỏi tự đặt cho `ch4_probability/selfstudy.md`
- [ ] Ôn vấn đáp: mọi hàm Ch3, ít nhất `inverse_gj` của Ch1 và `gradient_descent` của Ch5
