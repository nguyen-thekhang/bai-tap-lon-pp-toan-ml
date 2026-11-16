# Công việc – Quốc Trí

**Vai trò:** Chương 3 · Chương 5 · hỗ trợ C1 (hồi quy logistic) · phản biện Chương 1
**GitHub:** _(gửi username cho Khang để được mời vào repo)_ · **Nhánh gợi ý:** `tri/<viec>`

| Mình bàn giao | Hạn | Cho ai |
|---|---|---|
| `numerical_gradient`, `numerical_hessian` (Ch3) | cuối tuần 3 | chính mình (Ch5), Thái Tuấn (Ch6) |
| `gradient_descent` (Ch5) | cuối tuần 5 | Thái Tuấn (Ch6: MLE bằng gradient ascent), Khang (C1) |

| Mình cần nhận | Từ ai | Hạn |
|---|---|---|
| `sylvester_positive_definite` / trị riêng (kiểm tra lồi bằng Hessian) | Anh Hoàng | cuối tuần 3 |

> Chương 3 không phụ thuộc chương nào, nên **bắt đầu ngay từ tuần 2**.

---

## Việc ngay
- [ ] Gửi username GitHub cho Khang → chấp nhận lời mời → `git clone`, chạy được `pytest`

## Tuần 1 – Phần A
- [ ] Đọc `flow/flow.md`, `flow/RULES.md`, `flow/risks.md`
- [ ] Bổ sung vào `flow/risks.md` ít nhất 1 ví dụ cụ thể cho R1 (sai đạo hàm) hoặc R3 (ổn định số học), lấy từ
      kinh nghiệm hỏi AI về Ch3/Ch5

## Tuần 2–3 – Chương 3: Giải tích ma trận
Mã: `mlmath/ch3.py` · Hồ sơ: `chapters/ch3_matrix_calculus/` · Cấm: `sympy.diff`, `jax.grad`, `torch.autograd` (chỉ làm oracle)

**Cài đặt bắt buộc**
- [ ] `numerical_gradient` bằng sai phân tiến và sai phân trung tâm; **vẽ sai số theo δ trên thang log** để thấy bậc o(δ) và o(δ²)
- [ ] Jacobian và Hessian bằng số cho hàm nhiều biến
- [ ] Công thức giải tích cho **≥ 8 hàm**: aᵀx, Ax, xᵀAx, ‖Ax − b‖², trace(AX), trace(XᵀAX), aᵀXb, ‖X‖_F², det X.
      Gom thành “bảng đạo hàm” có test tự động (so với đạo hàm số)
- [ ] Kiểm chứng quy tắc tích và quy tắc chuỗi trên các ví dụ đề mẫu
- [ ] Khai triển Taylor bậc 1 và 2 của hàm 2 biến; vẽ sai số xấp xỉ khi điểm tiến gần tâm khai triển

**Đề mẫu bài giảng**
- [ ] f(x₁, x₂) = x₁² − 2x₁x₂ + 2x₂²: gradient, Hessian, kiểm tra bằng số
- [ ] f(x, y, z) = (y, z, x)ᵀ, g(x, y, z) = (x + z, y − z)ᵀ: ∇ₓg(f(x)) bằng quy tắc chuỗi
- [ ] Quy tắc tích cho f(x)ᵀ·g(x) với f, g là hàm vector
- [ ] ∇‖Ax − b‖² = 2Aᵀ(Ax − b) và ∇‖X‖_F² = 2X

**Tự đặt đề (≥ 2)**
- [ ] Cơ bản: hàm của ma trận 3×3, hoặc hàm hợp nhiều lớp
- [ ] Ứng dụng ML: gradient + Hessian của L(w) = ‖Xw − y‖² (có thể thêm chính quy hóa); xác nhận Hessian xác định
      dương bằng hàm Ch2; hoặc gradient của loss logistic/softmax

**Kiểm chứng:** sai số tương đối gradient giải tích – số < 1e-6 (sai phân trung tâm, δ ≈ 1e-5) · thử nhiều δ ·
đối chiếu SymPy · **dùng A không đối xứng** khi test xᵀAx (rủi ro R1)

**Câu phản biện:** vì sao quy tắc tích cho hàm ma trận không giao hoán được? AI có nhầm gradient dạng cột/hàng không?
Vì sao δ quá nhỏ làm sai số tăng trở lại?

## Cuối tuần 2 – đầu tuần 3 – Phản biện Chương 1 (Khang)
> Làm sớm, vì Anh Hoàng và Thái Tuấn cần `inverse_gj` đã merge vào `main` mới dùng được.

- [ ] Chạy `pytest`, đọc spec/test của `inverse_gj`, `det_*`, `rank`
- [ ] Nghe giải thích, hỏi ≥ 1 câu trong PR (ví dụ: pivot bằng 0 xử lý ở đâu?), tự giải thích lại `inverse_gj`
- [ ] Đối chiếu [flow/checklist.md](../flow/checklist.md), chỉ approve khi đủ

## Tuần 4–5 – Chương 5: Các bài toán tối ưu
Mã: `mlmath/ch5.py` · Hồ sơ: `chapters/ch5_optimization/` · LP/QP **được** dùng `cvxopt` / `scipy.optimize.linprog`;
GD/Newton phải tự cài (`scipy.optimize.minimize` chỉ làm oracle)

**Cài đặt bắt buộc**
- [ ] Kiểm tra tính lồi: bằng định nghĩa (lấy mẫu ngẫu nhiên các cặp điểm) và bằng Hessian (Ch3 + Sylvester/trị riêng Ch2);
      thử ≥ 6 hàm gồm lồi, lồi chặt, không lồi
- [ ] Mô hình hóa ≥ 2 bài LP thực tế: biến, mục tiêu, ràng buộc, đưa về dạng chuẩn Ax = b, x ≥ 0; giải; kiểm tra thỏa mọi ràng buộc
- [ ] Gradient descent: bước cố định, bước giảm dần, backtracking line search; có và không có momentum; phương pháp Newton.
      **Vẽ đường đồng mức + quỹ đạo**, so sánh số vòng lặp
- [ ] Ràng buộc đẳng thức bằng nhân tử Lagrange: nghiệm giải tích đối chiếu nghiệm số
- [ ] QP: điểm gần nhất trên đa diện lồi {x : Gx ≤ h} bằng CVXOPT. *(Nâng cao: gradient chiếu hoặc Frank–Wolfe tự cài)*

**⭐ Ưu tiên: 2 ví dụ vận tải cho bài tập lớn** (tin nhắn lớp “BTL 2 BÀI VD CHƯƠNG 5”, slide 16)
> Đề, số liệu, đáp án đối chiếu và danh sách test đã có trong
> [chapters/ch5_optimization/spec.md](../chapters/ch5_optimization/spec.md#bài-toán-vận-tải--2-ví-dụ-dùng-cho-bài-tập-lớn).
> Cách hiểu “2 bài VD” chưa được giảng viên xác nhận, nên Khang sẽ hỏi lại.
- [ ] **VD1 – Nhà xuất bản (S > R):** mô hình 4 biến gốc + mô hình 6 biến có điểm thu giả; đáp án f* = 64 000
- [ ] **VD2 – Xi măng (S < R):** thêm điểm phát giả; đáp án f* = 700, B₁ thiếu 20 tấn, B₃ thiếu 10 tấn
- [ ] Tính tay cả hai bằng phương pháp thế vị (slide ghi chú), trình bày bảng thế vị trong `analysis.md`
- [ ] *(Điểm cộng)* tự cài phương pháp thế vị (`transport_potentials`) và đối chiếu với `linprog`

**Đề mẫu bài giảng còn lại**
- [ ] Cắt thanh vật liệu, tổng phần dư nhỏ nhất
- [ ] Đường ngắn nhất từ con thuyền tới đảo trong vùng đa giác lồi (QP)

**Tự đặt đề (≥ 2)**
- [ ] Cơ bản: LP 2 biến kèm đồ thị vùng chấp nhận; một hàm lồi và một hàm không lồi
- [ ] Ứng dụng ML: hồi quy logistic có L2 bằng GD và Newton, đối chiếu `scipy.optimize.minimize`
      (hoặc hồi quy tuyến tính bằng GD so với nghiệm đóng)

**Kiểm chứng:** so với `linprog` / `minimize` · ‖∇f‖ → 0 · loss giảm theo vòng lặp · thử nhiều bước học, chẩn đoán
khi không hội tụ · hàm GD **trả về cả số vòng lặp và ‖∇f‖ cuối** (rủi ro R10)

**Câu phản biện:** vì sao hàm lồi thì cực tiểu địa phương là toàn cục? Newton nhanh hơn GD nhưng đắt ở đâu?
Vận tải mở khác cân bằng ở điểm nào, AI có xử lý đúng không?

**Nộp mỗi chương:** `spec.md` · `tests/` · `prompts.md` (≥ 2 prompt, ≥ 1 prompt AI sai) · `analysis.md`

## Tuần 6–8
- [ ] Hỗ trợ Khang phần logistic trong pipeline C1
- [ ] Viết phản tư Ch3, Ch5 gửi Anh Hoàng; góp ≥ 1 “lỗi đáng nhớ của AI”
- [ ] Góp 1 câu hỏi tự đặt cho `ch4_probability/selfstudy.md`
- [ ] Ôn vấn đáp: mọi hàm Ch3, Ch5 và ít nhất `inverse_gj` của Ch1
