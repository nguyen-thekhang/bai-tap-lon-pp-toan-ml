# Công việc – Hồ Bảo (`baoho545-debug`)

> Thành viên thứ 5, vào nhóm ngày 01/12. Khi có tên thật: đổi tên file này thành tên của bạn và sửa các bảng trong
> [README.md](README.md).

**Vai trò:** Chương 5 (gồm 2 ví dụ vận tải cho bài tập lớn) · pilot lần 2 theo flow mới · phản biện Chương 6
**GitHub:** `baoho545-debug` · **Nhánh gợi ý:** `baoho/<viec>`

| Mình bàn giao | Hạn | Cho ai |
|---|---|---|
| `gradient_descent` (Ch5) | cuối tuần 5 | Thái Tuấn (Ch6: MLE bằng gradient ascent), Khang (C1: hồi quy logistic) |

| Mình cần nhận | Từ ai | Hạn |
|---|---|---|
| `numerical_gradient`, `numerical_hessian` (GD, Newton, kiểm tra lồi) | Quốc Trí | cuối tuần 3 |
| `sylvester_positive_definite` / trị riêng (kiểm tra lồi bằng Hessian) | Anh Hoàng | cuối tuần 3 |

> Bài vận tải và các bài LP **không phụ thuộc ai** (được dùng `linprog` / `cvxopt`), nên **bắt đầu ngay**. Phần GD,
> Newton, kiểm tra lồi làm sau khi nhận hàm của Ch3, Ch2.

---

## Việc ngay
- [ ] Chấp nhận lời mời vào repo (email GitHub, hạn 7 ngày) → `git clone`, chạy được `pytest`
      (xem `huong-dan/01-cai-dat-lan-dau.md`)
- [ ] Gửi tên thật cho Khang để cập nhật README và bảng phân công
- [ ] Đọc `flow/flow.md` (flow đã sửa: phân tích → hướng giải → code → kết quả → test), `flow/RULES.md`,
      `flow/bai_toan_template.md`, `huong-dan/03-giai-mot-bai-toan-tu-a-den-z.md`

## Tuần 1–2 – Pilot lần 2 trên VD1 vận tải (Phần A, cùng Khang)
Đây là lần đầu nhóm chạy **flow đã sửa** trọn một bài, và cũng là bài đầu tiên của Chương 5.

- [ ] Hồ sơ `chapters/ch5_optimization/bai/van_tai_nha_xuat_ban.md` theo `flow/bai_toan_template.md`, đề và đáp án
      đối chiếu lấy từ [chapters/ch5_optimization/spec.md](../chapters/ch5_optimization/spec.md)
- [ ] Bước 2 (T0): cho AI phân tích bài, **chưa** cho viết code. Ghi rõ AI có nhận ra bài **vận tải mở (S > R)** và
      cần **điểm thu giả** không
- [ ] Bước 3 (T0b): hướng giải, hàm cần cài (vd. cân bằng bài toán bằng điểm giả, giải bằng `linprog`), cách kiểm tra
- [ ] Bước 4–7: code, chạy ra kết quả, diễn giải, test (f* = 64 000; mô hình 4 biến và 6 biến cho cùng f*)
- [ ] Điền bảng lần chạy 2 trong `flow/pilot.md` mục 3, thêm `[Pilot-02]` vào `PROMPT_LOG.md`.
      **Phải ghi lại ít nhất 1 chỗ AI sai hoặc thiếu** ở bước phân tích hoặc hướng giải
- [ ] Khang phản biện (GATE 3) và viết phần so sánh lần chạy 1 với lần chạy 2

## Tuần 2–5 – Chương 5: Các bài toán tối ưu
Mã: `mlmath/ch5.py` · Hồ sơ: `chapters/ch5_optimization/` (mỗi bài một hồ sơ trong `bai/`) · LP/QP **được** dùng
`cvxopt` / `scipy.optimize.linprog`; GD/Newton phải tự cài (`scipy.optimize.minimize` chỉ làm oracle)

**⭐ Ưu tiên: 2 ví dụ vận tải cho bài tập lớn** (tin nhắn lớp “BTL 2 BÀI VD CHƯƠNG 5”, slide 16)
> Đề, số liệu, đáp án đối chiếu và danh sách test đã có trong
> [chapters/ch5_optimization/spec.md](../chapters/ch5_optimization/spec.md#bài-toán-vận-tải--2-ví-dụ-dùng-cho-bài-tập-lớn).
> Cách hiểu “2 bài VD” chưa được giảng viên xác nhận, nên Khang sẽ hỏi lại.
- [ ] **VD1 – Nhà xuất bản (S > R):** làm trong pilot lần 2 ở trên
- [ ] **VD2 – Xi măng (S < R):** hồ sơ riêng, đi đủ 9 bước; đáp án f* = 700, B₁ thiếu 20 tấn, B₃ thiếu 10 tấn
- [ ] Tính tay cả hai bằng phương pháp thế vị (slide ghi chú), trình bày bảng thế vị trong hồ sơ bài
- [ ] *(Điểm cộng)* tự cài phương pháp thế vị (`transport_potentials`) và đối chiếu với `linprog`

**Cài đặt bắt buộc** (mỗi mục là một bài, có hồ sơ riêng)
- [ ] Mô hình hóa ≥ 2 bài LP thực tế: biến, mục tiêu, ràng buộc, đưa về dạng chuẩn Ax = b, x ≥ 0; giải; kiểm tra thỏa mọi ràng buộc
- [ ] Kiểm tra tính lồi: bằng định nghĩa (lấy mẫu ngẫu nhiên các cặp điểm) và bằng Hessian (Ch3 + Sylvester/trị riêng Ch2);
      thử ≥ 6 hàm gồm lồi, lồi chặt, không lồi
- [ ] Gradient descent: bước cố định, bước giảm dần, backtracking line search; có và không có momentum; phương pháp Newton.
      **Vẽ đường đồng mức + quỹ đạo**, so sánh số vòng lặp
- [ ] Ràng buộc đẳng thức bằng nhân tử Lagrange: nghiệm giải tích đối chiếu nghiệm số
- [ ] QP: điểm gần nhất trên đa diện lồi {x : Gx ≤ h} bằng CVXOPT. *(Nâng cao: gradient chiếu hoặc Frank–Wolfe tự cài)*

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
Vận tải mở khác cân bằng ở điểm nào, AI có xử lý đúng không ngay ở bước phân tích?

**Nộp:** `bai/` (hồ sơ từng bài, đủ 9 mục) · `spec.md` · `tests/` · `prompts.md` (≥ 2 prompt, ≥ 1 prompt AI sai) ·
`analysis.md`

## Tuần 6 – Phản biện Chương 6 (Thái Tuấn)
- [ ] Chạy `pytest`, đọc hồ sơ bài: phần AI phân tích có được đối chiếu với bài giảng không? đáp án đối chiếu có chốt
      trước khi có code không?
- [ ] Nghe giải thích, hỏi ≥ 1 câu trong PR (ví dụ: `ddof` bằng mấy, vì sao?), tự giải thích lại ≥ 1 hàm MLE
      (vì hàm đó dùng `gradient_descent` của mình)
- [ ] Đối chiếu [flow/checklist.md](../flow/checklist.md), chỉ approve khi đủ

## Tuần 6–8
- [ ] Viết phản tư Ch5 gửi Anh Hoàng; góp ≥ 1 “lỗi đáng nhớ của AI”
- [ ] Báo cáo: viết B.5 (Chương 5, khoảng 3 trang) theo khung của B.1; bài tiêu biểu nên chọn VD1 hoặc VD2 vận tải.
      Gửi Anh Hoàng file `docs/bao-cao/phan/bao.docx` (xem [huong-dan/08-viet-bao-cao.md](../huong-dan/08-viet-bao-cao.md))
- [ ] Góp 1 câu hỏi tự đặt cho `ch4_probability/selfstudy.md`
- [ ] Ôn vấn đáp: mọi hàm Ch5, ít nhất 1 hàm Ch6, và `numerical_gradient` của Ch3 (vì mình dùng nó)
