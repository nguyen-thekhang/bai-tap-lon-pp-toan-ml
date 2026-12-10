# Công việc – Khang

**Vai trò:** Trưởng nhóm · Phần A · Chương 1 · Phần C1 (mini-pipeline) · phản biện Chương 4, 5
**GitHub:** `nguyen-thekhang` (chủ repo) · **Nhánh gợi ý:** `khang/<viec>`

| Mình bàn giao | Hạn | Cho ai |
|---|---|---|
| `inverse_gj`, `det_triangular`, `rank` (Ch1) | cuối tuần 2 | Anh Hoàng (Ch2), Thái Tuấn (Ch6) |

| Mình cần nhận | Từ ai | Hạn |
|---|---|---|
| `orthogonal_diagonalize` (PCA cho C1) | Anh Hoàng | tuần 3 |
| `gradient_descent` (logistic cho C1) | `baoho545-debug` | tuần 5 |
| `mle_*`, `ci_*` (cuối pipeline) | Thái Tuấn | tuần 6 |

---

## Việc trưởng nhóm (liên tục)
- [x] Mời **Quốc Trí** (`phamquoctri-vsc`) và `baoho545-debug` vào repo (01/12)
- [x] Nhắc Quốc Trí, `baoho545-debug` chấp nhận lời mời (hạn 7 ngày); mời lại Thái Tuấn vì lời mời cũ đã quá hạn
      · 09/12: cả 4 bạn đã là thành viên repo
- [ ] Bật bảo vệ nhánh `main`: bắt buộc PR + 1 người duyệt (Settings → Branches) · repo private gói miễn phí không bật
      được (GitHub báo cần GitHub Pro); nhóm tự giữ luật không push thẳng lên `main`
- [ ] Họp 15 phút cuối tuần; cập nhật bảng tiến độ trong `README.md` · bảng tiến độ cập nhật 11/12
- [x] Theo dõi bảng hàm bàn giao trong [phan-cong/README.md](README.md#2-hàm-bàn-giao-giữa-các-chương-hợp-đồng-giao-diện); báo sớm nếu ai trễ
      · 11/12: mọi hàm bàn giao đã trên `main` và được dùng (`cholesky` ở Ch4, Ch6; `inverse_gj`, `rank` ở Ch6;
      `normal_ppf` ở C1; `gradient_descent` ở C1 và test Ch6). Ch4, Ch6 trễ, Anh Hoàng làm thay phần test
- [ ] Tuần 7: chốt tỷ lệ tham gia (%) với cả nhóm, ghi vào `README.md`

## Tuần 1 – Hoàn thiện Phần A
- [x] **Pilot lần 2** theo flow đã sửa: `baoho545-debug` chạy trên VD1 vận tải; mình phản biện (GATE 3), rồi viết phần so sánh
      lần chạy 1 (flow cũ) với lần chạy 2 (flow mới) trong `flow/pilot.md` §3 · bảng so sánh đã thêm; GATE 3 hỏi Hồ Bảo trong PR còn chờ
- [x] Xuất `flow/flow.png` từ `flow/flow.mmd`
- [x] Điền khai báo công cụ AI trong `README.md` (Quốc Trí, Hồ Bảo tự điền phiên bản; MSSV cả nhóm còn trống)
- [x] Gom góp ý của Quốc Trí (risks) và Thái Tuấn (checklist), chốt bản cuối `flow/` · 11/12: góp ý của Quốc Trí
      (ví dụ R1, R3 trong `flow/risks.md`, quy tắc [Ch3-03] trong `RULES.md`) đã vào qua PR #26; Thái Tuấn không gửi
      góp ý checklist. Chốt `flow/` như hiện tại

## Tuần 2–3 – Chương 1: Ma trận – Định thức
Mã: `mlmath/ch1.py` · Hồ sơ: `chapters/ch1_linear_algebra/`

**Cài đặt bắt buộc** (bản tự cài không dùng `@`, `np.dot`, `np.linalg.*`)
- [x] `matmul` (pilot, đã xong)
- [x] `transpose`, `conj_transpose`, `add`, `matrix_power` (Aᵏ) · `bai/phep_toan_ma_tran.md`
- [x] Nhận dạng: `is_row_echelon`, `is_upper_triangular`, `is_lower_triangular`, `is_diagonal`, `is_symmetric`, `is_hermitian` · `bai/nhan_dang_ma_tran.md`
- [x] Định thức 2 cách: `det_laplace` (đệ quy) và `det_triangular` (biến đổi sơ cấp, theo dõi dấu khi đổi hàng)
      · `bai/dinh_thuc_tam_giac.md`, `bai/dinh_thuc_laplace.md`
- [x] Đo thời gian 2 cách theo n, vẽ đồ thị để thấy khác biệt O(n!) và O(n³) · `bai/do_thoi_gian_dinh_thuc.png`
- [x] `rank` bằng biến đổi về dạng bậc thang (nhánh `khang/ch1-gauss`, hồ sơ `bai/hang_ma_tran.md`)
- [x] `inverse_gj` trên (A | I) **có chọn pivot**, và `inverse_adjugate` = adj(A)/det(A); báo “không khả nghịch” khi det(A) = 0
      · `bai/nghich_dao_gj.md`, `bai/nghich_dao_phu_hop.md`

**Đề mẫu bài giảng**
- [x] A = [[1, 2, −1], [1, 2, 1], [2, 3, 0]]: khảo sát khả nghịch, tìm A⁻¹ (det A = 2) · trong `bai/nghich_dao_gj.md`
- [x] Hạng của một ma trận 3×5 bằng biến đổi sơ cấp · `bai/hang_ma_tran.md` (thêm Vd 1, Vd 2 của slide tr. 10–11)
- [x] Tìm m để ma trận 3×3 chứa m khả nghịch · `bai/tim_m_kha_nghich.md` (đã đổi sang ma trận slide tr. 12, Vd 6)
- [x] Giải (X − A)·Aᵀ = B; tính Aᵏ của ma trận đường chéo · `bai/phuong_trinh_ma_tran.md` (thêm A, B 4×4 của slide tr. 12, Vd 2)

**Tự đặt đề (≥ 2)**
- [x] Cơ bản: ma trận 4×4 có tham số, hoặc hệ phương trình có nghiệm duy nhất / vô nghiệm / vô số nghiệm · `bai/tu_dat_he_phuong_trinh.md`
- [x] Ứng dụng ML: giải (XᵀX)w = Xᵀy của hồi quy tuyến tính bằng `inverse_gj` trên dữ liệu tự chọn, đối chiếu `np.linalg.lstsq` · `bai/tu_dat_hoi_quy_tuyen_tinh.md`

- [x] GATE 1: đối chiếu mục 2 của 11 hồ sơ với slide (AI soát, ghi trang slide trong từng hồ sơ; [Ch1-09]).
      Mình mở đúng các trang slide đã ghi để xác nhận.

- [x] Mục 5 của 11 hồ sơ có giải thích bằng lời và trả lời câu tự kiểm tra; 3 câu phản biện trong `analysis.md`
      viết hoàn chỉnh ([Ch1-10]).

**Còn lại cho Chương 1:** Quốc Trí phản biện (GATE 3). PR #9 và #11 đã merge khi chưa có câu hỏi phản biện, nên
câu hỏi và câu trả lời ghi vào phần bình luận của PR #11.

**Kiểm chứng:** A·A⁻¹ ≈ I · det khớp `np.linalg.det` · det(AB) = det A · det B · rank khớp `np.linalg.matrix_rank` ·
ma trận suy biến và gần suy biến · sai số theo số điều kiện · test tĩnh `ast` cấm hàm bị cấm (như `test_matmul.py`)

**Nộp:** `bai/` (hồ sơ từng bài, đủ 9 mục) · `spec.md` · `tests/` · `prompts.md` (≥ 2 prompt, ≥ 1 prompt AI sai) · `analysis.md` (1 trang + trả lời 3 câu phản biện)

## Tuần 2–5 – Phản biện Chương 4 (Thái Tuấn) và Chương 5 (`baoho545-debug`)
Với mỗi PR được gán:
- [x] Chạy `pytest`, đọc spec và test: có oracle độc lập không? có trường hợp biên không?
      · Chương 5 (09/12, [Ch1-11]): 18 passed; vận tải có oracle độc lập (tính tay + thế vị); thiếu test biên.
      Chương 4 (11/12): 70 test trên `main`; Khang bổ sung 121 test cho Ch4 và test cho Ch3, Ch5, Ch6 ([C1-04])
- [x] Nghe người làm giải thích, hỏi ít nhất 1 câu, ghi câu hỏi vào PR · 11/12: 3 câu Chương 5 ở PR #14, 3 câu
      Chương 4 ở PR #29, ghi vào hồ sơ bài liên quan; chờ Hồ Bảo, Thái Tuấn trả lời
- [ ] Tự giải thích lại được ít nhất 1 hàm chính của chương (chuẩn bị vấn đáp)
- [x] Đối chiếu [flow/checklist.md](../flow/checklist.md), chỉ approve khi đủ · Chương 5 chưa approve: phần tự cài gọi
      `np.linalg.solve`, `np.linalg.eigvalsh`, `np.linalg.norm` (RULES §4), mỗi hàm chỉ 1–2 test (RULES §5)

## Tuần 5–7 – Phần C1: Mini-pipeline tích hợp
Thư mục: `integration/`
- [x] Chọn dữ liệu (nhỏ, có nhãn 2 lớp), **chia train/test trước** mọi bước fit (rủi ro R6)
- [x] Chuẩn hóa (fit trên train) → PCA bằng `mlmath.ch2` → hồi quy logistic bằng `mlmath.ch5.gradient_descent`
      → ước lượng tham số / khoảng tin cậy · Wald CI (Hessian Ch3 + `inverse_gj`), phân vị z₀,₉₇₅ lấy từ
      `normal_ppf` Ch4 (10/12/2026); Ch6 không có khoảng tin cậy cho hệ số hồi quy nên giữ `wald_ci`
- [x] Test tích hợp `integration/test_pipeline.py` (15 test); đối chiếu với `sklearn` (chỉ làm oracle)
- [x] Viết `integration/README.md`: sơ đồ luồng, kết quả, hàm của chương nào được dùng ở đâu

## Tuần 7–8
- [x] Viết phần phản tư Ch1 và C1 gửi Anh Hoàng (C2) · `docs/reflection.md` mục 8
- [x] Báo cáo: viết Mở đầu, Phần A, C.1; rà lại B.1 (Chương 1) khi các hàm còn lại xong, điền phần đối chiếu slide
      và câu trả lời phản biện · viết thẳng vào `docs/bao-cao/bao-cao-tong-hop.docx` (PR #10) thay vì gửi file riêng
- [x] Góp ≥ 1 “lỗi đáng nhớ của AI” và 1 câu hỏi tự đặt cho `ch4_probability/selfstudy.md` · lỗi [Ch1-07] ở dòng 4
      bảng lỗi AI của `docs/reflection.md`; câu hỏi 5 của selfstudy (độ chính xác C1 so với giới hạn Bayes)
- [ ] Rà `README.md` lần cuối, nộp link Git, ôn vấn đáp (giải thích được mọi hàm Ch1 + ít nhất 1 hàm Ch4, Ch5)
- [x] Xoá thư mục hướng dẫn nội bộ và bản nháp báo cáo theo mục 3 của hướng dẫn số 07 (11/12/2026, nhánh `khang/don-truoc-nop`)
- [ ] Mời giảng viên vào repo (cần username GitHub của thầy) hoặc chuyển repo sang public nếu thầy cho phép
