# Công việc – Khang

**Vai trò:** Trưởng nhóm · Phần A · Chương 1 · Phần C1 (mini-pipeline) · phản biện Chương 4, 5
**GitHub:** `nguyen-thekhang` (chủ repo) · **Nhánh gợi ý:** `khang/<viec>`

| Mình bàn giao | Hạn | Cho ai |
|---|---|---|
| `inverse_gj`, `det_triangular`, `rank` (Ch1) | cuối tuần 2 | Anh Hoàng (Ch2), Thái Tuấn (Ch6) |

| Mình cần nhận | Từ ai | Hạn |
|---|---|---|
| `orthogonal_diagonalize` (PCA cho C1) | Anh Hoàng | tuần 3 |
| `gradient_descent` (logistic cho C1) | Quốc Trí | tuần 5 |
| `mle_*`, `ci_*` (cuối pipeline) | Thái Tuấn | tuần 6 |

---

## Việc trưởng nhóm (liên tục)
- [ ] Mời **Quốc Trí** vào repo khi có username GitHub
- [ ] Nhắc Thái Tuấn và Anh Hoàng chấp nhận lời mời (hạn 7 ngày)
- [ ] Bật bảo vệ nhánh `main`: bắt buộc PR + 1 người duyệt (Settings → Branches)
- [ ] Họp 15 phút cuối tuần; cập nhật bảng tiến độ trong `README.md`
- [ ] Theo dõi bảng hàm bàn giao trong [phan-cong/README.md](README.md#2-hàm-bàn-giao-giữa-các-chương-hợp-đồng-giao-diện); báo sớm nếu ai trễ
- [ ] Tuần 7: chốt tỷ lệ tham gia (%) với cả nhóm, ghi vào `README.md`

## Tuần 1 – Hoàn thiện Phần A
- [ ] Chạy **pilot lần 2** bằng công cụ AI của nhóm (gợi ý: `mean`, `variance(ddof)`), điền `flow/pilot.md` §3
      và thêm mục `[Pilot-02]` vào `PROMPT_LOG.md`. **Phải ghi lại ít nhất 1 vòng gỡ lỗi thật.**
- [ ] Xuất `flow/flow.png` từ `flow/flow.mmd` (https://mermaid.live)
- [ ] Điền khai báo công cụ AI và thành viên trong `README.md`
- [ ] Gom góp ý của Quốc Trí (risks) và Thái Tuấn (checklist), chốt bản cuối `flow/`

## Tuần 2–3 – Chương 1: Ma trận – Định thức
Mã: `mlmath/ch1.py` · Hồ sơ: `chapters/ch1_linear_algebra/`

**Cài đặt bắt buộc** (bản tự cài không dùng `@`, `np.dot`, `np.linalg.*`)
- [x] `matmul` (pilot, đã xong)
- [ ] `transpose`, `conj_transpose`, `add`, `matrix_power` (Aᵏ)
- [ ] Nhận dạng: `is_row_echelon`, `is_upper_triangular`, `is_lower_triangular`, `is_diagonal`, `is_symmetric`, `is_hermitian`
- [ ] Định thức 2 cách: `det_laplace` (đệ quy) và `det_triangular` (biến đổi sơ cấp, theo dõi dấu khi đổi hàng)
- [ ] Đo thời gian 2 cách theo n, vẽ đồ thị để thấy khác biệt O(n!) và O(n³)
- [ ] `rank` bằng biến đổi về dạng bậc thang
- [ ] `inverse_gj` trên (A | I) **có chọn pivot**, và `inverse_adjugate` = adj(A)/det(A); báo “không khả nghịch” khi det(A) = 0

**Đề mẫu bài giảng**
- [ ] A = [[1, 2, −1], [1, 2, 1], [2, 3, 0]]: khảo sát khả nghịch, tìm A⁻¹ (det A = 2)
- [ ] Hạng của một ma trận 3×5 bằng biến đổi sơ cấp
- [ ] Tìm m để ma trận 3×3 chứa m khả nghịch
- [ ] Giải (X − A)·Aᵀ = B; tính Aᵏ của ma trận đường chéo

**Tự đặt đề (≥ 2)**
- [ ] Cơ bản: ma trận 4×4 có tham số, hoặc hệ phương trình có nghiệm duy nhất / vô nghiệm / vô số nghiệm
- [ ] Ứng dụng ML: giải (XᵀX)w = Xᵀy của hồi quy tuyến tính bằng `inverse_gj` trên dữ liệu tự chọn, đối chiếu `np.linalg.lstsq`

**Kiểm chứng:** A·A⁻¹ ≈ I · det khớp `np.linalg.det` · det(AB) = det A · det B · rank khớp `np.linalg.matrix_rank` ·
ma trận suy biến và gần suy biến · sai số theo số điều kiện · test tĩnh `ast` cấm hàm bị cấm (như `test_matmul.py`)

**Nộp:** `spec.md` · `tests/` · `prompts.md` (≥ 2 prompt, ≥ 1 prompt AI sai) · `analysis.md` (1 trang + trả lời 3 câu phản biện)

## Tuần 4–5 – Phản biện Chương 4 (Thái Tuấn) và Chương 5 (Quốc Trí)
Với mỗi PR được gán:
- [ ] Chạy `pytest`, đọc spec và test: có oracle độc lập không? có trường hợp biên không?
- [ ] Nghe người làm giải thích, hỏi ít nhất 1 câu, ghi câu hỏi vào PR
- [ ] Tự giải thích lại được ít nhất 1 hàm chính của chương (chuẩn bị vấn đáp)
- [ ] Đối chiếu [flow/checklist.md](../flow/checklist.md), chỉ approve khi đủ

## Tuần 5–7 – Phần C1: Mini-pipeline tích hợp
Thư mục: `integration/`
- [ ] Chọn dữ liệu (nhỏ, có nhãn 2 lớp), **chia train/test trước** mọi bước fit (rủi ro R6)
- [ ] Chuẩn hóa (fit trên train) → PCA bằng `mlmath.ch2` → hồi quy logistic bằng `mlmath.ch5.gradient_descent`
      → ước lượng tham số / khoảng tin cậy bằng `mlmath.ch6`
- [ ] Test tích hợp `integration/test_pipeline.py`; đối chiếu với `sklearn` (chỉ làm oracle)
- [ ] Viết `integration/README.md`: sơ đồ luồng, kết quả, hàm của chương nào được dùng ở đâu

## Tuần 7–8
- [ ] Viết phần phản tư Ch1 và C1 gửi Anh Hoàng (C2)
- [ ] Góp ≥ 1 “lỗi đáng nhớ của AI” và 1 câu hỏi tự đặt cho `ch4_probability/selfstudy.md`
- [ ] Rà `README.md` lần cuối, nộp link Git, ôn vấn đáp (giải thích được mọi hàm Ch1 + ít nhất 1 hàm Ch4, Ch5)
- [ ] Xoá thư mục `huong-dan/` theo checklist trong `huong-dan/07-truoc-khi-nop.md` (mục 3), mời giảng viên vào repo
