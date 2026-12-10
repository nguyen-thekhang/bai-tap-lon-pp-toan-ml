# Công việc – Anh Hoàng

**Vai trò:** Chương 2 · Phần C2 (báo cáo phản tư) · Báo cáo PDF tổng hợp · phản biện Chương 3
**GitHub:** `anhhoang1212` · **Nhánh gợi ý:** `hoang/<viec>`

| Mình bàn giao | Hạn | Cho ai |
|---|---|---|
| `cholesky` | cuối tuần 3 | Thái Tuấn (Ch4: sinh mẫu chuẩn nhiều chiều) |
| `sylvester_positive_definite`, `orthogonal_diagonalize` | cuối tuần 3 | `baoho545-debug` (Ch5: kiểm tra lồi), Quốc Trí (Ch3), Khang (C1: PCA) |

| Mình cần nhận | Từ ai | Hạn |
|---|---|---|
| `inverse_gj`, `det_triangular`, `rank` | Khang | cuối tuần 2 |

> Trong lúc chờ Ch1, có thể làm trước các phần không cần nghịch đảo (chuẩn, Gram–Schmidt, Cholesky).

---

## Việc ngay
- [x] Chấp nhận lời mời vào repo (email GitHub, hạn 7 ngày), `git clone`, chạy được `pytest`

## Tuần 1 – Phần A: GATE 3 cho pilot
- [x] Đọc `mlmath/ch1.py::matmul` và `chapters/ch1_linear_algebra/tests/test_matmul.py`
- [ ] Trả lời 5 câu hỏi hiểu mã trong `flow/pilot.md` §2 **bằng lời của mình**, rồi giải thích lại cho Khang nghe

## Tuần 2–3 – Chương 2: Không gian vector, ánh xạ tuyến tính
Mã: `mlmath/ch2.py` · Hồ sơ: `chapters/ch2_vector_spaces/`
Bị cấm trong phần tự cài: `np.linalg.qr/eig/eigh/cholesky/norm`, `scipy.linalg.*` (được dùng hàm Ch1 tự cài)

**Cài đặt bắt buộc**
- [x] Kiểm tra độc lập tuyến tính, hạng của hệ vector, trích cơ sở từ hệ sinh, tính số chiều
- [x] Chuẩn ‖x‖₂, ‖x‖∞, ‖x‖ₚ, chuẩn Frobenius ‖A‖_F; **vẽ hình cầu đơn vị trong R²** cho nhiều chuẩn
- [x] Đổi cơ sở: ma trận chuyển P(B→S) bằng (B* | S*) → (I | A); kiểm tra [u]_B = A·[u]_S
- [x] Gram–Schmidt trên hệ độc lập tuyến tính; kiểm tra QᵀQ = I và không gian sinh không đổi
- [x] Ánh xạ tuyến tính: từ công thức f(x, y, z) lập ma trận trong cơ sở chính tắc; cơ sở của Im f và Ker f;
      kiểm tra dim Im f + dim Ker f = n; đổi cơ sở A′ = P⁻¹·A·P
- [x] Trị riêng, vector riêng: đa thức đặc trưng det(A − λI), không gian riêng N_λ; chéo hóa trực giao ma trận đối
      xứng (P⁻¹AP = D); Aᵏ = P·Dᵏ·P⁻¹
- [x] Xác định dương bằng tiêu chuẩn Sylvester; tự cài Cholesky A = L·Lᴴ

> ⚠ Cần chốt trong `spec.md` cách tìm nghiệm của đa thức đặc trưng: giải tay với bậc ≤ 3, lặp số (ví dụ power
> iteration / QR tự cài), hay dùng `np.roots`. Nếu không chắc có được phép hay không thì hỏi giảng viên, và ghi rõ lựa chọn.

**Đề mẫu bài giảng** (chạy hết trong `notebooks/ch2_demo.py`; Ch2: 110 test pass, PR #19)
- [x] Trực chuẩn hóa {(1, 1, 1), (1, 1, 0), (0, 1, 1)} bằng Gram–Schmidt
- [x] Ma trận chuyển giữa hai cơ sở của R³ hoặc R⁴ và tọa độ một vector trong cơ sở mới
- [x] f: R³ → R⁴, f(x, y, z) = (2x, x + y, x − y, x + z): chứng minh tuyến tính, tìm Im f, Ker f, ma trận của f
- [x] Trị riêng, vector riêng, chéo hóa trực giao B = [[3, −2, 0], [−2, 3, 0], [0, 0, 5]]
- [x] Xét tính xác định dương của các ma trận đối xứng 2×2 và 3×3

**Tự đặt đề (≥ 2)**
- [x] Cơ bản: cơ sở và ánh xạ tuyến tính trong R⁴, hoặc trong không gian đa thức Pₙ[x]
- [x] Ứng dụng ML: **PCA từ đầu** (ma trận hiệp phương sai → chéo hóa trực giao → chiếu lên k thành phần), hoặc nén ảnh nhỏ

**Kiểm chứng:** QᵀQ = I · đối chiếu `np.linalg.qr`, `eigh`, `cholesky`, `scipy.linalg.null_space` · A·v = λ·v ·
tổng trị riêng = vết, tích trị riêng = định thức · test tĩnh `ast` cấm hàm bị cấm

**Câu phản biện cần trả lời trong `analysis.md`:** Gram–Schmidt cổ điển mất trực giao khi nào? Vì sao ma trận đối xứng
thực luôn chéo hóa trực giao được? AI có nhầm P(B→S) với P(S→B) không?

**Nộp:** `bai/` (hồ sơ từng bài, đủ 9 mục) · `spec.md` · `tests/` · `prompts.md` (≥ 2 prompt, ≥ 1 prompt AI sai) · `analysis.md`

## Tuần 3 – Phản biện Chương 3 (Quốc Trí)
- [x] Chạy `pytest`, đọc spec và test (oracle độc lập? trường hợp biên?) — issue #22 (08/12); chạy lại 10/12: Ch3 57 passed, 4 điểm của #22 đã được sửa
- [ ] Nghe giải thích, hỏi ≥ 1 câu trong PR, tự giải thích lại ≥ 1 hàm chính
- [ ] Đối chiếu [flow/checklist.md](../flow/checklist.md), chỉ approve khi đủ

## Tuần 4–7 – Phần C2 và báo cáo bài tập lớn
**Thu thập (từ tuần 4, mỗi tuần một lần)**
- [ ] Cập nhật bảng thống kê đầu `PROMPT_LOG.md`: số prompt, tỷ lệ đúng ngay lần đầu, số lỗi toán / số học / API, phát hiện ở bước nào
- [ ] Nhắc mọi người góp “lỗi đáng nhớ của AI” và phần phản tư chương của họ

**C2 – Báo cáo phản tư (3–4 trang)** → `docs/reflection.md`, xuất ra `reflection.pdf`
- [x] Thống kê tổng hợp
- [x] 5 lỗi đáng nhớ nhất của AI: mô tả, nguyên nhân, cách phát hiện, cách sửa
- [x] Những prompt hiệu quả nhất và vì sao; flow Phần A đã thay đổi gì sau khi thực hành, vì sao
- [x] Ranh giới: việc gì nên tự làm, việc gì nên giao AI khi học toán cho ML

**Báo cáo bài tập lớn (≤ 30 trang, không tính bìa, mục lục, phụ lục)**: thay phần tự luận. Mẫu Word đã có:
[docs/bao-cao/bao-cao-tong-hop.docx](../docs/bao-cao/bao-cao-tong-hop.docx), cách làm trong [huong-dan/08-viet-bao-cao.md](../huong-dan/08-viet-bao-cao.md)
- [x] Viết B.2 (Chương 2) theo khung của B.1; rà lại số liệu đã điền sẵn (số test, thử phá code, quy ước P(B→S)) — PR #18
- [x] Viết C.2 trong báo cáo (khoảng 2,5 trang, rút gọn từ `docs/reflection.md`), Kết luận, Tài liệu tham khảo
- [ ] Điền bìa, bảng phân công, bảng khai báo công cụ AI (khớp `README.md` và `PROMPT_LOG.md`)
- [ ] Tuần 6: chèn phần của từng người (`docs/bao-cao/phan/<ten>.docx`) vào file chính, gửi cả nhóm đọc chéo
- [ ] Tuần 7: chốt số liệu sau lần merge mã cuối, chạy checklist mục 7 của hướng dẫn 08, xuất PDF

## Tuần 7–8
- [x] Góp 1 câu hỏi tự đặt cho `ch4_probability/selfstudy.md` (câu 2)
- [ ] Ôn vấn đáp: giải thích được mọi hàm Ch2 và ít nhất 1 hàm Ch3, Ch6
