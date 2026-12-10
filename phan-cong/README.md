# Phân công công việc – Nhóm 5 người

| Thành viên | GitHub | Phụ trách chính | Phản biện (GATE 3) cho | File công việc |
|---|---|---|---|---|
| **Khang** | `nguyen-thekhang` | Trưởng nhóm · Phần A · Chương 1 · Phần C1 (pipeline) | Chương 4, Chương 5 | [Khang.md](Khang.md) |
| **Anh Hoàng** | `anhhoang1212` | Chương 2 · Phần C2 (phản tư) · Ghép báo cáo, xuất PDF | Chương 3 | [Anh Hoàng.md](<Anh Hoàng.md>) |
| **Quốc Trí** | `phamquoctri-vsc` | Chương 3 · hỗ trợ C1 (logistic) · Video demo | Chương 1 | [Quốc Trí.md](<Quốc Trí.md>) |
| **Thái Tuấn** | `tuantt3850-cell` | Chương 4 (tự học + lập trình) · Chương 6 | Chương 2 | [Thái Tuấn.md](<Thái Tuấn.md>) |
| **Hồ Bảo** | `baoho545-debug` | Chương 5 (gồm 2 ví dụ vận tải) · Pilot lần 2 theo flow mới | Chương 6 | [baoho545-debug.md](baoho545-debug.md) |

## 1. Nguyên tắc chia việc

- **Chia theo chuỗi phụ thuộc.** Chương 4 → 6 (phân phối, Bayes dùng cho MLE, bộ phân loại Gaussian) giao cùng một
  người. Chương 3 → 5 (gradient dùng cho gradient descent) chia cho hai người từ khi nhóm có 5 thành viên, nối với
  nhau bằng hợp đồng giao diện ở mục 2: `numerical_gradient` phải merge xong **cuối tuần 3**.
- **Phản biện chéo.** Người phản biện là người **không viết prompt** cho chương đó. Họ phải nghe giải thích và tự giải
  thích lại được mã (GATE 3 trong [flow/flow.md](../flow/flow.md)). Ai cũng có thể bị hỏi về bất kỳ đoạn mã nào khi
  vấn đáp, nên ai cũng phải đọc hiểu ít nhất 2 chương ngoài phần của mình.
- **Khối lượng:** Thái Tuấn 2 chương. Khang, Anh Hoàng, Quốc Trí, `baoho545-debug` mỗi người 1 chương, cộng thêm
  việc chung (Phần A, C1, C2 + báo cáo PDF, video, pilot lần 2) và 1–2 lượt phản biện.

## 2. Hàm bàn giao giữa các chương (hợp đồng giao diện)

Người nhận chỉ được import hàm khi hàm đó **đã pass test và đã merge vào `main`**. Nếu trễ hạn thì báo trong nhóm,
người nhận tạm dùng hàm NumPy *trong test* để làm tiếp, sau đó thay bằng hàm tự cài.

| Hàm | Người làm | Hạn (cuối tuần) | Người dùng lại | Dùng vào việc |
|---|---|---|---|---|
| `mlmath.ch1.matmul` | Khang | ✅ đã xong (pilot) | mọi người | phép nhân ma trận |
| `mlmath.ch1.transpose` | Khang | ✅ đã có trên `main` (PR #8) | mọi người | Aᵀ trong OLS, Gram, chuyển vị gradient |
| `mlmath.ch1.inverse_gj` | Khang | ✅ đã có trên `main` (PR #8); dùng ở Ch5, Ch6, C1 | Anh Hoàng (Ch2), Thái Tuấn (Ch6) | đổi cơ sở `P⁻¹AP`; OLS `(XᵀX)⁻¹Xᵀy` |
| `mlmath.ch1.det_triangular`, `rank` | Khang | ✅ đã có trên `main` (PR #8) | Anh Hoàng (Ch2) | độc lập tuyến tính, Sylvester |
| `mlmath.ch2.cholesky` | Anh Hoàng | ✅ đã có trên `main`; dùng ở Ch4, Ch6 | Thái Tuấn (Ch4) | sinh mẫu chuẩn nhiều chiều |
| `mlmath.ch2.sylvester_positive_definite`, `orthogonal_diagonalize` | Anh Hoàng | ✅ đã có trên `main`; dùng ở Ch3, Ch5, C1 | `baoho545-debug` (Ch5), Quốc Trí (Ch3), Khang (C1 – PCA) | kiểm tra lồi bằng Hessian; PCA |
| `mlmath.ch3.numerical_gradient`, `numerical_hessian` | Quốc Trí | ✅ đã có trên `main` (PR #5) | `baoho545-debug` (Ch5), Thái Tuấn (Ch6) | GD/Newton; kiểm tra MLE |
| `mlmath.ch4.normal_pdf`, các hàm phân phối | Thái Tuấn | ✅ đã có trên `main` (09/12, sửa import ở PR #29); `normal_ppf` dùng ở Ch6, C1 | Thái Tuấn (Ch6) | MLE, khoảng tin cậy |
| `mlmath.ch5.gradient_descent` | `baoho545-debug` | ✅ đã có trên `main` (PR #4); dùng ở C1, test Ch6 | Thái Tuấn (Ch6), Khang (C1) | MLE bằng gradient ascent; logistic |
| `mlmath.ch6.mle_*`, `ci_*` | Thái Tuấn | ✅ đã có trên `main`; C1 lấy phân vị từ `normal_ppf` (Ch4) vì Ch6 không có khoảng tin cậy cho hệ số hồi quy | Khang (C1) | bước cuối pipeline |

## 3. Lịch tổng

| Tuần | Khang | Anh Hoàng | Quốc Trí | Thái Tuấn | `baoho545-debug` |
|---|---|---|---|---|---|
| 1 | Phần A: `flow.png`, chốt RULES, phản biện pilot lần 2 | Phần A: GATE 3 cho `matmul` | Phần A: đọc flow, thêm ví dụ vào risks | Phần A: đọc flow, góp ý checklist | Cài đặt, đọc flow mới · **pilot lần 2** trên VD1 vận tải |
| 2 | **Ch1** | **Ch2** (phần 1) | Ch3: bắt đầu `numerical_gradient` | Ch4: tự học, bắt đầu hàm đếm | Pilot lần 2 xong · Ch5: VD2 vận tải |
| 3 | Ch1 hoàn thiện theo góp ý phản biện | **Ch2** (phần 2) · phản biện Ch3 | **Ch3** · phản biện Ch1 · bàn giao gradient | Ch4 lập trình · phản biện Ch2 | Ch5: LP, đề mẫu cắt thanh |
| 4 | Phản biện Ch4 · chuẩn bị C1 | Gom số liệu PROMPT_LOG | Kịch bản video | **Ch4** | **Ch5**: lồi, GD, Newton |
| 5 | Phản biện Ch5 · C1 | Báo cáo: nhận phần từng người theo mẫu | Hỗ trợ C1 (logistic) | Ch6: đặc trưng mẫu, khoảng tin cậy | **Ch5**: Lagrange, QP · bàn giao `gradient_descent` |
| 6 | C1 · báo cáo Phần A, B.1 | C2 · báo cáo B.2 · ghép nháp 1 | Hỗ trợ C1 (logistic) · báo cáo B.3 | **Ch6** · báo cáo B.4 | Phản biện Ch6 · báo cáo B.5 |
| 7 | C1 hoàn thiện · báo cáo C.1 · README | **C2 + ghép báo cáo, xuất PDF** | Phản tư Ch3 · quay video | Phản tư Ch4, Ch6 · báo cáo B.6 | Phản tư Ch5 |
| 8 | Nộp bài | Nộp bài | Nộp bài | Nộp bài | Nộp bài |

## 4. Quy trình Git chung

1. Mỗi việc làm trên **nhánh riêng**: `<ten>/<viec>`, ví dụ `khang/ch1-inverse`, `tri/ch3-gradient`.
2. Commit nhỏ theo mẫu trong [README.md](../README.md#5-quy-ước-làm-việc), **bằng tài khoản GitHub của chính mình**.
   Lịch sử commit là căn cứ tính tỷ lệ tham gia.
3. Xong thì mở Pull Request vào `main`, **gán người phản biện** của chương làm reviewer.
4. Người phản biện chạy `pytest`, đọc mã, ghi câu hỏi vào PR. Chỉ merge khi đạt [checklist](../flow/checklist.md).
5. Mỗi lần dùng AI → ghi vào [PROMPT_LOG.md](../PROMPT_LOG.md). Để tránh xung đột khi merge, mỗi người thêm mục
   **ở cuối phần chương của mình**.

## 5. Việc chung của cả nhóm

- Mỗi người tự học Chương 4 ở mức đủ trả lời vấn đáp, và viết **1 câu hỏi tự đặt kèm trả lời** vào
  `chapters/ch4_probability/selfstudy.md` (5 người thành 5 câu, đạt yêu cầu 3–5 câu).
- Mỗi người góp **ít nhất 1 “lỗi đáng nhớ của AI”** cho báo cáo phản tư C2.
- Cuối mỗi tuần: họp 15 phút, cập nhật bảng tiến độ trong README và bảng thống kê trong PROMPT_LOG.
- Tỷ lệ tham gia (%) chốt ở tuần 7, dựa trên commit, PR và phần việc thực tế.

## 6. Báo cáo bài tập lớn (thay phần tự luận)

Giảng viên bỏ phần tự luận, thay bằng báo cáo bài tập lớn trình bày chi tiết. Mẫu Word:
[docs/bao-cao/bao-cao-tong-hop.docx](../docs/bao-cao/bao-cao-tong-hop.docx). Cách viết và cách ghép file: [huong-dan/08-viet-bao-cao.md](../huong-dan/08-viet-bao-cao.md).

| Người | Viết phần |
|---|---|
| Khang | Mở đầu · Phần A · B.1 (Chương 1, bản mẫu đã viết sẵn) · C.1 |
| Anh Hoàng | B.2 · C.2 · Kết luận · Tài liệu tham khảo · bìa, phân công, khai báo AI · **ghép file, xuất PDF** |
| Quốc Trí | B.3 |
| Thái Tuấn | B.4 · B.6 |
| Hồ Bảo | B.5 |

Mỗi chương khoảng 3 trang, theo đúng khung của B.1. Viết ngay khi chương xong, vào file riêng
`docs/bao-cao/phan/<ten>.docx`. Chỉ Anh Hoàng sửa file chính (file Word không merge được bằng Git).
