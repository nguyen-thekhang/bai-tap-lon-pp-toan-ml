# Phân công công việc – Nhóm 4 người

| Thành viên | GitHub | Phụ trách chính | Phản biện (GATE 3) cho | File công việc |
|---|---|---|---|---|
| **Khang** | `nguyen-thekhang` | Trưởng nhóm · Phần A · Chương 1 · Phần C1 (pipeline) | Chương 4, Chương 5 | [Khang.md](Khang.md) |
| **Anh Hoàng** | `sklshiro12345-create` | Chương 2 · Phần C2 (phản tư) · Báo cáo PDF tổng hợp | Chương 3, Chương 6 | [Anh Hoàng.md](<Anh Hoàng.md>) |
| **Quốc Trí** | _(chưa có, cần mời vào repo)_ | Chương 3 · Chương 5 | Chương 1 | [Quốc Trí.md](<Quốc Trí.md>) |
| **Thái Tuấn** | `tuantt3850-cell` | Chương 4 (tự học + lập trình) · Chương 6 · Video demo | Chương 2 | [Thái Tuấn.md](<Thái Tuấn.md>) |

## 1. Nguyên tắc chia việc

- **Chia theo chuỗi phụ thuộc.** Chương 3 → 5 (gradient dùng cho gradient descent) giao cùng một người, Chương 4 → 6
  (phân phối, Bayes dùng cho MLE, bộ phân loại Gaussian) cũng vậy, nên ít phải chờ nhau.
- **Phản biện chéo.** Người phản biện là người **không viết prompt** cho chương đó. Họ phải nghe giải thích và tự giải
  thích lại được mã (GATE 3 trong [flow/flow.md](../flow/flow.md)). Ai cũng có thể bị hỏi về bất kỳ đoạn mã nào khi
  vấn đáp, nên ai cũng phải đọc hiểu ít nhất 2 chương ngoài phần của mình.
- **Khối lượng:** Quốc Trí và Thái Tuấn mỗi người 2 chương. Khang và Anh Hoàng mỗi người 1 chương, cộng thêm phần
  tích hợp/báo cáo và 2 lượt phản biện.

## 2. Hàm bàn giao giữa các chương (hợp đồng giao diện)

Người nhận chỉ được import hàm khi hàm đó **đã pass test và đã merge vào `main`**. Nếu trễ hạn thì báo trong nhóm,
người nhận tạm dùng hàm NumPy *trong test* để làm tiếp, sau đó thay bằng hàm tự cài.

| Hàm | Người làm | Hạn (cuối tuần) | Người dùng lại | Dùng vào việc |
|---|---|---|---|---|
| `mlmath.ch1.matmul` | Khang | ✅ đã xong (pilot) | mọi người | phép nhân ma trận |
| `mlmath.ch1.transpose` | Khang | Tuần 2 | mọi người | Aᵀ trong OLS, Gram, chuyển vị gradient |
| `mlmath.ch1.inverse_gj` | Khang | Tuần 2 | Anh Hoàng (Ch2), Thái Tuấn (Ch6) | đổi cơ sở `P⁻¹AP`; OLS `(XᵀX)⁻¹Xᵀy` |
| `mlmath.ch1.det_triangular`, `rank` | Khang | Tuần 2 | Anh Hoàng (Ch2) | độc lập tuyến tính, Sylvester |
| `mlmath.ch2.cholesky` | Anh Hoàng | Tuần 3 | Thái Tuấn (Ch4) | sinh mẫu chuẩn nhiều chiều |
| `mlmath.ch2.sylvester_positive_definite`, `orthogonal_diagonalize` | Anh Hoàng | Tuần 3 | Quốc Trí (Ch5), Khang (C1 – PCA) | kiểm tra lồi bằng Hessian; PCA |
| `mlmath.ch3.numerical_gradient`, `numerical_hessian` | Quốc Trí | Tuần 3 | Quốc Trí (Ch5), Thái Tuấn (Ch6) | GD/Newton; kiểm tra MLE |
| `mlmath.ch4.normal_pdf`, các hàm phân phối | Thái Tuấn | Tuần 4 | Thái Tuấn (Ch6) | MLE, khoảng tin cậy |
| `mlmath.ch5.gradient_descent` | Quốc Trí | Tuần 5 | Thái Tuấn (Ch6), Khang (C1) | MLE bằng gradient ascent; logistic |
| `mlmath.ch6.mle_*`, `ci_*` | Thái Tuấn | Tuần 6 | Khang (C1) | bước cuối pipeline |

## 3. Lịch tổng

| Tuần | Khang | Anh Hoàng | Quốc Trí | Thái Tuấn |
|---|---|---|---|---|
| 1 | Phần A: pilot lần 2, `flow.png`, chốt RULES | Phần A: GATE 3 cho `matmul` | Phần A: đọc flow, thêm ví dụ vào risks | Phần A: đọc flow, góp ý checklist |
| 2 | **Ch1** | **Ch2** (phần 1) | Ch3: bắt đầu `numerical_gradient` | Ch4: tự học, bắt đầu hàm đếm |
| 3 | Ch1 hoàn thiện theo góp ý phản biện | **Ch2** (phần 2) · phản biện Ch3 | **Ch3** · phản biện Ch1 | Ch4 lập trình · phản biện Ch2 |
| 4 | Phản biện Ch4 · chuẩn bị C1 | Gom số liệu PROMPT_LOG | Ch5: lồi, LP/QP | **Ch4** |
| 5 | Phản biện Ch5 · C1 | Khung báo cáo PDF | **Ch5** | Ch6: đặc trưng mẫu, khoảng tin cậy |
| 6 | C1 | Phản biện Ch6 · C2 | Hỗ trợ C1 (logistic) | **Ch6** |
| 7 | C1 hoàn thiện · README | **C2 + báo cáo PDF** | Phần phản tư Ch3, Ch5 | Phần phản tư Ch4, Ch6 · video |
| 8 | Nộp bài | Nộp bài | Nộp bài | Nộp bài |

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
  `chapters/ch4_probability/selfstudy.md` (4 người thành 4 câu, đạt yêu cầu 3–5 câu).
- Mỗi người góp **ít nhất 1 “lỗi đáng nhớ của AI”** cho báo cáo phản tư C2.
- Cuối mỗi tuần: họp 15 phút, cập nhật bảng tiến độ trong README và bảng thống kê trong PROMPT_LOG.
- Tỷ lệ tham gia (%) chốt ở tuần 7, dựa trên commit, PR và phần việc thực tế.
