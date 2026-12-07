# Tự đặt ứng dụng ML: hồi quy logistic có L2

- Chương: 5 · Loại bài: tự đặt đề (ứng dụng ML)
- Người làm: Hồ Bảo · Người phản biện: Khang · Công cụ AI: Muse · Mã prompt: [Ch5-04]

## 1. Đề bài

Huấn luyện hồi quy logistic có phạt L2 bằng GD và Newton tự cài, đối chiếu `scipy.optimize.minimize`. Dữ liệu tổng hợp 60 mẫu, 2 đặc trưng, trọng số thật (1.5, −2.0), seed cố định 0, hệ số phạt λ = 0.1.

## 2. AI phân tích bài toán (T0) — GATE 1

Loss là trung bình log-loss cộng λ/2||w||²; Hessian Xᵀ diag(p(1−p)) X / n + λI xác định dương nên loss lồi chặt, nghiệm duy nhất và Newton hội tụ nhanh. Gradient tiến về 0 là tiêu chí dừng.

## 3. Hướng giải (T0b) — GATE 2

Đáp án đối chiếu lấy từ oracle scipy BFGS trong script (không nằm trong `mlmath/ch5.py`). Tiêu chí chốt: GD và Newton cho cùng w với oracle tới 1e−3, loss giảm và ||∇f|| cuối < 1e−6.

## 4. Code (T1)

Script `bai/tu_dat_logistic.py` định nghĩa loss/grad/hess giải tích và gọi `gradient_descent` (backtracking) cùng `newton` của `mlmath/ch5.py`.

## 5. Hiểu code — GATE 3

Gradient là Xᵀ(p − y)/n + λw; Hessian dùng trọng số p(1−p) của từng mẫu. Newton dùng độ cong nên cần ít vòng lặp hơn GD.
- Câu hỏi của người phản biện: (chờ Khang hỏi trong PR)

## 6. Kết quả và diễn giải

Cả ba cách cho w ≈ (0.7378, −0.7862), loss 0.547682. GD cần 70 vòng, Newton 4 vòng, oracle 8 vòng. w ước lượng lệch trọng số thật do mẫu nhỏ và phạt L2 kéo về 0.

## 7. Test — GATE 4

Script đối chiếu trực tiếp ba kết quả; GD/Newton được test riêng trên hàm bậc hai có đáp án giải tích.

## 8. Gỡ lỗi

Không phát sinh lỗi.

## 9. Phản tư — GATE 5

(BẢN NHÁP — Hồ Bảo đọc lại và sửa bằng lời của mình trước khi chốt.) Bài này không phát sinh lỗi: cả ba cách (GD 70 vòng, Newton 4 vòng, oracle 8 vòng) cho cùng w ≈ (0.7378, −0.7862), loss 0.547682. Bài học: cùng một hàm GD dùng cho MLE ở Chương 6 bằng cách cực tiểu hoá log-likelihood âm — nhưng Newton dùng độ cong nên cần ít vòng lặp hơn GD, và w ước lượng lệch trọng số thật do mẫu nhỏ và phạt L2 kéo về 0.
