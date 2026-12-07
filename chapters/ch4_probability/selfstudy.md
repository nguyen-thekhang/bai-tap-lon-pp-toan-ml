# Chương 4 – Bản tự học

> 1–2 trang, **viết bằng lời của chính mình**, không chép nguyên văn từ AI. AI chỉ đóng vai gia sư (template T7).

## 1. Tóm lược
### Công thức đếm
### Xác suất có điều kiện, xác suất đầy đủ, Bayes, Bernoulli
### Đại lượng ngẫu nhiên và các phân phối quan trọng
### Luật số lớn, xấp xỉ chuẩn, các bất đẳng thức
### Vector ngẫu nhiên, hiệp phương sai, chuẩn nhiều chiều

## 2. Câu hỏi tự đặt (3–5) kèm trả lời
1. **Hỏi (Hồ Bảo):** Nếu X ~ Poisson(λ) và quan sát mẫu độc lập x1..xn, vì sao MLE của λ là trung bình mẫu, và điều gì xảy ra khi mẫu toàn số 0?
   **Đáp:** log-likelihood ℓ(λ) = −nλ + (Σxi) ln λ − Σ ln(xi!), đạo hàm bằng 0 cho λ̂ = x̄; mẫu toàn 0 cho λ̂ = 0 ở biên không gian tham số.
2. **Hỏi (Anh Hoàng):** Muốn sinh mẫu X ~ N(μ, Σ) trong Rⁿ khi chỉ có bộ sinh số chuẩn tắc, vì sao lấy X = μ + L·Z với Σ = L·Lᵀ (Cholesky) và Z ~ N(0, I) là đúng? Nếu Σ chỉ nửa xác định dương thì làm sao?
   **Đáp:** Biến đổi tuyến tính của vector chuẩn vẫn là vector chuẩn, nên chỉ cần khớp kỳ vọng và hiệp phương sai: E[X] = μ + L·E[Z] = μ, Cov(X) = L·E[ZZᵀ]·Lᵀ = L·I·Lᵀ = Σ. Cholesky cần Σ xác định dương; nếu Σ chỉ nửa xác định dương (ví dụ [[1, 1], [1, 1]], hai thành phần luôn bằng nhau) thì `cholesky` báo lỗi, khi đó chéo hóa trực giao Σ = P·D·Pᵀ và lấy L = P·D^(1/2), vẫn có L·Lᵀ = Σ. Kiểm bằng số (seed 0, 200 000 mẫu, μ = (1, −2), Σ = [[4, 2], [2, 3]]): trung bình mẫu (1,000; −2,000), hiệp phương sai mẫu [[4,01; 2,00], [2,00; 3,00]].
   > ⚠ Bản nháp do AI soạn (Claude, theo yêu cầu của Anh Hoàng ngày 08/12/2026). Anh Hoàng cần viết lại bằng lời của mình trước khi nộp và vấn đáp, theo quy định ở đầu file.

## 3. Nguồn đã đối chiếu
- 
