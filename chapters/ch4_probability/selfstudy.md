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
   **Đáp:**
   1. Tính chất của Z. Z là vectơ gồm n biến chuẩn tắc độc lập, nên E[Z] = 0 và E[Z·Zᵀ] = I.
   2. Biến đổi tuyến tính. Đặt X = μ + L·Z. Biến đổi tuyến tính của một vectơ chuẩn vẫn cho phân phối chuẩn, nên X cũng có phân phối chuẩn. Kỳ vọng của X là E[X] = μ + L·E[Z] = μ. Ma trận hiệp phương sai của X là Cov(X) = L·E[Z·Zᵀ]·Lᵀ = L·Lᵀ. Vì vậy, để X có hiệp phương sai Σ thì chỉ cần chọn L sao cho L·Lᵀ = Σ. Phân rã Cholesky cho ra đúng một ma trận L như vậy, là ma trận tam giác dưới có đường chéo dương.
   3. Trường hợp Σ suy biến. Cholesky chỉ chạy được khi Σ xác định dương. Lấy ví dụ Σ = [[1, 1], [1, 1]]: hai thành phần lúc nào cũng bằng nhau, nên Σ suy biến (định thức bằng 0) và hàm Cholesky báo lỗi. Khi đó ta chéo hóa Σ = P·D·Pᵀ, trong đó P là ma trận trực giao gồm các vectơ riêng và D là ma trận đường chéo gồm các trị riêng không âm. Sau đó lấy L = P·√D. Ma trận này vẫn thỏa L·Lᵀ = P·D·Pᵀ = Σ.

## 3. Nguồn đã đối chiếu
- 
