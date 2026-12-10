# Chương 4 – Bản tự học

> 1–2 trang, **viết bằng lời của chính mình**, không chép nguyên văn từ AI. AI chỉ đóng vai gia sư (template T7).

## 1. Tóm lược
1. Đếm: hoán vị n!, chỉnh hợp A(n,k)=n!/(n−k)! (có thứ tự), tổ hợp C(n,k) (không thứ tự). Xác suất cổ điển = số trường hợp thuận lợi / tổng số trường hợp đồng khả năng.
2. Xác suất có điều kiện P(A|B)=P(AB)/P(B). Công thức đầy đủ: P(B)=Σ P(A_i)P(B|A_i). Bayes: P(A_i|B)=P(A_i)P(B|A_i)/P(B) – đảo chiều điều kiện, cần “xác suất tiên nghiệm”.
3. Đại lượng ngẫu nhiên: kỳ vọng EX là trung bình có trọng số, phương sai DX=E(X−EX)² đo mức phân tán; mốt là giá trị xác suất lớn nhất, trung vị chia đôi phân phối.
4. Bất đẳng thức: Markov P(X≥a)≤EX/a (X≥0); Chebyshev P(|X−EX|≥ε)≤DX/ε². Luật số lớn: trung bình mẫu hội tụ về kỳ vọng; xấp xỉ chuẩn: trung bình mẫu ≈ N(μ, σ²/n).
5. Vector ngẫu nhiên: hiệp phương sai Cov(X,Y)=E[XY]−EX·EY; độc lập ⇒ Cov=0 nhưng không ngược lại.


## 2. Câu hỏi tự đặt (3–5) kèm trả lời
1. **Hỏi (Hồ Bảo):** Nếu X ~ Poisson(λ) và quan sát mẫu độc lập x1..xn, vì sao MLE của λ là trung bình mẫu, và điều gì xảy ra khi mẫu toàn số 0?
   **Đáp:** log-likelihood ℓ(λ) = −nλ + (Σxi) ln λ − Σ ln(xi!), đạo hàm bằng 0 cho λ̂ = x̄; mẫu toàn 0 cho λ̂ = 0 ở biên không gian tham số.
2. **Hỏi (Anh Hoàng):** Muốn sinh mẫu X ~ N(μ, Σ) trong Rⁿ khi chỉ có bộ sinh số chuẩn tắc, vì sao lấy X = μ + L·Z với Σ = L·Lᵀ (Cholesky) và Z ~ N(0, I) là đúng? Nếu Σ chỉ nửa xác định dương thì làm sao?
   **Đáp:**
   1. Tính chất của Z. Z là vectơ gồm n biến chuẩn tắc độc lập, nên E[Z] = 0 và E[Z·Zᵀ] = I.
   2. Biến đổi tuyến tính. Đặt X = μ + L·Z. Biến đổi tuyến tính của một vectơ chuẩn vẫn cho phân phối chuẩn, nên X cũng có phân phối chuẩn. Kỳ vọng của X là E[X] = μ + L·E[Z] = μ. Ma trận hiệp phương sai của X là Cov(X) = L·E[Z·Zᵀ]·Lᵀ = L·Lᵀ. Vì vậy, để X có hiệp phương sai Σ thì chỉ cần chọn L sao cho L·Lᵀ = Σ. Phân rã Cholesky cho ra đúng một ma trận L như vậy, là ma trận tam giác dưới có đường chéo dương.
   3. Trường hợp Σ suy biến. Cholesky chỉ chạy được khi Σ xác định dương. Lấy ví dụ Σ = [[1, 1], [1, 1]]: hai thành phần lúc nào cũng bằng nhau, nên Σ suy biến (định thức bằng 0) và hàm Cholesky báo lỗi. Khi đó ta chéo hóa Σ = P·D·Pᵀ, trong đó P là ma trận trực giao gồm các vectơ riêng và D là ma trận đường chéo gồm các trị riêng không âm. Sau đó lấy L = P·√D. Ma trận này vẫn thỏa L·Lᵀ = P·D·Pᵀ = Σ.

3. **Hỏi (Anh Hoàng):** Khi nào được thay phân phối siêu bội bằng nhị thức?
   **Đáp:** Slide tr. 30 cho quy tắc n ≤ 0,05N (lấy ít phần tử so với tổng thể thì lấy có hay không hoàn lại gần như như nhau). Chạy thử với n = 10, tỷ lệ phần tử có tính chất 0,3: N = 1000 (n = 0,01N) thì chênh lệch lớn nhất giữa hai bảng xác suất là 0,0013; N = 20 (n = 0,5N) thì chênh lệch lên tới 0,105, không thay được.
4. **Hỏi (Anh Hoàng):** Vì sao `binomial_pmf` tính trong miền log?
   **Đáp:** Với n = 2000, p = 0,5, số C(2000, 1000) không đổi được sang float (OverflowError) còn 0,5²⁰⁰⁰ bị làm tròn về 0. Tính log C(n, k) + k·ln p + (n − k)·ln(1 − p) rồi lấy mũ cho P(X = 1000) = 0,017839, khớp `scipy.stats.binom.pmf`.
5. **Hỏi (Khang):** Ở Phần C1, mô hình logistic đoán đúng 66/90 điểm test (độ chính xác 0,7333), thấp hơn giới hạn Bayes 0,832 của dữ liệu. Có phải mô hình kém không, hay chỉ là dao động do tập test nhỏ? Tính bằng phân phối nhị thức và so chặn Chebyshev với xấp xỉ chuẩn.
   **Đáp:**
   1. Mô hình. Coi mỗi điểm test là một phép thử Bernoulli, đoán đúng với xác suất p, các điểm độc lập nhau. Khi đó số điểm đúng K ~ B(90; p), nên EK = 90p và DK = 90p(1 − p). Độ chính xác K/90 có kỳ vọng p và phương sai p(1 − p)/90. Lấy p bằng giới hạn Bayes 0,832 thì độ lệch chuẩn σ = √(0,832 · 0,168 / 90) ≈ 0,039.
   2. Độ lệch. Kết quả 0,7333 lệch khỏi 0,832 khoảng 0,099, tức khoảng 2,5σ. Theo Chebyshev, P(|K/90 − p| ≥ 2,5σ) ≤ 1/2,5² = 0,16. Theo xấp xỉ chuẩn thì xác suất này chỉ khoảng 0,012, và tính đúng theo nhị thức P(K ≤ 66) cũng ra khoảng 0,012. Chebyshev đúng với mọi phân phối có phương sai hữu hạn nên chặn lỏng hơn nhiều.
   3. Kết luận. Khoảng p ± 3σ là [0,714; 0,950] và có chứa 0,7333, nên chưa đủ căn cứ nói mô hình kém. Trung bình 20 lần chia dữ liệu khác nhau là 0,796. Thêm nữa, mô hình đã học chỉ đạt p thật nhỏ hơn hoặc bằng giới hạn Bayes, nên độ lệch thật còn nhỏ hơn 2,5σ. Đây cũng là lý do đáp án “độ chính xác > 0,75” mà AI đặt ở [C1-02] là sai: với 90 điểm test, riêng dao động ngẫu nhiên đã cỡ ±0,04. Giới hạn Bayes 0,832 tính bằng Monte Carlo với 10⁶ mẫu nên tự nó cũng có sai số, khoảng 0,15/√10⁶ ≈ 1,5·10⁻⁴ (0,15 là độ lệch chuẩn của từng mẫu), nhỏ hơn σ khoảng 260 lần nên bỏ qua được.

## 3. Nguồn đã đối chiếu
- Slide bài giảng `Math_for_ML_chapter3_4.pdf`, phần Chương 4 (tr. 17–47 của file PDF): công thức đầy đủ và Bayes tr. 21, phân phối tr. 29–36, bất đẳng thức tr. 37–38, vector ngẫu nhiên tr. 38–47.
- Câu 3, 4 và các số liệu kiểm chứng do Anh Hoàng bổ sung cùng Claude (claude.ai), PROMPT_LOG [C2-03].
- Slide `Math_for_ML_chapter3,4.pdf`: tr. 29 (phân phối nhị thức, EX = np, DX = np(1 − p)) và tr. 37 (bất đẳng thức Chebyshev), dùng cho câu hỏi 5.
- `integration/README.md` mục 8 và `integration/test_pipeline.py` (`bayes_accuracy`): số liệu của Phần C1 trong câu hỏi 5.
