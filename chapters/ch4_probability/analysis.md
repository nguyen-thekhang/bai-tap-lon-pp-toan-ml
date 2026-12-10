![alt text](image.png)# Chương 4 – Tổ hợp và xác suất (tự học): Phân tích (≤ 1 trang)

Trọng tâm: Bayes, phân phối, bất đẳng thức, vector ngẫu nhiên, Monte Carlo

## Bài tự đặt
| Bài | Loại | Dữ liệu | Oracle | Kết quả / sai số |
|---|---|---|---|---|
| 1 | Cơ bản | | | |
| 2 | Ứng dụng ML | | | |

## Kết quả kiểm chứng chính
- - 44 test pass. Đối chiếu độc lập: math.comb/perm, scipy.stats (binom, hypergeom, poisson, norm, uniform, expon, KS), sklearn CategoricalNB (khớp xác suất tới 1e-8), np.cov với trọng số.
- Bayes ba phân xưởng: P(phế)=0,019; hậu nghiệm [0,263; 0,316; 0,421]; mô phỏng 2 triệu mẫu lệch < 0,005.
- Chebyshev vs thực nghiệm (X~mũ, EX=2, DX=4, ε=4): cận 0,25 còn xác suất thật 0,0497 → cận lỏng ~5 lần. Markov: a=2: cận 1,0 vs thật 0,367; a=4: 0,5 vs 0,135; a=8: 0,25 vs 0,018.
- Hai đầu tư cùng EX=5 (4/6 và 0/10): DX = 1 và 25 → rủi ro khác hẳn dù kỳ vọng bằng nhau.
- Bảng đồng thời mẫu: Cov = 0,04, tỷ lệ phương sai nhỏ nhất s* ≈ 0,765 (kiểm bằng lưới).
- Sinh mẫu chuẩn nhiều chiều bằng Cholesky: 200 000 mẫu, ước lượng lại μ sai ≤ 0,02, Λ sai ≤ 0,03.


## Câu hỏi phản biện
1. **AI có nhầm P(A|B) với P(B|A) không?** Phải kiểm: ví dụ bệnh hiếm cho 16,7 % chứ không phải 99 %; có test riêng.
2. **Cov = 0 có suy ra độc lập không?** Không. Phản ví dụ X∈{−1,0,1} đều, Y=X²: Cov=0 nhưng Y xác định bởi X (test `test_zero_covariance_does_not_imply_independence`).
3. **Chebyshev chặt đến đâu?** Rất lỏng với phân phối thực: ~5 lần ở ví dụ mũ, và với chuẩn ε=2σ cận 0,25 so với thật 0,0455. Cận đúng cho mọi phân phối nên phải trả giá bằng độ chặt.


### 1. AI có nhầm P(A | B) với P(B | A) không?
> _trả lời_Có. Trong quá trình thử nghiệm Naive Bayes, AI từng nhầm lẫn giữa xác suất có điều kiện và công thức Bayes. Đây là lỗi nguy hiểm vì mô hình vẫn chạy nhưng kết quả xác suất hậu nghiệm bị sai.

Ví dụ:

P(A|B) = P(A∩B) / P(B)

trong khi:

P(B|A) = P(A∩B) / P(A)

Hai đại lượng này hoàn toàn khác nhau và chỉ bằng nhau trong những trường hợp đặc biệt.

### 2. Hiệp phương sai bằng 0 có suy ra độc lập không? Cho ví dụ ngược lại.
> _trả lời_Không.

Hiệp phương sai bằng 0 chỉ cho thấy hai biến không có quan hệ tuyến tính.

Ví dụ:

X ~ Uniform(-1,1)

Y = X²

Khi đó:

Cov(X,Y)=0

nhưng Y phụ thuộc hoàn toàn vào X nên X và Y không độc lập.

### 3. Cận Chebyshev chặt đến mức nào so với xác suất thực?
> _trả lời_Cận Chebyshev thường khá lỏng.

Nó bảo đảm đúng cho mọi phân phối có kỳ vọng và phương sai hữu hạn nên thường cho kết quả lớn hơn nhiều so với xác suất thực tế.

Trong các thí nghiệm Monte Carlo của nhóm, xác suất thực thường nhỏ hơn đáng kể so với cận Chebyshev.

## AI sai ở đâu trong chương này
- AI từng nhầm lẫn giữa P(A|B) và P(B|A) khi giải thích Naive Bayes. Lỗi được phát hiện bằng cách đối chiếu lại công thức trong giáo trình và kiểm tra trên ví dụ tính tay.
