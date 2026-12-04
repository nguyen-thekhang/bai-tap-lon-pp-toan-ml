# Công việc – Thái Tuấn

**Vai trò:** Chương 4 (tự học + lập trình) · Chương 6 · phản biện Chương 2
**GitHub:** `tuantt3850-cell` · **Nhánh gợi ý:** `tuan/<viec>`

| Mình bàn giao | Hạn | Cho ai |
|---|---|---|
| Hàm phân phối Ch4 (`normal_pdf`, …) | cuối tuần 4 | chính mình (Ch6) |
| `mle_*`, `ci_*` (Ch6) | cuối tuần 6 | Khang (C1) |

| Mình cần nhận | Từ ai | Hạn |
|---|---|---|
| `cholesky` (sinh mẫu chuẩn nhiều chiều) | Anh Hoàng | cuối tuần 3 |
| `inverse_gj` (OLS phương trình chuẩn) | Khang | cuối tuần 2 |
| `numerical_gradient` (kiểm tra MLE) | Quốc Trí | cuối tuần 3 |
| `gradient_descent` (MLE bằng gradient ascent) | `baoho545-debug` | cuối tuần 5 |

> Tuần 2 bắt đầu tự học Ch4 và các hàm không phụ thuộc ai (hàm đếm, Bayes, phân phối 1 chiều).

---

## Việc ngay
- [ ] Chấp nhận lời mời vào repo (email GitHub, hạn 7 ngày), `git clone`, chạy được `pytest`

## Tuần 1 – Phần A
- [ ] Đọc `flow/flow.md` và `flow/checklist.md`; góp ý checklist (thiếu gì cho bài xác suất/thống kê?), gửi Khang

## Tuần 2–4 – Chương 4: Tổ hợp và xác suất (tự học)
Mã: `mlmath/ch4.py` · Hồ sơ: `chapters/ch4_probability/` · Cấm trong phần tự cài: `scipy.stats.*`, `math.comb/perm`
(được dùng `math.lgamma`)

**Tự học** → `chapters/ch4_probability/selfstudy.md`
- [ ] Tóm lược 1–2 trang **bằng lời của mình**, không chép nguyên văn từ AI (AI chỉ làm gia sư, dùng template T7)
- [ ] Gom 3–5 câu hỏi tự đặt kèm trả lời (mỗi thành viên góp 1 câu, mình chịu trách nhiệm gom và sửa)

**Cài đặt bắt buộc**
- [ ] Hàm đếm hoán vị, chỉnh hợp, tổ hợp an toàn số học (truy hồi hoặc log-gamma); dùng cho xác suất nhị thức, siêu bội
- [ ] Công thức xác suất đầy đủ và Bayes, đối chiếu mô phỏng Monte Carlo
- [ ] PMF/PDF/CDF tự cài cho nhị thức, Poisson, chuẩn, đều, mũ; sinh mẫu bằng biến đổi ngược (đều, mũ);
      đối chiếu `scipy.stats`, vẽ histogram
- [ ] Từ bảng phân phối rời rạc: EX, DX, ModX, MedX; so sánh rủi ro hai phương án cùng kỳ vọng khác phương sai
- [ ] Xác suất thực nghiệm so với cận Markov, Chebyshev; mô phỏng luật số lớn và xấp xỉ chuẩn N(μ, σ²/n), vẽ histogram + đường chuẩn
- [ ] Vector ngẫu nhiên 2 chiều rời rạc: phân phối biên, kỳ vọng, phương sai, hiệp phương sai, hệ số tương quan,
      E(Y | X = x); tìm s để Var(sX + (1 − s)Y) nhỏ nhất
- [ ] Sinh mẫu N(μ, Λ) bằng `cholesky` của Ch2, ước lượng lại μ, Λ từ mẫu

**Đề mẫu bài giảng**
- [ ] Ba phân xưởng (tỷ lệ sản lượng, tỷ lệ phế phẩm): phế phẩm khả năng cao nhất thuộc phân xưởng nào
- [ ] Bài trắc nghiệm chọn ngẫu nhiên: số câu đúng có khả năng nhất (lược đồ Bernoulli)
- [ ] Lãi suất dự án theo bảng phân phối: bình quân, độ lệch chuẩn, xác suất lỗ, chọn dự án theo rủi ro
- [ ] Cổ phiếu – trái phiếu theo bảng đồng thời (X, Y): tỷ lệ đầu tư cho kỳ vọng lớn nhất và cho rủi ro nhỏ nhất

**Tự đặt đề (≥ 2)**
- [ ] Cơ bản: Bayes hoặc phân phối, kèm mô phỏng đối chiếu
- [ ] Ứng dụng ML: Naive Bayes tự cài cho dữ liệu categorical (làm trơn Laplace), hoặc bộ phân loại sinh chuẩn nhiều chiều

**Kiểm chứng:** tần suất mô phỏng khớp giải tích, sai số giảm theo 1/√N · tổng xác suất = 1 · đối chiếu `scipy.stats` ·
kỳ vọng/phương sai mẫu hội tụ về lý thuyết · mọi mô phỏng có seed

**Câu phản biện:** AI có nhầm P(A | B) với P(B | A) không? Hiệp phương sai bằng 0 có suy ra độc lập không (ví dụ ngược)?
Cận Chebyshev chặt đến đâu?

## Tuần 3 – Phản biện Chương 2 (Anh Hoàng)
- [ ] Chạy `pytest`, đọc spec/test (Gram–Schmidt, đổi cơ sở, Cholesky)
- [ ] Nghe giải thích, hỏi ≥ 1 câu trong PR (ví dụ: P(B→S) hay P(S→B)?), tự giải thích lại `cholesky` (vì mình sẽ dùng nó)
- [ ] Đối chiếu [flow/checklist.md](../flow/checklist.md), chỉ approve khi đủ

## Tuần 5–6 – Chương 6: Đặc trưng mẫu và phương pháp ước lượng
Mã: `mlmath/ch6.py` · Hồ sơ: `chapters/ch6_estimation/` · Cấm: `np.var/std/cov`, `np.polyfit`, `np.linalg.lstsq`,
`scipy.stats.*.fit` (chỉ làm oracle)

> ⚠ Cần chốt trong `spec.md` cách lấy **phân vị** chuẩn / Student / χ² cho khoảng tin cậy: tra bảng rồi ghi cứng, hay
> dùng `scipy.stats.*.ppf` như “tra bảng”. Nếu không chắc có được phép hay không thì hỏi giảng viên, và ghi rõ lựa chọn.

**Cài đặt bắt buộc**
- [ ] Đặc trưng mẫu từ dữ liệu thô và từ bảng tần số / bảng khoảng; mô phỏng để thấy S² chệch (kỳ vọng (n − 1)/n·σ²),
      S′² không chệch; vector trung bình mẫu và ma trận hiệp phương sai mẫu
- [ ] Khoảng tin cậy: trung bình (σ² biết → chuẩn; chưa biết → Student), tỷ lệ, phương sai (χ²); hai phía và một phía.
      **Mô phỏng độ phủ ≥ 10 000 lần**, so với mức tin cậy γ
- [ ] OLS: f(x) = a + bx bằng công thức đóng; dạng tổng quát (đa thức, nhiều biến) bằng phương trình chuẩn, dùng
      `inverse_gj` (Ch1) và gradient (Ch3); đối chiếu `np.polyfit` / `lstsq`
- [ ] MLE: chuẩn 1 chiều (μ̂ = X̄, σ̂² = S²), chuẩn nhiều chiều (μ̂, Λ̂), categorical (λ̂ᵢ = Xᵢ/n), và một trong
      {nhị thức, Poisson, mũ}. Kiểm tra bằng cực đại hóa log-hợp lý bằng số (`gradient_descent` của Ch5)
- [ ] MAP Beta–Bernoulli: θ̂ = (m + α − 1)/(n + α + β − 2); minh họa ảnh hưởng của tiên nghiệm khi n nhỏ / n lớn, so với MLE

**Đề mẫu bài giảng**
- [ ] Thu nhập 365 hộ theo bảng khoảng: trung bình, phương sai, độ lệch chuẩn mẫu, khoảng tin cậy cho trung bình
- [ ] Xấp xỉ f(x) = a + bx từ bảng (xᵢ, yᵢ) bằng OLS
- [ ] MLE cho (μ, σ²) của chuẩn; p của B(n, p), λ của Poisson, λ của mũ
- [ ] MAP cho xác suất thành công Bernoulli với tiên nghiệm Beta(α, β)

**Tự đặt đề (≥ 2)**
- [ ] Cơ bản: khoảng tin cậy và độ phủ trên dữ liệu tự sinh
- [ ] Ứng dụng ML: bộ phân loại sinh Gaussian (MLE μₖ, Λₖ theo lớp + quy tắc Bayes, nối Ch4), hoặc hồi quy tuyến tính
      theo MLE và MAP (liên hệ ridge)

**Kiểm chứng:** `np.var` với `ddof = 0` và `1` · `scipy.stats` (khoảng Student, `norm.fit`) · sai số MLE giảm theo 1/√n ·
MAP tiến về MLE khi n tăng · ước lượng chỉ dùng tập train (rủi ro R6)

**Câu phản biện:** vì sao MLE của phương sai chuẩn bị chệch? MAP khác MLE ở đâu, khi nào trùng (α = β = 1)?
Tiên nghiệm liên hợp là gì, vì sao thuận tiện?

**Nộp mỗi chương:** `bai/` (hồ sơ từng bài, đủ 9 mục) · `spec.md` · `tests/` · `prompts.md` (≥ 2 prompt, ≥ 1 prompt AI sai) · `analysis.md`

## Tuần 7–8
- [ ] Viết phản tư Ch4, Ch6 gửi Anh Hoàng; góp ≥ 1 “lỗi đáng nhớ của AI”
- [ ] Báo cáo: viết B.4 (có mục tóm lược tự học) và B.6, mỗi chương khoảng 3 trang theo khung của B.1, gửi Anh Hoàng
      file `docs/bao-cao/phan/tuan.docx` (xem [huong-dan/08-viet-bao-cao.md](../huong-dan/08-viet-bao-cao.md))
- [ ] Gửi Quốc Trí 1–2 kết quả nổi bật của Ch4, Ch6 cho video demo
- [ ] Ôn vấn đáp: mọi hàm Ch4, Ch6 và ít nhất `cholesky` của Ch2
