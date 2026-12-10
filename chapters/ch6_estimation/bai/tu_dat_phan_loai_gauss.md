# Tự đặt (ứng dụng ML): bộ phân loại Gauss sinh

**Chương:** 6 · **Loại:** tự đặt (ứng dụng ML) · **Nguồn:** MLE chuẩn k chiều, slide tr. 25
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter5_6.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch6.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Hai lớp 300 điểm 2 chiều: lớp 0 ~ N((0, 0), diag(1; 0,36)), lớp 1 ~ N((2; 1,5), [[0,6; 0,3], [0,3; 0,8]]). Học μ_k, Λ_k bằng MLE trên 400 điểm, phân loại 200 điểm còn lại bằng log P(y) + log N(x; μ_k, Λ_k).

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: MLE nhiều chiều + công thức Bayes (QDA)
- Đại lượng, ký hiệu: Λ_k là hiệp phương sai lớp k
- Công thức: ŷ = argmax_k [log P(k) − ½log det Λ_k − ½(x − μ_k)ᵀΛ_k⁻¹(x − μ_k)]
- Giả định, điểm đặc biệt: Λ_k suy biến thì cộng ridge·I

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| MLE μ, Λ | như trên | Đúng | VD3, tr. 25 |

## 3. Hướng giải (template T0b) · GATE 2
1. Sinh dữ liệu, chia 400/200.
2. Huấn luyện GaussianGenerativeClassifier.
3. Đo độ chính xác, kiểm tra xác suất mỗi hàng có tổng 1.

**Hàm dùng:** `GaussianGenerativeClassifier`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Thư viện | dữ liệu tương tự | nhãn trùng sklearn QDA ≥ 97% | — |
| 2 | Tính chất | predict_proba | tổng mỗi hàng = 1 | 1e-12 |

## 4. Code (template T1)
- Hàm: `GaussianGenerativeClassifier`
- Script giải bài: `chapters/ch6_estimation/bai/tu_dat_phan_loai_gauss.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `fit` gọi `mle_mvn` cho từng lớp, tính log det bằng Cholesky (Ch2) và Λ⁻¹ bằng `inverse_gj` (Ch1); `predict_proba` trừ giá trị lớn nhất trước khi lấy mũ để tránh tràn số.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch6_estimation/bai/tu_dat_phan_loai_gauss.py`:
```text
độ chính xác trên 200 mẫu test = 0.89
tổng xác suất mỗi hàng = 1: True
lớp 0: μ̂ = [ 0.016 -0.019]
lớp 1: μ̂ = [2.016 1.501]
```

**Diễn giải:** Độ chính xác 0,89 trên 200 điểm test; μ̂ của hai lớp gần (0, 0) và (2; 1,5).

## 7. Test kết quả · GATE 4
- File: `chapters/ch6_estimation/tests/test_ch6_bai.py`
- `test_tu_dat_phan_loai_gauss` và `test_ch6.py::test_gaussian_classifier_vs_sklearn_qda`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Quên log det Λ_k, bộ phân loại thiên về lớp có phương sai lớn.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
