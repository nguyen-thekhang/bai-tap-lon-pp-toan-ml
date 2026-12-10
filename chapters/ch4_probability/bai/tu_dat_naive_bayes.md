# Tự đặt (ứng dụng ML): phân loại Naive Bayes rời rạc

**Chương:** 4 · **Loại:** tự đặt (ứng dụng ML) · **Nguồn:** công thức Bayes, slide tr. 21 (ứng dụng trong ML)
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter3_4.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch4.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Sinh 2000 mẫu: nhãn y ~ Bernoulli(0,4); hai đặc trưng rời rạc 3 giá trị, độc lập có điều kiện theo y với P(x = c | y = 0) = (0,7; 0,2; 0,1), P(x = c | y = 1) = (0,2; 0,3; 0,5). Huấn luyện trên 1500 mẫu, đo độ chính xác trên 500 mẫu, so với bộ phân loại Bayes dùng đúng tham số thật.

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: công thức Bayes, giả thiết độc lập có điều kiện, ước lượng tần suất có làm trơn
- Đại lượng, ký hiệu: P(y | x) ∝ P(y)·∏ⱼ P(xⱼ | y)
- Công thức: P̂(xⱼ = c | y = k) = (N_kjc + α)/(N_k + α·C_j), α = 1
- Giả định, điểm đặc biệt: dữ liệu sinh đúng giả thiết Naive Bayes nên độ chính xác phải gần bộ phân loại Bayes tối ưu

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Công thức Bayes ứng dụng trong ML | P(Aₖ|A) ∝ P(Aₖ)P(A|Aₖ) | Đúng | tr. 21 |

## 3. Hướng giải (template T0b) · GATE 2
1. Sinh dữ liệu theo mô hình biết trước.
2. Huấn luyện CategoricalNaiveBayes.
3. Tính bộ phân loại Bayes với tham số thật trên cùng tập test và so sánh.

**Hàm dùng:** `CategoricalNaiveBayes.fit`, `.predict`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Mô hình thật | tham số sinh dữ liệu | độ chính xác gần bộ Bayes tối ưu | 0,03 |

## 4. Code (template T1)
- Hàm: `CategoricalNaiveBayes.fit`, `.predict`
- Script giải bài: `chapters/ch4_probability/bai/tu_dat_naive_bayes.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: Mọi phép nhân xác suất được làm trong miền log để không bị underflow; làm trơn Laplace tránh xác suất 0 khi một giá trị chưa xuất hiện trong lớp.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch4_probability/bai/tu_dat_naive_bayes.py`:
```text
độ chính xác Naive Bayes (500 mẫu test) = 0.810; bộ phân loại Bayes với tham số thật = 0.810
```

**Diễn giải:** Naive Bayes đạt 0,810 trên 500 mẫu test, bằng bộ phân loại Bayes dùng tham số thật (0,810), vì dữ liệu sinh đúng giả thiết của mô hình.

## 7. Test kết quả · GATE 4
- File: `chapters/ch4_probability/tests/test_ch4_bai.py`
- `test_tu_dat_naive_bayes` và `test_ch4.py::test_categorical_naive_bayes_separable`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Nhân trực tiếp nhiều xác suất nhỏ gây underflow khi có nhiều đặc trưng.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
