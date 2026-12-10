# Công thức Bernoulli: điểm bài thi có nhiều khả năng nhất

**Chương:** 4 · **Loại:** đề mẫu · **Nguồn:** VD3, slide tr. 22
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter3_4.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch4.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Bài trắc nghiệm 10 câu, mỗi câu 5 phương án, chỉ 1 đúng. Đúng được 10 điểm, sai bị trừ 2 điểm. Thí sinh chọn ngẫu nhiên. Điểm bài thi có nhiều khả năng nhất là bao nhiêu?

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: mô hình Bernoulli, số thành công có khả năng nhất
- Đại lượng, ký hiệu: X ~ B(10; 0,2) là số câu đúng; điểm D = 10X − 2(10 − X) = 12X − 20
- Công thức: k* = [(n + 1)p] nếu (n + 1)p ∉ ℕ; có hai giá trị (n + 1)p − 1 và (n + 1)p nếu (n + 1)p ∈ ℕ
- Giả định, điểm đặc biệt: D là hàm tăng của X nên điểm có nhiều khả năng nhất ứng với k*

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Công thức Bernoulli | Pₖ(n, p) = C(n,k)pᵏ(1 − p)ⁿ⁻ᵏ | Đúng | công thức (9), tr. 22 |
| Số thành công có khả năng nhất | như trên | Đúng | Mệnh đề, tr. 22 |

## 3. Hướng giải (template T0b) · GATE 2
1. Tính (n + 1)p = 2,2 → k* = 2.
2. Kiểm tra bằng bảng P(X = k), k = 0..4.
3. Điểm = 12k* − 20.

**Hàm dùng:** `most_likely_successes`, `binomial_pmf`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | n = 10, p = 0,2 | k* = 2 | — |
| 2 | Tính tay | k* = 2 | điểm = 4 | — |
| 3 | Tính chất | n = 9, p = 0,5 | hai mốt 4 và 5 | — |

## 4. Code (template T1)
- Hàm: `most_likely_successes`, `binomial_pmf`
- Script giải bài: `chapters/ch4_probability/bai/bernoulli_trac_nghiem.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `most_likely_successes` tính các k có P(X = k) lớn nhất (bằng công thức của mệnh đề); `binomial_pmf` tính trong miền log nên không tràn với n lớn.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch4_probability/bai/bernoulli_trac_nghiem.py`:
```text
(n+1)p = 2.2 → số câu đúng có khả năng nhất k* = [2]
P(X=0) = 0.107374
P(X=1) = 0.268435
P(X=2) = 0.301990
P(X=3) = 0.201327
P(X=4) = 0.088080
điểm có nhiều khả năng nhất = [4]
```

**Diễn giải:** Thí sinh làm bừa có nhiều khả năng nhất đúng 2 câu, tức được 4 điểm (P = 0,302).

## 7. Test kết quả · GATE 4
- File: `chapters/ch4_probability/tests/test_ch4_bai.py`
- `test_bernoulli_trac_nghiem`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay; chỗ cần tự kiểm là trường hợp (n + 1)p nguyên có hai mốt.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Trả lời theo kỳ vọng EX = 2 thay vì mốt; ở bài này hai số trùng nhau nhưng nói chung khác.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
