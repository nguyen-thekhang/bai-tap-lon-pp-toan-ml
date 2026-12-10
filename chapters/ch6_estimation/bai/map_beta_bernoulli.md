# Ước lượng hậu nghiệm cực đại (MAP) cho Bernoulli với tiên nghiệm Beta

**Chương:** 6 · **Loại:** đề mẫu · **Nguồn:** VD5, slide tr. 28
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter5_6.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch6.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Ước lượng θ = P(X = 1) của X ~ Bernoulli bằng MAP với tiên nghiệm Beta(α, β) từ mẫu cỡ n có m thành công; so với MLE m/n.

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: MAP, tiên nghiệm liên hợp
- Đại lượng, ký hiệu: α, β là siêu tham số
- Công thức: θ̂ = (m + α − 1)/(n + α + β − 2)
- Giả định, điểm đặc biệt: α = β = 1 cho tiên nghiệm đều, MAP trùng MLE; khi m = 0 hoặc m = n, MAP không cho ước lượng 0 hoặc 1 như MLE

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Bài toán tối ưu và nghiệm | như trên | Đúng | tr. 28 |
| NX: α = β = 1 cho MLE | như trên | Đúng | tr. 28 |

## 3. Hướng giải (template T0b) · GATE 2
1. Tính MAP và MLE cho vài (m, n, α, β).
2. So sánh khi n nhỏ và n lớn.

**Hàm dùng:** `map_bernoulli`, `mle_bernoulli`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | m = 7, n = 10, Beta(2, 2) | 8/12 | 1e-12 |
| 2 | Tính tay | Beta(1, 1) | = MLE = 0,7 | 1e-12 |
| 3 | Tính tay | m = 0, n = 3, Beta(2, 2) | 1/5 | 1e-12 |

## 4. Code (template T1)
- Hàm: `map_bernoulli`, `mle_bernoulli`
- Script giải bài: `chapters/ch6_estimation/bai/map_beta_bernoulli.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `map_bernoulli` báo lỗi khi tham số hậu nghiệm nhỏ hơn 1 (không có mốt hữu hạn).

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch6_estimation/bai/map_beta_bernoulli.py`:
```text
m =  7, n =  10, Beta(2,2): MAP = 0.6667,  MLE = 0.7000
m =  7, n =  10, Beta(1,1): MAP = 0.7000,  MLE = 0.7000
m =  0, n =   3, Beta(2,2): MAP = 0.2000,  MLE = 0.0000
m =  3, n =   3, Beta(2,2): MAP = 0.8000,  MLE = 1.0000
m = 70, n = 100, Beta(2,2): MAP = 0.6961,  MLE = 0.7000
```

**Diễn giải:** Với ít dữ liệu, tiên nghiệm kéo ước lượng về 0,5 (0 thành công trong 3 lần cho MAP 0,2 thay vì 0); với n = 100 hai ước lượng gần như trùng nhau.

## 7. Test kết quả · GATE 4
- File: `chapters/ch6_estimation/tests/test_ch6_bai.py`
- `test_map_beta_bernoulli` và `test_ch6.py::test_map_beta_bernoulli_hand`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Dùng kỳ vọng hậu nghiệm (m + α)/(n + α + β) thay cho mốt.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
