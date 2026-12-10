# Phân phối nhị thức và siêu bội

**Chương:** 4 · **Loại:** đề mẫu · **Nguồn:** VD 7, slide tr. 29; VD 8, slide tr. 31
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter3_4.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch4.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
VD 7: Tỷ lệ sản phẩm đạt tiêu chuẩn xuất khẩu là 60%. Tìm xác suất có ít nhất 4 sản phẩm đạt trong 5 sản phẩm lấy ngẫu nhiên. VD 8: Lô 10 sản phẩm gồm 7 loại A (100 ngàn) và 3 loại B (80 ngàn). Lấy ngẫu nhiên 4 sản phẩm; X là tổng giá trị. a) Lập bảng phân phối của X. b) Tính P(X ≥ 370).

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: phân phối nhị thức (lấy có hoàn lại / tổng thể lớn) và siêu bội (lấy không hoàn lại)
- Đại lượng, ký hiệu: VD 7: Y ~ B(5; 0,6). VD 8: K ~ H(4, 7, 10) là số sản phẩm loại A; X = 100K + 80(4 − K)
- Công thức: P(Y = k) = C(n,k)pᵏ(1 − p)ⁿ⁻ᵏ; P(K = k) = C(7,k)C(3,4−k)/C(10,4)
- Giả định, điểm đặc biệt: VD 8 lấy không hoàn lại nên dùng siêu bội; K ≥ 1 vì chỉ có 3 sản phẩm loại B

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Nhị thức | như trên | Đúng | 4.3.1, tr. 29 |
| Siêu bội và cách phân biệt với nhị thức | như trên | Đúng | 4.3.2, tr. 29–30 |

## 3. Hướng giải (template T0b) · GATE 2
1. VD 7: cộng P(Y = 4) + P(Y = 5), đối chiếu 1 − F(3).
2. VD 8: liệt kê K = 1..4, tính X và xác suất.
3. Cộng xác suất các X ≥ 370.

**Hàm dùng:** `binomial_pmf`, `binomial_cdf`, `hypergeometric_pmf`, `combinations`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | B(5; 0,6) | P(Y ≥ 4) = 5·0,6⁴·0,4 + 0,6⁵ = 0,33696 | 1e-9 |
| 2 | Tính tay | H(4,7,10) | P(X = 340, 360, 380, 400) = (7, 63, 105, 35)/210 | 1e-12 |
| 3 | Tính tay | như trên | P(X ≥ 370) = 140/210 = 2/3 | 1e-12 |

## 4. Code (template T1)
- Hàm: `binomial_pmf`, `binomial_cdf`, `hypergeometric_pmf`, `combinations`
- Script giải bài: `chapters/ch4_probability/bai/nhi_thuc_sieu_boi.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `hypergeometric_pmf` dùng `combinations` tự cài (truy hồi chia hết từng bước) nên kết quả chính xác với số nguyên.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch4_probability/bai/nhi_thuc_sieu_boi.py`:
```text
VD7: P(X ≥ 4) = 0.33696  | 1 − F(3) = 0.33696
VD8: bảng phân phối của X = 100k + 80(4 − k), k = số sản phẩm loại A
  X = 340  P = 0.033333  (7/210)
  X = 360  P = 0.300000  (63/210)
  X = 380  P = 0.500000  (105/210)
  X = 400  P = 0.166667  (35/210)
  tổng xác suất = 1.0
  P(X ≥ 370) = 0.666667
```

**Diễn giải:** Xác suất có ít nhất 4/5 sản phẩm đạt chuẩn là 33,7%. Với lô hàng, tổng giá trị ≥ 370 ngàn khi có ít nhất 3 sản phẩm loại A, xác suất 2/3.

## 7. Test kết quả · GATE 4
- File: `chapters/ch4_probability/tests/test_ch4_bai.py`
- `test_nhi_thuc_sieu_boi`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Dùng nhị thức cho bài lấy không hoàn lại từ lô nhỏ (10 sản phẩm), sai rõ rệt.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
