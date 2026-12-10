# Công thức Bayes: sản phẩm không đạt loại 1 thuộc phân xưởng nào

**Chương:** 4 · **Loại:** đề mẫu · **Nguồn:** VD 2, slide tr. 22
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter3_4.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch4.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Cơ sở A có 3 phân xưởng cùng sản xuất một loại sản phẩm với sản lượng tỷ lệ 4 : 5 : 4 và tỷ lệ loại 1 là 0,6; 0,7; 0,75. Chọn ngẫu nhiên 1 sản phẩm thì gặp sản phẩm không đạt loại 1. Sản phẩm này có nhiều khả năng nhất thuộc phân xưởng nào?

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: công thức xác suất đầy đủ và công thức Bayes
- Đại lượng, ký hiệu: Aᵢ: sản phẩm thuộc phân xưởng i (hệ đầy đủ); B: sản phẩm không đạt loại 1
- Công thức: P(B) = Σ P(Aᵢ)P(B|Aᵢ); P(Aᵢ|B) = P(Aᵢ)P(B|Aᵢ)/P(B)
- Giả định, điểm đặc biệt: P(B|Aᵢ) = 1 − tỷ lệ loại 1, không phải tỷ lệ loại 1; so sánh các P(Aᵢ|B) chỉ cần so tử số

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Công thức đầy đủ | như trên | Đúng | công thức (7), tr. 21 |
| Công thức Bayes | như trên | Đúng | công thức (8), tr. 21 |

## 3. Hướng giải (template T0b) · GATE 2
1. Lập P(Aᵢ) = (4, 5, 4)/13 và P(B|Aᵢ) = (0,4; 0,3; 0,25).
2. Tính P(B) bằng công thức đầy đủ.
3. Tính P(Aᵢ|B) và chọn i lớn nhất.
4. Mô phỏng 200 000 lần để đối chiếu.

**Hàm dùng:** `total_probability`, `bayes_posterior`, `simulate_bayes`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | (4,5,4)/13; (0,4; 0,3; 0,25) | P(B) = 4,1/13 ≈ 0,3154 | 1e-12 |
| 2 | Tính tay | như trên | P(A|B) = (1,6; 1,5; 1,0)/4,1 = (0,3902; 0,3659; 0,2439) | 1e-12 |
| 3 | Mô phỏng | 200 000 lần | gần hậu nghiệm | 0,03 |

## 4. Code (template T1)
- Hàm: `total_probability`, `bayes_posterior`, `simulate_bayes`
- Script giải bài: `chapters/ch4_probability/bai/bayes_phan_xuong.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `bayes_posterior` nhân từng tiên nghiệm với likelihood rồi chia cho P(B) lấy từ `total_probability`; nếu P(B) = 0 thì báo lỗi.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi (Khang, PR #29, 11/12/2026): `bayes_posterior` kiểm tra `pb == 0.0`, trái RULES §3; nếu P(B) = 1e-300 thì hàm trả về gì, có nên thêm `tol` không? → trả lời: (chờ Thái Tuấn trả lời trong PR #29)

## 6. Kết quả
Chạy `python chapters/ch4_probability/bai/bayes_phan_xuong.py`:
```text
P(không đạt loại 1) = 0.315385 (tính tay 4,1/13 = 0.315385)
P(phân xưởng 1 | không đạt) = 0.390244
P(phân xưởng 2 | không đạt) = 0.365854
P(phân xưởng 3 | không đạt) = 0.243902
nhiều khả năng nhất: phân xưởng 1
mô phỏng 200 000 lần: [0.3896 0.3656 0.2447]
```

**Diễn giải:** Sản phẩm không đạt loại 1 có nhiều khả năng nhất thuộc phân xưởng 1 (≈ 39%), dù phân xưởng 2 có sản lượng lớn nhất, vì phân xưởng 1 có tỷ lệ không đạt cao nhất.

## 7. Test kết quả · GATE 4
- File: `chapters/ch4_probability/tests/test_ch4_bai.py`
- `test_bayes_phan_xuong`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Phân tích và code đúng; điểm dễ nhầm là dùng tỷ lệ loại 1 thay cho tỷ lệ *không đạt* loại 1.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Nhầm P(B|Aᵢ) với P(Aᵢ|B) (rủi ro R11 trong flow/risks.md).
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
