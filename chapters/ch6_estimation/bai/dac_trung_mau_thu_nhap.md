# Đặc trưng mẫu từ bảng số liệu theo khoảng: thu nhập hộ gia đình

**Chương:** 6 · **Loại:** đề mẫu · **Nguồn:** Vd 1, slide tr. 18
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter5_6.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch6.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Điều tra thu nhập X (triệu đ/tháng) của 365 hộ theo các khoảng [4,8–5), [5–5,2), …, [6,2–6,4] với số hộ 5, 20, 65, 105, 100, 50, 15, 5. Tính thu nhập bình quân và độ lệch mẫu.

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: đặc trưng mẫu từ bảng tần số theo khoảng
- Đại lượng, ký hiệu: xᵢ là trung điểm khoảng, nᵢ là tần số, n = Σnᵢ
- Công thức: X̄ = (1/n)Σnᵢxᵢ; S² = (1/n)Σnᵢxᵢ² − X̄²; S′² = n/(n − 1)·S²
- Giả định, điểm đặc biệt: đại diện mỗi khoảng bằng trung điểm (4,9; 5,1; …; 6,3) như bảng trên slide

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Trung điểm khoảng, công thức X̄, S² | như trên | Đúng | tr. 18 |
| S² chệch, S′² không chệch | như trên | Đúng | c1–c2, tr. 19 |

## 3. Hướng giải (template T0b) · GATE 2
1. Tính trung điểm.
2. Tính X̄, S², S′² bằng stats_from_intervals.
3. Lấy căn để có độ lệch mẫu.

**Hàm dùng:** `stats_from_intervals`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | bảng | n = 365, ΣnᵢXᵢ = 2036,5 → X̄ ≈ 5,5795 | 1e-4 |
| 2 | Thư viện | np.var trên dữ liệu trung điểm lặp lại | S² ≈ 0,07095, S′² ≈ 0,07114 | 1e-9 |

## 4. Code (template T1)
- Hàm: `stats_from_intervals`
- Script giải bài: `chapters/ch6_estimation/bai/dac_trung_mau_thu_nhap.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `stats_from_intervals` kiểm tra mốc tăng chặt và số mốc = số tần số + 1, rồi gọi `stats_from_freq_table` trên trung điểm; phương sai tính dạng tâm hoá.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch6_estimation/bai/dac_trung_mau_thu_nhap.py`:
```text
n = 365.0, X̄ = 5.579452
S² = 0.070948 → S = 0.266360;  S′² = 0.071143 → S′ = 0.266726
trung điểm: [4.9 5.1 5.3 5.5 5.7 5.9 6.1 6.3]
```

**Diễn giải:** Thu nhập bình quân ≈ 5,58 triệu đ/tháng, độ lệch mẫu ≈ 0,266 triệu (S) hoặc 0,267 triệu (S′). Với n = 365 hai cách chia gần như trùng nhau.

## 7. Test kết quả · GATE 4
- File: `chapters/ch6_estimation/tests/test_ch6_bai.py`
- `test_dac_trung_mau_thu_nhap`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay; cần chốt dùng S hay S′ vì slide gọi S² là phương sai mẫu (chia n).
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Lẫn quy ước chia n và chia n − 1 (rủi ro R7).
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
