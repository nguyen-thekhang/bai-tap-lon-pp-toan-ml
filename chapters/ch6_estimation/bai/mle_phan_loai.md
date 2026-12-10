# Ước lượng hợp lý cực đại cho phân phối phân loại

**Chương:** 6 · **Loại:** đề mẫu (số liệu tự chọn) · **Nguồn:** VD4, slide tr. 26
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter5_6.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch6.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Tìm ước lượng ML cho λ₁, …, λ_k của phân phối phân loại. Kiểm tra với 100 lần tung khối 4 mặt có số lần 12, 30, 18, 40 (số liệu tự chọn).

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: MLE có ràng buộc Σλᵢ = 1, phân phối đa thức
- Đại lượng, ký hiệu: Xᵢ là số lần ra mặt i, n = ΣXᵢ
- Công thức: λ̂ᵢ = Xᵢ/n
- Giả định, điểm đặc biệt: thay λ_k = 1 − Σ_{i<k}λᵢ để bỏ ràng buộc

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Hệ (*), (**) và nghiệm | như trên | Đúng | tr. 26 |

## 3. Hướng giải (template T0b) · GATE 2
1. Tính λ̂ = counts/n.
2. So log L tại λ̂ với vài λ khác.

**Hàm dùng:** `mle_categorical`, `loglik_categorical`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | (12, 30, 18, 40) | (0,12; 0,30; 0,18; 0,40) | 1e-12 |
| 2 | Tính chất | λ khác | log L nhỏ hơn | — |

## 4. Code (template T1)
- Hàm: `mle_categorical`, `loglik_categorical`
- Script giải bài: `chapters/ch6_estimation/bai/mle_phan_loai.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `loglik_categorical` bỏ các số hạng có Xᵢ = 0 để tránh 0·log 0.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch6_estimation/bai/mle_phan_loai.py`:
```text
λ̂ = [0.12 0.3  0.18 0.4 ]
  log L([0.25, 0.25, 0.25, 0.25]) − log L(λ̂) = -9.549089
  log L([0.1, 0.3, 0.2, 0.4]) − log L(λ̂) = -0.291369
  log L([0.13, 0.29, 0.18, 0.4]) − log L(λ̂) = -0.056534
```

**Diễn giải:** λ̂ = tần suất; λ đều (0,25 mỗi mặt) cho log L thấp hơn 9,5 đơn vị.

## 7. Test kết quả · GATE 4
- File: `chapters/ch6_estimation/tests/test_ch6_bai.py`
- `test_mle_phan_loai`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Quên ràng buộc tổng bằng 1, đạo hàm riêng rẽ cho kết quả vô nghĩa.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
