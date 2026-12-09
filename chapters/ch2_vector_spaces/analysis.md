# Chương 2 – Không gian vector, ánh xạ tuyến tính: Phân tích

**Trạng thái:** bản cập nhật theo yêu cầu mới ngày 01/12/2026. Hồ sơ từng bài nằm trong [`bai/`](bai/README.md). Anh Hoàng cần đối chiếu slide gốc, viết lại phần hiểu mã/phản tư và hoàn tất GATE 3 trước khi nộp.

> ⚠ **Bản nháp do AI soạn (Claude Sonnet 5.5, claude.ai), ghi ở `PROMPT_LOG.md` [Ch2-01].** Phần câu trả lời phản biện\
> đã viết lại ngắn, dễ hiểu hơn. Anh Hoàng vẫn phải đọc, chạy `python notebooks/ch2_demo.py` và tự giải thích được\
> từng ý bằng lời của mình trước khi vấn đáp (GATE 3).

## Bài tự đặt

| Bài | Loại | Kết quả đã chạy | Oracle |
|---|---|---|---|
| Đạo hàm `D:P₂[x]→P₂[x]` | Cơ bản | `D=[[0,1,0],[0,0,2],[0,0,0]]`; `dim Ker=1`, `dim Im=2` | Tính tay + `scipy.linalg.null_space` trong test |
| PCA trên 200 mẫu 4 chiều, 2 nhân tố ẩn, seed 0 | Ứng dụng ML | Giữ 2 thành phần: tổng explained ratio `0.9996374057` (≈99.9637%) | `sklearn.decomposition.PCA` |

## Kết quả kiểm chứng mới

- `python -m pytest`: **129 passed** (01/12/2026).
- 08/12/2026, sau khi gỡ dấu xung đột PR #12 trong `mlmath/ch2.py`: `python -m pytest` → **417 passed** toàn kho, riêng Chương 2 **110 passed**; demo mục 3 in `[u]_B = [0, 3, 2]` (sửa thứ tự cơ sở, xem `bai/ma_tran_chuyen_co_so.md`).
- `python notebooks/ch2_demo.py`: chạy thành công; `docs/ch2_unit_balls.png` được sinh lại.
- Gram–Schmidt ví dụ bài giảng: `max|QᵀQ−I|=7.4814e-16`; sai khác trị tuyệt đối với `np.linalg.qr` là `9.3088e-16`.
- Ma trận đối xứng `B=[[3,-2,0],[-2,3,0],[0,0,5]]`: trị riêng `1,5,5`; `max|PᵀBP−D|=2.2371e-17`; `dim N₁=1`, `dim N₅=2`.
- Cholesky: ví dụ 3×3 có `max|LLᵀ−A|=0` và khớp oracle NumPy ở 0.
- Mutation script hiện **chưa được xác nhận đầy đủ trong lần rà soát này**: chạy thử bị dừng ở mutant M11 do timeout; một lần chạy cũng bỏ qua M08. Vì vậy không giữ tuyên bố 32/32 đã được tái kiểm chứng trong đợt cập nhật này. Mã nguồn `mlmath/ch2.py` đã được khôi phục nguyên bản từ ZIP trước khi tiếp tục.

## Giải tay Gram–Schmidt: {(1,1,1), (1,1,0), (0,1,1)}
- q₁ = v₁/‖v₁‖ = (1,1,1)/√3
- ⟨q₁,v₂⟩ = 2/√3, nên v₂ − (2/3)(1,1,1) = (1/3, 1/3, −2/3), chuẩn hóa được q₂ = (1,1,−2)/√6
- ⟨q₁,v₃⟩ = 2/√3, ⟨q₂,v₃⟩ = −1/√6, nên v₃ − (2/3)(1,1,1) + (1/6)(1,1,−2) = (−1/2, 1/2, 0), chuẩn hóa được q₃ = (−1,1,0)/√2
- Kiểm tra: q₃·v₁ = 0, q₃·v₂ = 0, q₂·v₁ = 0, các vector đều có chuẩn 1. Khớp kết quả của `gram_schmidt` trong demo.

## Câu hỏi phản biện

### 1. Gram–Schmidt cổ điển mất trực giao khi nào?
Khi các vector gần phụ thuộc tuyến tính, phép trừ các hình chiếu có thể gây mất chữ số có nghĩa. Dấu hiệu là `QᵀQ` lệch đáng kể khỏi I. Trong demo Hilbert 8×8, sai số max là `1.000e+00` với CGS và `5.038e-07` với MGS.

### 2. Vì sao ma trận đối xứng thực chéo hóa trực giao được?
Các trị riêng của ma trận đối xứng thực là thực; vector riêng ứng với các trị riêng phân biệt trực giao. Mỗi không gian riêng có thể chọn một cơ sở trực chuẩn; ghép các cơ sở đó tạo ma trận trực giao P sao cho `A=PDPᵀ`.

### 3. AI có nhầm P(B→S) với P(S→B) không?
**Có, trong thí nghiệm Ch2-03.** Theo `spec.md` §0, dự án định nghĩa `P(B→S)=B⁻¹S` và `[u]B=P[u]S`. AI trả `S⁻¹B`, tức ma trận nghịch chiều theo quy ước của dự án. Tọa độ `[u]B` AI tính độc lập vẫn đúng, nhưng P mà AI gắn nhãn không thỏa quan hệ tọa độ đã chốt. Mutant M07 là lỗi giả được cấy để kiểm tra test, không phải bằng chứng riêng về lỗi AI.

## Các vấn đề AI có ghi nhận

1. **Ch2-02:** AI đưa expected matrix sai dấu cho `similar_matrix`; người làm sửa expected value thành `[[2,-1],[0,3]]` trước lần chạy test. Hàm `similar_matrix` không cần đổi công thức; code đúng theo `P⁻¹AP`.
2. **Ch2-03:** AI chọn ma trận đổi cơ sở ngược quy ước dự án khi prompt không nói rõ chiều.
3. **Ch2-01:** spec ban đầu nói có bước chỉnh Newton nhưng code dùng Durand–Kerner; spec đã được sửa để khớp code.

Các mutant M09, M28–M30 là lỗi giả được cấy trong mutation testing; không được gọi chúng là lỗi AI đã xảy ra nếu không có prompt/log độc lập.
