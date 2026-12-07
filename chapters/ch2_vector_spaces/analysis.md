# Chương 2 – Không gian vector, ánh xạ tuyến tính: Phân tích

**Trạng thái:** bản cập nhật theo yêu cầu mới ngày 01/12/2026. Hồ sơ từng bài nằm trong [`bai/`](bai/README.md). Anh Hoàng cần đối chiếu slide gốc, viết lại phần hiểu mã/phản tư và hoàn tất GATE 3 trước khi nộp.

> ⚠ **Bản nháp do AI soạn (Claude Sonnet 5.5, claude.ai), ghi ở `PROMPT_LOG.md` [Ch2-01].** Phần câu trả lời phản biện\
> đã viết lại ngắn, dễ hiểu hơn. Anh Hoàng vẫn phải đọc, chạy `python notebooks/ch2_demo.py` và tự giải thích được\
> từng ý bằng lời của mình trước khi vấn đáp (GATE 3).

## Bài tự đặt
<<<<<<< HEAD
| Bài | Loại | Dữ liệu | Oracle | Kết quả / sai số |
|---|---|---|---|---|
| 1 | Cơ bản | Đạo hàm D: P₂[x] → P₂[x] trong cơ sở {1, x, x²}; D = [[0,1,0],[0,0,2],[0,0,0]] | Tính tay + `scipy.linalg.null_space` | Ker D = hằng số (dim 1), dim Im D = 2, 1 + 2 = 3 ✔; Im ⊂ span{1, x} |
| 2 | Ứng dụng ML | PCA, 200 mẫu 4 chiều sinh từ 2 nhân tố ẩn (seed 0) + nhiễu 0,05 | `sklearn.decomposition.PCA` | Phương sai giữ lại 91,36% + 8,60% = **99,96%**; ma trận chiếu lệch sklearn 1,9·10⁻¹⁵ |

Ý nghĩa ML của bài 2: hai thành phần chính giữ gần hết phương sai ⇒ dữ liệu 4 chiều thực chất nằm gần một mặt phẳng,
nén 4 → 2 chiều gần như không mất thông tin.

## Kết quả kiểm chứng chính
- 129 test (kể cả Ch1) pass; 32/32 lỗi giả bị bắt (`mutation_check.py`); test tĩnh `ast` cấm hàm bị cấm trên cả module.
- Gram–Schmidt đề mẫu: ‖QᵀQ − I‖ = 7,5·10⁻¹⁶, khớp `np.linalg.qr` (theo |Q|) 9,3·10⁻¹⁶.
- B = [[3,−2,0],[−2,3,0],[0,0,5]]: det(λI − B) = λ³ − 11λ² + 35λ − 25, trị riêng 1, 5, 5; ‖PᵀBP − D‖ = 2·10⁻¹⁷;
  dim N₁ = 1, dim N₅ = 2; ‖B⁵ − PD⁵Pᵀ‖ = 1,6·10⁻¹².
- Cholesky khớp `np.linalg.cholesky` ở 0 (ma trận 3×3 mẫu); Sylvester ⇔ `eigvalsh > 0` trên 100 ma trận ngẫu nhiên.

## Giải tay Gram–Schmidt: {(1,1,1), (1,1,0), (0,1,1)}
- q₁ = v₁/‖v₁‖ = (1,1,1)/√3
- ⟨q₁,v₂⟩ = 2/√3, nên v₂ − (2/3)(1,1,1) = (1/3, 1/3, −2/3), chuẩn hóa được q₂ = (1,1,−2)/√6
- ⟨q₁,v₃⟩ = 2/√3, ⟨q₂,v₃⟩ = −1/√6, nên v₃ − (2/3)(1,1,1) + (1/6)(1,1,−2) = (−1/2, 1/2, 0), chuẩn hóa được q₃ = (−1,1,0)/√2
- Kiểm tra: q₃·v₁ = 0, q₃·v₂ = 0, q₂·v₁ = 0, các vector đều có chuẩn 1. Khớp kết quả của `gram_schmidt` trong demo.

## Câu hỏi phản biện

### 1. Gram–Schmidt cổ điển mất tính trực giao khi nào, nhận biết bằng cách nào?
> Khi các vector đầu vào gần như song song. Lúc đó v_j trừ đi các phần chiếu sẽ là hiệu của hai số gần bằng nhau,
> phần còn lại rất nhỏ và gần như toàn là sai số làm tròn, nên vector q_j tính ra bị lệch. Bản cổ điển còn dùng v_j gốc
> để chiếu lên từng q_i, nên không sửa được sai số của các q_i trước đó. Bản modified chiếu lần lượt trên vector đã
> được trừ dần, nên ổn định hơn. Cách nhận biết: ‖QᵀQ − I‖ lớn, hoặc độ dài phần còn lại sau khi trừ rất nhỏ so với ‖v_j‖.
> Thực nghiệm ma trận Hilbert 8×8: cổ điển lệch **1,0** (mất hẳn trực giao), modified lệch **5·10⁻⁷**.

### 2. Vì sao ma trận đối xứng thực luôn chéo hóa trực giao được?
> Có ba ý. (i) Trị riêng của ma trận đối xứng thực đều là số thực. (ii) Hai vector riêng ứng với hai trị riêng khác nhau
> thì vuông góc nhau, vì λ⟨u,v⟩ = ⟨Au,v⟩ = ⟨u,Av⟩ = μ⟨u,v⟩ mà λ ≠ μ nên ⟨u,v⟩ = 0. (iii) Lấy một vector riêng v thì
> không gian vuông góc với v vẫn được A giữ nguyên, nên lặp lại cho số chiều nhỏ hơn (quy nạp). Với trị riêng bội thì
> dùng Gram–Schmidt trong không gian riêng đó để lấy cơ sở trực chuẩn. Ví dụ B trong đề có trị riêng 5 bội 2 và vẫn
> chọn được hai vector riêng vuông góc. Hàm `orthogonal_diagonalize` (Jacobi) làm điều này bằng cách nhân liên tiếp
> các phép quay (ma trận trực giao) cho đến khi A thành ma trận chéo.

### 3. AI có nhầm P(B→S) với P(S→B) không?
> Trong lần làm này chưa thấy nhầm, vì quy ước đã chốt trước trong `spec.md` §0 (cột j của P là tọa độ của s_j trong B,
> [u]_B = P·[u]_S). Nhưng đây là chỗ dễ nhầm vì sách tiếng Anh gọi ma trận này theo chiều ngược lại. Lỗi giả M07 (đảo
> chiều) bị 8 test bắt. **Chưa làm:** thử hỏi AI mà KHÔNG nêu quy ước, rồi ghi kết quả thật vào `prompts.md` ([Ch2-03])
> và cập nhật câu này theo kết quả đó.

## AI sai ở đâu trong chương này
- Tính tay sai dấu P⁻¹AP trong test (viết +1, đúng −1): bắt khi tự kiểm lại lúc viết hàm (xem Ch2-02).
- Spec ghi “chỉnh Newton” nhưng mã không cài (Newton trên nghiệm bội hội tụ chậm): sửa spec cho khớp mã.
- Bản test đầu có vài assert rườm rà (`... if False else ...`), đã dọn trước khi chạy.
=======

| Bài | Loại | Kết quả đã chạy | Oracle |
|---|---|---|---|
| Đạo hàm `D:P₂[x]→P₂[x]` | Cơ bản | `D=[[0,1,0],[0,0,2],[0,0,0]]`; `dim Ker=1`, `dim Im=2` | Tính tay + `scipy.linalg.null_space` trong test |
| PCA trên 200 mẫu 4 chiều, 2 nhân tố ẩn, seed 0 | Ứng dụng ML | Giữ 2 thành phần: tổng explained ratio `0.9996374057` (≈99.9637%) | `sklearn.decomposition.PCA` |

## Kết quả kiểm chứng mới

- `python -m pytest`: **129 passed** (01/12/2026).
- `python notebooks/ch2_demo.py`: chạy thành công; `docs/ch2_unit_balls.png` được sinh lại.
- Gram–Schmidt ví dụ bài giảng: `max|QᵀQ−I|=7.4814e-16`; sai khác trị tuyệt đối với `np.linalg.qr` là `9.3088e-16`.
- Ma trận đối xứng `B=[[3,-2,0],[-2,3,0],[0,0,5]]`: trị riêng `1,5,5`; `max|PᵀBP−D|=2.2371e-17`; `dim N₁=1`, `dim N₅=2`.
- Cholesky: ví dụ 3×3 có `max|LLᵀ−A|=0` và khớp oracle NumPy ở 0.
- Mutation script hiện **chưa được xác nhận đầy đủ trong lần rà soát này**: chạy thử bị dừng ở mutant M11 do timeout; một lần chạy cũng bỏ qua M08. Vì vậy không giữ tuyên bố 32/32 đã được tái kiểm chứng trong đợt cập nhật này. Mã nguồn `mlmath/ch2.py` đã được khôi phục nguyên bản từ ZIP trước khi tiếp tục.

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
>>>>>>> origin/main
