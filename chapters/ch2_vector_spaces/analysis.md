# Chương 2 – Không gian vector, ánh xạ tuyến tính: Phân tích (≤ 1 trang)

Trọng tâm: Cơ sở, đổi cơ sở, Gram–Schmidt, trị riêng, chéo hóa, Cholesky

> ⚠ **Bản nháp do AI soạn.** Anh Hoàng phải đọc, chạy lại `python notebooks/ch2_demo.py` và **viết lại các câu trả lời
> bằng lời của mình** trước khi nộp (GATE 3 + vấn đáp).

## Bài tự đặt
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

## Câu hỏi phản biện

### 1. Gram–Schmidt cổ điển mất tính trực giao khi nào, nhận biết bằng cách nào?
> Khi các vector gần phụ thuộc (gần song song): q̃_j = v_j − Σ⟨q_i, v_j⟩q_i là hiệu hai số gần bằng nhau nên sai số
> làm tròn bị khuếch đại, và bản cổ điển dùng v_j gốc nên không tự sửa sai số của các q_i trước đó (sai số trực giao
> cỡ ε·κ(V)², bản modified cỡ ε·κ(V)). Nhận biết: ‖QᵀQ − I‖ lớn, hoặc ‖q̃_j‖/‖v_j‖ rất nhỏ. Thực nghiệm Hilbert 8×8:
> cổ điển **1,0** (mất hoàn toàn), modified **5·10⁻⁷**.

### 2. Vì sao ma trận đối xứng thực luôn chéo hóa trực giao được?
> (i) Trị riêng thực: λ⟨v,v⟩ = ⟨Av,v⟩ = ⟨v,Av⟩ = λ̄⟨v,v⟩. (ii) Vector riêng của hai trị riêng khác nhau trực giao:
> λ⟨u,v⟩ = ⟨Au,v⟩ = ⟨u,Av⟩ = μ⟨u,v⟩. (iii) Nếu v là vector riêng thì v^⊥ bất biến qua A, nên quy nạp theo n; trong mỗi
> không gian riêng bội dùng Gram–Schmidt lấy cơ sở trực chuẩn. Jacobi minh họa trực tiếp: tích các phép quay (trực giao)
> đưa A về dạng chéo.

### 3. AI có nhầm P(B→S) với P(S→B) không?
> Trong lần làm này **chưa quan sát thấy nhầm**, vì quy ước (cột j của P là tọa độ của s_j trong B, [u]_B = P·[u]_S)
> được chốt trong `spec.md` §0 trước khi viết mã. Rủi ro vẫn cao vì sách tiếng Anh gọi ma trận này theo chiều ngược lại;
> lỗi giả M07 (đảo chiều) bị 8 test bắt.
> **Thí nghiệm Ch2-03** (prompt không nêu quy ước, xem `prompts.md`): AI tự chọn "cột là vector B theo S", ra P = [[1,0,1],
> [1,1,0],[0,1,1]], [u]_B = (0.5, 2.5, 1.5), B@[u]_B = (2,3,4) ✓ → đúng ngay lần đầu. Kết luận: AI ít nhầm chiều hơn
> kỳ vọng, nhưng rủi ro vẫn còn; quy ước vẫn nên chốt trong spec trước khi viết mã.

## AI sai ở đâu trong chương này
- Tính tay sai dấu P⁻¹AP trong test (viết +1, đúng −1): bắt khi tự kiểm lại lúc viết hàm (xem Ch2-02).
- Spec ghi “chỉnh Newton” nhưng mã không cài (Newton trên nghiệm bội hội tụ chậm): sửa spec cho khớp mã.
- Bản test đầu có vài assert rườm rà (`... if False else ...`), đã dọn trước khi chạy.
