# A6. Danh mục rủi ro khi vibe coding trong toán/ML

Cột **Phát hiện ở bước** ứng với số bước trong [flow.md](flow.md). Cột **Ví dụ thực tế** để nhóm điền mã prompt log
khi gặp rủi ro đó trong lúc làm (dùng cho báo cáo phản tư C2).

| # | Rủi ro | Biểu hiện / ví dụ | Phòng ngừa | Phát hiện ở bước | Ví dụ thực tế |
|---|---|---|---|---|---|
| R1 | **Sai công thức đạo hàm** | Quên hệ số 2 trong ∇‖Ax−b‖²; ∇(xᵀAx) = 2Ax trong khi A không đối xứng (đúng là (A+Aᵀ)x); quên chia n khi loss là trung bình | RULES §2: bắt AI nêu công thức trước khi viết mã. Luôn kiểm tra bằng gradient số (sai phân trung tâm, sai số tương đối < 1e-6) với A **không đối xứng** | 2 (oracle), 6 | |
| R2 | **Nhầm chiều ma trận / broadcasting** | `y` shape `(n,)` trừ `X@w` shape `(n,1)` ra `(n,n)` mà không báo lỗi; nhầm `A[i,:]` với `A[:,i]` | Spec ghi rõ shape từng đại lượng; `assert`/`ValueError` kiểm tra shape ở đầu hàm; test với ma trận **không vuông** (m ≠ n) | 1, 6 | |
| R3 | **Bỏ qua ổn định số học** | Gauss–Jordan không chọn pivot nên chia cho số rất nhỏ; Gram–Schmidt cổ điển mất trực giao; `exp` tràn số trong softmax; δ quá nhỏ trong gradient số; so sánh `det == 0` | RULES: chọn pivot lớn nhất, log-sum-exp, so sánh bằng ngưỡng. Test ma trận **gần suy biến** và vẽ sai số theo số điều kiện / theo δ | 5, 6 | |
| R4 | **AI “tự bịa” API** | Gọi `np.linalg.rref`, `scipy.stats.norm.ci`, tham số không tồn tại; dùng API đã bị bỏ ở NumPy 2.x | Chạy mã ngay sau khi sinh; RULES §4: buộc ghi chữ ký hàm + phiên bản; đối chiếu tài liệu chính thức khi gặp hàm lạ | 4, 6 | |
| R5 | **Test tự sinh chỉ kiểm tra điều hiển nhiên / test vòng tròn** | Test chỉ `assert result.shape == (3,3)`; đáp án kỳ vọng lấy từ chính hàm đang test; test chỉ dùng ma trận đơn vị (mọi cài đặt sai đều pass) | Chốt đáp án đối chiếu từ nguồn độc lập ở bước hướng giải, **trước** khi có code (GATE 2); dùng T5 để AI thử viết một cài đặt sai mà vẫn pass test; dùng ma trận ngẫu nhiên có seed | 2, 6 | |
| R6 | **Rò rỉ dữ liệu khi ước lượng** | Chuẩn hóa/PCA fit trên toàn bộ dữ liệu trước khi chia train/test; ước lượng μ, Λ của bộ phân loại Gaussian có dùng cả tập test | Spec bài ứng dụng ML ghi rõ thứ tự: chia dữ liệu → fit trên train → transform test. Có test kiểm tra tham số chỉ phụ thuộc train | 1, 5 | |
| R7 | **Nhầm quy ước** | P(B→S) với P(S→B); gradient cột hay hàng (numerator/denominator layout); S² (ddof=0) với S′² (ddof=1); Λ hay Λ⁻¹ trong mật độ chuẩn | RULES §2.3: bắt AI nêu quy ước; spec chốt quy ước theo bài giảng; test bằng ví dụ có đáp án trong bài giảng | 1, 5 | |
| R8 | **Lén dùng hàm bị cấm** | AI dùng `np.linalg.inv` bên trong `inverse_gj`, hoặc `@` trong `matmul`, mà vẫn pass test | Danh sách cấm trong RULES §4; mỗi hàm có **test tĩnh bằng `ast`** quét toán tử `@` và lời gọi bị cấm (`grep` dễ báo nhầm vì khớp cả docstring) | 2, 6 | Pilot-01: mutant `return A @ B` pass mọi test so giá trị, chỉ test `ast` bắt được |
| R9 | **Sửa mảng đầu vào / sai kiểu dữ liệu** | Biến đổi sơ cấp trực tiếp trên `A` truyền vào, làm hỏng dữ liệu của người gọi; ma trận `int` khiến phép chia bị làm tròn | RULES §3: luôn `np.array(A, dtype=float, copy=True)`; có test kiểm tra input không đổi sau khi gọi hàm; test với input `int` | 6 | |
| R10 | **Kết luận hội tụ / thống kê sai** | GD “hội tụ” chỉ vì đạt `max_iter`; mô phỏng Monte Carlo với N nhỏ rồi kết luận khớp lý thuyết; khoảng tin cậy dùng phân vị chuẩn khi σ chưa biết và n nhỏ | Trả về cả số vòng lặp và ‖∇f‖ cuối; kiểm tra sai số giảm theo 1/√N; spec ghi rõ khi nào dùng chuẩn / Student / χ² | 5, 6, 9 | |
| R11 | **Ảo giác về lý thuyết** | AI khẳng định “hiệp phương sai bằng 0 thì độc lập”, “mọi ma trận vuông đều chéo hóa được” | Đối chiếu bài giảng/giáo trình; với mọi khẳng định thì tìm phản ví dụ bằng số; dùng T6 | 5, 9 | |
| R12 | **Phụ thuộc AI, không hiểu mã** | Mã chạy được nhưng không ai trong nhóm giải thích được, gây mất 50% khi vấn đáp | GATE 3 bắt buộc: người không viết prompt phải giải thích lại; dùng T2 để AI đặt câu hỏi kiểm tra | 5 | |

### R1 – AI dùng sai công thức đạo hàm (ví dụ cụ thể, Ch3)
- Tình huống: yêu cầu AI cho gradient của f(x) = xᵀAx.
- Lỗi dễ gặp: trả `2Ax` (chỉ đúng khi A đối xứng); đúng là (A + Aᵀ)x. Bài `bang_dao_ham` đo được: dùng `2Ax` lệch tương đối 0.64 so với đạo hàm số.
- Vì sao lọt: test dùng A đối xứng thì hai biểu thức trùng nhau.
- Phòng ngừa: oracle dùng A không đối xứng; kiểm bằng `numerical_gradient` (sai số tương đối < 1e-6); bắt AI nêu công thức trước khi viết mã.

### R3 – Ổn định số học (ví dụ cụ thể, Ch3)
- Tình huống: chọn δ cho gradient số. Đo được δ = 1e-12 cho sai số ~1e-4, tệ hơn δ = 1e-5 (~2e-11), vì sai số làm tròn ∝ ε/δ (xem `chapters/ch3_matrix_calculus/figures/delta_error.png`).
- Phòng ngừa: quét nhiều δ, vẽ log-log; mặc định 1e-5 (gradient), 1e-4 (Hessian).
