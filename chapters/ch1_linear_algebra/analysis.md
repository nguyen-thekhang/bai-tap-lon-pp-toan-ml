# Chương 1 – Ma trận – Định thức: Phân tích (≤ 1 trang)

Trọng tâm: Phép toán, định thức, hạng, Gauss–Jordan

## Bài tự đặt
| Bài | Loại | Dữ liệu | Oracle | Kết quả / sai số |
|---|---|---|---|---|
| 1. [Hệ phương trình có tham số m](bai/tu_dat_he_phuong_trinh.md) | Cơ bản | A(m) = [[m, 1, 1], [1, m, 1], [1, 1, m]], b = (1, 1, 1); thêm hệ 4×3 và 2×3 | Biện luận tay; `np.linalg.matrix_rank` của A và (A \| b) | m = −2 vô nghiệm, m = 1 vô số nghiệm, còn lại x = y = z = 1/(m + 2); khớp tuyệt đối |
| 2. [Hồi quy tuyến tính bằng hệ phương trình chuẩn](bai/tu_dat_hoi_quy_tuyen_tinh.md) | Ứng dụng ML | 50 mẫu, y = 3 + 2x₁ − 1,5x₂ + nhiễu, seed 0; thêm đặc trưng gần cộng tuyến | `np.linalg.lstsq`; không nhiễu ⇒ w thật | Lệch `lstsq` 6·10⁻¹⁴; gần cộng tuyến: sai số ≈ κ(XᵀX)·10⁻¹⁶, κ ≥ 10¹⁴ thì `inverse_gj` báo suy biến |

## Kết quả kiểm chứng chính
- 17 hàm trong `mlmath/ch1.py`, 11 hồ sơ bài trong [bai/](bai/), mỗi bài đi đủ 9 bước; đáp án đối chiếu được commit
  **trước** code (commit `b809aa7` trước `49dc4e7`).
- **222 test** Chương 1: tính tay, ví dụ và đáp án in trong slide, `np.linalg`/SymPy làm oracle (chỉ trong test),
  tính chất (det(AB) = det A·det B, (AB)ᵀ = BᵀAᵀ, rank A = rank Aᵀ, A·A⁻¹ = I), trường hợp biên, test tĩnh cấm hàm
  bị cấm.
- **GATE 1** ([Ch1-09]): mục 2 của 11 hồ sơ đã đối chiếu với slide `Math_for_ML_chapter1,2.pdf` (tr. 3–12). Hai đề
  đổi sang số liệu slide (tìm m: Vd 6 tr. 12; phương trình ma trận: Vd 2 tr. 12); thêm 7 ví dụ của slide vào test
  (nghịch đảo 4×4 và ma trận suy biến của Vd 1 tr. 12, hạng Vd 1–2, bậc thang VD 2 tr. 4, chuyển vị vd 1 tr. 3,
  3A − 2B VD 3 tr. 5).
- Thử phá code [mutation_check.py](mutation_check.py): **25 lỗi giả, 0 sống sót**. Lần đầu (10 lỗi giả cho 3 hàm khử
  Gauss) có 1 lỗi giả sống sót, phải bổ sung test ([Ch1-04]).
- Đề mẫu: det A = 2, adj A = [[−3, −3, 4], [2, 2, −2], [−1, 1, 0]] (hai cách tính nghịch đảo trùng nhau, khớp slide
  tr. 10); hạng: ma trận 3×5 = 2, slide Vd 1 = 2, Vd 2 = 3; tìm m (slide Vd 6): det A(m) = −3(m − 1)(m + 2), khả nghịch
  ⇔ m ∉ {1, −2}; (X − A)Aᵀ = B với A, B của slide: det A = −3, 3X = [[−14, 2, −6, −4], [−25, −5, −33, 13],
  [−35, 5, −36, 23], [−21, −3, −6, 3]]; D⁵ = diag(32, −1, 243).

## Câu hỏi phản biện

### 1. Vì sao khai triển Laplace không dùng được khi n lớn? (kèm số liệu đo thời gian O(n!) và O(n³))
Khai triển theo một hàng biến định thức cấp n thành n định thức cấp n − 1, mỗi định thức con lại khai triển tiếp, nên số
phép tính tăng như n!. Khử Gauss chỉ cần cỡ n³. Nhóm em đo trên máy ([dinh_thuc_laplace.md](bai/dinh_thuc_laplace.md)):
với n = 8, Laplace mất 0,47 giây, chậm hơn khử Gauss khoảng 1 700 lần; với n = 9 mất 9,1 giây, chậm hơn khoảng 25 000
lần, trong khi khử Gauss với n = 200 vẫn chỉ mất 0,08 giây. Ngoại suy theo n! thì Laplace với n = 20 cần khoảng 1,9 triệu
năm. Slide tr. 9 cũng hướng dẫn tính định thức bằng cách đưa ma trận về dạng tam giác. Laplace chỉ còn có ích khi n rất
nhỏ, hoặc khi cần kết quả nguyên chính xác vì nó không có phép chia.

### 2. Chọn pivot lớn nhất có ý nghĩa gì với sai số làm tròn?
Khi khử, mỗi hàng bên dưới bị trừ đi lᵢₖ = aᵢₖ/aₖₖ lần hàng pivot. Chọn |aₖₖ| lớn nhất trong cột thì |lᵢₖ| ≤ 1, sai số
làm tròn đã có trong hàng pivot không bị nhân lên. Ngược lại, pivot rất nhỏ làm lᵢₖ rất lớn. Ví dụ hệ
[[10⁻²⁰, 1], [1, 1]]·x = (1, 2) có nghiệm gần (1, 1). Nếu không đổi hàng thì l = 10²⁰, phép tính 1 − 10²⁰ trong máy ra
đúng −10²⁰ vì số thực chỉ giữ được khoảng 16 chữ số, và cuối cùng máy ra x₁ = 0, sai hoàn toàn. Có chọn pivot thì
`inverse_gj` cho đúng (1, 1). Pivot nhỏ còn là dấu hiệu ma trận gần suy biến: ở bài hồi quy, sai số tăng theo số điều
kiện, và khi κ(XᵀX) khoảng 10¹⁴ thì hàm báo suy biến thay vì trả về kết quả không tin được.

### 3. Mã AI sinh ra đã xử lý trường hợp pivot bằng 0 chưa?
Đã xử lý, theo hai trường hợp. Trường hợp thứ nhất là pivot bằng 0 nhưng ma trận vẫn khả nghịch: chọn pivot từng phần
sẽ tự đổi hàng. Đề mẫu được đổi hàng ngay ở cột đầu (nếu không đổi hàng thì gặp pivot 0 ở cột thứ hai), có test riêng
cho ma trận hoán vị [[0, 1], [1, 0]], và khi thử bỏ dòng đổi hàng (M1) thì 4 test báo lỗi. Trường hợp thứ hai là cả phần
cột từ hàng hiện tại trở xuống đều coi là 0 theo ngưỡng tol·max|aᵢⱼ|: `inverse_gj` và `inverse_adjugate` báo
`ValueError`, `det_triangular` trả về 0, còn `rank` bỏ qua cột nhưng giữ nguyên hàng. Vì ngưỡng là tương đối nên
10⁻¹⁴·I vẫn được coi là khả nghịch. Chỗ chưa tốt là trường hợp bỏ cột, giữ hàng của `rank`: bộ test đầu tiên AI đề xuất
không kiểm tra, đến khi thử phá code mới phát hiện và bổ sung ([Ch1-04]).

## AI sai ở đâu trong chương này
- [Ch1-04] Bảng đáp án ở bước hướng giải của bài hạng thiếu đúng trường hợp đặc biệt mà chính bước phân tích đã nêu;
  phát hiện nhờ thử phá code, không phải nhờ test xanh.
- [Ch1-07] Bước phân tích bài (X − A)Aᵀ = B ghi sai shape (“B không cần vuông”); phát hiện ở bước viết code nhờ hàm
  `add` tự cài từ chối broadcasting.
- [Ch1-08] Bộ kiểm tra tĩnh do AI viết cho pilot báo nhầm khi các hàm bắt đầu gọi nhau (`matrix_power` gọi `matmul`
  tự cài); sửa kèm test chứng minh bộ kiểm tra vẫn bắt được vi phạm thật.
- [Ch1-09] GATE 1 (đối chiếu slide): phân tích bài hạng gọi “hạng = số hàng khác 0 của dạng bậc thang” là *định nghĩa*,
  trong khi slide định nghĩa hạng qua định thức con cấp cao nhất (đó là định lý và cách tìm); code không đổi. Hai đề
  mẫu dùng số liệu nhóm tự chọn trong khi slide có số liệu cụ thể. Một test SymPy do AI viết so sánh sai cấu trúc
  biểu thức (`factor` với −3·(m − 1)·(m + 2)).
