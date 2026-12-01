# Chương 1 – Ma trận – Định thức: Phân tích (≤ 1 trang)

Trọng tâm: Phép toán, định thức, hạng, Gauss–Jordan

## Bài tự đặt
| Bài | Loại | Dữ liệu | Oracle | Kết quả / sai số |
|---|---|---|---|---|
| 1 | Cơ bản | | | |
| 2 | Ứng dụng ML | | | |

## Kết quả kiểm chứng chính
- `inverse_gj`, `det_triangular`, `rank`: 55 test (tính tay, `np.linalg` làm oracle, tính chất, biên, kiểm tra tĩnh),
  toàn repo 74 passed. Đề mẫu: det A = 2, 2·A⁻¹ = adj A tính tay, A·A⁻¹ = I; hạng ma trận 3×5 = 2.
- Thử phá code bằng 10 lỗi giả (`mutation_check.py`): lần đầu 1/10 sống sót (bộ test `rank` thiếu trường hợp
  “bỏ cột, giữ hàng”), sau khi bổ sung: 0/10.
- Hồ sơ từng bài: [bai/nghich_dao_gj.md](bai/nghich_dao_gj.md), [bai/dinh_thuc_tam_giac.md](bai/dinh_thuc_tam_giac.md),
  [bai/hang_ma_tran.md](bai/hang_ma_tran.md).

## Câu hỏi phản biện

### 1. Vì sao khai triển Laplace không dùng được khi n lớn? (kèm số liệu đo thời gian O(n!) và O(n³))
> _trả lời_

### 2. Chọn pivot lớn nhất có ý nghĩa gì với sai số làm tròn?
> _trả lời_

### 3. Mã AI sinh ra đã xử lý trường hợp pivot bằng 0 chưa?
> _trả lời_

## AI sai ở đâu trong chương này
- [Ch1-04] Bảng đáp án ở bước hướng giải của bài hạng thiếu đúng trường hợp đặc biệt mà chính bước phân tích đã nêu;
  phát hiện nhờ thử phá code, không phải nhờ test xanh.
