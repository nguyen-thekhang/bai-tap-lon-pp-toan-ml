# A3. Mẫu prompt

Cách dùng: copy mẫu, thay phần `[...]`, dán vào AI **sau khi** AI đã nhận `RULES.md`.
Ghi prompt thực tế vào `PROMPT_LOG.md` kèm mã mẫu (T1, T2, ...).

---

## T1. Sinh hàm mới

```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ RULES.md.

Bối cảnh: tôi đang cài đặt [tên phương pháp] từ đầu trong mlmath/[chN].py,
chỉ dùng NumPy cơ bản. KHÔNG dùng: [danh sách hàm bị cấm].
Được dùng lại: [hàm tự cài của chương trước, nếu có].

Spec (đã chốt, không tự thay đổi):
[dán nội dung spec.md của hàm: công thức, input/shape/dtype, output, biên, Raises]

Test đã có (hàm của bạn phải pass):
[dán file test hoặc liệt kê test case]

Yêu cầu:
1. TRƯỚC khi viết mã: nhắc lại công thức + shape, nêu giả định, quy ước, các bước thuật toán.
2. Viết DUY NHẤT hàm [tên_hàm] (và hàm phụ private nếu thật cần).
3. Type hint, docstring kiểu NumPy nêu công thức, xử lý [các trường hợp biên], độ phức tạp.
4. SAU khi viết mã: chỉ ra dòng nào ứng với bước nào; đề xuất thêm 3 test mà test hiện tại chưa phủ.
```

## T2. Giải thích mã (dùng ở bước 5, Hiểu mã)

```text
Đây là hàm [tên_hàm] cài [phương pháp] theo công thức [công thức]:
[dán mã]

1. Giải thích từng khối (không cần từng dòng hiển nhiên): khối này ứng với bước nào của công thức?
2. Với input cụ thể [ví dụ nhỏ, 2x2 hoặc 3x3], hãy chạy tay từng bước và cho giá trị trung gian.
3. Trường hợp nào hàm có thể sai hoặc mất ổn định số học?
4. Đặt cho tôi 3 câu hỏi kiểm tra hiểu biết về đoạn mã này (KHÔNG kèm đáp án).
```

> Sau đó người làm **tự viết lại lời giải thích bằng lời của mình** và trả lời 3 câu hỏi. Nhờ thành viên khác
> chấm (GATE 3).

## T3. Gỡ lỗi

```text
Hàm [tên_hàm] trong mlmath/[chN].py cho kết quả sai.

Mã hiện tại:
[dán mã]

Input tối thiểu tái hiện lỗi:
[ví dụ nhỏ nhất, có seed nếu ngẫu nhiên]

Kết quả nhận được: [...]
Kết quả kỳ vọng:   [...]  (nguồn: [tính tay / np.linalg.xxx / tính chất ...])
Thông báo lỗi / traceback (nếu có):
[dán]

Yêu cầu:
1. Trước khi sửa: nêu GIẢ THUYẾT nguyên nhân gốc và cách kiểm chứng giả thuyết đó.
2. Sửa tối thiểu, chỉ đụng tới phần gây lỗi.
3. Đề xuất 1 test hồi quy (regression test) bắt đúng lỗi này.
4. Lỗi này thuộc loại nào: công thức toán / chỉ số-shape / số học (làm tròn, ổn định) / API / spec mơ hồ?
```

## T4. Tối ưu / tái cấu trúc

```text
Hàm sau đã pass toàn bộ test:
[dán mã + dán file test]

Hãy tái cấu trúc để [dễ đọc hơn / tách hàm phụ / vector hóa vòng lặp trong cùng / giảm độ phức tạp từ O(...) xuống O(...)],
với điều kiện:
- KHÔNG đổi chữ ký hàm, KHÔNG đổi hành vi (kể cả các trường hợp raise).
- Vẫn tuân thủ danh sách hàm bị cấm trong RULES.md.
- Giải thích từng thay đổi và vì sao không làm đổi kết quả.
Tôi sẽ chạy lại test sau khi nhận mã.
```

## T5. Phản biện bộ test

```text
Đây là spec và bộ test của hàm [tên_hàm]:
[dán spec + test]

Đóng vai người phản biện:
1. Test nào chỉ kiểm tra điều hiển nhiên hoặc dùng vòng tròn (đáp án sinh từ chính hàm đang test)?
2. Hãy viết một cài đặt SAI nhưng vẫn pass bộ test này (nếu có thể). Đó là dấu hiệu test còn thiếu.
3. Đề xuất test bổ sung: trường hợp biên, ma trận suy biến/gần suy biến, tính chất toán học.
```

## T6. Kiểm tra lời giải tay / đề tự đặt

```text
Tôi tự đặt bài: [đề bài]. Lời giải tay của tôi: [các bước + đáp án].
1. Kiểm tra từng bước, chỉ ra bước sai (nếu có), KHÔNG giải lại từ đầu nếu tôi đúng.
2. Đề bài có đủ dữ kiện và đáp án có đối chiếu được bằng thư viện không? Gợi ý hàm oracle.
```

## T7. Gia sư (Chương 4, tự học)

```text
Tôi đang tự học [chủ đề]. Đừng giảng cả bài.
1. Hỏi tôi 3 câu để biết tôi đang hiểu tới đâu.
2. Sau khi tôi trả lời, chỉ giải thích phần tôi sai hoặc thiếu, kèm 1 ví dụ số cụ thể.
3. Cuối cùng cho tôi 1 bài tập nhỏ (không kèm lời giải).
```
