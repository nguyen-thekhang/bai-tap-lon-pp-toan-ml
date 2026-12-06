# 08. Viết báo cáo bài tập lớn

> Nội bộ. Giảng viên đã bỏ phần tự luận, thay bằng **báo cáo bài tập lớn trình bày chi tiết**. File này nói cách cả
> nhóm viết chung một báo cáo Word mà không giẫm chân nhau.

## 1. File mẫu

[docs/bao-cao/bao-cao-tong-hop.docx](../docs/bao-cao/bao-cao-tong-hop.docx), mở bằng Microsoft Word.

Trong file đã có sẵn:

- trang bìa;
- bảng phân công và tỷ lệ tham gia;
- khai báo công cụ AI;
- mục lục, danh mục hình, danh mục bảng (tự cập nhật);
- danh mục viết tắt;
- Mở đầu, Phần A, Phần B (6 chương), Phần C, Kết luận, Tài liệu tham khảo, Phụ lục.

Trang thứ hai là **trang hướng dẫn sử dụng mẫu**, đọc nó trước.

| Ký hiệu trong mẫu | Nghĩa |
|---|---|
| Chữ nền vàng `[...]` | Chỗ phải điền |
| Đoạn nghiêng màu xám “Hướng dẫn: …” | Gợi ý viết; xoá khi viết xong |
| Mục B.1 (Chương 1) | Đã viết đủ, **làm mẫu**: chương nào cũng theo đúng khung này |

Chương 2, 3, 5 đã điền sẵn một phần số liệu lấy từ kho mã. Người phụ trách rà lại cho khớp với mã mới nhất.

## 2. Ai viết phần nào

| Phần | Trang (gợi ý) | Người viết | Lấy số liệu từ |
|---|---|---|---|
| Mở đầu | 1 | Khang | – |
| Phần A – Flow | 5 | Khang | `flow/` |
| B.1 – Chương 1 | 3 | Khang | `chapters/ch1_linear_algebra/` |
| B.2 – Chương 2 | 3 | Anh Hoàng | `chapters/ch2_vector_spaces/` |
| B.3 – Chương 3 | 3 | Quốc Trí | `chapters/ch3_matrix_calculus/` |
| B.4 – Chương 4 | 3 | Thái Tuấn | `chapters/ch4_probability/` (cả `selfstudy.md`) |
| B.5 – Chương 5 | 3 | Hồ Bảo | `chapters/ch5_optimization/` |
| B.6 – Chương 6 | 3 | Thái Tuấn | `chapters/ch6_estimation/` |
| C.1 – Mini-pipeline | 1,5 | Khang (Quốc Trí hỗ trợ) | `integration/` |
| C.2 – Phản tư | 2,5 | Anh Hoàng (mỗi người gửi phần mình) | `PROMPT_LOG.md`, `prompts.md` các chương, `docs/reflection.md` |
| Kết luận, Tài liệu tham khảo | 2 | Anh Hoàng | – |
| Bìa, phân công, khai báo AI, ghép file, xuất PDF | – | Anh Hoàng | `README.md` |

Tổng phần chính ≤ **30 trang**. Bìa, phân công, mục lục và phụ lục không tính vào 30 trang. Nếu vượt thì **cắt chữ**,
đừng thu nhỏ cỡ chữ hay lề.

## 3. Mỗi chương viết những gì (khung 6 mục)

1. **Nội dung và các hàm đã cài đặt:** 1 đoạn ngắn và 1 bảng (hàm, phương pháp, số test, trạng thái).
2. **Bài toán tiêu biểu:** chọn **1 bài** trong `bai/`, trình bày đủ 7 ý:
   1. đề bài;
   2. phân tích bài toán, có đối chiếu bài giảng;
   3. hướng giải;
   4. bảng đáp án đối chiếu (chốt trước khi viết code);
   5. trích code ngắn (≤ 20 dòng);
   6. kết quả và diễn giải;
   7. kiểm chứng.

   Đây là phần giảng viên nhìn kỹ nhất: phải thấy rõ trình tự **phân tích → hướng giải → code → kết quả → test**.
3. **Đề mẫu bài giảng và đề tự đặt:** 1 bảng (bài, loại, đối chiếu bằng gì, kết quả), có ≥ 2 bài tự đặt.
4. **Kiểm chứng:** tổng số test, các loại đáp án đối chiếu, kết quả thử phá code, trường hợp biên đáng chú ý.
5. **Prompt tiêu biểu:** ≥ 2 prompt, trong đó ≥ 1 prompt AI trả lời sai hoặc chưa tốt. Nêu 5 ý:
   1. prompt;
   2. AI trả lời gì;
   3. phát hiện ở bước nào;
   4. sửa thế nào;
   5. bài học.

   Ghi mã mục `[ChN-xx]` để người đọc tra trong `PROMPT_LOG.md`.
6. **Trả lời câu hỏi phản biện:** câu hỏi nằm trong file phân công của mình. Trả lời bằng lời của mình, mỗi câu 3–6
   dòng, có số liệu làm bằng chứng.

Phần lớn nội dung **đã có sẵn** trong hồ sơ bài (`bai/<ten_bai>.md`) và `analysis.md`. Việc viết báo cáo chủ yếu là
chọn lọc và viết lại cho gọn, không phải làm mới.

## 4. Văn phong

Báo cáo nộp cho giảng viên nên viết như một báo cáo học thuật bình thường:

- Viết ở ngôi “nhóm”, câu ngắn, đủ chủ ngữ vị ngữ. Không dùng biểu tượng cảm xúc, ký hiệu trang trí, chữ in hoa hay
  in đậm để nhấn mạnh tràn lan.
- **Không dán nguyên văn câu trả lời của AI vào thân báo cáo.** Đọc hiểu rồi viết lại bằng lời của mình. Lời AI chỉ
  xuất hiện dưới dạng trích dẫn ngắn ở mục “Prompt tiêu biểu” hoặc trong phụ lục trích `PROMPT_LOG.md`.
- Bỏ các câu kiểu hội thoại: “Dưới đây là…”, “Hy vọng giúp ích…”, “Chắc chắn rồi…”, “Tóm lại, có thể thấy rằng…”.
- Mỗi khẳng định về kết quả phải có bằng chứng: con số, bảng, hình hoặc đường dẫn file. Tránh tính từ chung chung
  như “rất hiệu quả”, “hoàn hảo”.
- Thuật ngữ thống nhất với bảng viết tắt trong mẫu: “đáp án đối chiếu”, “thử phá code”, “cổng chất lượng”, …

**Không được bỏ** các phần nói về việc dùng AI mà đề bắt buộc:

- bảng khai báo công cụ AI;
- trích `PROMPT_LOG.md`;
- mục “Prompt tiêu biểu”;
- phần phản tư C.2.

Thiếu prompt log bị trừ 30% điểm chương. Khai báo phải **đúng sự thật**: dùng công cụ nào, phiên bản nào thì ghi
đúng như vậy, khớp với `PROMPT_LOG.md`.

## 5. Quy trình ghép bài (file Word không merge được bằng Git)

File `.docx` là file nhị phân. Hai người cùng sửa một file thì Git **không gộp được**, một bản sẽ bị mất. Vì vậy:

1. **Chỉ Anh Hoàng sửa file chính** `docs/bao-cao/bao-cao-tong-hop.docx`.
2. Mỗi người:
   1. Lấy mẫu về máy: `git switch main && git pull`, tạo nhánh `<ten>/bao-cao`.
   2. Sao `bao-cao-tong-hop.docx` thành `docs/bao-cao/phan/<ten>.docx`, ví dụ `phan/tri.docx`.
   3. Trong bản sao, xoá hết các phần không phải của mình, chỉ giữ và viết phần của mình. Dùng đúng style có sẵn
      (Heading 2, Heading 3, Body Text, Caption, CodeBlock); **không định dạng tay**.
   4. Chèn chú thích bằng References → Insert Caption, nhãn “Hình” hoặc “Bảng”. Không gõ số tay.
   5. Commit file của mình (`docs: viet phan B.3 bao cao`), mở PR, gán Anh Hoàng làm reviewer.
3. Anh Hoàng chèn từng phần vào file chính:
   1. Đặt con trỏ đúng chỗ, chọn Insert → Object (mũi tên) → Text from File, chọn file của bạn.
   2. Vì cùng một mẫu nên style giữ nguyên.
   3. Ctrl + A rồi F9 để cập nhật số hình, số bảng, mục lục; chọn “Update entire table”.

Hình (đồ thị, sơ đồ) lưu thêm bản `.png` cạnh mã sinh ra nó trong `chapters/.../bai/`, để báo cáo và hồ sơ bài dùng
chung một hình.

## 6. Lịch

| Mốc | Việc |
|---|---|
| Ngay khi chương xong | Viết phần chương của mình vào `phan/<ten>.docx` khi còn nhớ rõ (khoảng 3 trang) |
| Tuần 6 | Anh Hoàng ghép bản nháp 1, gửi cả nhóm đọc chéo theo cặp phản biện |
| Tuần 7, đầu tuần | Sửa theo góp ý; chốt số liệu (số test, thống kê PROMPT_LOG) **sau lần merge mã cuối** |
| Tuần 7, cuối tuần | Rà checklist mục 7, xuất PDF, đặt vào `docs/bao-cao/` |

## 7. Checklist trước khi xuất PDF (Anh Hoàng)

- [ ] Đã xoá trang “Hướng dẫn sử dụng mẫu báo cáo” và mọi đoạn “Hướng dẫn: …”
- [ ] Không còn chữ nền vàng: Ctrl + H → More → Format → Highlight → Find Next
- [ ] Ctrl + A, F9: mục lục, danh mục hình, danh mục bảng đúng số trang; không còn chỗ “Error! Reference source…”
- [ ] Số liệu khớp với kho mã ở lần merge cuối: số test (`pytest` trên bản clone sạch), bảng thống kê `PROMPT_LOG.md`
- [ ] Bảng khai báo công cụ AI khớp `README.md` và `PROMPT_LOG.md`
- [ ] Tỷ lệ tham gia đã chốt, tổng 100%; MSSV đủ 5 người; tên giảng viên, tên trường, khoa đúng
- [ ] Phần chính ≤ 30 trang (từ Mở đầu tới hết Tài liệu tham khảo)
- [ ] File → Save As → PDF, đặt tên `docs/bao-cao/bao-cao-nhom-<so-nhom>.pdf`; mở lại PDF kiểm tra hình, công thức,
      tiếng Việt
- [ ] Xoá thư mục `docs/bao-cao/phan/` (bản nháp từng người) cùng lúc với thư mục `huong-dan/`
      (xem [07-truoc-khi-nop.md](07-truoc-khi-nop.md) mục 3)
