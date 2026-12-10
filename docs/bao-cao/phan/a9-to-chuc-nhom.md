# Mục A.9 cho báo cáo tổng hợp (Khang, Phần A)

Ghi chú cho Anh Hoàng: dán mục này vào cuối Phần A, ngay sau đoạn cuối của A.8 và trước "PHẦN B". Tiêu đề dùng style
Heading 2. Bảng dưới đây chuyển thành bảng Word cùng kiểu với các bảng khác, chú thích "Bảng n" đặt trên bảng bằng
Insert Caption (số bảng tự đánh), rồi Ctrl + A, F9 để cập nhật số bảng phía sau, mục lục và danh mục bảng. Mục này
khoảng một trang. Số liệu lấy ngày 11/12/2026, trước khi gộp PR thêm mục này; nếu gộp thêm PR thì sửa số PR cho khớp.

Khang soạn cùng Claude Code, ghi ở PROMPT_LOG [C1-05].

Cùng lúc dán mục này, Bảng 21 cần sửa theo bảng thống kê đầu `PROMPT_LOG.md` ngày 11/12/2026: Ch4 2 / 0 / 0 / 0 / 1 / 1,
Ch6 2 / 1 / 1 / 0 / 0 / 0, C1 5 / 3 / 0 / 1 / 0 / 2, Tổng 40 / 20 / 5 / 2 / 2 / 16; tỷ lệ đúng ngay lần đầu 20/40 = 50%.
Kết luận: toàn repo 904 test (Ch1 222, Ch2 110, Ch3 104, Ch4 191, Ch5 82, Ch6 180, C1 15), 144 hàm, 57 hồ sơ bài.

---

A.9. Tổ chức và phối hợp trong nhóm

Quy trình ở các mục trên nói cách một người giải một bài toán cùng AI. Mục này nói cách năm người chia việc, kiểm soát
và xử lý sự cố khi làm chung một kho mã. Bằng chứng của từng ý đều nằm trong kho mã, như bảng sau.

Bảng n. Cách nhóm tổ chức công việc và bằng chứng trong kho mã

| Khía cạnh | Cách nhóm làm | Bằng chứng |
|---|---|---|
| Phân công công việc | Mỗi người phụ trách một hoặc hai chương và phản biện chéo một chương của người khác (Bảng 1). Mỗi người có một file việc theo tuần. Hàm dùng chung giữa các chương được ghi thành bảng hàm bàn giao, có người làm, hạn và người dùng lại | `phan-cong/` (5 file cá nhân), `phan-cong/README.md` mục 2 |
| Quản lý và kiểm soát | Mọi thay đổi đi qua Pull Request, có checklist hoàn thành trong mẫu PR, chạy pytest toàn kho trước khi gộp. Năm cổng chất lượng (mục A.2). Bảng tiến độ trong README cập nhật theo ngày | 29 PR đã gộp trên 30 PR; `.github/pull_request_template.md`; README mục 6 |
| Giải quyết và ra quyết định | Quy ước chung (cách đặt tên, hàm bị cấm, cách tính tỷ lệ tham gia) do nhóm trưởng chốt và ghi vào file. Quyết định kỹ thuật của một bài do người làm chốt ở bước hướng giải và ghi vào spec. Thay đổi quy trình ảnh hưởng cả nhóm được ghi lại kèm lý do | `flow/RULES.md`; spec từng chương (ví dụ Chương 6 chọn `scipy.special` để lấy phân vị); Bảng 8 |
| Thu thập và xử lý thông tin | Mỗi lần dùng AI ghi một mục vào nhật ký prompt; bảng thống kê đầu nhật ký là nguồn của Bảng 21. Phản biện ghi vào PR hoặc issue. Hồ sơ bài có cột đối chiếu slide | `PROMPT_LOG.md` (43 mục); issue #22 (phản biện Chương 3) |
| Phối hợp và tăng cam kết | Chương sau dùng lại hàm tự cài của chương trước thay vì thư viện: `cholesky` (Ch2) ở Ch4, Ch6; `inverse_gj` (Ch1) ở Ch5, Ch6, C1; `gradient_descent` (Ch5) ở C1 và test Ch6; `normal_ppf` (Ch4) ở Ch6, C1. Tỷ lệ tham gia tính theo commit, PR và phần việc thực tế | `from mlmath.chN import …` trong `mlmath/`; `phan-cong/README.md` |
| Đàm phán và giải quyết xung đột | Xung đột mã giải quyết bằng commit merge, có PR riêng để gỡ. Khi một chương trễ, thành viên khác làm thay, ghi đúng tên người làm thật; hai bên xác nhận với nhóm trưởng | PR #17, #19 (gỡ dấu xung đột); PR #27 (khôi phục file); PROMPT_LOG [C2-02], [C2-03] |

Hai sự cố cho thấy cách nhóm xử lý khi quy trình bị phá vỡ. Sự cố thứ nhất xảy ra ngày 10/12/2026: một lần merge đẩy
thẳng lên main (commit 38c8cae) đã xoá README.md, PROMPT_LOG.md và file báo cáo. Nhờ mọi thay đổi trước đó đều có
lịch sử, Anh Hoàng lấy lại đúng ba file này từ commit ngay trước lần merge (a207058) trong PR #27 mà không làm mất
phần mã Chương 4, Chương 6 vừa đẩy lên. Sự cố thứ hai là Chương 4 và Chương 6 bị trễ: trong lần rà soát ngày 09/12 hai chương
này chưa có commit nào. Anh Hoàng viết test, hồ sơ bài và mục B.4, B.6, còn mã vẫn là của người phụ trách; Anh Hoàng và
Thái Tuấn đều xác nhận với nhóm trưởng. Mỗi hồ sơ làm thay đều ghi "làm thay (phân công gốc: Thái Tuấn)", nhật ký prompt ghi đúng người làm, và tỷ lệ
tham gia được tính theo các bằng chứng đó.

Theo nhóm em, điểm làm được nhất của cách tổ chức này là mọi việc đều để lại dấu vết trong kho mã, nên khi có sự cố
nhóm biết ngay ai làm gì và lấy lại được bản cũ. Cách này có hai hạn chế. Thứ nhất, kho mã để chế độ riêng tư trên gói
miễn phí nên không bật được luật bảo vệ nhánh main; luật "chỉ gộp qua PR" chỉ dựa vào tự giác, và sự cố ngày 10/12
xảy ra đúng ở chỗ này. Thứ hai, chia việc theo chương làm hai chương dồn vào một người; bảng tiến độ chỉ cập nhật khi
có người mở PR, nên một chương không có commit nào bị phát hiện muộn, chỉ vài ngày trước hạn nộp. Nếu làm lại,
nhóm em sẽ đặt mốc kiểm tra giữa kỳ cho mỗi chương (ít nhất spec và test phải có trên main) thay vì chỉ đặt hạn cuối.
