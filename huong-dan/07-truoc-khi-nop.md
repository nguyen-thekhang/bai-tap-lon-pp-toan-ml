# 07. Trước khi nộp

> ⚠ Nội bộ. File này bị xoá ở bước cuối cùng (mục 3).

## 1. Tuần 7: rà nội dung

**Mã và test**
- [ ] `gh pr list` trống: mọi PR đã merge hoặc đã đóng
- [ ] Mỗi chương đạt [flow/checklist.md](../flow/checklist.md) mục 3 (đủ cài đặt bắt buộc, đề mẫu, ≥ 2 bài tự đặt)
- [ ] Mọi hàm có test `ast` cấm hàm bị cấm
- [ ] Không còn `TODO` nào chưa xử lý: `git grep -n "TODO"`
- [ ] Không còn `print` gỡ lỗi trong `mlmath/`: `git grep -n "print(" mlmath/`

**Hồ sơ**
- [ ] Mỗi chương có `spec.md`, `tests/`, `prompts.md` (≥ 2 prompt, ≥ 1 AI sai), `analysis.md` (trả lời câu phản biện)
- [ ] `chapters/ch4_probability/selfstudy.md`: tóm lược 1–2 trang + 3–5 câu hỏi tự đặt
- [ ] `PROMPT_LOG.md`: bảng thống kê điền đủ 6 chương; mục nào cũng đủ các dòng
- [ ] Phần C1 (`integration/`) chạy được; Phần C2 và báo cáo PDF nằm trong `docs/`
- [ ] Báo cáo bài tập lớn: đạt checklist trong [08-viet-bao-cao.md](08-viet-bao-cao.md) mục 7, PDF nằm trong
      `docs/bao-cao/`
- [ ] Đã hỏi giảng viên cách hiểu “2 bài VD Chương 5”, cập nhật `chapters/ch5_optimization/spec.md`, bỏ dòng ⚠

**README.md**
- [ ] Tên nhóm, MSSV, username GitHub của cả 5 người
- [ ] Tỷ lệ tham gia (%), tổng bằng 100, cả nhóm đã thống nhất
- [ ] Bảng khai báo công cụ AI đủ mọi công cụ đã dùng
- [ ] Bảng tiến độ cập nhật; link video (nếu làm)

## 2. Kiểm tra trên bản clone sạch (giống máy giảng viên)

Làm ở một thư mục **ngoài** repo đang dùng:

```bash
cd /d/tmp
git clone https://github.com/nguyen-thekhang/bai-tap-lon-pp-toan-ml.git kiem-tra-nop
cd kiem-tra-nop
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
pytest
```

- [ ] `pytest` báo 0 failed, 0 error
- [ ] Không có đường dẫn riêng của máy ai: `git grep -n -e "D:/" -e "C:/Users" -e "C:\\\\Users"`
- [ ] README mở trên GitHub hiển thị đúng, link nào cũng bấm được

Xong thì xoá thư mục `kiem-tra-nop`.

## 3. Xoá thư mục hướng dẫn

Làm như mọi việc khác: nhánh riêng, rồi mở PR.

```bash
git switch main && git pull
git switch -c docs/xoa-huong-dan
git rm -r huong-dan
git rm -r docs/bao-cao/phan      # bản nháp từng người, nếu còn
git grep -n "huong-dan"        # tìm chỗ còn nhắc tới thư mục này
```

`git grep` sẽ chỉ ra các dòng cần sửa tay. Hiện tại có:

- `README.md` mục 5: xoá dòng trỏ tới `huong-dan/`
- `phan-cong/Khang.md` mục Tuần 7–8: dòng nhắc xoá thư mục, tick xong là được, hoặc xoá dòng

Sửa xong:

```bash
git grep -n "huong-dan"        # lần này phải không còn kết quả nào
pytest
git commit -am "docs: xoá hướng dẫn nội bộ trước khi nộp"
git push -u origin docs/xoa-huong-dan
gh pr create --base main --fill
```

Merge PR này là xong.

**Giữ lại**, vì là một phần của quy trình nhóm và có ích cho người chấm:
- `.github/pull_request_template.md`: khung mô tả PR
- `phan-cong/`: bằng chứng phân công, căn cứ tỷ lệ tham gia

**Lưu ý về lịch sử Git:** xoá thư mục chỉ bỏ nó khỏi bản hiện tại. Ai xem lịch sử commit vẫn thấy được. Không cần viết
lại lịch sử: nội dung chỉ là hướng dẫn cách làm việc, không có gì trái quy định. Viết lại lịch sử sẽ đổi mã của mọi
commit, làm hỏng bằng chứng thứ tự “test trước mã” của cả nhóm.

## 4. Nộp

- [ ] **Repo đang private, giảng viên chưa xem được.** Chọn một cách:
  - Mời giảng viên làm collaborator: **Settings → Collaborators → Add people** (cần username GitHub của giảng viên);
  - hoặc chuyển public nếu giảng viên cho phép: **Settings → General → Danger Zone → Change visibility**.
- [ ] *(Nên làm)* Đánh dấu bản nộp, để sau này sửa gì cũng không lẫn với bản đã nộp:
  ```bash
  git switch main && git pull
  git tag -a nop-bai -m "Bản nộp bài tập lớn"
  git push origin nop-bai
  ```
- [ ] Nộp link repo (và file PDF nếu đề yêu cầu nộp riêng) đúng hạn
- [ ] Cả nhóm ôn vấn đáp: ai cũng giải thích được hàm của mình và ít nhất 2 chương khác
