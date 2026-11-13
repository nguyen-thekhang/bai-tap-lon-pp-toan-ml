# Mẫu spec cho một hàm

Copy khối dưới vào `chapters/chN/spec.md` (mỗi hàm một mục `##`).

```markdown
## Spec: <tên_hàm>

**Mục tiêu:** <một câu>

**Công thức:** <công thức toán, ký hiệu>

**Đầu vào:**
- `<tham số>`: <kiểu>, shape <...>, dtype <...>, <điều kiện>

**Đầu ra:** <kiểu>, shape <...>, dtype <...>

**Ràng buộc:**
- Chỉ dùng: <...>
- Không dùng: <hàm bị cấm>
- Không sửa mảng đầu vào; có type hint và docstring.

**Raises:**
- `ValueError` khi <...>

**Trường hợp biên:**
1. <...>
2. <...>

**Oracle kiểm chứng:**
1. Tính tay: <ví dụ nhỏ + đáp án>
2. Thư viện: <hàm oracle>
3. Tính chất: <...>

**Definition of Done:** <ngưỡng sai số> trên mọi oracle; test pass; tự giải thích được <điểm mấu chốt>.
```
