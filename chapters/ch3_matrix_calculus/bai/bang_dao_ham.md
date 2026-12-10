# Bảng đạo hàm 10 hàm (gồm đề mẫu 4)

**Chương:** 3 · **Loại:** cài đặt bắt buộc + đề mẫu
**Người làm:** Quốc Trí (phamquoctri-vsc) · **Người phản biện:** (điền) · **Công cụ AI:** Claude Sonnet 5.5 (giao diện claude.ai, ghi theo thông tin phiên bản hiển thị trong cuộc trò chuyện; nếu bạn đã đổi model giữa chừng, sửa lại cho đúng) · **Mã prompt:** [Ch3-03], [Ch3-04]

> **Lưu ý hồ sơ (bổ sung 04/12/2026):** hồ sơ này được dựng lại từ `spec.md`, mã, test và script hiện có; mục 2–3 **không phải transcript nguyên văn** của lúc làm. Mã `mlmath/ch3.py` được sinh bằng Claude trước khi viết test và spec, nên đáp án ở mục 3 được hệ thống hóa **sau** khi code đã tồn tại, không phải chốt trước code như GATE 2 yêu cầu. Người làm cần đối chiếu bài giảng gốc và xác nhận phần hiểu mã bằng lời của mình (mục 5).

## 1. Đề bài
Cài đặt công thức giải tích cho ≥ 8 hàm (aᵀx, Ax, xᵀAx, ‖Ax−b‖², tr(AX), tr(XᵀAX), aᵀXb, ‖X‖_F², det X), kiểm tra tất cả bằng đạo hàm số, gom thành bảng có test tự động. Đề mẫu 4: ∇‖Ax−b‖² = 2Aᵀ(Ax−b) và ∇‖X‖_F² = 2X.

## 2. AI phân tích bài toán (template T0) · GATE 1
**Prompt:** xem [Ch3-03], [Ch3-04] trong PROMPT_LOG.md

**AI trả lời (tóm tắt các ý chính):** *(dựng lại)*
- Dạng toán / kiến thức: Đạo hàm theo vector và theo ma trận.
- Đại lượng, ký hiệu, shape: a,b,x shape (n,); A,B,C,X shape (n,n); gradient theo X cùng shape với X.
- Mô hình / công thức: aᵀx→a · Ax→A (Jacobian) · xᵀAx→(A+Aᵀ)x · ‖Ax−b‖²→2Aᵀ(Ax−b) · tr(AX)→Aᵀ · tr(XᵀAX)→(A+Aᵀ)X · aᵀXb→abᵀ · ‖X‖_F²→2X · det X→ma trận phụ hợp (= det(X)·X⁻ᵀ khi khả nghịch) · ‖AXB−C‖²_F→2Aᵀ(AXB−C)Bᵀ.
- Giả định, điểm đặc biệt của đề: A không đối xứng (rủi ro R1); quy ước gradient cùng shape với biến.

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide số mấy) |
|---|---|---|---|
| aᵀx → a; xᵀAx → (A + Aᵀ)x; ‖Ax − b‖² → 2Aᵀ(Ax − b) | như trên | Đúng | 3.6.1, 3.6.3, 3.6.4 (tr. 10–11); bảng tr. 14 |
| Ax → A (Jacobian) | như trên | Đúng, khác quy ước | 3.6.2 (tr. 10) ghi ∇(Ax) = Aᵀ theo quy ước gradient của slide |
| tr(AX) → Aᵀ; tr(XᵀAX) → (A + Aᵀ)X; aᵀXb → abᵀ; ‖X‖²_F → 2X | như trên | Đúng | 3.6.6–3.6.9 (tr. 11–13); bảng tr. 14 |
| det X → ma trận phụ hợp (= det X·X⁻ᵀ khi khả nghịch) | như trên | Đúng; slide sai | 3.6.10 (tr. 13) và bảng tr. 14 ghi (det X)·X⁻¹ và ghi ∇det X = 0 khi det X = 0. Kiểm bằng số: với X = [[2,1,0],[0,3,1],[1,0,1]] gradient số khớp det X·X⁻ᵀ (sai số 1e-10) nhưng lệch det X·X⁻¹ tới 4; với X = [[1,2,3],[4,5,6],[7,8,9]] (det = 0) gradient số có phần tử lớn tới 12, không bằng 0 |
| ‖AXB − C‖²_F → 2Aᵀ(AXB − C)Bᵀ | như trên | Đúng | slide chỉ có ‖AX − B‖²_F → 2Aᵀ(AX − B) (3.6.11, tr. 13); dạng AXB − C suy từ quy tắc chuỗi (3.13, tr. 9) |
| Shape / quy ước | gradient shape (n,), Jacobian shape (m, n) | Khác quy ước | Slide định nghĩa ∇f của f: Rᵐ → Rⁿ là ma trận m×n với phần tử ∂fⱼ/∂xᵢ (3.9, tr. 8), tức là Jacobian của nhóm chuyển vị. Hai cách cho cùng nội dung; khi so với slide phải chuyển vị |

*Cột đối chiếu do Anh Hoàng điền thay ngày 10/12/2026 theo slide `Math_for_ML_chapter3_4.pdf` (số trang của file PDF), PROMPT_LOG [C2-03]; Quốc Trí kiểm lại khi qua GATE 1.*

**Phân tích đã chốt:** như mục "AI trả lời" ở trên, sau khi người làm đối chiếu bài giảng.

## 3. Hướng giải (template T0b) · GATE 2
**Các bước giải:**
1. Viết từng công thức giải tích trong `mlmath/ch3.py`.
2. So với `numerical_gradient`/`numerical_jacobian`/`numerical_matrix_gradient`.
3. Kiểm chứng giá trị tính tay trên ví dụ nhỏ.
4. Kiểm tra đáp án sai hay gặp (2Ax; det·X⁻¹ quên chuyển vị) bị test bắt.

**Hàm cần tự cài:** 10 hàm `grad_*`/`jac_linear_map` trong `mlmath/ch3.py`; dùng `ch3._det` (khử Gauss) cho định thức con. Có thể thay bằng hàm định thức của `mlmath.ch1`.
**Thư viện:** được dùng `numpy` (phép toán phần tử, `np.sum`, `np.sqrt`…) · bị cấm `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` trong phần cài đặt (RULES §4).

**Spec chốt:** xem `chapters/ch3_matrix_calculus/spec.md`.

**Đáp án đối chiếu (hệ thống hóa sau khi có code, xem lưu ý đầu hồ sơ):**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | A=[[1,2],[3,4]], x=(1,1) | ∇xᵀAx = (7,13) | 1e-12 |
| 2 | Tính tay | X=[[1,2],[3,4]] | ∇det X = [[4,−3],[−2,1]] | 1e-12 |
| 3 | Tính tay | A=B=I, C=0 | ∇‖AXB−C‖² = 2X | 1e-12 |
| 4 | Đạo hàm số | mọi hàm, seed 1 | rel < 1e-6 (det < 1e-5) | — |
| 5 | Biên | X suy biến [[1,2],[2,4]]; X 1×1; shape sai | [[4,−2],[−2,1]]; [[1]]; ValueError | — |

## 4. Code (template T1)
- Hàm: `mlmath/ch3.py` (bản đầu: commit ee39b4d; bản sửa `grad_det`: điền hash)
- Script giải bài: `chapters/ch3_matrix_calculus/bai/bang_dao_ham.py`
- AI có sai lệch so với hướng giải không? Có: `grad_det` ban đầu dùng `np.linalg` (xem mục 8).

## 5. Hiểu code · GATE 3
Bản nháp: ∇xᵀAx có hai số hạng vì x xuất hiện ở cả hai vị trí (đạo hàm theo vị trí trái cho Ax, theo vị trí phải cho Aᵀx), nên khi A không đối xứng là (A+Aᵀ)x chứ không phải 2Ax. `grad_det` dùng ma trận phụ hợp thay cho det(X)·X⁻ᵀ vì công thức này còn đúng khi X suy biến và không cần nghịch đảo.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch3_matrix_calculus/bai/bang_dao_ham.py`:
```text
hàm           sai số tương đối (giải tích vs số)
aᵀx           4.36e-12
Ax (Jacobian) 7.15e-12
xᵀAx          7.13e-12
‖Ax−b‖²       2.30e-11
tr(AX)        9.50e-12
tr(XᵀAX)      1.70e-11
aᵀXb          7.43e-12
‖X‖_F²        2.29e-11
det X         1.23e-11
‖AXB−C‖²_F    2.43e-11
sai số nếu dùng '2Ax' cho xᵀAx: 6.40e-01 (phải lớn)
```

**Diễn giải:** Các công thức này là nền của gradient loss hồi quy (bài tự đặt) và của gradient descent ở Ch5.

## 7. Test kết quả · GATE 4
- File: `chapters/ch3_matrix_calculus/tests/`
- `test_ch3_derivative_table.py::test_1_…` đến `test_10_composite`, `test_known_wrong_answers_are_rejected`
- `test_ch3_hand_values.py::test_hand_*`, `test_det_gradient_singular_matrix`, `test_det_gradient_n1`, `test_shape_errors_raise_valueerror`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một test ở trên.
- Kết quả `pytest` (toàn repo, 04/12/2026): `200 passed`

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| `grad_det` dùng `np.linalg.det` và `np.linalg.inv` | Đối chiếu `flow/RULES.md` §4 (bảng: `np.linalg.*` chỉ làm oracle trong test); test tĩnh `ast` xác nhận | Dùng thư viện bị cấm khi cài đặt (AI không biết quy tắc nhóm) | Bước 4 Code | Đổi sang công thức ma trận phụ hợp với `_det` tự cài; thêm `test_ch3_no_forbidden.py` |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào** của quy trình (phân tích / hướng giải / code)? Công thức toán đúng ngay lần đầu; chỗ sai nằm ở bước **code**, vì AI chưa biết quy tắc nhóm (RULES §4: `np.linalg.*` chỉ làm oracle) và tên hàm theo khung nhóm. Xem [Ch3-03].
- Prompt nào hiệu quả, prompt nào không? Hiệu quả: dán nguyên `RULES.md`, `spec_template.md`, `checklist.md` của nhóm vào prompt rồi yêu cầu sửa theo ([Ch3-04]). Kém hiệu quả: yêu cầu "làm hết" khi chưa đưa quy tắc nhóm ([Ch3-02], [Ch3-03]).
- Nếu bảo AI “giải bài này” ngay từ đầu thì sẽ bỏ sót điều gì? Đã xảy ra: bỏ sót quy tắc §4, quy ước tên hàm của nhóm, test tĩnh `ast`, và thứ tự phân tích → hướng giải → code (GATE 1, 2).
- Cần thêm quy tắc vào RULES.md không? Có, đã thêm vào `flow/RULES.md` mục 7: luôn dán RULES vào đầu phiên và chạy test `ast` cho mọi hàm tự cài.
