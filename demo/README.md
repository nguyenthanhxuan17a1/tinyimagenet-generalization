# Demo

Trang web chạy mô hình tốt nhất của nhóm ngay trong trình duyệt: TinyResidual-18 dùng tổ hợp đầy đủ (augmentation, weight decay, label smoothing, dropout), seed 17, checkpoint ở epoch 57. Trên `eval_holdout`, mô hình này đạt top-1 59,43%, top-5 81,47%.

## Chạy

```bash
cd demo
python -m http.server 8000
# mở http://localhost:8000
```

Trang cần chạy qua một máy chủ tĩnh như trên. Mở thẳng `index.html` bằng đường dẫn `file://` thì trình duyệt sẽ chặn việc đọc `weights.bin`.

Chọn một trong 16 ảnh val mẫu hoặc tải ảnh lên. Trang thu ảnh về 64 × 64, chuẩn hoá giống lúc huấn luyện rồi hiện top-5 kèm tên lớp tiếng Anh và tiếng Việt. Với mỗi ảnh mẫu, trang ghi thêm dự đoán của baseline (TinyResidual-18 không regularization, seed 17) để so sánh.

## Các tệp

| Tệp | Nội dung |
|---|---|
| `index.html` | Giao diện |
| `tinynet.js` | Lan truyền xuôi của TinyResidual-18 viết bằng JavaScript (conv 3 × 3, ReLU, kết nối tắt, global average pooling, lớp Linear) |
| `weights.bin` | 2.800.584 trọng số float32, BatchNorm đã gộp vào conv |
| `samples.json` | Tên 200 lớp (tiếng Anh, tiếng Việt) và 16 ảnh val mẫu |
| `xuat_trong_so.py` | Tạo lại `weights.bin` từ `best.pt`, không cần cài PyTorch |

Trên 500 ảnh val, dự đoán của trang trùng 100% với dự đoán của PyTorch.

## Giới hạn

Mô hình chỉ biết 200 lớp của Tiny ImageNet và học trên ảnh 64 × 64. Ảnh chụp ngoài đời, hoặc vật không thuộc 200 lớp (ví dụ con vẹt), thường bị đoán sai.
