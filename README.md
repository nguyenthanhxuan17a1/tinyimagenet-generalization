# Ảnh hưởng của kiến trúc và regularization lên khả năng tổng quát hoá trên Tiny ImageNet

Bài tập lớn học phần Học sâu, Khoa Khoa học Ứng dụng, Trường Đại học Kinh tế - Kỹ thuật Công nghiệp.
Giảng viên hướng dẫn: Trần Quốc Hưng.

| Thành viên | MSSV | Phụ trách |
|---|---|---|
| Nguyễn Xuân Huy | 23174600019 | Phần 1: dữ liệu, pilot learning rate, hai baseline |
| Nguyễn Thanh Xuân | 23174600025 | Phần 2: độ sâu và residual connection (Q1) |
| Lê Danh Quân | 23174600029 | Phần 3: thiết kế giai thừa 2 × 2 (Q2) |
| Trần Minh Quang | 23174600065 | Phần 4: ablation, kiểm định thống kê, phân tích lỗi |

## Câu hỏi nghiên cứu

- Q1: residual connection giúp quá trình tối ưu như thế nào khi tăng độ sâu mạng?
- Q2: data augmentation và regularization đóng góp bao nhiêu vào khả năng tổng quát hoá?

## Kết quả chính

Top-1 trên eval_holdout, trung bình 3 seed.

| Kết quả | Giá trị |
|---|---|
| Baseline TinyResidual-18, không augmentation, không weight decay | 42,39% |
| D = 34: TinyResidual hơn TinyPlain | +8,19 điểm (p = 0,007) |
| Tác động chính của augmentation | +11,16 điểm |
| Tác động chính của weight decay | +5,18 điểm |
| Tương tác augmentation × weight decay | +1,65 điểm |
| Tổ hợp đầy đủ (augmentation, weight decay, label smoothing, dropout) | 59,50 ± 0,07% |

Phân tích đầy đủ nằm trong `bao_cao/`.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `bao_cao/` | Báo cáo (.docx, .pdf) |
| `notebooks/` | Notebook Kaggle của từng phần, tải từ bản đã chạy nên giữ nguyên output |
| `src/` | `tiny_study.py` (dữ liệu, mô hình, huấn luyện, chấm điểm), script của Phần 1 (`buoc1`–`buoc5`) và Phần 2 (`xuan1`–`xuan3`) |
| `ket_qua/phan1_huy/` | Log 6 run baseline ở D = 18, bảng và hình baseline, kết quả sanity check và kiểm tra dữ liệu |
| `ket_qua/phan2_xuan/` | Log khảo sát độ sâu, đo gradient, bảng tổng hợp |
| `ket_qua/phan3_quan/` | Log thiết kế 2 × 2, bảng tác động chính và tương tác |
| `ket_qua/phan4_quang/` | Log của cả 41 thư mục chạy kèm `holdout_metrics.json`, ablation, phân tích lỗi |
| `demo/` | Trang web chạy mô hình tốt nhất ngay trong trình duyệt |

Mỗi thư mục run trong `logs/` gồm `config.json` (siêu tham số), `history.json` (chỉ số theo từng epoch)
và, nếu đã chấm, `holdout_metrics.json` (top-1, top-5, cross-entropy, macro-F1 trên eval_holdout).

## Demo

Thư mục `demo/` chạy TinyResidual-18 dùng tổ hợp đầy đủ (seed 17, top-1 59,43% trên eval_holdout) bằng JavaScript ngay trên trình duyệt, không cần GPU hay máy chủ suy luận. Chọn một trong 16 ảnh val mẫu hoặc tải ảnh lên để xem top-5 kèm tên lớp tiếng Anh và tiếng Việt.

```bash
cd demo
python -m http.server 8000
# mở http://localhost:8000
```

## Môi trường và cách chạy lại

- Kaggle, GPU Tesla T4, PyTorch 2.11.0+cu128.
- Dữ liệu: Kaggle `akash2sharma/tiny-imagenet`.
- Cấu hình chung: SGD momentum 0,9, learning rate 0,1, lịch cosine, 60 epoch, batch 128, seed 17/29/43, split_seed 2026.
- Tổng cộng 38 lần huấn luyện độc lập, 80,9 giờ GPU.

Để chạy lại: mở notebook trong `notebooks/` trên Kaggle, gắn bộ dữ liệu trên, bật GPU rồi chọn Save & Run All.

## Ghi chú

- Notebook Phần 2 tổng hợp 2 seed (17, 29) ở D = 34; hai run seed 43 ở D = 34 do Phần 4 chạy.
  Số liệu trong báo cáo tính trên đủ 3 seed.
- Ba thư mục `abl_base_A1R1_D18_*` trùng với cấu hình `residual_D18_A1_R1_*` của Phần 3 nên không tính là lần huấn luyện riêng.
- Checkpoint `.pt` (hơn 1 GB) không đưa lên repo vì giới hạn dung lượng của GitHub.
