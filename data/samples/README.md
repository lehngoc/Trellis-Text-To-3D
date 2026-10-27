# Dữ liệu mẫu

## Toys4K (ảnh thật)

`toys4k_samples.csv`: 3 vật thể Toys4K (`airplane_003`, `airplane_008`, `airplane_014`) với caption (lấy từ `data/toys4k_eval.csv`) và đường dẫn ảnh render thật trong `toys4k_gt_views/` (`<id>_v<NNN>.png`, RGBA nền trong suốt, góc nhìn trùng với camera dùng khi đánh giá FD, xem `prepare_gt.py`). Ảnh `airplane_014_v014.png` bị thiếu (tải dở), nên vật thể này chỉ có 3 góc.

| id | caption |
|---|---|
| airplane_003 | Purple biplane with black struts, resembling a vibrant toy. |
| airplane_008 | Airplane with blue accents and swept wings. |
| airplane_014 | White biplane with cylindrical fuselage and rectangular wings. |

Toàn bộ ảnh render Toys4K (24 góc mỗi vật thể, kèm `transforms.json`) lấy từ dataset Hugging Face [chenzhaiyu/toys4k](https://huggingface.co/datasets/chenzhaiyu/toys4k) (`prepare_gt.py` tải tự động).
So sánh với kết quả sinh ra của base/large/xlarge: `assets/fd/fd_compare_<id>.jpg`.

## GLB sinh bởi ứng dụng (`app.py`)

| Tệp | Prompt / nội dung |
|---|---|
| `sofa_v1.glb` | sofa sinh bởi `app.py` (biến thể 1, smoke test qua API Gradio) |
| `lamp_v1.glb` | đèn cây sinh bởi `app.py` (cùng lần chạy) |
| `room.glb` | phòng 5 x 4 m ghép từ sofa và đèn ở trên (`compose_room`) |

Mở bằng Blender, Windows 3D Viewer hoặc https://gltf-viewer.donmccurdy.com/ (trục Y hướng lên).
