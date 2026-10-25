# Trellis-Text-To-3D

Đồ án môn Đồ họa máy tính — **Đồ án 4.2: Xây dựng ứng dụng tạo đối tượng 3D từ câu mô tả**.

Repo cài đặt lại mô hình **TRELLIS** (Xiang et al., *Structured 3D Latents for Scalable and Versatile 3D Generation*, CVPR 2025) để sinh đối tượng 3D từ một câu mô tả tiếng Anh. Mỗi câu mô tả cho ra:

- `model.glb`: lưới tam giác (mesh) có texture, mở được bằng Blender, Windows 3D Viewer, three.js…
- `gaussian.ply`: biểu diễn 3D Gaussian.
- `gaussian_color.mp4`, `mesh_normal.mp4`: video xoay quanh vật thể (màu và pháp tuyến).
- `preview.png`: 4 góc nhìn (hàng trên: màu từ Gaussian, hàng dưới: pháp tuyến của mesh).

## Kết quả mẫu

Mô hình `microsoft/TRELLIS-text-xlarge`, seed 1, 25 bước lấy mẫu cho mỗi giai đoạn, GPU NVIDIA RTX PRO 6000 (Kaggle).

| Câu mô tả | Kết quả |
|---|---|
| A chair looking like a avocado. | ![](assets/samples/00_a_chair_looking_like_a_avocado.png) |
| A wooden horse-drawn carriage with large spoked wheels. | ![](assets/samples/01_a_wooden_horse_drawn_carriage_with_large.png) |
| A futuristic spaceship with sleek silver wings. | ![](assets/samples/02_a_futuristic_spaceship_with_sleek_silver.png) |
| A red sports car with black tires. | ![](assets/samples/03_a_red_sports_car_with_black_tires.png) |
| A cute cartoon cat sitting on a cushion. | ![](assets/samples/04_a_cute_cartoon_cat_sitting_on_a_cushion.png) |
| A medieval stone castle tower with a wooden door. | ![](assets/samples/05_a_medieval_stone_castle_tower_with_a_woo.png) |
| A small potted cactus in a terracotta pot. | ![](assets/samples/06_a_small_potted_cactus_in_a_terracotta_po.png) |
| A vintage brass telescope on a wooden tripod. | ![](assets/samples/07_a_vintage_brass_telescope_on_a_wooden_tr.png) |

Thời gian trên RTX PRO 6000 (chi tiết trong [`assets/samples/summary.json`](assets/samples/summary.json)): nạp mô hình khoảng 2 phút, sinh 3D 3–9 giây mỗi câu, xuất GLB 6–12 giây, bộ nhớ GPU đỉnh khoảng 11–12 GB.

## Cấu trúc thư mục

```
run_trellis.py            # chương trình chính: đọc prompts.txt, sinh 3D, xuất GLB/PLY/video/preview
prompts.txt               # danh sách câu mô tả, mỗi dòng một câu
trellis/                  # mã nguồn TRELLIS của Microsoft (MIT, xem trellis/LICENSE), có vài chỉnh sửa nhỏ
stubs/                    # module thay thế cho kaolin và rembg (xem phần "Chỉnh sửa")
scripts/build_bundle.sh   # biên dịch CUDA extension + tải trọng số mô hình (cần internet)
scripts/install_offline.sh# cài bundle trên máy không có internet
requirements.txt          # gói pip cần thêm vào môi trường Kaggle GPU
requirements.kaggle.txt   # phiên bản chính xác đã dùng khi chạy
assets/samples/           # ảnh kết quả mẫu
```

## Môi trường đã kiểm chứng

| Thành phần | Phiên bản |
|---|---|
| Image | Kaggle GPU image `gcr.io/kaggle-gpu-images/python@sha256:9a6bcfda…` |
| Python / PyTorch / CUDA | 3.13 / 2.11.0+cu128 / 12.8 |
| GPU | NVIDIA RTX PRO 6000 Blackwell (sm_120). Bản build cũng nhắm sm_75 (T4). |
| Attention / sparse conv | xformers 0.0.35 / spconv-cu126 2.3.8 |
| Rasterizer | nvdiffrast 0.4.0, diff-gaussian-rasterization (mip-splatting), tự biên dịch |

Cần GPU NVIDIA khoảng 16 GB VRAM trở lên và Linux.

## Cách chạy

### Cách 1: máy Linux có GPU và internet

```bash
pip install -r requirements.txt
BUNDLE_DIR=./bundle bash scripts/build_bundle.sh      # build extension vào bundle/wheels, tải mô hình vào bundle/models
pip install --no-index --no-deps --find-links bundle/wheels utils3d nvdiffrast diff_gaussian_rasterization
TRELLIS_MODEL=bundle/models/TRELLIS-text-xlarge \
TRELLIS_TEXT_COND_MODEL=bundle/models/clip-vit-large-patch14 \
python run_trellis.py --prompts prompts.txt --out outputs
```

Có thể bỏ qua bước tải bundle: `python run_trellis.py` sẽ tự tải `microsoft/TRELLIS-text-xlarge` từ Hugging Face (vẫn cần cài các extension).

Tùy chọn hay dùng: `--limit N` (chỉ chạy N câu đầu), `--seed`, `--steps`, `--texture 2048`, `--no-video`.

### Cách 2: Kaggle (GPU RTX PRO 6000 thường tắt internet)

1. **Kernel setup** (bật internet, T4): cài `requirements.txt` vào thư mục wheels rồi chạy `scripts/build_bundle.sh`. Output của kernel (`wheels/`, `models/`) là bundle.
2. **Kernel chính** (tắt internet, RTX PRO 6000): gắn output của kernel setup làm input, cài `requirements.kaggle.txt` từ `wheels/` bằng `pip install --no-index`, rồi chạy

   ```bash
   source scripts/install_offline.sh && python run_trellis.py
   ```

Lưu ý: Kaggle bỏ symlink khi lưu output kernel, nên mô hình được tải dạng file thường (`snapshot_download(local_dir=...)`) chứ không dùng cache của Hugging Face.

## Chỉnh sửa so với TRELLIS gốc

Mã trong `trellis/` lấy từ [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS). Các chỉnh sửa:

- `trellis/pipelines/trellis_text_to_3d.py`: `open3d` thành tùy chọn (chỉ dùng cho `run_variant`); biến môi trường `TRELLIS_TEXT_COND_MODEL` cho phép nạp CLIP text encoder từ thư mục local.
- Bỏ các thư mục ví dụ/ảnh của FlexiCubes (không dùng khi suy luận).
- `stubs/kaolin`: TRELLIS chỉ dùng `kaolin.utils.testing.check_tensor` (kiểm tra kích thước tensor), mà kaolin không có bản cho PyTorch 2.11 / Python 3.13, nên thay bằng hàm tương đương.
- `stubs/rembg`: chỉ pipeline image-to-3D dùng (tách nền ảnh); text-to-3D không gọi tới.
- `run_trellis.py` đặt `CUMM_DISABLE_JIT=1`, `SPCONV_DISABLE_JIT=1` để spconv dùng bản biên dịch sẵn thay vì tự biên dịch lại khi import.

## Trích dẫn

```bibtex
@inproceedings{xiang2025structured,
  title     = {Structured 3D Latents for Scalable and Versatile 3D Generation},
  author    = {Xiang, Jianfeng and Lv, Zelong and Xu, Sicheng and Deng, Yu and Wang, Ruicheng and Zhang, Bowen and Chen, Dong and Tong, Xin and Yang, Jiaolong},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025}
}
```

Mã TRELLIS © Microsoft Corporation, giấy phép MIT (`trellis/LICENSE`). Trọng số mô hình tải từ Hugging Face theo giấy phép của từng repo mô hình.
