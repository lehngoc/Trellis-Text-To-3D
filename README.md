# Trellis-Text-To-3D

Đồ án môn Đồ họa máy tính — **Đồ án 4.2: Xây dựng ứng dụng tạo đối tượng 3D từ câu mô tả**.

Repo cài đặt lại mô hình **TRELLIS** (Xiang et al., *Structured 3D Latents for Scalable and Versatile 3D Generation*, CVPR 2025) để sinh đối tượng 3D từ một câu mô tả tiếng Anh, và xây trên đó một **ứng dụng phác thảo ý tưởng thiết kế nội thất** (`app.py`): chọn loại đồ vật, phong cách, vật liệu, màu sắc, sinh nhiều biến thể 3D rồi xếp các món vào một căn phòng có tỉ lệ thật. Tài liệu chi tiết nằm trong [`docs/`](docs/): [lý thuyết và mã nguồn](docs/LY_THUYET_VA_MA_NGUON.md), [mô tả module](docs/MO_TA_MODULE.md), [hướng dẫn sử dụng](docs/HUONG_DAN_SU_DUNG.md).

Mỗi câu mô tả cho ra:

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

## Ứng dụng phác thảo nội thất

```bash
pip install -r requirements-app.txt      # gradio, trimesh, scipy (nếu máy chưa có)
source scripts/install_offline.sh        # hoặc đặt TRELLIS_MODEL / TRELLIS_TEXT_COND_MODEL như ở mục "Cách chạy"
python app.py --port 7860                # thêm --share để có liên kết công khai tạm thời
python tests/test_app_local.py           # test phần không cần GPU (prompt, bố cục phòng)
```

- Tab **Tạo đồ nội thất**: 20 loại đồ vật, 8 phong cách, 10 vật liệu, 15 màu và ô chi tiết thêm được ghép thành prompt tiếng Anh (`A Scandinavian green armchair made of oak wood, velvet cushion.`); sinh 1-4 biến thể, xem GLB và video xoay, tải `.glb`.
- Tab **Phòng thử**: mỗi món được chuẩn hóa về kích thước thật (mét), tự xếp theo quy tắc cố định (ghế/tủ sát tường, bàn cà phê cách sofa 0,45 m, đèn cạnh sofa, thảm dưới nhóm sofa, đồ trang trí ở góc), có thể sửa kích thước/xoay/vị trí trong bảng; xuất `room.glb`.

| Giao diện | Biến thể và trình xem GLB | Phòng thử |
|---|---|---|
| ![](assets/app/01_ui.jpg) | ![](assets/app/03_selected.jpg) | ![](assets/app/04_room.jpg) |

Ảnh bên phải là bố cục trước khi đổi quy tắc xếp (bàn cà phê đứng cạnh sofa); bố cục hiện tại (ghế sát tường, đèn cạnh sofa) trong trình xem GLB:

![](assets/app/05_room_layout_rule.jpg)

Mẫu GLB sinh ra bởi app nằm ở [`data/samples/`](data/samples/) (`sofa_v1.glb`, `lamp_v1.glb`, `room.glb`).

## Cấu trúc thư mục

```
run_trellis.py            # sinh 3D từ prompts.txt: GLB/PLY/video/preview
run_experiment.py         # sinh 3D theo lô + CLIP score; E1-E7 (--via-image, --save-views, --views-cams, --ids-file)
app.py                    # ứng dụng Gradio phác thảo nội thất
illustrate_stages.py      # ảnh minh họa từng công đoạn pipeline + đếm tham số
prepare_gt.py, fd_eval.py # ảnh thật Toys4K + tính FD/KD-DINOv2 (E7)
prompts.txt               # 8 câu mô tả mẫu
trellis/                  # mã nguồn TRELLIS của Microsoft (MIT, xem trellis/LICENSE), có vài chỉnh sửa nhỏ
stubs/                    # module thay thế cho kaolin và rembg (xem phần "Chỉnh sửa")
scripts/                  # build_bundle.sh, install_offline.sh (+ _e4, _fd), build_fd_data.sh, run_fd.sh
data/                     # toys4k_eval.csv (3.180 caption), toys4k_sha.csv, prompts_e5.txt, prompts_e6.txt, samples/
tests/test_app_local.py   # test CPU cho app.py
docs/                     # tài liệu (lý thuyết, mô tả module, hướng dẫn)
assets/                   # samples/ (kết quả mẫu), stages/ (minh họa công đoạn), app/ (giao diện), fd/ (so sánh với ảnh thật)
requirements*.txt         # gói pip (requirements.kaggle.txt: phiên bản đã dùng; -app, -e4: bổ sung)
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
TRELLIS_SHARED_MODELS=bundle/models/shared \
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

## Thí nghiệm đánh giá

`run_experiment.py` sinh 3D theo lô và tính **CLIP score** theo giao thức của paper (Phụ lục C.1(c): 8 góc nhìn, yaw cách 45°, pitch 30°, bán kính 2, FoV 40°; cosine giữa đặc trưng CLIP của ảnh và câu mô tả, ×100).

| Thí nghiệm | Lệnh (sau `source scripts/install_offline.sh`) |
|---|---|
| E1: xlarge trên 3.180 caption Toys4K | `python run_experiment.py --toys4k data/toys4k_eval.csv --model xlarge --tag e1_xlarge` |
| E2: so sánh kích thước mô hình | `... --model base --tag e2_base`, `... --model large --tag e2_large` |
| E3: số bước / CFG (100 caption) | `... --subset 500 --n 100 --steps 10 --tag e3_s10`, `... --cfg 3 --tag e3_c3`, ... |
| E4: Text → Image (SDXL) → 3D | `source scripts/install_offline_e4.sh && python run_experiment.py --via-image --toys4k data/toys4k_eval.csv --subset 500 --tag e4_via_image` |
| E5: định tính theo nhóm prompt | `python run_experiment.py --prompts data/prompts_e5.txt --seeds 1,2,3,4 --save-assets 1000 --tag e5` |
| E6: prompt nội thất theo nhóm | `python run_experiment.py --prompts data/prompts_e6.txt --seeds 1,2,3,4 --save-assets 1000 --tag e6` |
| E7: FD/KD-DINOv2 so với ảnh thật (1.250 vật thể × 3 mô hình) | `bash scripts/build_fd_data.sh` (internet), rồi `source scripts/install_offline_fd.sh && bash scripts/run_fd.sh` |

`data/toys4k_eval.csv`: 3.180 vật thể Toys4K có caption (từ `JeffreyXiang/TRELLIS-500K`), mỗi vật thể một caption chọn cố định (seed 0). Kết quả: `<out>/<tag>/results.jsonl`, `summary.json`, `thumbs/`.

### Kết quả (RTX PRO 6000, mỗi caption một seed)

| Thí nghiệm | Kết quả | Paper |
|---|---|---|
| E1: TRELLIS-text-xlarge, 3.180 caption Toys4K | CLIP **26,18 ± 0,12**; 3,6 s/mẫu; 9,7 GB VRAM | 26,70 |
| E2: base / large / xlarge, 3.180 caption | 26,20 / **26,41** / 26,18; 1,2 / 2,4 / 3,6 s; 5,4 / 7,5 / 9,7 GB | 26,47 / 26,60 / 26,70 |
| E3: 10 / 25 / 50 bước (100 caption) | 25,68 / 25,78 / 25,91 (khác biệt không có ý nghĩa); 1,5 / 3,6 / 7,3 s | — |
| E3: CFG 3 / 5 / 7,5 / 10 (100 caption) | 25,22 / 25,67 / 25,78 / 26,25 | — |
| E4: Text → SDXL → TRELLIS-image (500 caption) | 26,99 so với 26,27 (text → 3D trực tiếp, cùng caption): **+0,71 ± 0,27**; 22 GB VRAM | — |
| E5: 40 prompt × 4 seed theo nhóm | tốt nhất: thuộc tính màu/vật liệu (29,1); kém nhất: chữ/chi tiết nhỏ (22,7), nhiều vật thể (23,3) | — |
| E6: 40 prompt nội thất × 4 seed (xlarge) | CLIP **26,86** [25,93; 27,78]; theo nhóm: seating 29,3 · color 28,8 · tables 28,0 · lighting 27,6 · material 27,0 · style 25,3 · decor 25,3 · storage 23,5 | — |
| E7: FD-DINOv2 ↓ (1.250 vật thể, 4 góc khớp ảnh thật) base / large / xlarge | **339,0 / 279,1 / 272,5** (±8); KD×100: 13,4 / 6,7 / 5,8; CLIP 4 góc: 26,31 / 26,59 / 26,32 (ảnh thật: 26,37) | 265,3 / 238,6 / 237,5 |

Số tham số (đếm trực tiếp): flow transformer 342,1M / 1.130,8M / 2.048,9M; tổng toàn pipeline (base / large / xlarge) 800,5M / 1.589,2M / 2.507,3M. FD giảm đơn điệu theo kích thước như paper, bước nhảy chính ở base → large; CLIP đã bão hòa nên không phân biệt được ba mô hình (xem ảnh ở cuối mục này).

Nhận xét E6 (chi tiết trong `docs/` và báo cáo): màu sắc đúng 20/20 mẫu và vật liệu có kết cấu (mây, marble, gỗ) nhận ra rõ; kính/gương bị đục và số lượng ("hai ngăn kéo") chỉ đúng một phần; CLIP chênh tới 7,5 điểm giữa các phong cách dù hình dạng armchair gần như giống nhau, nên **CLIP chỉ nên dùng để loại seed hỏng, không phản ánh thuộc tính thiết kế**. Prompt quyết định khoảng 72% phương sai; chọn tốt nhất trong 4 seed tăng thêm ≈ +1,5 điểm, nên app cho sinh nhiều biến thể. T4 16 GB hết bộ nhớ ở 43/160 mẫu (khoảng 1 triệu Gaussian); RTX PRO 6000 chạy các mẫu đó trong 6,7 s/mẫu.

± là khoảng tin cậy 95%. Paper không ghi rõ biến thể CLIP và cách chọn caption, nên con số tái hiện chỉ so được về bậc. Quan sát định tính: mô hình bỏ qua quan hệ không gian ("a red cube on top of a blue sphere" cho ra quả cầu nằm trên khối lập phương ở cả 4 seed) mà CLIP score vẫn chấm cao; nhiều vật thể dễ bị trộn thành một; đếm số lượng và chữ không chính xác.

### Hình minh họa

Các công đoạn của pipeline (giai đoạn 1: cấu trúc thưa; giai đoạn 2: latent có cấu trúc; ba decoder), xlarge, seed 1, 25 bước, sinh bởi `illustrate_stages.py`:

![](assets/stages/stages_avocado_chair.png)

Thêm 3 ảnh trong [`assets/stages/`](assets/stages/). So sánh ảnh thật Toys4K (hàng 1) với base / large / xlarge ở cùng camera, một vật thể mỗi ảnh ([`assets/fd/`](assets/fd/); `airplane_014` thiếu một góc ảnh thật):

![](assets/fd/fd_compare_airplane_003.jpg)

### Dữ liệu mẫu

[`data/samples/`](data/samples/): 3 vật thể Toys4K (`airplane_003`, `airplane_008`, `airplane_014`) với ảnh render thật và caption trong `toys4k_samples.csv`, cùng GLB sinh bởi app. Toàn bộ ảnh render Toys4K lấy từ dataset Hugging Face [`chenzhaiyu/toys4k`](https://huggingface.co/datasets/chenzhaiyu/toys4k) (`prepare_gt.py` tải tự động).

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
