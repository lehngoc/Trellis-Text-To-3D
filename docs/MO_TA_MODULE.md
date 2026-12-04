# Mô tả module của repo

Repo cài đặt lại pipeline **TRELLIS text-to-3D** (Microsoft, CVPR 2025) và bổ sung: script sinh 3D theo lô, đánh giá (CLIP score, FD/KD-DINOv2), minh họa từng công đoạn, và một ứng dụng web **phác thảo ý tưởng nội thất** (`app.py`).

Bố cục repo:

```
run_trellis.py  run_experiment.py  illustrate_stages.py  app.py  prepare_gt.py  fd_eval.py   prompts.txt
scripts/   build_bundle.sh  install_offline.sh  build_bundle_e4.sh  install_offline_e4.sh
           build_fd_data.sh  install_offline_fd.sh  run_fd.sh
data/      toys4k_eval.csv  toys4k_sha.csv  prompts_e5.txt  prompts_e6.txt  samples/
stubs/     kaolin/  rembg/
assets/    samples/  stages/  app/  fd/
tests/     test_app_local.py
docs/      LY_THUYET_VA_MA_NGUON.md  MO_TA_MODULE.md  HUONG_DAN_SU_DUNG.md
trellis/   (mã TRELLIS vendored, kèm trellis/LICENSE)
requirements.txt  requirements.kaggle.txt  requirements-app.txt  requirements-e4.txt
```

---

## 1. Bảng module cấp cao nhất

| Thành phần | Mục đích | Đầu vào | Đầu ra | Hàm / lớp chính |
|---|---|---|---|---|
| `run_trellis.py` | Chạy pipeline cho từng dòng trong file prompt: sinh 3D, xuất GLB/PLY, video xoay, ảnh xem trước | `--prompts` (mỗi dòng 1 câu mô tả, bỏ dòng trống và dòng bắt đầu bằng `#`), `--model`, `--seed`, `--steps`, `--texture`, `--frames`, `--limit`, `--no-video`, `--out` | `<out>/<idx>_<slug>/{model.glb, gaussian.ply, gaussian_color.mp4, mesh_normal.mp4, preview.png}` và `<out>/summary.json` (thời gian, VRAM đỉnh, số Gaussian, số mặt) | `main()`, `slugify()`. Gọi `TrellisTextTo3DPipeline.run`, `postprocessing_utils.to_glb`, `render_utils.render_video` |
| `run_experiment.py` | Sinh 3D theo lô (không cần xuất GLB) và chấm **CLIP score** theo giao thức paper (8 góc, yaw cách 45°, pitch 30°, r = 2, FoV 40°, nhân 100). Dùng cho E1-E7 (E4 cần bundle riêng, xem mục 4.2) | `--toys4k <csv>` (Toys4K) hoặc `--prompts <txt>` (dòng `nhóm \| prompt`); `--model base\|large\|xlarge\|<đường dẫn>`, `--subset`, `--n`, `--offset`, `--seeds`, `--steps`, `--cfg`, `--save-assets N`, `--save-views`, `--views-cams`, `--ids-file`, `--via-image` (E4: text → SDXL → TRELLIS-image) cùng `--t2i-template`, `--t2i-steps`, `--t2i-guidance`, `--max-minutes`, `--tag` (bắt buộc), `--out`. Biến môi trường `RESUME_DIR` để chạy tiếp | `<out>/<tag>/results.jsonl` (mỗi dòng: id, group, seed, prompt, clip, generate_s, peak_vram_gb, num_gaussians), `summary.json` (trung bình, độ lệch chuẩn, theo nhóm), `thumbs/*.jpg` (lưới 8 góc), tùy chọn `assets/<id>_s<seed>/{views.png, model.glb}` và `views/` | `main()`, `load_items()`, `ClipScorer` (CLIP ViT-L/14, nửa độ chính xác), `summarize()`, `grid()`, `resolve_model()` |
| `illustrate_stages.py` | Sinh ảnh minh họa từng công đoạn của pipeline (xem `LY_THUYET_VA_MA_NGUON.md`) và đếm tham số | `--model base\|large\|xlarge\|<path>`, `--prompts` (mặc định 4 prompt có sẵn), `--seed`, `--steps` (25), `--snap` (các bước cần chụp, mặc định `0,1,2,4,24`), `--params-only`, `--params-models`, `--tag` | `<out>/<tag>/<idx>_<slug>/{stage1_step*.png, stage2_step*.png, slat_pca.png, dec_gaussian.png, dec_radiance.png, dec_mesh_normal.png, overview.png, coords.npy, stats.json}`, `<tag>/summary.json`, `<tag>/params.json` | `illustrate()` (chạy lại `sample_sparse_structure` và `sample_slat` từng bước để giữ `pred_x_0`), `voxel_image()`, `pca_colors()`, `count_params()`, `overview()` |
| `app.py` | Ứng dụng web Gradio **phác thảo nội thất**: chọn loại đồ vật, phong cách, màu, vật liệu rồi ghép thành prompt tiếng Anh và sinh nhiều biến thể 3D; "Phòng thử" xếp các món vào một căn phòng có tỉ lệ thật và xuất `room.glb` | `--model`, `--share`, `--port` (7860), `--server-name`. Trong giao diện: các trường ở mục `HUONG_DAN_SU_DUNG.md` | Trên giao diện: bộ sưu tập biến thể, trình xem GLB, nút tải `.glb`, phòng `room.glb`. Tệp tạm trong `tempfile.mkdtemp("trellis_app_")` | Phần thuần Python (không cần GPU, test được local): `compose_prompt()`, `category_size()`, `load_item_meshes()`, `_fit_item()`, `_shell()` (sàn/tường có vật liệu PBR), `compose_room()` (xếp đồ có quy tắc: ghế/tủ sát tường, bàn cà phê cách sofa 0,45 m, đèn cạnh sofa, thảm dưới nhóm sofa, đồ trang trí ở góc, đèn trần ở trên cao, đồ treo tường gắn lên tường), `resolve_rows()`, `auto_values()` (phân biệt ô người dùng sửa với ô tự điền); phần GPU: `build_demo()` (các hàm lồng: `generate`, `on_select`, `load_pending`, `current_model`, `_load_variant`, `add_to_room`, `build_room`, `ask_remove`, `remove_confirmed`, `clear_room`), `main()`. Từ điển `OBJECTS`, `STYLES`, `MATERIALS`, `COLORS` |
| `prepare_gt.py` | Chuẩn bị phía **ảnh thật** cho đánh giá FD: tải stream các shard `renders_XX.tar` của Toys4K (HF `chenzhaiyu/toys4k`), giữ 4 góc nhìn mỗi vật thể (pitch gần 30°, yaw trải đều), suy ra tham số camera, và cache DINOv2 ViT-L/14 | Cần **internet**. Biến môi trường: `GT_SHARDS` (mặc định 16 shard `00..15`), `GT_MAX_OBJ` (chế độ smoke), `GT_SUBSET` (1250), `GT_RETRIES` (5), `OUTPUT_DIR`. Đọc `toys4k_eval.csv` để biết 1.250 id | `$OUTPUT_DIR/{gt_views/<id>_v<NNN>.png, gt_cams.json, gt_ids.txt, summary.json, torch/ (TORCH_HOME có DINOv2), prepare_gt.log}` | `cam_from_c2w()` (ma trận camera Blender sang yaw/pitch/r kiểu TRELLIS), `select_views()`, `frame_cams()`, `stream_shard()`, `cache_dinov2()`, `main()` |
| `fd_eval.py` | Tính **FD-DINOv2**, **KD-DINOv2** (kèm CLIP trên cùng ảnh) giữa ảnh thật và ảnh sinh | `--real <thư mục gt_views>`, `--fake name=dir [name=dir ...]` (thư mục `run_experiment.py` với `--save-views`), `--out fd.json`, `--captions`, `--clip-model`, `--boot` (200). Cần `TORCH_HOME` có DINOv2 (offline). Đặt `XFORMERS_DISABLED=1` trong file | `fd.json`: với mỗi tập `fd_dinov2`, `fd_dinov2_sqrtm`, `kd_dinov2_x100`, `kd_dinov2_std_x100`, `fd_dinov2_boot` (bootstrap), `clip_mean`; chung: `real_split_fd` (mức sàn), `real_clip_mean` | `main()`, `features()`, `frechet()`, `frechet_sqrtm()`, `kernel_distance()` (MMD² kernel đa thức bậc 3), `bootstrap_fd()`, `clip_scores()` (dùng lại `run_experiment.ClipScorer`) |
| `scripts/build_bundle.sh` | **Bước setup (internet BẬT, không cần GPU):** biên dịch các CUDA extension thành wheel (`utils3d` ghim commit, `nvdiffrast`, `diff-gaussian-rasterization` của mip-splatting) cho sm_75 và sm_120 (hoặc PTX nếu `nvcc` quá cũ), rồi tải trọng số `TRELLIS-text-{base,large,xlarge}`, các decoder dùng chung, và CLIP | `BUNDLE_DIR`/`W` (mặc định `/kaggle/working`), `MAX_JOBS` | `$W/wheels/*.whl`, `$W/models/{TRELLIS-text-*, shared/..., clip-vit-large-patch14}`, `build_bundle.log` (cũng là dấu hiệu để `install_offline.sh` nhận ra bundle) | các bước `step "..."` |
| `scripts/install_offline.sh` | **Source** ở bước chạy offline: tìm bundle trong `/kaggle/input`, cài wheel bằng `pip install --no-index`, đặt biến môi trường | không có đối số; cần có bundle | Xuất: `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `TRELLIS_MODELS_DIR`, `TRELLIS_MODEL`, `TRELLIS_SHARED_MODELS`, `TRELLIS_TEXT_COND_MODEL` | (script để `source`, trả lỗi 1 nếu thiếu bundle) |
| `scripts/build_fd_data.sh` | **Kernel dữ liệu cho E7 (internet BẬT, CPU đủ):** chạy `prepare_gt.py`, rồi build wheel `diffoctreerast` (renderer radiance field); lỗi build wheel không làm dừng | như `prepare_gt.py` | như `prepare_gt.py` + `$OUT/wheels/diffoctreerast*.whl` | (script) |
| `scripts/install_offline_fd.sh` | **Source** ở bước chạy FD offline: gọi `install_offline.sh`, tìm bundle ảnh thật (`prepare_gt.log` + `gt_cams.json`), cài `diffoctreerast` nếu có, chép `torch/` sang `/tmp/torch` và đặt `TORCH_HOME` | cần bundle model + bundle `gt` | Xuất `GT_DIR`, `TORCH_HOME` + các biến của `install_offline.sh` | (script để `source`) |
| `scripts/run_fd.sh` | Chạy **E7**: với mỗi mô hình trong `MODELS` (mặc định `base,large,xlarge`) sinh 1.250 vật thể, render đúng camera của ảnh thật (`--save-views --views-cams`), rồi gọi `fd_eval.py` | Biến môi trường `MODELS`, `SMOKE=1` (dùng `gt_ids.txt`), `IDS_FILE`, `N`, `BOOT`, `RESUME_DIR`, `OUTPUT_DIR`; cần đã `source install_offline_fd.sh` | `$OUT/fd_<m>/{results.jsonl, summary.json, views/}`, `$OUT/fd.json`, `$OUT/gt_summary.json` | (script) |
| `data/` | Dữ liệu đầu vào nhỏ | - | - | `data/toys4k_eval.csv` (3.180 vật thể Toys4K có caption: cột `id, category, caption`; mỗi vật thể một caption chọn cố định), `data/toys4k_sha.csv` (id → mã băm thư mục render trong dataset HF, dùng cho `prepare_gt.py`), `data/prompts_e5.txt` (40 prompt chia nhóm, E5), `data/prompts_e6.txt` (prompt nội thất chia nhóm, E6), `data/samples/` (3 mẫu Toys4K và vài GLB sinh ra). `prompts.txt` (8 prompt mẫu cho `run_trellis.py`) nằm ở **gốc repo** |
| `trellis/` | Mã TRELLIS của Microsoft (MIT), có vài sửa đổi (xem mục 3) | - | - | xem mục 2 |
| `stubs/` | Module thay thế cho `kaolin` và `rembg`, được `run_trellis.py`, `run_experiment.py`, `illustrate_stages.py`, `app.py` và `fd_eval.py` thêm vào `sys.path` | - | - | `stubs/kaolin/utils/testing.py` (hàm `check_tensor` tương đương), `stubs/rembg/__init__.py` (chỉ để `import` không lỗi; text-to-3D không gọi tới) |
| `assets/` | Ảnh kết quả đi kèm tài liệu | - | - | `assets/samples/` (ảnh `preview` của 8 prompt mẫu + `summary.json`), `assets/stages/` (4 ảnh `overview.png` do `illustrate_stages.py` sinh, đổi tên `stages_<tên>.png`), `assets/app/` (ảnh chụp giao diện `app.py`), `assets/fd/` (ảnh so sánh ảnh thật / base / large / xlarge cho 3 vật thể) |
| `requirements.txt` / `requirements.kaggle.txt` / `requirements-app.txt` / `requirements-e4.txt` | Gói pip cần thêm vào image Kaggle: bản linh hoạt, bản ghim phiên bản đã chạy, `gradio` + `trimesh` + `scipy` riêng cho app, và gói bổ sung cho E4 | - | - | - |

### Tệp phụ

| Tệp | Vai trò |
|---|---|
| `tests/test_app_local.py` | Test CPU (cần `numpy`, `trimesh`, `scipy`) cho `compose_prompt` và `compose_room` (kích thước, đứng trên sàn, không chồng lấn, quy tắc bố cục); chạy từ gốc repo: `python tests/test_app_local.py` |
| `scripts/build_bundle_e4.sh`, `scripts/install_offline_e4.sh`, `requirements-e4.txt` | Bundle bổ sung cho E4 (SDXL, TRELLIS-image, `diffusers`) |

Các script điều phối riêng của tác giả (công cụ dòng lệnh Kaggle/Modal, script smoke test, nhiều đường dẫn cứng) và ghi chú vận hành đi kèm **không nằm trong repo**; không cần chúng để chạy lại kết quả.

---

## 2. Gói `trellis/` (vendored)

Chỉ những phần được text-to-3D dùng ở suy luận là bắt buộc; `datasets/` và `trainers/` đi kèm nhưng **không có cấu hình/dữ liệu huấn luyện** nên không chạy lại được việc huấn luyện.

| Gói con | Vai trò một dòng |
|---|---|
| `pipelines/` | Điểm vào cấp cao: `trellis_text_to_3d.py` (`TrellisTextTo3DPipeline`: `from_pretrained`, `get_cond`, `sample_sparse_structure`, `sample_slat`, `decode_slat`, `run`, `run_variant`), `trellis_image_to_3d.py` (pipeline ảnh sang 3D, dùng cho E4), `base.py` (`Pipeline`: đọc `pipeline.json`, nạp model, hỗ trợ `TRELLIS_SHARED_MODELS`) |
| `pipelines/samplers/` | Sampler rectified flow: `flow_euler.py` (`FlowEulerSampler`, `FlowEulerCfgSampler`, `FlowEulerGuidanceIntervalSampler`) cùng mixin CFG và guidance interval |
| `models/` | Mạng nơ-ron: `sparse_structure_vae.py` (encoder/decoder 3D conv cho occupancy), `sparse_structure_flow.py` (flow transformer dày, giai đoạn 1), `structured_latent_flow.py` (flow transformer thưa, giai đoạn 2), `structured_latent_vae/` (encoder SLAT và 3 decoder: `decoder_gs.py`, `decoder_rf.py`, `decoder_mesh.py`), `sparse_elastic_mixin.py` (quản lý bộ nhớ khi huấn luyện) |
| `modules/` | Khối dựng cơ bản: `attention/`, `transformer/` (khối có adaLN và cross-attention), `sparse/` (`SparseTensor`, sparse linear/conv/norm, downsample/upsample, attention thưa, transformer thưa), `norm.py`, `spatial.py` (patchify), `utils.py` (chuyển fp16/fp32) |
| `representations/` | Biểu diễn 3D đầu ra: `gaussian/` (`Gaussian`, lưu/đọc PLY), `radiance_field/` (`Strivec`), `octree/` (`Octree` cơ sở), `mesh/` (`SparseFeatures2Mesh`, `MeshExtractResult`, `flexicubes/`) |
| `renderers/` | Bộ render: `gaussian_render.py` (diff-gaussian-rasterization), `octree_renderer.py` (cần `diffoctreerast`), `mesh_renderer.py` (nvdiffrast), `sh_utils.py` |
| `utils/` | `postprocessing_utils.py` (`postprocess_mesh`, `parametrize_mesh`, `bake_texture`, `to_glb`, `simplify_gs`), `render_utils.py` (camera, `render_frames`, `render_video`, `render_multiview`), `random_utils.py` (dãy Hammersley), và tiện ích huấn luyện (`loss_utils`, `dist_utils`, `elastic_utils`, ...) |
| `trainers/` | Lớp trainer (flow matching có CFG, VAE cấu trúc, VAE SLAT cho Gaussian/RF/mesh): **chỉ để đối chiếu công thức**, không chạy trong đồ án |
| `datasets/` | Lớp dataset cho huấn luyện: không dùng khi suy luận |

---

## 3. Sửa đổi so với TRELLIS gốc

- `trellis/pipelines/trellis_text_to_3d.py`: `open3d` là import tùy chọn (chỉ `run_variant` cần); biến môi trường `TRELLIS_TEXT_COND_MODEL` cho phép nạp CLIP từ thư mục local.
- `trellis/pipelines/base.py`: biến môi trường `TRELLIS_SHARED_MODELS` trỏ tới thư mục chứa checkpoint mà `pipeline.json` gọi bằng tên repo khác (ví dụ decoder dùng chung ở `JeffreyXiang/TRELLIS-image-large/ckpts/...`), để nhiều pipeline dùng chung khi chạy offline.
- Bỏ thư mục ví dụ/ảnh của FlexiCubes (không dùng khi suy luận).
- `stubs/kaolin`, `stubs/rembg`: thay thế vì không có bản kaolin cho PyTorch 2.11 / Python 3.13.
- Các script đặt `CUMM_DISABLE_JIT=1`, `SPCONV_DISABLE_JIT=1`, `SPCONV_ALGO=native`, `ATTN_BACKEND=xformers` (xem phần xử lý lỗi trong `HUONG_DAN_SU_DUNG.md`).

---

## 4. Sơ đồ phụ thuộc

### 4.1 Script gọi nhau và thư viện

```mermaid
flowchart LR
    subgraph setup["Bước setup (internet BẬT)"]
        BB["scripts/build_bundle.sh"]
        BF["scripts/build_fd_data.sh"]
        PG["prepare_gt.py"]
        BF --> PG
    end
    BB -->|"wheels/ + models/"| BUNDLE[("bundle model<br/>(wheels, TRELLIS-text-*, CLIP)")]
    PG -->|"gt_views, gt_cams.json,<br/>torch/ (DINOv2)"| GT[("bundle ảnh thật")]
    BF -->|"diffoctreerast wheel"| GT

    subgraph run["Bước chạy (offline được)"]
        IO["scripts/install_offline.sh<br/>(source)"]
        IOF["scripts/install_offline_fd.sh<br/>(source)"]
        IOF --> IO
        RT["run_trellis.py"]
        RE["run_experiment.py"]
        IS["illustrate_stages.py"]
        APP["app.py"]
        RFD["scripts/run_fd.sh"]
        FD["fd_eval.py"]
        RFD --> RE
        RFD --> FD
        FD -->|"ClipScorer"| RE
    end
    BUNDLE --> IO
    GT --> IOF

    subgraph lib["trellis/ (thư viện)"]
        PIPE["pipelines.TrellisTextTo3DPipeline"]
        PP["utils.postprocessing_utils.to_glb"]
        RU["utils.render_utils"]
    end
    RT --> PIPE
    RT --> PP
    RT --> RU
    RE --> PIPE
    RE --> RU
    RE --> PP
    IS --> PIPE
    IS --> RU
    APP --> PIPE
    APP --> PP
    APP --> RU
    STUB["stubs/kaolin, stubs/rembg"] -.sys.path.-> RE
    STUB -.sys.path.-> IS
    IO -.biến môi trường.-> RT
    IO -.-> RE
    IO -.-> IS
    IO -.-> APP
    DATA["data/*.csv, data/*.txt"] --> RE
    DATA --> RT
    DATA --> PG
```

### 4.2 Thí nghiệm E1-E7 dùng module nào

```mermaid
flowchart TD
    subgraph E["Thí nghiệm"]
        E1["E1: xlarge, 3.180 caption Toys4K"]
        E2["E2: base / large / xlarge"]
        E3["E3: số bước và CFG (100 caption)"]
        E4["E4: Text → SDXL → TRELLIS-image"]
        E5["E5: 40 prompt × 4 seed, theo nhóm"]
        E6["E6: prompt nội thất theo nhóm"]
        E7["E7: FD/KD-DINOv2 (1.250 vật thể × 3 mô hình)"]
    end
    RE["run_experiment.py"]
    E1 --> RE
    E2 --> RE
    E3 --> RE
    E4 --> RE
    E5 --> RE
    E6 --> RE
    E7 --> RFD["scripts/run_fd.sh"] --> RE
    E7 --> PG["prepare_gt.py + build_fd_data.sh"]
    E7 --> FD["fd_eval.py"]
    D1["data/toys4k_eval.csv"] --> E1
    D1 --> E2
    D1 --> E3
    D1 --> E4
    D1 --> E7
    D5["data/prompts_e5.txt"] --> E5
    D6["data/prompts_e6.txt"] --> E6
    E4 -.cần thêm.-> X4["scripts/build_bundle_e4.sh, install_offline_e4.sh,<br/>requirements-e4.txt (SDXL, rembg, diffusers)"]
    IS["illustrate_stages.py"] -.hình cho chương pipeline.-> RT["trellis/"]
```

| Thí nghiệm | Lệnh chính | Script/dữ liệu liên quan |
|---|---|---|
| E1 | `run_experiment.py --toys4k data/toys4k_eval.csv --model xlarge --tag e1_xlarge` | `data/toys4k_eval.csv` |
| E2 | như E1 với `--model base` / `--model large` | như E1 |
| E3 | `--subset 500 --n 100 --steps 10/50` hoặc `--cfg 3/5/10` | như E1 |
| E4 | `source scripts/install_offline_e4.sh && python run_experiment.py --via-image --toys4k data/toys4k_eval.csv --subset 500 --save-assets 20 --tag e4_via_image` | `scripts/build_bundle_e4.sh`, `scripts/install_offline_e4.sh`, `requirements-e4.txt` |
| E5 | `--prompts data/prompts_e5.txt --seeds 1,2,3,4 --save-assets 1000 --tag e5` | `data/prompts_e5.txt` |
| E6 | `--prompts data/prompts_e6.txt --seeds 1,2,3,4 --save-assets 1000 --tag e6` (kết quả chưa có) | `data/prompts_e6.txt`, có thể xem thêm bằng `app.py` |
| E7 | `bash scripts/build_fd_data.sh` (gọi `prepare_gt.py`), rồi `bash scripts/run_fd.sh` (gọi `run_experiment.py` và `fd_eval.py`) | `prepare_gt.py`, `fd_eval.py` |

---

## 5. Trạng thái cuối của bố cục `scripts/` và `data/`

Các việc chuyển từ bố cục phẳng sang `scripts/` + `data/` đã được xử lý:

1. `scripts/run_fd.sh` tự xác định thư mục gốc repo (`ROOT`, từ vị trí của script) và gọi `"$ROOT/run_experiment.py" --toys4k "$ROOT/data/toys4k_eval.csv"`, `"$ROOT/fd_eval.py"`, `--captions "$ROOT/data/toys4k_eval.csv"`; chạy được từ bất kỳ thư mục làm việc nào.
2. `scripts/build_fd_data.sh` dùng cùng cách (`ROOT`) để gọi `"$ROOT/prepare_gt.py"`, không còn `cd` vào thư mục chứa script.
3. `prepare_gt.py` đọc `data/toys4k_eval.csv` và `data/toys4k_sha.csv` (so với thư mục chứa chính nó, tức gốc repo).
4. Mọi script Python cần `trellis` (`run_trellis.py`, `run_experiment.py`, `illustrate_stages.py`, `app.py`, `fd_eval.py`) thêm `stubs/` vào cuối `sys.path` (nên `kaolin`/`rembg` thật, nếu đã cài, được ưu tiên).
5. `run_experiment.py` đã được **hợp nhất**: một tệp có đủ `--via-image` (E4) và `--save-views` / `--views-cams` / `--ids-file` (E7); khi không dùng các cờ này hành vi giống bản cũ.
6. Các script `source`: `scripts/install_offline*.sh` dùng `BASH_SOURCE` để tìm tệp cùng thư mục nên không phụ thuộc vị trí; lệnh đúng là `source scripts/install_offline_fd.sh`.
7. `prompts.txt` giữ ở gốc repo (mặc định của `run_trellis.py --prompts`), không chuyển vào `data/`.
