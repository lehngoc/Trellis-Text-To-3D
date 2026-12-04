# Hướng dẫn sử dụng

Tất cả lệnh dưới đây chạy từ **thư mục gốc repo**, theo bố cục: `run_trellis.py`, `run_experiment.py`, `illustrate_stages.py`, `app.py`, `prepare_gt.py`, `fd_eval.py` ở gốc; `.sh` trong `scripts/`; `csv/txt` trong `data/` (riêng `prompts.txt` ở gốc); test trong `tests/`. Phần `trellis/` là mã vendored, không cần sửa. Chi tiết từng module nằm ở `MO_TA_MODULE.md`, lý thuyết ở `LY_THUYET_VA_MA_NGUON.md` (cùng thư mục `docs/`).

---

## 1. Yêu cầu

| Hạng mục | Yêu cầu |
|---|---|
| Hệ điều hành | **Linux** (đã kiểm chứng trên image Kaggle). Windows/macOS không được hỗ trợ cho phần sinh 3D vì phụ thuộc CUDA extension, spconv, nvdiffrast |
| GPU | NVIDIA, **từ khoảng 16 GB VRAM trở lên**. Đo thực tế: xlarge dùng 9,7 GB lúc sinh, 11-12 GB tính cả xuất GLB. Mô hình `base` (5,4 GB) và `large` (7,5 GB) chạy được GPU nhỏ hơn |
| Kiến trúc GPU | Wheel trong bundle chỉ biên dịch cho **sm_75 (T4)** và **sm_120 (RTX PRO 6000 Blackwell)**. GPU khác (A100, H100, L40S...) báo lỗi "no kernel image"; cần biên dịch lại với `TORCH_CUDA_ARCH_LIST` phù hợp (xem `scripts/build_bundle.sh`) |
| CUDA / Python / PyTorch | Môi trường đã kiểm chứng: CUDA 12.8, Python 3.13, PyTorch 2.11.0+cu128 (image `gcr.io/kaggle-gpu-images/python`). Có `nvcc` để build extension |
| Thư viện chính | `xformers==0.0.35`, `spconv-cu126==2.3.8`, `nvdiffrast`, `diff-gaussian-rasterization` (bản mip-splatting), `utils3d`, `xatlas`, `pyvista`, `pymeshfix`, `trimesh`, `igraph`, `plyfile`, `easydict`, `imageio-ffmpeg`; app cần thêm `gradio>=4.44` |
| Dung lượng | Bundle mô hình (3 kích thước + decoder + CLIP) khoảng 10 GB; riêng xlarge khoảng 9,5 GB |
| Mạng | Cần internet cho bước **build bundle** (tải code, trọng số). Bước chạy có thể offline hoàn toàn |

---

## 2. Cài đặt

### 2.1 Cách 1: máy Linux có GPU và internet

```bash
pip install -r requirements.txt                       # gói pip bổ sung trên nền image có sẵn torch
pip install -r requirements-app.txt                   # chỉ cần cho app.py, nếu máy chưa có gradio

BUNDLE_DIR=./bundle bash scripts/build_bundle.sh      # build extension vào bundle/wheels, tải mô hình vào bundle/models
pip install --no-index --no-deps --find-links bundle/wheels utils3d nvdiffrast diff_gaussian_rasterization

export TRELLIS_MODEL=bundle/models/TRELLIS-text-xlarge
export TRELLIS_SHARED_MODELS=bundle/models/shared
export TRELLIS_TEXT_COND_MODEL=bundle/models/clip-vit-large-patch14
```

Lưu ý: `scripts/build_bundle.sh` mặc định ghi vào `/kaggle/working`; biến `BUNDLE_DIR` đổi thư mục đích (như lệnh trên).

Có thể bỏ qua bước tải bundle: `python run_trellis.py` tự tải `microsoft/TRELLIS-text-xlarge` từ Hugging Face (vẫn cần cài các CUDA extension ở bước trên).

### 2.2 Cách 2: Kaggle (RTX PRO 6000, **tắt internet**)

Chạy hai kernel:

1. **Kernel setup** (internet BẬT, GPU T4 đủ): cài `requirements.txt` vào thư mục `wheels`, rồi chạy `bash scripts/build_bundle.sh`. Output của kernel (`wheels/`, `models/`, `build_bundle.log`) chính là **bundle**.
2. **Kernel chính** (internet TẮT, RTX PRO 6000): gắn output của kernel setup làm input, cài `requirements.kaggle.txt` từ `wheels/` bằng `pip install --no-index`, rồi:

   ```bash
   source scripts/install_offline.sh && python run_trellis.py
   ```

   `install_offline.sh` tìm bundle trong `/kaggle/input` (thư mục có cả `build_bundle.log` và `wheels/`), cài wheel, và đặt các biến: `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `TRELLIS_MODELS_DIR`, `TRELLIS_MODEL` (mặc định xlarge), `TRELLIS_SHARED_MODELS`, `TRELLIS_TEXT_COND_MODEL`.

Các mô hình được tải bằng `snapshot_download(local_dir=...)`, không dùng cache Hugging Face, vì Kaggle bỏ symlink khi lưu output kernel (xem mục 7).

### 2.3 Kiểm tra nhanh phần không cần GPU

```bash
pip install numpy trimesh scipy
python tests/test_app_local.py   # kiểm tra compose_prompt và compose_room (quy tắc bố cục) của app.py
```

---

## 3. Sinh 3D từ một vài câu mô tả: `run_trellis.py`

Chuẩn bị `prompts.txt` (repo có sẵn 8 câu ở gốc): mỗi dòng một câu mô tả **tiếng Anh**; dòng trống và dòng bắt đầu bằng `#` bị bỏ qua.

```bash
python run_trellis.py --prompts prompts.txt --out outputs
```

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--prompts` | `prompts.txt` | file prompt (`prompts.txt` ở gốc repo) |
| `--model` | `$TRELLIS_MODEL` hoặc `microsoft/TRELLIS-text-xlarge` | repo HF hoặc thư mục có `pipeline.json` |
| `--seed` | 1 | seed ngẫu nhiên |
| `--steps` | 0 (= mặc định mô hình, 25) | số bước lấy mẫu cho cả hai giai đoạn |
| `--limit` | 0 (tất cả) | chỉ chạy N prompt đầu |
| `--texture` | 1024 | kích thước texture GLB |
| `--frames` | 120 | số khung video xoay |
| `--no-video` | tắt | bỏ qua render video |
| `--out` | `$OUTPUT_DIR/results` hoặc `outputs/results` | thư mục kết quả |

Kết quả cho mỗi prompt, trong `<out>/<idx>_<slug>/`:

- `model.glb`: mesh có texture (Blender, Windows 3D Viewer, three.js...).
- `gaussian.ply`: biểu diễn 3D Gaussian.
- `gaussian_color.mp4`, `mesh_normal.mp4`: video xoay quanh vật thể.
- `preview.png`: 4 góc nhìn (hàng trên: màu từ Gaussian; hàng dưới: pháp tuyến của mesh).

Ngoài ra `<out>/summary.json` ghi thời gian nạp mô hình, thời gian sinh/xuất/render, VRAM đỉnh, số Gaussian và số mặt mesh. Tham khảo: nạp mô hình khoảng 2 phút (từ đĩa tốt), sinh 3D 3-9 s, xuất GLB 6-12 s mỗi câu trên RTX PRO 6000. Tiến trình thoát với mã 0 nếu ít nhất một prompt thành công.

---

## 4. Ứng dụng phác thảo nội thất: `app.py`

### 4.1 Khởi chạy

```bash
python app.py [--model microsoft/TRELLIS-text-xlarge] [--port 7860] [--server-name 0.0.0.0] [--share]
```

`--model` mặc định đọc `$TRELLIS_MODEL`. Sau khi dòng `Loaded in ...s` hiện ra, mở `http://localhost:7860`. `--share` tạo thêm liên kết công khai `*.gradio.live` (cần internet và tải được tệp `frpc` của Gradio). Chỉ mở trình duyệt có **WebGL** để xem GLB.

**Cách chạy:**

- **Máy local có GPU Linux:** như trên, sau khi hoàn tất mục 2.1.
- **Link công khai tạm thời:** thêm `--share` trên máy có GPU kiểu RTX PRO 6000/T4 (wheel chỉ có sm_75/sm_120) và có internet. Các script chạy demo trên Modal của tác giả không nằm trong repo.
- **Kaggle: không phù hợp** cho app tương tác. RTX PRO 6000 trên Kaggle tắt internet nên Gradio không tạo được link công khai, và kernel không cung cấp cổng truy cập từ ngoài.

### 4.2 Giao diện: tab "Tạo đồ nội thất"

1. **Chọn thuộc tính** (cột trái):
   - **Loại đồ vật**: 21 loại, hoặc gõ tên khác bằng tiếng Anh rồi Enter (ghế sofa, ghế bành, ghế ăn, bàn ăn, bàn cà phê, bàn làm việc, giường, tủ quần áo, kệ sách, tủ TV, tủ đầu giường, đèn bàn, đèn cây, đèn thả trần, bình hoa, chậu cây, gương, thảm, đồng hồ treo tường, tượng trang trí, tranh treo tường).
   - **Phong cách** (8 lựa chọn, nhãn ghi kèm đặc điểm hình dáng, ví dụ "Bắc Âu: đơn giản, chân gỗ sáng"), **Vật liệu chính** (gỗ sồi, gỗ óc chó, mây, tre, đá cẩm thạch, vải nhung, da, kim loại xước, kính, gốm sứ) và **Màu chủ đạo** (15 màu, chọn trên ô màu): mỗi mục có thể để "(không)".
   - **Chi tiết thêm (tiếng Anh)**: ví dụ `velvet cushion, slim legs`.
   - Hộp **Prompt sau khi ghép (chỉ đọc)** hiện câu tiếng Anh sẽ được gửi vào mô hình, dạng `A {màu} {đồ vật} made of {vật liệu}, {mô tả phong cách}, {chi tiết}.` (ví dụ `A green armchair made of velvet fabric, simple clean lines, slim light wood legs.`). Tên phong cách không được đưa vào câu, chỉ đưa đặc điểm cụ thể.
   - Muốn tự viết: bật **Tự viết prompt** rồi nhập câu tiếng Anh vào ô "Prompt tự viết"; khi bật, các lựa chọn phong cách/màu/vật liệu bị bỏ qua nhưng **Loại đồ vật** vẫn quyết định kích thước thật khi đặt vào phòng.
2. **Số biến thể** (1-4, mặc định 2): mỗi biến thể dùng `seed gốc + k`. **Seed ngẫu nhiên** (mặc định bật) đổi seed gốc mỗi lần; tắt để lặp lại kết quả với **Seed gốc** đã chọn.
3. **Nâng cao**: CFG và số bước cho giai đoạn hình khối và giai đoạn màu/chi tiết (mặc định CFG 7,5 và 25 bước), **Mức giản lược lưới** 0,90-0,98 (mặc định 0,95), **Độ phân giải ảnh bề mặt** 512/1024/2048; có nút **Khôi phục mặc định**.
4. Bấm **Tạo các biến thể**. Các biến thể xuất hiện lần lượt kèm dòng trạng thái; mô hình 3D của biến thể 1 được tạo và hiển thị sẵn.
5. **Bấm vào ảnh** của biến thể khác để xem mô hình 3D của nó (lần đầu phải chờ tạo GLB; khung xem để trống trong lúc đó).
6. **Tải xuống .glb** lưu file của biến thể đang xem; **Thêm vào phòng** chuyển nó sang tab Phòng thử (sao chép GLB, nên tạo lại biến thể mới không làm mất món đã thêm).

### 4.3 Giao diện: tab "Phòng thử"

1. Thêm các món từ tab đầu; bảng **Danh sách đồ trong phòng** có 7 cột: *Tên*, *Loại*, *Kích thước thực (m)*, *Xoay (độ)*, *x (m)*, *z (m)*, *Xoá*.
2. Mỗi món được **chuẩn hóa về kích thước thật theo loại** (ví dụ ghế bành cao 0,85 m, sofa dài 2,1 m, tủ quần áo cao 2,0 m, thảm 2,0 m dẹt 2 cm), đặt đứng trên sàn. Cột "Kích thước thực" cho phép đè giá trị (là chiều cao hoặc chiều dài lớn nhất, tùy loại).
3. **Sàn** đặt bằng *Rộng sàn* và *Sâu sàn* (2-12 m; mặc định 5×4); *Hai tường (sau + trái)* bật/tắt tường thứ hai.
4. Để trống `x`, `z` thì món được **tự xếp** theo quy tắc cố định (không ngẫu nhiên), không chồng lấn (có khoảng đệm):
   - ghế sofa, ghế bành, tủ quần áo, kệ sách, tủ TV (cả giường và bàn làm việc) **sát tường**: dọc tường sau từ trái sang phải, hết chỗ thì sang tường trái/phải (tự xoay 90° để mặt trước hướng vào phòng, nếu cột *Xoay* là 0);
   - **bàn cà phê** đặt cách mặt trước của sofa/ghế bành đầu tiên khoảng 0,45 m;
   - **đèn** (đèn cây, đèn bàn) cạnh một đầu sofa, lưng thẳng hàng với lưng sofa;
   - **thảm** đặt ở tâm nhóm sofa + bàn cà phê (không có sofa/ghế bành thì ở tâm phòng), không tính va chạm;
   - **bình hoa, chậu cây, tượng** ở các góc còn trống (sau-trái, sau-phải, trước-trái, trước-phải);
   - **đèn thả trần** treo sát trần (2,6 m), phía trên bàn nếu có bàn;
   - **đồng hồ, gương, tranh** gắn phẳng lên tường ở độ cao cố định, tránh tủ cao và tránh nhau (nhập `x`, `z` thì món được dán vào tường gần nhất);
   - món còn lại: chỗ trống đầu tiên quét từ góc sau-trái, từ sau ra trước, trái sang phải.

   Muốn tự đặt, nhập `x`, `z` là **tọa độ tâm** của món (gốc `(0,0)` là tâm sàn; tường sau ở `z = -sâu/2`, tường trái ở `x = -rộng/2`); món đã nhập tay được tính là vật cản cho các món tự xếp. Muốn xoay, nhập độ ở cột *Xoay*.
5. Bấm **Cập nhật phòng**. Ô vị trí/góc xoay do ứng dụng tự điền mà bạn không sửa sẽ được tính lại (ví dụ khi đổi kích thước phòng); vị trí nhập ngoài sàn được kéo vào trong. Phòng hiện trong trình xem 3D (trình xem cần vài giây để nạp; phòng cũng được dựng lại mỗi khi bạn chuyển sang tab này); thông báo cảnh báo nếu hết chỗ trống hoặc món vượt ra ngoài sàn. Bảng được cập nhật lại với vị trí cuối cùng.
6. **Tải room.glb** lưu cả phòng. Bấm 🗑️ ở cuối dòng để xóa riêng một món (có hỏi lại), **Xoá hết** xóa danh sách. Thêm món mới sẽ đặt lại bảng, các số đã sửa tay không được giữ. Các chỉnh sửa trong bảng được ghép với món theo **tên** (tên là duy nhất, dạng `#1 armchair (seed 123)`), vì vậy không đổi tên.

### 4.4 Mở file GLB bằng phần mềm ngoài

- **Blender:** `File → Import → glTF 2.0 (.glb/.gltf)`, chọn file. Texture đi kèm. Trục hướng lên là **Y** trong glTF (Blender tự đổi sang Z-up khi nhập).
- **Windows 3D Viewer:** nhấp đúp vào `.glb` hoặc mở bằng ứng dụng "3D Viewer" (nếu ứng dụng này chưa có trên máy bạn, dùng Blender hoặc trình xem web như three.js editor / gltf-viewer). **[chưa kiểm chứng trên máy cụ thể]**
- `gaussian.ply` là PLY của 3D Gaussian splatting: mở bằng trình xem Gaussian splatting (SuperSplat, ...), không phải trình xem mesh thông thường.

---

## 5. Chạy thí nghiệm E1-E7

Điều kiện chung: đã `source scripts/install_offline.sh` (Kaggle offline) **hoặc** đã đặt `TRELLIS_MODELS_DIR` / `TRELLIS_TEXT_COND_MODEL` trên máy có mạng. `--model base|large|xlarge` tìm thư mục `TRELLIS-text-<size>` trong `$TRELLIS_MODELS_DIR`, nếu không có sẽ tải từ `microsoft/TRELLIS-text-<size>`. Kết quả: `<out>/<tag>/results.jsonl`, `summary.json`, `thumbs/`.

Giao thức CLIP score theo Phụ lục C.1(c) của paper: 8 góc nhìn, yaw cách 45°, pitch 30°, bán kính 2, FoV 40°, cosine giữa đặc trưng CLIP của ảnh và câu mô tả, nhân 100. Biến thể CLIP được dùng: ViT-L/14.

| Thí nghiệm | Mục đích | Lệnh |
|---|---|---|
| **E1** | xlarge trên 3.180 caption Toys4K | `python run_experiment.py --toys4k data/toys4k_eval.csv --model xlarge --tag e1_xlarge` |
| **E2** | so sánh kích thước mô hình | `... --model base --tag e2_base` và `... --model large --tag e2_large` (cùng tham số như E1) |
| **E3** | số bước và CFG (100 caption, tập con cố định) | `python run_experiment.py --toys4k data/toys4k_eval.csv --subset 500 --n 100 --steps 10 --tag e3_s10`; tương tự `--steps 50`; và `... --subset 500 --n 100 --cfg 3 --tag e3_c3` (cũng `--cfg 5`, `--cfg 10`); cấu hình gốc (25 bước, CFG 7,5) chính là E1/E2 hoặc `... --subset 500 --n 100 --tag e3_default` (tag `e3_default` do tài liệu này đặt) |
| **E4** | Text → Image (SDXL) → 3D (TRELLIS-image) | `source scripts/install_offline_e4.sh && python run_experiment.py --via-image --toys4k data/toys4k_eval.csv --subset 500 --save-assets 20 --tag e4_via_image` |
| **E5** | định tính theo nhóm prompt (40 prompt × 4 seed) | `python run_experiment.py --prompts data/prompts_e5.txt --seeds 1,2,3,4 --save-assets 1000 --tag e5` |
| **E6** | prompt nội thất/trang trí theo nhóm | `python run_experiment.py --prompts data/prompts_e6.txt --seeds 1,2,3,4 --save-assets 1000 --tag e6` (160/160 mẫu, kết quả ở `Ket_qua_thi_nghiem_TRELLIS.md` mục 5d và README) |
| **E7** | FD/KD-DINOv2 so với ảnh thật (1.250 vật thể × 3 mô hình) | xem mục 5.1 |

**Ghi chú:**

- Mỗi dòng prompt của file `--prompts` có dạng `nhóm | câu mô tả` (bỏ `nhóm |` thì nhóm là `all`).
- `--save-assets N` còn xuất GLB và ảnh lưới 8 góc cho N phần tử đầu (thư mục `assets/` trong output).
- `--max-minutes M` dừng sạch sau M phút; chạy tiếp bằng cách đặt `RESUME_DIR` trỏ tới thư mục output cũ (chứa `<tag>/results.jsonl`). Các id đã thành công được bỏ qua.
- E4 cần bundle E4 riêng (`scripts/build_bundle_e4.sh`, `scripts/install_offline_e4.sh`, `requirements-e4.txt`: thêm `diffusers`, `rembg[cpu]`, SDXL, TRELLIS-image-large); cờ `--via-image` nằm trong `run_experiment.py` chung.
- Biểu đồ minh họa từng công đoạn: `python illustrate_stages.py --model xlarge --tag stages`, đếm tham số: `python illustrate_stages.py --params-only --params-models base,large,xlarge --tag params`. Kết quả ở `<out>/<tag>/<idx>_<slug>/`. `--snap 0,1,2,4,24` chọn các bước chụp (chỉ số bước, phải nhỏ hơn `--steps`). Muốn có ảnh radiance field cần `diffoctreerast` (mục 7).

### 5.1 E7 (FD/KD-DINOv2) từng bước

Ba bước; chỉ bước 1 cần internet, chỉ bước 2 cần GPU nặng (bước 3 chạy được trên GPU nhỏ hoặc CPU, chậm hơn).

**Bước 1: dữ liệu ảnh thật (internet BẬT, CPU đủ).** Tải stream các shard `chenzhaiyu/toys4k` và cache DINOv2:

```bash
bash scripts/build_fd_data.sh          # gọi prepare_gt.py rồi build wheel diffoctreerast
# kết quả: $OUTPUT_DIR (mặc định /kaggle/working)/{gt_views, gt_cams.json, gt_ids.txt, summary.json, torch/, wheels/}
```

Tham số (biến môi trường): `GT_SHARDS="00,03"` (mặc định 16 shard), `GT_MAX_OBJ=N` (chế độ smoke: chỉ lấy N vật thể bất kỳ tìm thấy), `GT_SUBSET=1250`, `GT_RETRIES=5`. Tải đầy đủ khoảng 53 GB luồng, dừng sớm khi tìm đủ 1.250 vật thể, output khoảng 2-3 GB. Kiểm tra `summary.json`: `n_found` phải bằng 1250 và `n_missing` bằng 0.

**Bước 2: sinh và render đúng camera (GPU, có thể offline).**

```bash
source scripts/install_offline_fd.sh          # = install_offline.sh + cài diffoctreerast + đặt GT_DIR, TORCH_HOME
bash scripts/run_fd.sh                         # 3 mô hình × 1.250 vật thể, rồi fd_eval.py
```

Biến môi trường của `run_fd.sh`: `MODELS` (mặc định `base,large,xlarge`), `SMOKE=1` (dùng `$GT_DIR/gt_ids.txt`), `IDS_FILE`, `N`, `BOOT` (số lần bootstrap, mặc định 200), `RESUME_DIR`. Dùng `export SMOKE=1` rồi `source ...`; nếu viết `SMOKE=1 source ...` biến chỉ có hiệu lực trong lệnh `source`.

**Bước 3: tính độ đo (chạy được riêng trên output đã tải về).**

```bash
TORCH_HOME=<bundle ảnh thật>/torch python fd_eval.py \
  --real <gt_views> --fake base=fd_base large=fd_large xlarge=fd_xlarge --out fd.json \
  --captions data/toys4k_eval.csv --clip-model "$TRELLIS_TEXT_COND_MODEL" --boot 200
```

Kết quả `fd.json`: với mỗi mô hình `fd_dinov2`, `kd_dinov2_x100`, `fd_dinov2_boot`, `clip_mean`; chung có `real_split_fd` (mức sàn nhiễu) và `real_clip_mean`.

Trên Kaggle, bước 1 chạy thành một kernel (internet bật) và bước 2 thành kernel khác (offline, RTX PRO 6000) với output của bước 1 gắn làm input; công cụ dòng lệnh Kaggle/Modal của tác giả dùng để điều phối không nằm trong repo. Ảnh so sánh kết quả mẫu: `assets/fd/`.

---

## 6. Biến môi trường được dùng

| Biến | Tác dụng | Nơi đặt |
|---|---|---|
| `ATTN_BACKEND` | Backend attention (`xformers`/`flash_attn`/`sdpa`/`naive`). Đặt mặc định `xformers` (không có wheel flash-attn cho image Kaggle) | các script `.py` ở gốc |
| `SPCONV_ALGO=native` | Bỏ benchmark khởi động của spconv | như trên |
| `CUMM_DISABLE_JIT=1`, `SPCONV_DISABLE_JIT=1` | Dùng bản đã biên dịch của cumm/spconv thay vì tự biên dịch lại (xem mục 7) | như trên |
| `TRELLIS_MODEL` | Mô hình mặc định cho `run_trellis.py`/`app.py` | `install_offline.sh` |
| `TRELLIS_MODELS_DIR` | Thư mục chứa `TRELLIS-text-{base,large,xlarge}` cho `--model base|large|xlarge` | `install_offline.sh` |
| `TRELLIS_SHARED_MODELS` | Thư mục chứa checkpoint dùng chung mà `pipeline.json` gọi bằng tên repo khác | `install_offline.sh` |
| `TRELLIS_TEXT_COND_MODEL` | CLIP text encoder local (vừa cho pipeline, vừa cho CLIP score) | `install_offline.sh` |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | Chặn truy cập mạng khi chạy offline | `install_offline.sh` |
| `OUTPUT_DIR` | Thư mục output mặc định | tùy chạy |
| `TORCH_HOME` | Cache `torch.hub` (DINOv2) | `install_offline_fd.sh` |
| `GT_DIR` | Thư mục bundle ảnh thật | `install_offline_fd.sh` |

---

## 7. Xử lý sự cố

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| Lỗi khi DINOv2 chạy trên RTX PRO 6000 (sm_120), đặc biệt `fd_eval.py`/`prepare_gt.py` | `xformers` ở fp32 không có kernel cho Blackwell; DINOv2 (torch.hub) tự dùng xformers nếu có. Đặt **`XFORMERS_DISABLED=1`** (đã đặt sẵn trong `fd_eval.py` và `prepare_gt.py`); DINOv2 chuyển sang attention thường. Chỉ ảnh hưởng DINOv2. Pipeline TRELLIS chạy xformers ở fp16 bình thường |
| `cumm`/`spconv` tự biên dịch lại khi `import` (rất chậm hoặc lỗi) | cumm/spconv nhận nhầm bản `pip install` là "editable" rồi cố JIT-build lõi. Đặt **`CUMM_DISABLE_JIT=1`** và **`SPCONV_DISABLE_JIT=1`** để dùng bản prebuilt (các script đã `setdefault`). `SPCONV_ALGO=native` tránh benchmark khởi động |
| `flash_attn` không cài được | Không có wheel cho image này; dùng `ATTN_BACKEND=xformers` (đã là mặc định trong script) |
| Mô hình tải về bị thiếu tệp / lỗi symlink sau khi lưu output Kaggle | Kaggle bỏ symlink của cache Hugging Face khi lưu output kernel. Tải bằng `snapshot_download(..., local_dir=...)` (như `build_bundle.sh` làm) rồi xóa `.cache` bên trong; kiểm tra bằng `find <models> -type l` |
| `bundle with wheels/ not found under /kaggle/input` | `install_offline.sh` tìm thư mục có **cả** `build_bundle.log` và `wheels/`. Kiểm tra kernel setup đã gắn làm input và đã chạy xong `build_bundle.sh` |
| `GT bundle (prepare_gt.log + gt_cams.json) not found` | Tương tự cho `install_offline_fd.sh`: cần gắn thêm kernel dữ liệu của `build_fd_data.sh` |
| `no kernel image is available for execution on the device` | Wheel chỉ được biên dịch cho sm_75 và sm_120. Biên dịch lại với `TORCH_CUDA_ARCH_LIST` đúng GPU (sửa `scripts/build_bundle.sh`) |
| `[WARNING] diffoctreerast is not installed. The renderer will be disabled.` | Muốn **render** radiance field (Strivec) phải có CUDA extension `diffoctreerast`. `scripts/build_fd_data.sh` build wheel này; `install_offline_fd.sh` cài nó. `run_trellis.py`/`app.py`/`run_experiment.py` không cần (chỉ dùng Gaussian và mesh). `illustrate_stages.py` ghi `radiance_field_error` vào `stats.json` và bỏ qua ảnh `dec_radiance.png` |
| Lỗi liên quan `texture_size` khi gọi `to_glb` qua API hoặc từ UI | `to_glb(texture_size=...)` cần **số nguyên**; giá trị từ giao diện/API Gradio có thể là chuỗi hoặc số thực. `app.py` ép `int(texture_size)` trước khi dùng. Khi tự gọi qua `gradio_client`, truyền số nguyên (ví dụ `1024`) **[hành vi chính xác của từng phiên bản Gradio chưa kiểm chứng]** |
| `CUDA out of memory` | Dùng `--model base` hoặc `large`, giảm `--texture` (512), giảm "Tỉ lệ giảm mesh" hoặc số biến thể trong app. Xlarge cần khoảng 11-12 GB cho một vật thể kèm xuất GLB |
| Gradio báo lỗi tham số `loop`/`clear_color` | Phiên bản Gradio cũ/mới khác API. `app.py` dùng `gr.Model3D`, `gr.DownloadButton`, `gr.Dataframe`; bản hiện tại đã chạy với Gradio 6.26; nếu lỗi, bỏ tham số được nêu trong thông báo |
| `--share`: "Could not create share link" | Cần internet và tải được tệp `frpc` từ Hugging Face CDN. Trên Kaggle (offline) không dùng được |
| Không xem được GLB trong trang web | Trình xem `gr.Model3D` cần **WebGL** trên máy bạn (không phải máy chủ) |
| Mô hình bỏ qua một phần mô tả | Hạn chế đã đo (E5): quan hệ không gian ("A on top of B"), đếm số lượng, chữ, nhiều vật thể dễ bị trộn. Mô tả một vật thể với màu, vật liệu, hình dáng cụ thể cho kết quả tốt nhất. Prompt chỉ dùng tiếng Anh, tối đa 77 token |
| Nạp mô hình rất lâu trên Kaggle | Đọc 9,5 GB từ ổ mạng của input có thể mất khoảng 40 phút; cùng việc đó trên Modal chỉ mất 15-20 s |
| Chạy `run_experiment.py` bị ngắt giữa chừng | Dùng `--max-minutes` kết hợp `RESUME_DIR`, hoặc chạy lại cùng lệnh khi cùng thư mục `--out` (các id đã `ok` được bỏ qua) |
