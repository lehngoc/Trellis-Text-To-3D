# Lý thuyết TRELLIS và ánh xạ sang mã nguồn

Tài liệu này đối chiếu từng công đoạn của pipeline **text-to-3D** của TRELLIS (Xiang et al., *Structured 3D Latents for Scalable and Versatile 3D Generation*, CVPR 2025) với mã nguồn trong thư mục `trellis/` (vendored từ microsoft/TRELLIS, có sửa nhỏ) và các script của đồ án. Mỗi giai đoạn gồm ba phần: (a) lý thuyết, (b) mã nguồn, (c) so sánh lý thuyết với mã nguồn.

Quy ước: đường dẫn tính từ gốc repo; "paper" là bản CVPR 2025 (mục 3.x là phần chính, Phụ lục A là chi tiết cài đặt). Chỗ nào không kiểm chứng được từ repo thì ghi rõ **[chưa chắc]**.

---

## 0. Tổng quan pipeline

Ý tưởng của paper: biểu diễn một vật thể 3D bằng **Structured Latent (SLAT)**, là một tập các vector latent gắn vào các voxel "bật" trên lưới thưa `64^3`:

```
z = { (z_i, p_i) }_{i=1..L},   p_i ∈ {0..N-1}^3,  z_i ∈ R^C,  N = 64,  L ≈ 20K (trung bình theo paper)
```

`p_i` (các voxel active, tức voxel giao với bề mặt) phác họa hình dạng thô; `z_i` mang chi tiết hình học và màu sắc cục bộ. Cùng một SLAT được giải mã được sang nhiều định dạng (3D Gaussians, radiance field, mesh). Sinh SLAT bằng **hai giai đoạn rectified flow**: `G_S` sinh cấu trúc thưa `{p_i}`, rồi `G_L` sinh các latent `{z_i}` trên cấu trúc đó.

```mermaid
flowchart TD
    P["Prompt (str)"] --> T0["Giai đoạn 0: CLIP text encoder<br/>encode_text(): (B,77,768)<br/>+ null_cond = encode_text('')"]
    T0 -->|cond, neg_cond| S1
    subgraph S1["Giai đoạn 1: sinh cấu trúc thưa  (sample_sparse_structure)"]
        N1["noise ε ~ N(0,I)<br/>(B,8,16,16,16)"] --> F1["FlowEulerSampler + CFG<br/>SparseStructureFlowModel (G_S)<br/>v(x_t,t,c), 25 bước (mặc định)"]
        F1 --> Z1["z_s (B,8,16,16,16)"]
        Z1 --> D1["SparseStructureDecoder (D_S)<br/>logit (B,1,64,64,64)"]
        D1 -->|"argwhere(logit>0)"| C1["coords (L,4) int32<br/>[batch,x,y,z]"]
    end
    C1 --> S2
    T0 -->|cond, neg_cond| S2
    subgraph S2["Giai đoạn 2: sinh structured latent  (sample_slat)"]
        N2["noise SparseTensor<br/>feats (L,8), coords (L,4)"] --> F2["FlowEulerSampler + CFG<br/>SLatFlowModel (G_L)"]
        F2 --> Z2["slat_chuẩn_hóa (L,8)"]
        Z2 -->|"× std + mean"| Z3["SLAT SparseTensor<br/>feats (L,8), coords (L,4)"]
    end
    Z3 --> S3
    subgraph S3["Giai đoạn 3: giải mã SLAT  (decode_slat)"]
        G["SLatGaussianDecoder → Gaussian<br/>32 Gaussians / voxel"]
        R["SLatRadianceFieldDecoder → Strivec<br/>(rank 16 CP-decomposition)"]
        M["SLatMeshDecoder → MeshExtractResult<br/>FlexiCubes, lưới 256^3"]
    end
    G --> S4
    M --> S4
    subgraph S4["Giai đoạn 4: hậu xử lý / xuất"]
        PM["postprocess_mesh: decimate + fill holes"] --> UV["parametrize_mesh: xatlas UV"]
        UV --> BK["bake_texture: tối ưu texture từ 100 ảnh render Gaussian"]
        BK --> GLB["trimesh → model.glb"]
        G --> PLY["Gaussian.save_ply → gaussian.ply"]
        G --> VID["render_video → mp4"]
    end
```

### 0.1 Cấu trúc dữ liệu lưu vật thể ở từng giai đoạn

| Giai đoạn | Biến trong code | Kiểu / hình dạng | Ý nghĩa |
|---|---|---|---|
| 0 | `cond['cond']`, `cond['neg_cond']` | `Tensor (B, 77, 768)` **[768 là kích thước hidden của CLIP ViT-L/14, không in ra trong repo]** | Chuỗi 77 token văn bản đã mã hóa |
| 1 (vào) | `noise` | dense `Tensor (B, 8, 16, 16, 16)` | Nhiễu ban đầu trong không gian latent của occupancy |
| 1 (giữa) | `z_s` | dense `Tensor (B, 8, 16, 16, 16)` | Latent cấu trúc đã khử nhiễu |
| 1 (ra) | `coords` | `Tensor (L, 4) int32`, cột = `[batch, x, y, z]`, giá trị 0..63 | Tọa độ các voxel active (cấu trúc thưa) |
| 2 | `slat` | `SparseTensor`: `coords (L,4)`, `feats (L,8)` | SLAT. `feats` là các `z_i`; `coords` là `p_i` kèm chỉ số batch |
| 3 | `Gaussian` | `_xyz (32L,3)`, `_scaling (32L,3)`, `_rotation (32L,4)`, `_opacity (32L,1)`, `_features_dc (32L,1,3)` | 3D Gaussians (SH bậc 0 = màu RGB) |
| 3 | `Strivec` (kế thừa `Octree`) | `position (L,3)`, `trivec (L,16,3,8)`, `density (L,16)`, `features_dc (L,16,1,3)` | Radiance field dạng tri-vector thưa theo voxel |
| 3 | `MeshExtractResult` | `vertices (V,3)`, `faces (F,3) long`, `vertex_attrs (V,6)` (màu + pháp tuyến), `face_normal` | Lưới tam giác lấy ra từ FlexiCubes |
| 4 | `trimesh.Trimesh` → `.glb` | đỉnh + mặt + UV + `PBRMaterial(baseColorTexture)` | Mesh có texture, trục Y hướng lên |
| 4 | `.ply` | các thuộc tính Gaussian | Dùng cho trình xem Gaussian splatting |

Con số tham chiếu từ một lần chạy thật (`stats.json` do `illustrate_stages.py` sinh, xlarge, seed 1, 25 bước): 8.659 voxel active, 277.088 Gaussians (đúng 32 mỗi voxel), mesh 153.100 đỉnh / 306.172 mặt, `radiance_field_class = Strivec`.

---

## Nền tảng chung: rectified flow, lấy mẫu Euler, CFG

Hai giai đoạn sinh (1 và 2) dùng chung cơ chế này. Phần này viết một lần, các giai đoạn bên dưới chỉ trỏ lại.

### Lý thuyết

**Quá trình thuận (nội suy tuyến tính).** Với mẫu dữ liệu `x_0` và nhiễu `ε ~ N(0, I)`, paper (Eq. quanh mục 3.3) dùng

```
x_t = (1 - t) · x_0 + t · ε,        t ∈ [0, 1]      (t = 0: dữ liệu, t = 1: nhiễu)
```

**Vector field (vận tốc).** Đạo hàm theo `t`:

```
v(x_t, t) = d x_t / dt = ε - x_0
```

**Ẩn số cần tìm.** Mạng `v_θ(x_t, t, c)` (transformer) cần dự đoán vận tốc này. Cái mà mạng thật sự phải "tìm ra" là hướng đi từ nhiễu về dữ liệu, phụ thuộc điều kiện `c` (văn bản). Ở giai đoạn 1 ẩn số là `x_0 = z_s` (tensor dày `8×16×16×16`); ở giai đoạn 2 ẩn số là `x_0 = {z_i}` (các feature `L×8` trên cấu trúc `{p_i}` đã biết).

**Mục tiêu huấn luyện (Conditional Flow Matching, paper Eq. 5):**

```
L_CFM(θ) = E_{t, x_0, ε} ‖ v_θ(x_t, t, c) - (ε - x_0) ‖²
```

**Lấy mẫu (suy luận).** Giải ODE `dx/dt = v_θ(x, t, c)` từ `t = 1` (nhiễu) về `t = 0` bằng Euler với `K` bước. Với lưới thời gian `1 = t_0 > t_1 > ... > t_K = 0`:

```
x_{t_{k+1}} = x_{t_k} - (t_k - t_{k+1}) · v_θ(x_{t_k}, t_k, c)
```

**Classifier-free guidance (CFG).** Khi huấn luyện, điều kiện bị thay bằng điều kiện rỗng với xác suất `p_uncond` (paper: drop rate 0,1). Khi suy luận, trộn hai dự đoán. Paper không in công thức, chỉ nêu "CFG strength = 3, 50 bước"; dạng chuẩn (và dạng trong code, xem dưới) là

```
v̂ = (1 + w) · v_θ(x_t, t, c) - w · v_θ(x_t, t, ∅)  =  v_θ(x_t,t,c) + w · ( v_θ(x_t,t,c) - v_θ(x_t,t,∅) )
```

với `w = cfg_strength`. Hệ quả: mỗi bước Euler tốn **2 lần** forward của mạng.

### Mã nguồn

**`trellis/pipelines/samplers/flow_euler.py` - `FlowEulerSampler`** (biến thể có `sigma_min`):

```python
def _v_to_xstart_eps(self, x_t, t, v):
    eps = (1 - t) * v + x_t
    x_0 = (1 - self.sigma_min) * x_t - (self.sigma_min + (1 - self.sigma_min) * t) * v
    return x_0, eps
```

```python
# FlowEulerSampler.sample
t_seq = np.linspace(1, 0, steps + 1)
t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
t_pairs = list((t_seq[i], t_seq[i + 1]) for i in range(steps))
```

```python
# FlowEulerSampler.sample_once
pred_x_0, pred_eps, pred_v = self._get_model_prediction(model, x_t, t, cond, **kwargs)
pred_x_prev = x_t - (t - t_prev) * pred_v
```

```python
# _inference_model: mạng nhận t nhân 1000, không phải t ∈ [0,1]
t = torch.tensor([1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
```

**`trellis/pipelines/samplers/classifier_free_guidance_mixin.py`:**

```python
pred = super()._inference_model(model, x_t, t, cond, **kwargs)
neg_pred = super()._inference_model(model, x_t, t, neg_cond, **kwargs)
return (1 + cfg_strength) * pred - cfg_strength * neg_pred
```

**`trellis/pipelines/samplers/guidance_interval_mixin.py`** - cùng công thức nhưng chỉ áp dụng khi `cfg_interval[0] <= t <= cfg_interval[1]`, ngoài khoảng đó chỉ dùng `pred` có điều kiện.

**Lớp sampler** (`flow_euler.py`): `FlowEulerSampler` (không CFG), `FlowEulerCfgSampler` (CFG), `FlowEulerGuidanceIntervalSampler` (CFG theo khoảng). Pipeline chọn lớp nào bằng `pipeline.json` của checkpoint (`getattr(samplers, args['sparse_structure_sampler']['name'])`, xem `trellis_text_to_3d.py: from_pretrained`). Với `TRELLIS-text-*`, `pipeline.json` của checkpoint (đã kiểm tra trên Hugging Face) chọn `FlowEulerGuidanceIntervalSampler` cho cả hai giai đoạn, với `sigma_min = 1e-5` (xem mục 8).

**Huấn luyện (có trong repo nhưng không dùng khi suy luận):** `trellis/trainers/flow_matching/flow_matching.py`, lớp `FlowMatchingTrainer`:

```python
x_t = (1 - t) * x_0 + (self.sigma_min + (1 - self.sigma_min) * t) * noise     # diffuse()
return (1 - self.sigma_min) * noise - x_0                                      # get_v()
t = torch.sigmoid(torch.randn(batch_size) * std + mean)                        # sample_t(), 'logitNormal'
pred = self.training_denoiser(x_t, t * 1000, cond, **kwargs); mse = F.mse_loss(pred, target)
```

CFG khi huấn luyện: `trainers/flow_matching/mixins/classifier_free_guidance.py`, thay `cond` bằng `neg_cond` với xác suất `p_uncond = 0.1` (mặc định của lớp).

### So sánh lý thuyết với mã nguồn

| Điểm | Paper | Mã nguồn | Nhận xét |
|---|---|---|---|
| Quá trình thuận | `x_t = (1-t)x_0 + t·ε` | `x_t = (1-t)x_0 + (σ_min + (1-σ_min)·t)·ε`, `σ_min = 1e-5` (mặc định `FlowMatchingTrainer`; sampler nhận `sigma_min` từ `pipeline.json`) | **Thêm `sigma_min`** để ở `t = 0` vẫn còn một chút nhiễu (kỹ thuật như SD3/Flow Matching của Lipman). Với `σ_min = 1e-5` khác biệt số học gần như bằng 0 |
| Vận tốc | `v = ε - x_0` | `v = (1-σ_min)·ε - x_0` | Đạo hàm của dạng có `sigma_min`; trùng paper khi `σ_min → 0` |
| Hàm loss | MSE trên `v` (Eq. 5) | `F.mse_loss(pred, target)` | Khớp |
| Phân bố `t` khi huấn luyện | `logitNorm(1, 1)` thay cho `logitNorm(0,1)` của SD3 (Phụ lục A.2, Table 7) | Mặc định của `FlowMatchingTrainer` là `mean=0.0, std=1.0`; `t = sigmoid(N(mean,std))` | Mặc định trong code **khác** paper. File cấu hình huấn luyện (nơi đặt `mean=1`) **không có trong repo** nên không xác nhận được giá trị thật khi train **[chưa chắc]**. Dù sao `sample_t` chỉ chạy khi huấn luyện, **không có trong suy luận** |
| Lưới thời gian | không nêu | `linspace(1, 0, steps+1)` rồi `rescale_t`: `t' = r·t / (1 + (r-1)·t)` | **Chi tiết thêm.** `rescale_t = 1` (mặc định hàm `sample`) là lưới đều. `r > 1` dồn nhiều bước về phía nhiễu cao (`t` gần 1). Checkpoint dùng `rescale_t = 3,0` (đã kiểm tra), tức `t' = 3t/(1+2t)` |
| Mạng nhận `t` | `t ∈ [0,1]` | `t × 1000` (cả khi train `t * 1000` lẫn khi suy luận `1000 * t`) | Chỉ là chuẩn hóa thang cho bộ nhúng sinusoid `TimestepEmbedder` |
| Số bước | 50 | `FlowEulerSampler.sample(steps=50)` là mặc định của hàm; `pipeline.json` của checkpoint đặt **25** (đã kiểm tra) | Checkpoint công bố dùng 25 bước, không phải 50 như paper. E3: 10 bước gần bằng 50 bước |
| CFG strength | 3 | `cfg_strength=3.0` là mặc định của hàm `sample`; `pipeline.json` của checkpoint đặt **7,5** (đã kiểm tra) | Checkpoint công bố dùng CFG 7,5, không phải 3 như paper. E3: CFG 3 thấp hơn rõ so với CFG 7,5 và 10 |
| Công thức CFG | không in | `(1+w)·v_c - w·v_u` | Dạng chuẩn. Lưu ý: "strength 3" tương đương guidance scale `s = 1 + w = 4` theo cách viết `v_u + s(v_c - v_u)` |
| `cfg_interval` | không nêu | có lớp `FlowEulerGuidanceIntervalSampler` | **Thêm.** Checkpoint dùng `cfg_interval = [0,5; 0,95]` (đã kiểm tra): CFG chỉ bật khi t ∈ [0,5; 0,95] |
| Điều kiện rỗng | "drop rate 0,1" | `neg_cond = encode_text([''])` (embedding của chuỗi rỗng, **không phải tensor 0**); huấn luyện `p_uncond = 0.1` | Khớp ý tưởng, chi tiết cụ thể không có trong paper |

---

## 1. Giai đoạn 0: mã hóa văn bản bằng CLIP

### (a) Lý thuyết
Câu mô tả được mã hóa thành điều kiện `c` bằng text encoder của **CLIP** (paper mục 3.3: "For text conditions, we use features from a pretrained CLIP model"). Điều kiện được đưa vào các transformer của `G_S` và `G_L` qua **cross-attention** (key/value là đặc trưng văn bản), còn thời gian `t` đi qua **adaLN** có gating.

Không có ẩn số cần tìm ở bước này: CLIP đóng băng, chỉ là hàm `c = CLIP_text(prompt)`.

### (b) Mã nguồn
`trellis/pipelines/trellis_text_to_3d.py`:

```python
model = CLIPTextModel.from_pretrained(name); tokenizer = AutoTokenizer.from_pretrained(name)   # _init_text_cond_model
self.text_cond_model['null_cond'] = self.encode_text([''])
...
encoding = self.text_cond_model['tokenizer'](text, max_length=77, padding='max_length', truncation=True, return_tensors='pt')
embeddings = self.text_cond_model['model'](input_ids=tokens).last_hidden_state                  # encode_text
...
return {'cond': cond, 'neg_cond': neg_cond}                                                      # get_cond
```

- Tên model lấy từ `pipeline.json` (`text_cond_model`), có thể ghi đè bằng biến môi trường `TRELLIS_TEXT_COND_MODEL` (sửa của đồ án, để nạp CLIP từ thư mục local khi chạy offline).
- Hình dạng: văn bản được pad/cắt tới đúng 77 token, đầu ra là `last_hidden_state`, `(B, 77, D)` với `D` là hidden size của text transformer CLIP **[D = 768 với ViT-L/14, theo kiến thức về CLIP, không in ra trong repo]**. Đây là chuỗi token, **không** phải một vector `pooled_output`.
- Giới hạn độ dài 77 token: prompt dài hơn bị cắt. Ứng dụng `app.py` giữ prompt ngắn (có kiểm tra `< 30` từ trong `tests/test_app_local.py`).

### (c) So sánh
- Khớp paper (CLIP text features, cross-attention).
- Paper không nói dùng `last_hidden_state` của toàn chuỗi 77 token; code cho thấy chi tiết này.
- `null_cond` là embedding của chuỗi rỗng đã qua CLIP (có token BOS/EOS và pad), dùng làm nhánh "không điều kiện" của CFG.
- Hệ quả đã quan sát ở E5: CLIP yếu về quan hệ không gian, đếm, phủ định, nên "a red cube on top of a blue sphere" ra kết quả gần như "bag of words".

---

## 2. Giai đoạn 1: sinh cấu trúc thưa (sparse structure)

### (a) Lý thuyết
Mục tiêu: tìm tập voxel active `{p_i}` (hình dạng thô). Sinh trực tiếp lưới nhị phân `O ∈ {0,1}^{64×64×64}` thì tốn kém, nên paper (mục 3.3, Phụ lục A.1) nén `O` bằng một **VAE 3D thuần tích chập** (`E_S`, `D_S`, không có self-attention) xuống lưới đặc trưng `S ∈ R^{16×16×16×8}`:

- Kênh: 32, 128, 512 ở độ phân giải 64³, 32³, 16³; số kênh latent là 8; upsample dùng pixel shuffle; dùng LayerNorm thay GroupNorm.
- Việc nén gần như không mất mát vì `O` chỉ chứa hình học thô; đồng thời biến giá trị rời rạc thành đặc trưng liên tục để huấn luyện flow.

**Ẩn số cần tìm:** `S` (tensor `8×16×16×16`) khi sinh; sau đó `O = 1[D_S(S) > 0]`, rồi `{p_i} = { voxel : O = 1 }`.

Transformer `G_S` (paper Hình 3b): làm phẳng (serialize) lưới nhiễu, cộng positional encoding, đưa vào các khối transformer có adaLN (thời gian) và cross-attention (CLIP).

**Huấn luyện:**
- Flow `G_S`: `L_CFM` (Eq. 5) trên latent của VAE.
- VAE cấu trúc (Phụ lục A.2): bài toán phân loại nhị phân từng voxel; vì voxel active ít hơn nhiều voxel rỗng nên dùng **Dice loss**; cộng một số hạng KL nhỏ cho phần "variational".

### (b) Mã nguồn

**Khởi tạo nhiễu và lấy mẫu - `TrellisTextTo3DPipeline.sample_sparse_structure`:**

```python
flow_model = self.models['sparse_structure_flow_model']
reso = flow_model.resolution
noise = torch.randn(num_samples, flow_model.in_channels, reso, reso, reso).to(self.device)
z_s = self.sparse_structure_sampler.sample(flow_model, noise, **cond, **sampler_params, verbose=True).samples
```

Hình dạng: `flow_model.resolution = 16`, `in_channels = 8` (đã kiểm tra trong file cấu hình checkpoint), nên `noise` và `z_s` đều `(B, 8, 16, 16, 16)`.

**Mạng flow - `trellis/models/sparse_structure_flow.py: SparseStructureFlowModel.forward`:**

```python
h = patchify(x, self.patch_size)                       # patch_size = 1 (checkpoint): giữ nguyên (B,8,16,16,16)
h = h.view(*h.shape[:2], -1).permute(0, 2, 1)          # (B, 4096 token, 8)
h = self.input_layer(h) + self.pos_emb[None]           # Linear(in_channels·p³ -> model_channels) + APE 3D
t_emb = self.t_embedder(t)                              # sinusoid 256 chiều -> MLP
for block in self.blocks: h = block(h, t_emb, cond)     # ModulatedTransformerCrossBlock (adaLN + cross-attn CLIP)
h = self.out_layer(F.layer_norm(h, h.shape[-1:]))       # Linear(model_channels -> out_channels·p³)
return unpatchify(h, self.patch_size)                   # (B,8,16,16,16)
```

Theo file cấu hình checkpoint `ckpts/ss_flow_txt_dit_XL_16l8_fp16.json` (đã kiểm tra trên Hugging Face), `patch_size = 1`. Vì vậy chuỗi gồm đủ `16³ = 4096` token, mỗi token là một ô của latent 16³×8. Mạng xlarge có `model_channels = 1280`, 28 khối, 16 head, `cond_channels = 768` (CLIP ViT-L/14) và mã hóa vị trí tuyệt đối (`pe_mode = ape`). Giai đoạn này vẫn nhẹ (khoảng 1,6 s, theo `stats.json`) vì latent dày đặc chỉ có 4096 phần tử.

Số tham số (đếm trực tiếp bằng `illustrate_stages.py --params-only`; tổng số tham số ở `README.md`): `G_S` = 156,7M / 543,0M / 975,4M cho base / large / xlarge.

**Giải mã - `SparseStructureDecoder.forward` (`sparse_structure_vae.py`):**

```python
h = self.input_layer(x)            # Conv3d(latent_channels -> channels[0])
h = self.middle_block(h)
for block in self.blocks: h = block(h)   # ResBlock3d + UpsampleBlock3d (16³ -> 32³ -> 64³)
h = self.out_layer(h)              # norm + SiLU + Conv3d(channels[-1] -> out_channels)
```

Đầu ra là **logit** `(B, 1, 64, 64, 64)` (`out_channels = 1` cho nhị phân **[theo thiết kế, giá trị cụ thể từ checkpoint]**).

**Chuyển thành tọa độ voxel:**

```python
decoder = self.models['sparse_structure_decoder']
coords = torch.argwhere(decoder(z_s) > 0)[:, [0, 2, 3, 4]].int()
```

`argwhere` trả `(L, 5)` với cột `[batch, channel, x, y, z]`; `[0,2,3,4]` bỏ cột kênh, còn `(L, 4)` int32 `[batch, x, y, z]`. Ngưỡng `logit > 0` tương đương `sigmoid > 0,5`.

**Phía mã hóa (chỉ dùng khi huấn luyện VAE):** `SparseStructureEncoder.forward` trả `mean, logvar` (tách đôi kênh), lấy mẫu `z = mean + std · randn` nếu `sample_posterior`. Loss ở `trellis/trainers/vae/sparse_structure_vae.py`: hỗ trợ `'bce'`, `'l1'`, `'dice'`; số hạng KL `0.5 · mean(mean² + exp(logvar) - logvar - 1)` với `lambda_kl = 1e-6` mặc định.

### (c) So sánh lý thuyết với mã nguồn
- **Khớp:** kiến trúc hai phần (flow trên latent nén + VAE giải mã); không chuẩn hóa mean/std cho `z_s` (khác với giai đoạn 2): `z_s` đi thẳng vào decoder, không có bước `× std + mean`.
- **Độ phân giải latent:** tensor sinh ra là `16³ × 8` (nén 4 lần mỗi chiều), nhưng cấu trúc cuối nằm ở `64³`. Hình `stage1_step*.png` vẽ lưới 64³ này.
- **Lệch giữa mặc định trainer và paper:** trainer VAE cấu trúc (`trainers/vae/sparse_structure_vae.py`) mặc định `loss_type='bce'`, trong khi paper nói Dice. Cấu hình huấn luyện thật không có trong repo nên không biết cái nào được dùng **[chưa chắc]**. Mã **có** hỗ trợ `dice`.
- **Thêm so với paper:** ngưỡng `> 0` trên logit; việc `L` (số voxel) không cố định mà là kết quả của ngưỡng. Quan sát: ghế quả bơ cho 8.659 voxel; mèo khoảng 20.000.
- **Điều đáng chú ý từ thực nghiệm (minh họa):** dự đoán `x_0` ở bước 1-3 (trong 25) giải mã ra **0 voxel**, bước 5 đã ra một khối thô (25.809 voxel cho ghế), bước cuối còn 8.659. Tức là hình dạng thô quyết định sớm và các bước sau chủ yếu gọt voxel thừa. Phù hợp với kết quả E3 (10 bước gần bằng 50 bước).
- **Huấn luyện không nằm trong luồng suy luận:** `trellis/trainers/` và `trellis/datasets/` được vendor kèm nhưng **không có cấu hình, script huấn luyện và dữ liệu** (không có thư mục `configs/` hay `train.py`). Các lớp trainer chỉ để đối chiếu công thức.

---

## 3. Giai đoạn 2: sinh structured latent (SLAT) trên cấu trúc đã biết

### (a) Lý thuyết

**Ẩn số cần tìm:** các vector `z_i ∈ R^C` (feature 8 chiều) của `L` voxel active; vị trí `p_i` đã cho từ giai đoạn 1. Tức là sinh một ma trận `Z ∈ R^{L×8}` có điều kiện `c`, không gian trạng thái là **tensor thưa**, không phải lưới dày.

**Transformer thưa `G_L` (paper mục 3.3, Hình 3c):**
1. Thay vì serialize toàn bộ `L` voxel, **gói** các latent trong mỗi vùng `2³` thành một token bằng một khối downsample dùng sparse convolution (64³ -> 32³), làm chuỗi ngắn hơn.
2. Các khối transformer có điều biến thời gian (adaLN) và cross-attention vào CLIP.
3. Một khối upsample sparse conv ở cuối, có **skip connection** nối với khối downsample, để trả lại cấu trúc 64³ (với voxel active đã biết).
4. Paper (Phụ lục A.1): pooling = trung bình đặc trưng các voxel active trong cửa sổ `2³`; unpooling = gán lại giá trị cho voxel active từ láng giềng gần nhất ở 32³.

Huấn luyện bằng `L_CFM` (Eq. 5), tách riêng với `G_S`.

**Chuẩn hóa SLAT.** Các feature `z` của VAE có thang đo riêng nên được chuẩn hóa mean/std trước khi huấn luyện flow; khi suy luận phải đảo lại. Đây là chi tiết cài đặt, paper không nhấn mạnh.

### (b) Mã nguồn

**`trellis_text_to_3d.py: sample_slat`:**

```python
flow_model = self.models['slat_flow_model']
noise = sp.SparseTensor(feats=torch.randn(coords.shape[0], flow_model.in_channels).to(self.device), coords=coords)
slat = self.slat_sampler.sample(flow_model, noise, **cond, **sampler_params, verbose=True).samples
std = torch.tensor(self.slat_normalization['std'])[None].to(slat.device)
mean = torch.tensor(self.slat_normalization['mean'])[None].to(slat.device)
slat = slat * std + mean
```

- `coords` từ giai đoạn 1 `(L, 4)`; `feats` nhiễu `(L, in_channels)` với `in_channels = 8` **[theo paper/ghi chú của đồ án "SLAT 8 chiều"; hằng số thật nằm trong checkpoint]**.
- `slat_normalization` là dict `{'mean': [...8 số...], 'std': [...]}` đọc từ `pipeline.json`. Phép `× std + mean` xảy ra **sau** khi lấy mẫu xong và **trước** khi giải mã. Bản minh họa `illustrate_stages.py` làm đúng thế (`unnorm = lambda x: x * std + mean`), kể cả với các dự đoán `pred_x_0` trung gian.

Kiểu `sp.SparseTensor` hỗ trợ phép nhân/cộng/trừ với tensor và với nhau nên sampler Euler (`x_t - (t - t_prev) * pred_v`) dùng được nguyên vẹn cho cả tensor dày lẫn tensor thưa; sampler không cần biết loại tensor.

**Mạng `SLatFlowModel.forward` (`trellis/models/structured_latent_flow.py`):**

```python
h = self.input_layer(x).type(self.dtype)                # SparseLinear 8 -> io_block_channels[0]
for block in self.input_blocks:                         # SparseResBlock3d(downsample) 64³ -> 32³
    h = block(h, t_emb); skips.append(h.feats)
if self.pe_mode == "ape": h = h + self.pos_embedder(h.coords[:, 1:])
for block in self.blocks: h = block(h, t_emb, cond)     # ModulatedSparseTransformerCrossBlock, attn_mode='full'
for block, skip in zip(self.out_blocks, reversed(skips)):
    h = block(h.replace(torch.cat([h.feats, skip], dim=1)), t_emb)   # upsample + skip concat
h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
h = self.out_layer(h.type(x.dtype))                     # SparseLinear -> 8
```

Số tham số `G_L`: 185,4M / 587,8M / 1.073,4M (base / large / xlarge). Ba kích thước chỉ khác nhau ở `G_S` và `G_L`; các decoder và CLIP giống hệt (đếm bằng `illustrate_stages.py --params-only`).

**Lớp sparse tensor `trellis/modules/sparse/basic.py: SparseTensor`:** ghép `feats (N, C)`, `coords (N, 4)` (cột đầu là chỉ số batch), `layout` (danh sách slice theo batch). Backend tích chập thưa: `spconv` (mặc định `BACKEND='spconv'`, biến môi trường `SPARSE_BACKEND`); backend attention: `ATTN_BACKEND` (mặc định `flash_attn`, đồ án đặt `xformers` vì không có wheel flash-attn cho image Kaggle). Ghi chú trong docstring: tọa độ phải nằm trong `[0, 1023]`.

### (c) So sánh lý thuyết với mã nguồn
- **Khớp:** thiết kế downsample sparse conv -> transformer -> upsample có skip; điều kiện qua cross-attention, thời gian qua adaLN. Khối transformer dùng `attn_mode='full'` (attention toàn cục trên các token đã gói).
- **Chi tiết thêm so với paper:** chuẩn hóa mean/std của SLAT là một bước riêng trong pipeline; không có ở giai đoạn 1.
- **Sai khác cấu hình:** số bước/CFG của giai đoạn 2 lấy từ `pipeline.json` (script đồ án ghi mặc định 25 bước, CFG 7,5), trong khi paper nêu 50 bước, CFG 3. Ở `app.py`, hai giai đoạn có thanh trượt riêng cho CFG và số bước.
- **Cấu trúc đã biết:** `G_L` không sinh `p_i`; mọi `coords` đến từ giai đoạn 1. Nhờ tách hai giai đoạn mà chiến lược **biến thể chi tiết** (paper mục 3.4) cài được: `TrellisTextTo3DPipeline.run_variant` voxel hóa một mesh sẵn có (`voxelize`, lưới 64³) rồi chạy giai đoạn 2 với prompt mới. Đồ án không dùng hàm này (cần `open3d`, import tùy chọn).
- **Huấn luyện** (`trellis/trainers/flow_matching/sparse_flow_matching.py`): `SparseFlowMatchingTrainer` kế thừa `FlowMatchingTrainer`; cùng loss MSE trên vận tốc; không có trong luồng suy luận.
- Thời gian thực đo (xlarge, RTX PRO 6000): 1,4-2,5 s, tăng theo số voxel.

---

## 4. Giai đoạn 3: giải mã SLAT sang 3D Gaussians / radiance field / mesh

### (a) Lý thuyết

**Mã hóa (chỉ khi huấn luyện, paper mục 3.2).** Với vật thể `O`: (1) render ảnh nhiều góc, rút đặc trưng bằng **DINOv2**; (2) chiếu từng voxel active lên các feature map, lấy trung bình để được `f_i`; (3) **sparse VAE** gồm encoder `E` (transformer thưa, attention cửa sổ dịch 3D 8³ shift 4) cho `z = E(f)` và decoder `D` giải mã `z`. Huấn luyện end-to-end bằng 3D Gaussians; các decoder khác được huấn luyện riêng sau khi **đóng băng** encoder.

**Ba decoder (cùng đầu vào `{(z_i, p_i)}`):**

1. **3D Gaussians** `D_GS : {(z_i,p_i)} → { (o_i^k, c_i^k, s_i^k, α_i^k, r_i^k) }_{k=1..K}`, với `K = 32` Gaussian mỗi voxel: offset vị trí `o`, màu `c`, scale `s`, opacity `α`, quaternion xoay `r`. Loss: `L_GS = L_recon + L_vol + L_α`, `L_recon = L1 + 0,2(1 - SSIM) + 0,2·LPIPS`; chống aliasing kiểu Mip-Splatting (scale tối thiểu 9e-4, bộ lọc screen-space 0,1).
2. **Radiance field (Strivec)** `D_RF`: mỗi voxel dự đoán các vector `v^x, v^y, v^z ∈ R^{16×8}`, `v^c ∈ R^{16×4}` (CP-decomposition bậc `R = 16`) của một thể tích cục bộ `8³` với `4` kênh (màu + mật độ): `V_{xyzc} = Σ_r v^x_{r,x} v^y_{r,y} v^z_{r,z} v^c_{r,c}`.
3. **Mesh** `D_M`: thêm hai khối upsample sparse conv để đưa lên `256³`; mỗi voxel dự đoán tham số **FlexiCubes** `w` (21 giá trị: 12 + 8 + 1 trọng số nội suy/tách) và giá trị SDF `d` ở 8 đỉnh (cộng deform, màu, pháp tuyến); mesh là mặt `0` của SDF; loss: L1 trên depth/normal đã render, cộng các số hạng regularization của FlexiCubes.

**Ẩn số cần tìm** (đã được mạng học xong, tức là các tham số decoder): hàm ánh xạ từ `z_i` sang tham số biểu diễn. Khi suy luận chỉ là một lượt forward, không tối ưu gì.

### (b) Mã nguồn

**Điều phối - `decode_slat` (`trellis_text_to_3d.py`):**

```python
if 'mesh' in formats:           ret['mesh'] = self.models['slat_decoder_mesh'](slat)
if 'gaussian' in formats:       ret['gaussian'] = self.models['slat_decoder_gs'](slat)
if 'radiance_field' in formats: ret['radiance_field'] = self.models['slat_decoder_rf'](slat)
```

Mỗi giá trị là một **list** có độ dài bằng batch (nên dùng `out["gaussian"][0]`).

**Thân chung - `trellis/models/structured_latent_vae/base.py: SparseTransformerBase.forward`:**

```python
h = self.input_layer(x)                                         # SparseLinear
if self.pe_mode == "ape": h = h + self.pos_embedder(x.coords[:, 1:])
for block in self.blocks: h = block(h)                          # SparseTransformerBlock
```

Với `attn_mode="swin"` (mặc định của decoder/encoder): `("windowed", window_size, None, window_size // 2 * (i % 2), None)`, tức attention cửa sổ `window_size = 8` luân phiên không dịch/dịch 4, đúng "3D shifted window attention" của paper Phụ lục A.1.

**Gaussian - `decoder_gs.py: SLatGaussianDecoder`:**

```python
'_xyz':{'shape':(K,3)}, '_features_dc':{'shape':(K,1,3)}, '_scaling':{'shape':(K,3)},
'_rotation':{'shape':(K,4)}, '_opacity':{'shape':(K,1)}          # _calc_layout; K = rep_config['num_gaussians'] (32)
xyz = (x.coords[x.layout[i]][:, 1:].float() + 0.5) / self.resolution          # tâm voxel, trong [0,1]
offset = torch.tanh(offset) / self.resolution * 0.5 * self.rep_config['voxel_size']
_xyz = xyz.unsqueeze(1) + offset                                              # (L, K, 3)
```

Kênh đầu ra mỗi voxel: `K×(3+3+3+4+1) = 14K`; với `K = 32` là 448. Các tham số `K`, `voxel_size`, `lr`, `scaling_bias`, `opacity_bias` nằm trong `representation_config` của checkpoint **[giá trị cụ thể chưa kiểm chứng, nhưng `K = 32` khớp 277.088 / 8.659 = 32,0 trong `stats.json`]**. Có `perturb_offset` với chuỗi Hammersley (`offset_perturbation`) để các Gaussian ban đầu rải đều trong voxel. Lớp biểu diễn `trellis/representations/gaussian/gaussian_model.py: Gaussian` áp activation: `scale = sqrt(softplus_hoặc_exp(...)² + min_kernel²)`, `opacity = sigmoid`, `rotation = normalize(quaternion + (1,0,0,0))`, `xyz` được đưa về khối lập phương `aabb = [-0.5, ..., 1.0]`. `Gaussian.save_ply(path)` xoay trục (z-up -> y-up theo ma trận `transform`) khi xuất.

**Radiance field - `decoder_rf.py: SLatRadianceFieldDecoder`:**

```python
'trivec': (rank, 3, dim), 'density': (rank,), 'features_dc': (rank, 1, 3)       # _calc_layout
representation.position = (x.coords[x.layout[i]][:, 1:].float() + 0.5) / self.resolution
representation.trivec = representation.trivec + 1                               # bias +1 cho các vector CP
```

Biểu diễn: `trellis/representations/radiance_field/strivec.py: Strivec(Octree)`, `primitive="trivec"`. `rank`, `dim` từ `representation_config` (paper: `R = 16`, `dim = 8`). **Muốn render** radiance field cần CUDA extension **`diffoctreerast`** (`trellis/renderers/octree_renderer.py` import `OctreeTrivecRasterizer` từ đó; nếu thiếu chỉ in cảnh báo "renderer will be disabled"). Giải mã (`forward`) vẫn chạy mà không cần nó (0,009 s trong `stats.json`, vì chỉ là gán tham số).

**Mesh - `decoder_mesh.py: SLatMeshDecoder` + `representations/mesh/cube2mesh.py: SparseFeatures2Mesh`:**

```python
self.mesh_extractor = SparseFeatures2Mesh(res=self.resolution*4, use_color=self.rep_config.get('use_color', False))
h = super().forward(x); for block in self.upsample: h = block(h)    # SparseSubdivideBlock3d: mỗi voxel chia 2³, hai lần -> ×4
h = self.out_layer(h); return self.to_representation(h)             # mesh_extractor(x[i], training=...)
```

```python
LAYOUTS = {'sdf': (8,1), 'deform': (8,3), 'weights': (21,)}  (+ 'color': (8,6) nếu use_color)
vertices, faces, L_dev, colors = self.mesh_extractor(voxelgrid_vertices=x_nx3, scalar_field=sdf_d, ...
        beta=weights_d[:, :12], alpha=weights_d[:, 12:20], gamma_f=weights_d[:, 20], ...)   # FlexiCubes
mesh = MeshExtractResult(vertices=vertices, faces=faces, vertex_attrs=colors, res=self.res)
```

Với độ phân giải SLAT 64, lưới mesh là `res = 256` (đúng "256³" của paper). Các ô không active có SDF khởi tạo dương (`sdf_init=True`) nên mặt đẳng trị chỉ xuất hiện quanh cấu trúc thưa. `MeshExtractResult` có `vertices`, `faces`, `vertex_attrs`, `face_normal`, `success` và các trường chỉ dùng khi huấn luyện (`tsdf_v`, `tsdf_s`, `reg_loss`). FlexiCubes: `trellis/representations/mesh/flexicubes/flexicubes.py`.

**Mô-đun hỗ trợ:** `trellis/modules/sparse/` (SparseTensor, `SparseLinear`, `SparseConv3d`, `SparseDownsample/Upsample`, attention thưa), `trellis/modules/transformer/` (khối dày cho `G_S`), `trellis/modules/sparse/attention/` (full, windowed, serialized).

### (c) So sánh lý thuyết với mã nguồn
- **Khớp:** 3 decoder cùng nhận SLAT; `K = 32` Gaussian mỗi voxel; mesh ở `256³` bằng 2 khối upsample; attention cửa sổ 8³ dịch 4.
- **Chi tiết thêm:** `offset_perturbation` (Hammersley) để khởi tạo vị trí Gaussian; các hệ số `lr` nhân vào kết quả mạng; activation của scale có `min_kernel²` (chống aliasing); `trivec + 1`.
- **Tham số FlexiCubes:** paper nói `w ∈ R^45` (α: 8, β: 12, γ: 1, deformation `8×3 = 24`) cộng SDF `d ∈ R^8`. Code tách ra `weights (21)` = β 12 + α 8 + γ 1 (xem `beta=weights_d[:, :12], alpha=weights_d[:, 12:20], gamma_f=weights_d[:, 20]`), `deform (8,3)` và `sdf (8,1)`: tổng 21 + 24 + 8 = 53 = 45 + 8, khớp paper.
- **Màu của mesh:** `use_color` mặc định `False` trong decoder mesh (`rep_config.get('use_color', False)`); paper dự đoán thêm màu và pháp tuyến cho mesh để dùng trong huấn luyện. Khi suy luận, đồ án **không** dùng màu từ mesh: màu của GLB lấy bằng nướng texture từ render Gaussian (giai đoạn 4). Việc checkpoint công bố có `use_color` bật hay không **[chưa chắc]** nhưng `illustrate_stages.py` hiển thị mesh bằng **pháp tuyến**, đúng ý.
- **Huấn luyện không có trong luồng suy luận:** `trellis/trainers/vae/structured_latent_vae_{gaussian,mesh_dec,rf_dec}.py` cài `L1 + 0,2(1-SSIM) + 0,2 LPIPS` (đối chiếu: `lambda_ssim = 0.2`, `lambda_lpips = 0.2` mặc định), KL `lambda_kl = 1e-6`, `reg_vol`, `reg_opacity`. Mã **encoder** `SLatEncoder` có trong repo nhưng không dùng trong text-to-3D; bước rút đặc trưng DINOv2 từ ảnh nhiều góc cũng không có trong luồng này.
- Thời gian: mỗi decoder dưới 0,3 s (mesh là chậm nhất, 0,26 s).

---

## 5. Giai đoạn 4: hậu xử lý, xuất GLB và render

### (a) Lý thuyết
Paper chỉ nói chung về việc chuyển sang định dạng khác; phần xuất GLB thuộc bộ công cụ của repo, không phải đóng góp của paper. Quy trình để có file GLB dùng được trong phần mềm 3D thông thường:

1. **Giản lược mesh** (quadric edge collapse): giữ `1 - simplify` số mặt.
2. **Loại mặt vô hình / lấp lỗ:** rasterize mesh từ ~1000 góc, loại các thành phần ít được nhìn thấy, cắt min-cut mặt bên trong, vá lỗ nhỏ.
3. **Tham số hóa UV** bằng `xatlas`.
4. **Nướng texture (texture baking):** ẩn số là ảnh texture `T ∈ [0,1]^{S×S×3}`. Tối ưu `T` sao cho ảnh render mesh có texture khớp ảnh render Gaussian tại cùng camera:

```
min_T  E_{view} ‖ M_view ⊙ ( texel(T, uv_view) - I_view ) ‖_1  +  λ_tv · TV(T)
```

   (`I_view`: ảnh Gaussian 1024 px, `M_view`: mặt nạ nền khác đen, `TV`: total variation L1, `λ_tv = 0,01`). Sau đó điền (inpaint) vùng texel không được phủ.
5. **Xoay trục** z-up (TRELLIS) -> y-up (GLB) và đóng gói `PBRMaterial`.

### (b) Mã nguồn - `trellis/utils/postprocessing_utils.py: to_glb`
Luồng:

```python
vertices, faces = postprocess_mesh(vertices, faces, simplify=simplify > 0, simplify_ratio=simplify,
        fill_holes=fill_holes, fill_holes_max_hole_size=fill_holes_max_size,
        fill_holes_max_hole_nbe=int(250 * np.sqrt(1-simplify)), fill_holes_resolution=1024, fill_holes_num_views=1000, ...)
vertices, faces, uvs = parametrize_mesh(vertices, faces)                       # xatlas.parametrize
observations, extrinsics, intrinsics = render_multiview(app_rep, resolution=1024, nviews=100)
texture = bake_texture(vertices, faces, uvs, observations, masks, extrinsics, intrinsics,
                       texture_size=texture_size, mode='opt', lambda_tv=0.01, verbose=verbose)
vertices = vertices @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])             # z-up -> y-up
material = trimesh.visual.material.PBRMaterial(roughnessFactor=1.0, baseColorTexture=texture, ...)
```

- `postprocess_mesh`: `pyvista` `mesh.decimate(simplify_ratio)` rồi `_fill_holes(...)` (nvdiffrast + `igraph` min-cut + `pymeshfix`).
- `bake_texture(mode='opt')`: `torch.nn.Parameter` texture, Adam (`betas=(0.5, 0.9)`), **2500 bước**, mỗi bước chọn ngẫu nhiên 1 trong 100 góc, loss `L1(render[mask], observation[mask]) + lambda_tv · tv_loss`; lr giảm cosine từ `1e-2` xuống `1e-5`; nội suy bằng `nvdiffrast.dr.texture`; cuối cùng `cv2.inpaint(..., INPAINT_TELEA)`.
- `texture_size` mặc định hàm `to_glb` là 1024; `run_trellis.py` truyền `--texture` (mặc định 1024), `app.py` cho chọn 512/1024/2048.
- Điểm vào cấp cao: `run_trellis.py` gọi `to_glb(out["gaussian"][0], out["mesh"][0], simplify=0.95, texture_size=...)` rồi `glb.export(...)` và `gaussian.save_ply(...)`.

**Render - `trellis/utils/render_utils.py`:** `yaw_pitch_r_fov_to_extrinsics_intrinsics`, `get_renderer` (chọn `OctreeRenderer` cho `Octree/Strivec`, `GaussianRenderer` cho `Gaussian`, `MeshRenderer` cho `MeshExtractResult`), `render_frames`, `render_video` (quỹ đạo quay, mặc định 300 khung), `render_multiview` (camera Hammersley trên mặt cầu, `r = 2`, `fov = 40`). Dùng cho: video xoay (`run_trellis.py`: màu từ Gaussian, pháp tuyến từ mesh), nướng texture (100 góc), và đánh giá CLIP/FD (`run_experiment.py`: 8 góc, yaw cách 45°, pitch 30°).

### (c) So sánh
- Hoàn toàn nằm **ngoài** paper: giản lược, UV, texture bake, glTF.
- Phụ thuộc: `pyvista`, `pymeshfix`, `igraph`, `xatlas`, `utils3d`, `nvdiffrast`, `trimesh`, `opencv`. Các gói này nằm trong `requirements.txt`; `nvdiffrast` và `utils3d` được build thành wheel bởi `scripts/build_bundle.sh`.
- Texture lấy từ **ảnh render Gaussian**, không phải từ màu mesh. Chất lượng GLB vì vậy bị chặn bởi độ phân giải 1024 và 100 góc nhìn. Bước này tốn 6-14 s, lâu hơn toàn bộ phần sinh (3-9 s; số đo trong `assets/samples/summary.json`).
- Trục: Gaussian PLY và GLB đều được xoay sang Y-up; `app.py` dựa vào đó (`_fit_item` coi `+Y` là hướng lên).

---

## 6. Tổng hợp khớp / lệch giữa paper và mã nguồn

| # | Nội dung | Paper | Mã nguồn / quan sát | Mức chắc chắn |
|---|---|---|---|---|
| 1 | Dạng rectified flow | `x_t=(1-t)x_0+tε`, `v=ε-x_0` | có thêm `sigma_min=1e-5`: `x_t=(1-t)x_0+(σ+(1-σ)t)ε`, `v=(1-σ)ε-x_0` | Cao (đọc trực tiếp) |
| 2 | Lấy mẫu | Euler, 50 bước | Euler, checkpoint đặt 25 bước | Cao (đã kiểm tra `pipeline.json`) |
| 3 | `rescale_t` | không nêu | checkpoint đặt 3,0 | Cao (đã kiểm tra) |
| 4 | `cfg_interval` | không nêu | checkpoint đặt [0,5; 0,95] | Cao (đã kiểm tra) |
| 5 | CFG | strength 3 | công thức `(1+w)v_c - w v_u`; checkpoint đặt w = 7,5 | Cao (đã kiểm tra) |
| 6 | Phân bố `t` khi train | `logitNorm(1,1)` | mặc định trainer `logitNormal(0,1)`; cấu hình huấn luyện thật không có | Thấp: không có trong suy luận |
| 7 | Loss VAE cấu trúc | Dice | trainer hỗ trợ `bce`/`l1`/`dice`, mặc định `bce` | Thấp (chưa có cấu hình) |
| 8 | Độ phân giải latent cấu trúc | `16³ × 8` nén từ `64³` | `noise (B, in_channels, reso, reso, reso)` với `reso = flow_model.resolution`; decoder ra `64³` | Cao (đã kiểm tra config checkpoint: resolution 16, in_channels 8) |
| 9 | Chuẩn hóa SLAT | không nêu | `slat * std + mean` từ `pipeline.json` | Cao |
| 10 | Chuẩn hóa `z_s` | không nêu | không có | Cao |
| 11 | Attention của `G_L` | transformer sau khi gói `2³` | `attn_mode='full'` trên token đã gói, sparse conv down/up + skip | Cao |
| 12 | Gaussian mỗi voxel | `K=32` | `num_gaussians` từ `representation_config`; đo được 32 | Cao (đo) |
| 13 | Mesh | FlexiCubes, `256³`, có màu + pháp tuyến | `res = resolution*4`, `use_color` mặc định False | Trung bình |
| 14 | Radiance field | Strivec rank 16 | `Strivec`, cần `diffoctreerast` để render | Cao |
| 15 | Mã huấn luyện | đầy đủ | có `trellis/trainers`, `trellis/datasets` nhưng không có config/script/dữ liệu | Cao |
| 16 | Xuất GLB | không có | decimate, fill holes, xatlas, bake 2500 bước từ 100 ảnh Gaussian | Cao |
| 17 | Mã hóa DINOv2 (SLAT encoder) | có | `SLatEncoder` có trong repo, không dùng khi suy luận | Cao |

---

## 7. Hình minh họa từng công đoạn

Do `illustrate_stages.py` sinh ra (cấu hình: xlarge, seed 1, 25 bước, 4 prompt: ghế quả bơ, xe ngựa, mèo hoạt hình, kính viễn vọng). Mỗi prompt có một thư mục `<out>/<tag>/<idx>_<slug>/` chứa các tệp dưới đây. Repo chỉ giữ ảnh tổng hợp `overview.png` của mỗi prompt, đổi tên thành `assets/stages/stages_<tên>.png` (`stages_avocado_chair.png`, `stages_carriage.png`, `stages_cat.png`, `stages_telescope.png`):

![](../assets/stages/stages_avocado_chair.png)

| Tệp | Nội dung | Ứng với giai đoạn |
|---|---|---|
| `stage1_step{0,1,2,4,24}.png` | dự đoán `x_0` của flow giai đoạn 1 tại các bước tương ứng, giải mã qua `D_S`, vẽ dạng điểm 3D các voxel `64³` | Mục 2 |
| `stage2_step{0,1,2,4,24}.png` | dự đoán `x_0` của SLAT tại các bước, giải mã thành Gaussian và render | Mục 3 |
| `slat_pca.png` | SLAT cuối, 3 thành phần PCA của feature 8 chiều tô màu cho từng voxel | Mục 3 |
| `dec_gaussian.png`, `dec_radiance.png`, `dec_mesh_normal.png` | cùng một SLAT qua ba decoder, cùng camera (yaw 45°, pitch 30°, r = 2, fov 40°) | Mục 4 |
| `overview.png` | ghép tất cả thành lưới 3 hàng (giai đoạn 1 / giai đoạn 2 / kết quả cuối) | Toàn pipeline |
| `stats.json` | số voxel theo bước, số Gaussian, đỉnh/mặt mesh, thời gian từng giai đoạn, VRAM đỉnh | Số liệu |
| `params.json` | số tham số từng thành phần cho base/large/xlarge | Mục 2-4 |

Cách đọc: ở `stage1_step0..2` chưa có voxel nào (dự đoán `x_0` còn mờ), `step4` đã ra khối thô (25.809 voxel với ghế), `step24` là kết quả cuối (8.659). Hàng giai đoạn 2 cho thấy hình học cố định gần như ngay từ bước đầu (vì cấu trúc đã có) còn màu và texture hiện dần.

Tái tạo: `python illustrate_stages.py --model xlarge --tag stages` và `python illustrate_stages.py --params-only --params-models base,large,xlarge --tag params`.

---

## 8. Cấu hình checkpoint đã kiểm chứng và các điểm còn chưa chắc

**Đã kiểm tra trực tiếp** trên Hugging Face, các file `microsoft/TRELLIS-text-xlarge/pipeline.json` và `ckpts/*.json`:

| Tham số | Giá trị trong checkpoint công bố | Paper ghi | Nhận xét |
|---|---|---|---|
| Sampler (cả 2 giai đoạn) | `FlowEulerGuidanceIntervalSampler`, `sigma_min = 1e-5` | Euler | khớp |
| Số bước | **25** | 50 | checkpoint dùng ít bước hơn; E3 cho thấy 10 bước gần bằng 50 bước |
| CFG strength | **7,5** | 3 | checkpoint dùng CFG cao hơn nhiều; E3 cho thấy CFG 3 kém hơn rõ |
| `cfg_interval` | **[0,5; 0,95]** | không nêu | CFG chỉ áp dụng khi t ∈ [0,5; 0,95]; ở đầu (t > 0,95) và cuối (t < 0,5) chỉ dùng dự đoán có điều kiện |
| `rescale_t` | **3,0** | không nêu | lưới thời gian t' = 3t / (1 + 2t): nhiều bước hơn ở vùng nhiễu cao |
| `slat_normalization` | mean, std 8 chiều (ví dụ mean[0] = −2,17, std ≈ 2,1–2,7) | không nêu | SLAT được chuẩn hóa khi huấn luyện flow; khi suy luận nhân std, cộng mean |
| G_S (xlarge) | `resolution 16`, `in_channels 8`, `patch_size 1`, `model_channels 1280`, 28 khối, 16 head, `cond_channels 768`, `pe_mode ape` | lưới 16³×8 | khớp |
| G_L (xlarge) | `resolution 64`, `in/out_channels 8`, `patch_size 2`, `num_io_res_blocks 3`, `io_block_channels [256]`, `model_channels 1280`, 28 khối | gói 2³ bằng sparse conv | khớp: `patch_size 2` là khối downsample 2³ mô tả ở mục 3.4 của paper |
| Sparse structure decoder | `latent_channels 8`, `channels [512,128,32]`, conv3d, dùng chung từ `TRELLIS-image-large` | — | 3 decoder SLAT cũng dùng chung từ mô hình image |
| Text encoder | `openai/clip-vit-large-patch14` (768 chiều) | CLIP | khớp |

**Còn chưa chắc:**
1. Cấu hình huấn luyện (phân bố t, loại loss của VAE cấu trúc) không có trong repo. Code trainer vendored có mặc định khác paper (logitNormal(0,1) so với (1,1) trong paper; BCE so với Dice), nhưng không có file config để biết tác giả thực sự dùng giá trị nào.
