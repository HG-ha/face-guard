# face-guard

高性能、零 Python 运行时的肖像合规检测引擎（Rust + `axum` + `ort`），集 **原生高并发 HTTP API**、**可视化控制台** 与 **CLI 工具** 于单个二进制文件。

适用于**平台内部内容安全 / AIGC 防护栏**场景：检测图片或视频中是否出现底库内受保护肖像（版权肖像、公众人物等），支持**免重训动态增删人物**。

## 特性

- **纯 Rust 推理管道**：`YuNet` ONNX 3 尺度解码 + NMS + 5 点 Umeyama 相似变换对齐 + 双线性重采样，零 OpenCV C++ 依赖。
- **原生高并发**：内置有界 `SessionPool`（`--workers` / `NUM_WORKERS`），**人脸路与 IP 路通过 `std::thread::scope` 并行执行**，`fast_image_resize` SIMD 缩放（`YuNet` + `SigLIP 2`），搭配 `tokio` + `spawn_blocking` + `rayon` 无锁并行余弦检索（`8` 路展开 + `O(N)` Top-K 选择）。
- **API + Web + CLI 一体化**：
  - 生产级高并发 API：`GET /healthz`、`POST /api/v1/check`（原生支持**原始二进制 `image/*` / `application/octet-stream`**、`multipart/form-data` 和 JSON `image_base64`，支持 `mask_identity=true` 脱敏、`enable_ip`、`tta` 及 IP 阈值参数覆盖，直接返回 `decision: block | review | allow`）。
  - 控制台工作台：左右分栏操作台、综合决策横幅、**支持剪贴板直接粘贴图片（`Cmd/Ctrl + V`）**、拖动滑块**前端即时重算**（无需重复上传）、人脸 `TTA` 与多模板佐证（`×N 模板`）徽章、**IP 检测卡片 / 动态录入 / 底库管理一键切换**。
  - CLI 子命令：`serve`、`check`、`enroll`、`stats`、`bench`。
- **双路合规检测（可选）**：
  - **真人肖像路**：`YuNet` + `AuraFace-v1`（默认，512 维，GPU 优选）或 `SFace`（128 维，CPU 优选），内置**零冗余自适应 `Flip-TTA`**（灰区/侧脸仅补跑 1 次翻转推理并复用原图特征）。
  - **动漫 / 游戏 / 吉祥物 IP 路**：配置 `IP_ONNX`（如 `google/siglip2-base-patch16-224` `Apache-2.0` ONNX，768 维）后自动启用，支持 `POST /api/ip/enroll` 零重训动态录入 IP 参考图，未配置时零开销关闭。
- **百分制可信度 & 防误报门控**：
  - 使用 Sigmoid 校准将原始余弦相似度映射为直观的 **`1–100%` 可信度**（默认 `threshold_pct=89.5` 对应余弦 `0.55`）。
  - 视频自动过滤低置信度、过小、模糊、越界黑边裁切及极端侧脸。
  - 内置**按不同 `qid` 去重计算**的 `Top1 - Top2` 差值（`gap >= 0.05`）门控（`top_k=1` 也无法绕过），避免同人多模板自降分，并显著压低 `1:10,000+` 大库同族群误报。
- **免重训动态底库**：通过 Web、API 或 CLI 上传图片/短视频即可即时提取向量入库，原子写入 `.bin` 与 `.json`（`10,000` 人 FP16 向量在 512 维下仅约 **10 MB**，128 维下仅 **2.5 MB**）。

## 实测性能（NVIDIA GB10 CUDA，`2000×1333` 图片，10,219 人 / 13,355 模板）

### 单流延迟

| 模型 | 体积 / 底库 | `detect` | `align` | `embed` | `search` | 端到端总计 | CPU 单脸识别 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AuraFace-v1`**（默认） | 249 MB / 13 MB | `2.3–8.0 ms` | `0.10 ms` | `6.2 ms` | `1.5 ms` | **`10.2–15.9 ms`** | `64.2 ms` |
| **`SFace`**（`REC_MODE=sface`） | 37 MB / 3.3 MB | `12.8 ms` | `0.12 ms` | `0.87 ms` | `0.48 ms` | **`14.3 ms`** | **`4.87 ms`** |

### 并发吞吐压测（`AuraFace-v1`，`concurrency=8`）

| 模式 / Worker 数 | 请求数 | **QPS** | P50 | P95 | P99 | RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CLI `bench` · `1w` | 60 | `78.1` | `92.38 ms` | `185.41 ms` | `187.09 ms` | `1185.9 MB` |
| **CLI `bench` · `2w`（默认推荐）** | 120 | **`114.1`** | **`65.03 ms`** | `159.45 ms` | `286.91 ms` | `1468.7 MB` |
| CLI `bench` · `4w`（单卡流竞争） | 120 | `69.3` | `47.87 ms` | `139.46 ms` | `1672.01 ms` | `1833.3 MB` |
| **HTTP `POST /api/v1/check` · `2w`（`image/jpeg` 原始二进制）** | 100 | `109.1` | `71.04 ms` | `108.58 ms` | `152.46 ms` | `1425.5 MB` |
| **HTTP `POST /api/v1/check` · `2w`（`multipart/form-data`）** | 100 | **`118.3`** | **`63.88 ms`** | `111.61 ms` | **`118.70 ms`** | `1425.5 MB` |
| HTTP `POST /api/v1/check` · `2w`（JSON `base64`） | 100 | `116.6` | `67.63 ms` | **`92.86 ms`** | `128.79 ms` | `1425.5 MB` |
| **双路引擎（Face + `SigLIP 2` IP）· `2w`（21.7k + 1.35k 模板，并行 + 零冗余 TTA + SIMD）** | 80 | **`64.4`** | `128.48 ms` | `172.23 ms` | **`180.53 ms`** | `1933.0 MB` |
| **人脸单路（`enable_ip=false`，21.7k 模板 + 自动 TTA）· `2w`** | 80 | **`83.7`** | `106.51 ms` | `121.29 ms` | **`128.86 ms`** | `1933.0 MB` |

> 带宽/序列化对比（同一张 `303.1 KB` JPEG）：原始二进制 `303.1 KB`、multipart `303.2 KB`、JSON base64 **`404.2 KB`（+33.3% 体积膨胀）**。内网吞吐接近（瓶颈在 GPU 推理），但公网带宽与 CPU 编解码开销推荐优先使用原始二进制或 `multipart/form-data`。
>
> 单卡 GPU 推荐 `NUM_WORKERS=2`（吞吐最高且尾延迟稳定）；多卡或大核 CPU 部署可根据显存/核数调大。

## 快速开始

### 方式一：Docker 镜像（推荐）

每次推送 `v*` 标签后，GitHub Actions 会自动发布多架构（`linux/amd64`、`linux/arm64`）镜像到：
- **GHCR**：`ghcr.io/hg-ha/face-guard`
- **Docker Hub**：`<你的用户名>/face-guard`（仓库配置 `DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN` 后自动同步）

提供两个版本：
| 标签 | 内容说明 | 适用场景 |
| :--- | :--- | :--- |
| **`:full`**（如 `:v0.2.4-full`） | 内置 **`YuNet` + `AuraFace-v1` + `SFace`** 三个商用友好模型（不含底库），**一条命令开箱即用** | 快速部署、离线/内网一键启动 |
| **`:latest`**（如 `:v0.2.4`） | 轻量镜像，**不含任何 `.onnx` 模型权重和底库文件**，需自行挂载 `/app/models` | 体积敏感、自定义模型版本 |

**开箱即用（`:full`，无需下载模型）：**
```bash
# 默认启动 YuNet + AuraFace-v1；/app/data 为空时以空底库启动，支持网页/API 动态录入
docker run -d --name face-guard -p 8080:8080 \
  -v "$(pwd)/data:/app/data" \
  -e NUM_WORKERS=2 \
  ghcr.io/hg-ha/face-guard:full

# 纯 CPU 服务器推荐直接切到内置的 SFace（单脸 4.87 ms）：
docker run -d --name face-guard -p 8080:8080 \
  -v "$(pwd)/data:/app/data" \
  -e REC_ONNX=/app/models/face_recognition_sface_2021dec.onnx \
  ghcr.io/hg-ha/face-guard:full
```

**轻量镜像（`:latest`，不含模型）：**
```bash
# 1. 下载商用友好模型到宿主机 ./models（无需提前 clone 仓库，直接复用镜像内脚本）
docker run --rm -v "$(pwd)/models:/app/models" --entrypoint bash \
  ghcr.io/hg-ha/face-guard:latest /app/scripts/download_models.sh /app/models
# 如需纯 CPU 轻量模型 SFace，把末尾参数加上 --with-sface

# 2. 启动容器（挂载模型与向量底库目录）
docker run -d --name face-guard -p 8080:8080 \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/data:/app/data" \
  -e NUM_WORKERS=2 \
  ghcr.io/hg-ha/face-guard:latest
```

> - 两个镜像均内置 `ffmpeg` 与 **CPU 版 `libonnxruntime.so v1.22.0`**（以及 `LICENSE` / `NOTICE`）。
> - **NVIDIA GPU 服务器**：挂载宿主机 CUDA 版 `libonnxruntime.so` 并通过 `-e ORT_DYLIB_PATH=/path/to/libonnxruntime.so` 覆盖。

### 方式二：下载预编译 Release

推送 `v*` 标签后，GitHub Actions 会自动在 **Releases** 页面生成以下预编译包：
- `face-guard-rs-linux-x86_64-*.tar.gz`
- `face-guard-rs-linux-aarch64-*.tar.gz`
- `face-guard-rs-macos-arm64-*.tar.gz`

解压后执行：
```bash
# 下载默认商用友好模型（YuNet MIT + AuraFace-v1 Apache-2.0）
bash scripts/download_models.sh ./models
# 如需同时下载轻量 CPU 模型 SFace：
# bash scripts/download_models.sh ./models --with-sface

# 指向你的 ONNX Runtime 动态库（GPU 推理请使用 CUDA 版 libonnxruntime.so）
export ORT_DYLIB_PATH=/path/to/libonnxruntime.so
./face-guard-rs serve --port 8080 --workers 2
```

### 方式三：源码编译

```bash
bash scripts/download_models.sh ./models
export ORT_DYLIB_PATH=/path/to/libonnxruntime.so
cargo run --release -- serve --port 8080 --workers 2
```

浏览器打开 `http://127.0.0.1:8080`：
- **识别测试**：拖拽上传、点击选择或直接 **`Cmd/Ctrl + V` 粘贴截图**；拖动阈值与 `gap` 滑块即时重算告警状态；点击人脸缩略图「录入此脸」可快速加入底库队列。
- **底库录入**：支持粘贴多张图片或批量上传参考照/视频，立即提取向量生效。
- **底库管理**：搜索或删除条目。

> 视频抽帧功能依赖系统安装 `ffmpeg`。

## HTTP API

| 端点 | 方法 | 说明 |
| :--- | :---: | :--- |
| `/healthz` | `GET` | 健康检查（返回 `status`、`workers`、`templates`、`model`、`provider`） |
| `/api/v1/check` | `POST` | 高并发检测接口（支持 `image/*` / `application/octet-stream` 原始字节、`multipart/form-data` 及 JSON `image_base64`，支持 `mask_identity` 脱敏） |
| `/api/detect` | `POST` | Multipart 图片/视频上传检测（返回标注图与缩略图，供控制台使用） |
| `/api/enroll` | `POST` | Multipart 动态录入人脸模板（免重训） |
| `/api/gallery` | `GET` | 查询/搜索底库条目 |
| `/api/gallery/:idx` | `DELETE` | 按索引删除底库模板 |
| `/api/ip/enroll` | `POST` | Multipart 动态录入动漫 / 游戏 / 吉祥物 IP 参考图（需启用 `IP_ONNX`） |
| `/api/ip/gallery` | `GET` | 查询/搜索 IP 库条目 |
| `/api/ip/gallery/:idx` | `DELETE` | 按索引删除 IP 库模板 |
| `/api/stats` | `GET` | 运行时统计（模型、维度、底库分布、IP 引擎状态、RSS） |

### 调用示例：`POST /api/v1/check`

**方式 1：原始二进制字节（推荐，零 base64 编码开销、省 33% 流量）**
```bash
curl -s -X POST "http://127.0.0.1:8080/api/v1/check?threshold_pct=90&review_pct=63&gap_min=0.05&top_k=5&mask_identity=true" \
  -H "Content-Type: image/jpeg" \
  --data-binary @test.jpg
```
（也支持 `Content-Type: application/octet-stream`。）

**方式 2：`multipart/form-data`**
```bash
curl -s -X POST "http://127.0.0.1:8080/api/v1/check" \
  -F "file=@test.jpg" \
  -F "threshold_pct=90" \
  -F "mask_identity=true"
```

**方式 3：JSON `image_base64`（兼容旧调用方）**
```bash
IMG_B64=$(base64 < test.jpg | tr -d '\n')
curl -s http://127.0.0.1:8080/api/v1/check \
  -H 'Content-Type: application/json' \
  -d "{
    \"image_base64\": \"${IMG_B64}\",
    \"threshold_pct\": 90.0,
    \"review_pct\": 63.0,
    \"gap_min\": 0.05,
    \"top_k\": 5,
    \"mask_identity\": true
  }"
```

返回示例（`mask_identity: true` 时自动隐藏姓名 / QID 等身份字段，仅保留风险判定、类别与置信度）：
```json
{
  "decision": "allow",
  "engine": "Rust (axum + ort · 2w)",
  "face_count": 1,
  "faces": [
    {
      "face_id": 1,
      "status": "clear",
      "margin_gap": 0.0017,
      "det_score": 0.929,
      "blur": 857.9,
      "best": {
        "category": "celebrity_cn",
        "category_label": "华语明星",
        "similarity": 0.4088,
        "confidence": 40.6,
        "status": "clear",
        "hit": false
      }
    }
  ],
  "latency_ms": { "detect": 2.32, "align": 0.1, "embed": 6.23, "search": 1.53, "total": 10.17 },
  "throughput_fps": 98.3,
  "rss_mb": 1425.5
}
```

#### 请求参数（Query / Form / JSON 同名）

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :---: | :---: | :--- |
| `threshold_pct` | `f32` | `89.5` | 命中拦截（`hit` / `block`）可信度阈值（`1–99.9`，对应余弦 `0.55`） |
| `review_pct` | `f32` | `63.0` | 灰区复核（`review`）可信度阈值（`1–99.9`，对应余弦 `0.46`） |
| `gap_min` | `f32` | `0.05` | 按不同 `qid` 计算的 `Top1 - next_diff_qid` 最小差值门控（`top_k=1` 也生效） |
| `top_k` | `usize` | `5` | 每张人脸返回的候选数量 |
| `mask_identity` | `bool` | `false` | `true` 时脱敏隐藏 `index`/`qid`/`name_zh`/`name_en`/`display_name`/`source` |
| `enable_ip` | `bool` | `true` | IP 引擎启用时是否并行执行动漫/游戏/吉祥物 IP 检测 |
| `tta` | `bool` | `false` | `true` 时强制所有脸使用水平翻转融合（默认仅灰区/侧脸自动触发） |
| `ip_hit_sim` | `f32` | 服务端默认 (`0.89`) | 可选：覆盖本次请求的 IP 拦截余弦阈值 |
| `ip_review_sim` | `f32` | 服务端默认 (`0.84`) | 可选：覆盖本次请求的 IP 复核余弦阈值 |

#### 输出字段说明

**顶层字段**：

| 字段 | 类型 | 可能值 / 说明 |
| :--- | :---: | :--- |
| `decision` | `string` | **`block`**（至少一张脸为 `hit`）/ **`review`**（无 `hit` 但有 `review`）/ **`allow`**（全部 `clear` 或无人脸） |
| `face_count` | `number` | 检测到的有效人脸数（`0` 时 `faces: []`、`decision: "allow"`） |
| `faces` | `array` | 每张人脸的结果数组 |
| `latency_ms` | `object` | `{ detect, align, embed, search, total }`，单位毫秒 |
| `throughput_fps` | `number` | 按本次 `total` 折算的单流等效 FPS |
| `engine` | `string` | 引擎与 Worker 数，如 `"Rust (axum + ort · 2w)"` |
| `rss_mb` | `number` | 当前进程常驻内存（MB） |

**`faces[]` 单脸字段**：

| 字段 | 类型 | 可能值 / 说明 |
| :--- | :---: | :--- |
| `face_id` | `number` | 人脸序号，从 `1` 开始 |
| `box` | `[f32; 4]` | `[x, y, w, h]` 原图像素坐标 |
| `det_score` | `number` | `0–1`，`YuNet` 人脸检测置信度 |
| `blur` | `number` | 清晰度分（拉普拉斯方差，越大越清晰；`enroll` 默认要求 `>= 12.0`） |
| `margin_gap` | `number` | 按不同 `qid` 去重计算的 `Top1 - next_diff_qid` 余弦差值 |
| `support_count` | `number` | Top-10 召回中同身份（`qid`）高分模板佐证数量（多模板命中更可信） |
| `tta_used` | `bool` | 是否触发/强制使用了水平翻转融合（`Flip-TTA`） |
| `status` | `string` | **`hit`**（`sim >= threshold && (候选仅1条 || gap >= gap_min)`）/ **`review`**（`sim >= review_threshold`）/ **`clear`** |
| `hit` | `bool` | 是否命中告警（等价于 `status == "hit"`） |
| `best` | `object \| null` | `top_matches[0]`（底库为空时为 `null`） |
| `top_matches` | `array` | 按相似度降序排列的 `Top-K` 候选 |

**`best` / `top_matches[]` 候选字段**：

| 字段 | 类型 | 脱敏时保留 | 可能值 / 说明 |
| :--- | :---: | :---: | :--- |
| `category` | `string` | 是 | 人物类型编码（见下表） |
| `category_label` | `string` | 是 | 人物类型中文标签（见下表） |
| `similarity` | `number` | 是 | 原始余弦相似度（`[-1, 1]`，保留 4 位小数） |
| `confidence` | `number` | 是 | Sigmoid 校准后的百分制可信度（`1.0–99.9`） |
| `status` | `string` | 是 | `hit` / `review` / `clear`（仅按单条 `similarity` 判断，不含 `gap`） |
| `hit` | `bool` | 是 | `similarity >= threshold` |
| `index` | `number` | 否 | 底库模板索引（可用于 `DELETE /api/gallery/:idx`） |
| `qid` | `string` | 否 | 人物唯一标识（如 Wikidata QID 或 `CUSTOM:xxxxxxxx`） |
| `name_zh` | `string` | 否 | 中文名（可为空） |
| `name_en` | `string` | 否 | 英文/副标题（与 `name_zh` 相同或为纯 QID 时为空） |
| `display_name` | `string` | 否 | 展示名（优先 `name_zh` → `name_en` → `qid`） |
| `source` | `string` | 否 | 底库来源标签（录入时写入，如 `web_enroll` 或自定义建库来源） |

#### 内置 `category` 类型枚举

底库本身支持任意自定义 `category` 字符串；内置映射关系如下（未在表中的值 `category_label` 返回 `未分类`）：

| `category` | `category_label` | 说明 |
| :--- | :--- | :--- |
| `politician` | `政治人物` | 国际政要 |
| `politician_cn` | `华语政要` | 华语地区政要 |
| `celebrity` | `明星/公众人物` | 国际明星 / 艺人 / 公众人物 |
| `celebrity_cn` | `华语明星` | 华语地区明星 / 艺人 |
| `business_public` | `商业/科技领袖` | 国际商业 / 科技人物 |
| `business_cn` | `华语企业家` | 华语地区商业 / 科技人物 |
| `athlete` | `运动员` | 国际运动员 |
| `athlete_cn` | `华语运动员` | 华语地区运动员 |
| `copyright_vip` | `版权肖像` | 签约 / 受保护版权肖像（CLI `enroll` 默认值） |
| `public_figure_lfw` / `wikidata_plus_lfw` | `公众人物` | 通用公众人物 |
| `custom` | `自定义` | 自定义分类（Web/API `enroll` 默认值） |
| `ip_anime` | `动漫/漫画 IP` | 动漫 / 漫画角色（`POST /api/ip/enroll` 默认值） |
| `ip_game` | `游戏 IP` | 游戏角色 / 形象 |
| `ip_comic` | `美漫/漫画角色` | 超级英雄 / 漫画角色 |
| `ip_mascot` | `吉祥物/形象` | 吉祥物 / 品牌形象 |
| `ip_character` | `影视/动画角色` | 影视 / 动画角色 |
| `ip_logo` | `商标/徽标` | 商标 / 徽标 |
| *其他* | `未分类` | 任意自定义 `category` 未命中内置映射时 |

#### HTTP 错误码

错误响应统一为 `{"detail": "错误描述"}`：
- `400`：图片无法解析、请求体为空、JSON/base64/multipart 解析失败
- `413`：`/api/v1/check` 请求体超过 `64 MB`
- `415`：不支持的 `Content-Type`
- `500`：推理或内部错误

## CLI 命令

所有全局配置项（`--port`、`--workers`、`--det-onnx`、`--rec-onnx`、`--rec-mode`、`--gallery-bin`、`--gallery-meta`）均支持环境变量或子命令前后传参：

```bash
# 1. 启动高并发服务（不带子命令默认也是 serve）
face-guard-rs serve --port 8080 --workers 2

# 2. 本地检测图片或视频（--mask-identity 脱敏，--json 机器可读输出）
face-guard-rs check --input photo.jpg
face-guard-rs check --input clip.mp4 --sample-fps 1.0 --mask-identity --json

# 3. 命令行免重训录入
face-guard-rs enroll --person "张三" --name-en "Zhang San" --category copyright_vip --files ref1.jpg ref2.jpg

# 4. 查看模型与底库统计
face-guard-rs stats

# 5. 内置并发压测（输出 QPS / P50 / P95 / P99 / RSS）
face-guard-rs bench --input photo.jpg --workers 2 -c 8 -n 120
```

## 环境变量

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `PORT` | `8080` | HTTP 监听端口 |
| `NUM_WORKERS` | `2` | `SessionPool` 并行推理 Worker 数 |
| `REC_MODE` | 自动按文件名推断 | `arcface`（RGB `[-1..1]`）或 `sface`（BGR `[0..255]`） |
| `DET_ONNX` | `./models/face_detection_yunet_2023mar.onnx` | YuNet 模型路径 |
| `REC_ONNX` | `./models/auraface_glintr100.onnx` | 识别模型路径 |
| `GALLERY_BIN` | `./data/watchlist_embeddings_fp16.bin` | FP16 向量矩阵文件 |
| `GALLERY_META` | `./data/watchlist_meta.json` | 底库元数据 JSON |
| `INDEX_HTML` | `./static/index.html` | 前端控制台页面路径 |
| `ENABLE_AUTO_TTA` | `true` | 自适应水平翻转融合（仅对灰区/侧脸触发，安全图零额外开销） |
| `IP_ONNX` | 空（默认关闭） | `SigLIP 2` ONNX 视觉模型路径（配置后自动启用 IP 检测路） |
| `IP_GALLERY_BIN` | `./data/ip_embeddings_fp16.bin` | IP FP16 向量矩阵文件 |
| `IP_GALLERY_META` | `./data/ip_meta.json` | IP 元数据 JSON |
| `IP_HIT_SIM` | `0.89` | IP 拦截阈值（实测普通真人 max `0.838`） |
| `IP_REVIEW_SIM` | `0.84` | IP 灰区复核阈值 |
| `ORT_DYLIB_PATH` | — | ONNX Runtime 动态库路径 |

## 推荐阈值（基于 `1:13,355` 同族群真实误报压测）

以 `AuraFace-v1` 在 **13,355 条模板**上的实测分布为参考（旧 `1:1` 阈值 `0.37` 的同族群误报率高达 `73.3%`，不可直接用于 `1:N`）：

- **拦截告警（`block` / Hit）**：可信度 **`≥ 90%`**（余弦 `≥ 0.55`）**且** `Top1 - Top2 gap ≥ 0.05`（压测误报率 **~1.0%**）
- **灰区复核（`review`）**：可信度 **`63% ~ 90%`**（余弦 `0.46 ~ 0.55`）
- **放行（`allow` / Clear）**：可信度 **`< 63%`**（余弦 `< 0.46`）

## 模型与合规说明

- **本 Git 仓库及 `:latest` 轻量镜像不打包任何预训练模型权重、数据集、人脸原图或生物特征向量库**（`AuraFace-v1` 单文件 249 MB 亦超过 GitHub 100 MB 限制）。
- **`:full` Docker 镜像**仅在构建期从官方上游拉取并内置以下 3 个商用友好模型（含 `LICENSE` 与 `NOTICE`，**仍不含任何底库/人脸原图**）：
  - `YuNet`（`MIT`）— OpenCV Zoo
  - `fal/AuraFace-v1`（`Apache-2.0`）— Hugging Face
  - `SFace`（`Apache-2.0`，可选）— OpenCV Zoo
- 保留 `LICENSE`（MIT）和 `NOTICE`。生产环境处理真实人物人脸特征时，请遵循所在地区的隐私与个人信息保护法规（如 PIPL、GDPR、BIPA 等），建议内部风控场景开启 `mask_identity: true` 仅输出风险判定与类别并加密存储底库。
