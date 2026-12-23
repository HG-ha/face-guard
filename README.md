# face-guard

高性能、零 Python 运行时的肖像合规检测服务（Rust + `axum` + `ort`），内置可视化识别测试与动态底库录入控制台。

适用于**平台内部内容安全 / AIGC 防护栏**场景：检测图片或视频中是否出现底库内受保护肖像（版权肖像、公众人物等），支持**免重训动态增删人物**。

## 特性

- **纯 Rust 推理管道**：`YuNet` ONNX 3 尺度解码 + NMS + 5 点 Umeyama 相似变换对齐 + 双线性重采样，零 OpenCV C++ 依赖。
- **双模识别支持**（环境变量一键切换，自动识别 `128` / `512` 维）：
  - 默认：**`fal/AuraFace-v1`**（`Apache-2.0`，248.6 MB，512 维，LFW `99.52%`）——适合 GPU 服务器。
  - 可选：**`SFace`**（`Apache-2.0`，36.9 MB，128 维，LFW `99.22%`）——适合纯 CPU / 边缘设备。
- **速度优化**：`fast_image_resize` 零拷贝缩放、`rayon` 多线程 + 8 路展开余弦检索、`O(N)` Top-K 选择。
- **防误报门控**：
  - 视频自动过滤低置信度、过小、模糊、越界黑边裁切及极端侧脸。
  - 内置 `Top1 - Top2` 差值（`gap >= 0.05`）门控，显著压低 `1:10,000+` 大库同族群误报。
- **免重训动态底库**：网页端上传图片/短视频即可即时提取向量入库，原子写入 `.bin` 与 `.json`（`10,000` 人 FP16 向量在 512 维下仅约 **10 MB**，128 维下仅 **2.5 MB**）。

## 实测性能（NVIDIA GB10 CUDA，`2000×1333` 图片，10,219 人 / 13,355 模板）

| 模型 | 体积 / 底库 | `detect` | `align` | `embed` | `search` | 端到端总计 | CPU 单脸识别 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AuraFace-v1`**（默认） | 249 MB / 13 MB | `8.0 ms` | `0.12 ms` | `6.3 ms` | `1.5 ms` | **`15.9 ms`** | `64.2 ms` |
| **`SFace`**（`REC_MODE=sface`） | 37 MB / 3.3 MB | `12.8 ms` | `0.12 ms` | `0.87 ms` | `0.48 ms` | **`14.3 ms`** | **`4.87 ms`** |

## 快速开始

### 方式一：下载预编译 Release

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
./face-guard-rs
```

### 方式二：源码编译

```bash
bash scripts/download_models.sh ./models
export ORT_DYLIB_PATH=/path/to/libonnxruntime.so
cargo run --release
```

浏览器打开 `http://127.0.0.1:8080`：
- **识别测试**：上传图片或短视频，查看检测标注框、候选相似度、`gap` 差值与各阶段耗时。
- **底库录入**：输入姓名与分类，上传 1~多张参考照（建议重点人物 3~5 张不同角度）或视频，立即生效。
- **底库管理**：搜索或删除条目。

> 视频抽帧功能依赖系统安装 `ffmpeg`。

### 环境变量

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `PORT` | `8080` | HTTP 监听端口 |
| `REC_MODE` | 自动按文件名推断 | `arcface`（RGB `[-1..1]`）或 `sface`（BGR `[0..255]`） |
| `DET_ONNX` | `./models/face_detection_yunet_2023mar.onnx` | YuNet 模型路径 |
| `REC_ONNX` | `./models/auraface_glintr100.onnx` | 识别模型路径 |
| `GALLERY_BIN` | `./data/watchlist_embeddings_fp16.bin` | FP16 向量矩阵文件 |
| `GALLERY_META` | `./data/watchlist_meta.json` | 底库元数据 JSON |
| `INDEX_HTML` | `./static/index.html` | 前端控制台页面路径 |
| `ORT_DYLIB_PATH` | — | ONNX Runtime 动态库路径 |

## 推荐阈值（基于 `1:13,355` 同族群真实误报压测）

以 `AuraFace-v1` 在 **13,355 条模板**上的实测分布为参考（旧 `1:1` 阈值 `0.37` 的同族群误报率高达 `73.3%`，不可直接用于 `1:N`）：

- **告警（Hit）**：`≥ 0.55` **且** `Top1 - Top2 gap ≥ 0.05`（压测误报率 **~1.0%**）
- **灰区复核（Review）**：`0.46 ~ 0.55`
- **放行（Clear）**：`< 0.46`

## 模型与合规说明

- **本仓库不打包任何预训练模型权重、数据集、人脸原图或生物特征向量库**（`AuraFace-v1` 单文件 249 MB 亦超过 GitHub 100 MB 限制）。
- 请通过 `scripts/download_models.sh` 从官方上游下载：
  - `YuNet`（`MIT`）— OpenCV Zoo
  - `fal/AuraFace-v1`（`Apache-2.0`）— Hugging Face
  - `SFace`（`Apache-2.0`，可选）— OpenCV Zoo
- 保留 `LICENSE`（MIT）和 `NOTICE`。生产环境处理真实人物人脸特征时，请遵循所在地区的隐私与个人信息保护法规（如 PIPL、GDPR 等），建议内部风控场景仅输出风险判定与类别并加密存储底库。
