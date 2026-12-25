# Demucs wgpu

**基于 wgpu 的 HTDemucs v4 音乐源分离（Rust 实现）。**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/demucs-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/demucs-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/demucs-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/demucs-wgpu/network/members) [![License](https://img.shields.io/github/license/eclipse005/demucs-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTAsMEgxMS4zNzdWMTEuMzcySDBaTTEyLjYyMywwSDI0VjExLjM3MkgxMi42MjNaTTAsMTIuNjIzSDExLjM3N1YyNEgwWm0xMi42MjMsMEgyNFYyNEgxMi42MjMiLz48L3N2Zz4%3D)](#安装) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#安装) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#安装)

[English](README.md) · **简体中文**

Meta [HTDemucs v4](https://huggingface.co/adefossez/HTDemucs)（`htdemucs`、`htdemucs_ft`）的轻量级跨平台 Rust 实现，使用 [wgpu](https://github.com/gfx-rs/wgpu) 进行 GPU 加速。手写 CPU + wgpu 推理——不依赖 Python、torch，也不需要 CUDA 工具链。

目标很简单：把立体声混音分离为**鼓 / 贝斯 / 其他 / 人声**四轨，在 wgpu 能驱动的任何显卡（Vulkan、DX12、Metal、OpenGL）或 CPU 上本地原生运行。为 ASR 流水线提供人声隔离而构建。

### 特性

* 🦀 纯 Rust
* 🎮 wgpu GPU 加速
* 🌍 Vulkan / DX12 / Metal / OpenGL
* 🖥️ Windows / macOS / Linux
* ⚡ CPU 回退
* 📦 离线本地推理
* 🎵 HTDemucs v4（`htdemucs` / `htdemucs_ft`）
* 🎬 影视三轨分离支持（CDX'23 检查点：`music` / `sfx` / `speech`，歌声保留在 `music`）
* 🎤 面向 ASR 流水线的单轨人声模式
* 📊 分块进度回调
* 🧩 CLI + Rust 库

### 安装

作为 Cargo 依赖：

```toml
[dependencies]
demucs-core = { git = "https://github.com/eclipse005/demucs-wgpu.git" }
```

或从源码构建 CLI：

```bash
git clone https://github.com/eclipse005/demucs-wgpu.git
cd demucs-wgpu
cargo build --release        # target/release/demucs
cargo test --workspace       # 单元 + 集成测试
```

需要 Rust 1.82+（edition 2021）。不依赖 CUDA、Python 或任何外部工具链——`wgpu` 在运行时链接系统显卡驱动（Vulkan/DX12/GL/Metal）。测试会与参考转储及真实 `htdemucs` 检查点比对，缺失这些资源时自动跳过；重量级的 `htdemucs_ft` 集合与分片对比测试标记为 `#[ignore]`，可用 `cargo test --release -p demucs-core --test api_facade -- --ignored` 运行。

### 模型权重

权重**不在**本仓库内。请从 [adefossez/HTDemucs](https://huggingface.co/adefossez/HTDemucs) 的 Hugging Face 快照获取官方检查点（版权归原作者）。加载器按扩展名识别格式：`.th` / `.pth` / `.pt` 为 torch-zip 归档，其余一律按 `safetensors` 处理（配置来自文件元数据，缺省回退到内置 `htdemucs` 默认值）。`htdemucs_ft` 以 fp16 存储，加载时提升为 fp32。

| 模型（`--model`） | 指向内容 | 体积 |
|-------------------|----------|------|
| `htdemucs` | 单个文件：`955717e8-8726e21a.th` 或 `htdemucs.safetensors` | ~84 MB |
| `htdemucs_ft` | 一个**目录**，包含 `htdemucs_ft.yaml` + 四个分片 `.safetensors` | ~4 × 84 MB |

微调版本是四个单轨网络加上一个权重矩阵组成的**集合**（`htdemucs_ft.yaml`）。出厂矩阵是单位矩阵，因此每个分片恰好产生一个音轨——请以目录形式加载，而不是单个合并文件：

| 分片 | 音轨 |
|------|------|
| `f7e0c4bc.safetensors` | drums |
| `d12395a8.safetensors` | bass |
| `92cfc3b6.safetensors` | other |
| `04573f0d.safetensors` | vocals |

仅需要人声的 ASR 消费者可以完全跳过集合：人声通道与单独运行 `04573f0d` 分片逐比特一致（有测试锁定），因此只随包分发这一个分片并以 `ModelVariant::FourStem` 加载，输出相同而体积约为四分之一。加载完整集合时，`StemSelection::Some([...])` 只运行所请求音轨对应的网络。

加载器也支持影视向 **CDX'23 Demucs4 HT** 检查点（`ZFTurbo/MVSEP-CDX23-Cinematic-Sound-Demixing` 的 `.th` release 资产，约 54 MB，2690 万参数）。它把音轨分为 `music`、`sfx`、`speech` 三轨：与音乐 `vocals` 不同，`music` 轨可以保留背景唱歌，而 `speech` 针对非歌唱的台词对白。配置直接读取 `.th` pickle 中的 `kwargs`（包括 `sources`、`Fraction` 形式的 `segment`、`bottom_channels = 0`、`dconv_mode = 1`），并相应跳过通道上/下采样和 decoder 的 DConv 分支。CLI 直接把 `.th` 路径传给 `--model <path>` 即可；Rust 代码使用 `ModelVariant::Cdx23` 与 `StemId::{Music, Sfx, Speech}`（`Demucs::load` 会在加载时拒绝该模型并不产出的 `StemSelection::Some` 音轨）。可选的 GPU 与 CPU 一致性测试通过环境变量 `DEMUCS_CDX23_MODEL=<cdx23.th路径>` 启用，未设置时自动跳过（`cargo test --release -p demucs-core --test cdx23_gpu_parity`）。

### 快速上手

```powershell
# 指定 GPU 适配器，确定性输出人声
demucs separate song.wav -o out --device vulkan --shifts 0 --stem vocals

# 完整的四轨微调集合
demucs separate song.wav -o out --model htdemucs_ft --device auto

# 影视三轨分离（传入 CDX'23 检查点路径）
demucs separate clip.wav -o out_cdx23 --model /path/to/cdx23.th --device auto --shifts 0
```

```text
demucs separate <input.wav> -o <out-dir|out.wav> [options]

  -m, --model <name|path>     htdemucs | htdemucs_ft | 检查点文件 | ft 目录
  -o, --output <path>         输出目录，或单音轨时的单个 .wav
      --device <spec>         cpu | auto（先独显再集显，否则 CPU）| gpu（先独显再集显，没有则报错）| vulkan | vulkan:<idx> | <适配器名子串>
      --stem <STEM>           只输出该音轨（ASR 速记，等价 --two-stems --other-method none）
      --two-stems <STEM>      音轨 + 伴生轨，与参考 CLI 一致
      --other-method <m>      add | minus | none   （--two-stems 的伴生方式；默认 add）
      --shifts <N>            随机时移取平均；0 为确定性输出（默认 1）
      --overlap <F>           分块重叠比例（默认 0.25）
      --segment <SEC>         覆盖模型的分段长度
      --timings               打印每块耗时
      --dump-trace <dir>      记录首块激活（仅单网络）
```

其他子命令：`demucs adapters`（列出 wgpu 适配器）、`info`（模型配置与派生层表）、`compare`（两个 WAV 的 SNR），以及开发工具 `bench`、`profile`、`kernels`。内置的默认检查点路径与作者机器绑定——请通过 `--model <path>` 指定自己的权重。仅支持 `htdemucs` 家族（`htdemucs` 与 `htdemucs_ft`），输入为 float WAV。Vulkan 是验证过的 GPU 路径；CPU 路径任意平台可用。

### 作为库使用

```rust
use demucs_core::{Backend, Demucs, LoadOptions, ModelVariant, StemSelection};

// htdemucs：单个检查点文件。
let sep = Demucs::load(
    "models/htdemucs.safetensors",
    LoadOptions { variant: ModelVariant::FourStem, stems: StemSelection::All },
    Backend::Auto, // 或 Backend::Cpu，或 Backend::Gpu(DeviceSelector::parse("vulkan")?)
)?;

let stems = sep.separate(&left, &right, 44100)?;
for s in &stems {
    println!("{}: {} samples", s.id, s.left.len()); // s.id -> "drums" | "bass" | ...
}
```

需要进度（例如 GUI 任务列表）时传入回调——每个分块触发一次，且最终必然到达 `done == total`，跨时移轮次与微调集合同样成立：

```rust
let stems = sep.separate_with_progress(&left, &right, 44100, &mut |p| {
    eprintln!("{}%", p.percent());
})?;
```

`htdemucs_ft` 以相同方式从其**目录**加载（`ModelVariant::FineTuned`）。`Demucs::separate_file(path, &mut on_progress)` 直接读取 WAV（单声道会复制为立体声）；`from_bytes` 接受内存中的检查点。完整 API 见 `cargo doc -p demucs-core`。

### 为什么选择 wgpu？

本项目不依赖 CUDA、ROCm 或其他特定厂商的运行时，而是以 **wgpu** 作为统一的 GPU 抽象层。

这使得同一套 Rust 分离运行时可以覆盖不同平台与不同显卡厂商。

### 项目状态

🚧 **积极开发中**

性能与硬件兼容性仍在不同显卡上持续优化与测试。

### 相关项目

* [HTDemucs](https://huggingface.co/adefossez/HTDemucs) —— 原始模型与参考实现
* [wgpu](https://github.com/gfx-rs/wgpu)
* [demucs-native-rs](https://github.com/eclipse005/demucs-native-rs) —— CUDA 版姊妹项目；crate 结构与公开 API 相同（`Demucs::load` / `separate` / `separate_with_progress` / `Stem` / `StemSelection` / `LoadOptions` / `Backend` / `ModelVariant`），在两者之间切换消费端只需改 `Backend` 枚举与权重路径

### 许可证

MIT。HTDemucs 权重仍遵循其原始的 Meta Research / Demucs 条款，**不**包含在本仓库内。
