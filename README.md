# tiny-novel-gpt：本地训练中文小说续写模型

在本地 NVIDIA 显卡上，从零训练一个 **7M～70M 参数** 的小 GPT，投喂你自己的 TXT 或 EPUB 小说，看它学着续写。

**预期请放低：** 就几十 M 参数，写不出像样长篇，也别指望能当正经创作工具。好玩的地方在于过程——从一通乱码，到渐渐像话、偶尔接上上下文，看着 loss 往下掉、续写一点点「开窍」。图个乐子，顺便摸一遍训练小模型的全流程。

默认配置（bf16、`batch_size=16`）下，训练峰值显存大约 **2～5 GB**（见下表），**6GB 及以上**即可跑满全部预设；不需要云端 GPU，不需要 HuggingFace 账号，**上传小说 → 点几下 → 看曲线 → 试续写**，全程可在浏览器里完成。

---

## 亮点

| 特性 | 说明 |
|------|------|
| **可视化面板** | 上传语料、选模型、训练、看 loss 曲线、在线续写，一条龙 |
| **多项目管理** | 玄幻、言情、试验各开一个项目，数据与模型互不干扰 |
| **四档智能预设** | 按语料大小自动推荐 `micro` / `tiny` / `small` / `medium`，防过拟合 |
| **早停 + 断点续训** | 验证 loss 不再改善自动停；随时中断，下次接着训 |
| **中文 BPE 分词** | 自动学字词组合，无需自己造词表 |
| **混合架构** | 门控因果短卷积与全局 GQA 交替，搭配 RoPE、RMSNorm 和 SwiGLU |
| **省显存设计** | bf16、梯度累积、memmap 读数据；默认设置约 2～5 GB 即可训 |
| **代码精简可读** | 核心就 `model.py` + `train.py`，方便学习和改 |

---

## 快速开始（推荐：面板）

### 1. 安装环境

**Python 3.10+**，NVIDIA 显卡 + CUDA。

```powershell
# 先装 GPU 版 PyTorch（按你的 CUDA 版本选，查 nvidia-smi）
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 再装其余依赖
pip install -r requirements.txt
pip install flask   # 面板需要
```

或直接双击 `1_安装依赖.bat`（已内置 PyTorch + Flask 安装）。

验证 GPU：

```powershell
python smoke_test.py
```

### 2. 启动面板

双击 `2_启动面板.bat`，或：

```powershell
python dashboard.py
```

浏览器打开 **http://127.0.0.1:5000**

### 3. 三步走

1. **新建项目** → 上传同类小说 `.txt`（UTF-8）或 `.epub`（可混选、多次追加）
2. **选模型大小**（系统会按数据量自动推荐）→ 点 **开始处理**
3. **开始训练** → 看实时曲线 → 训练一段时间后点 **生成** 试续写

「开始处理」会自动清理 TXT 中多余的空格、行尾空白、连续空行和疑似句中断行，保留章节标题和能从标点、空行或缩进识别的段落边界。清理只作用于训练语料，原文件保留。已处理的项目可再次点击「开始处理」。从头训练项目已有检查点时，重新处理会沿用该模型的分词器。

EPUB 支持含可读文本的无 DRM 电子书。预处理按书内的阅读顺序提取正文，保留章节标题和段落换行，跳过导航目录。预设推荐按提取后的 UTF-8 正文大小计算，无需先把 EPUB 转成 TXT。

### 用预训练底座继续训练

新建项目时选择「继续预训练」。该模式以 **Qwen3.5-0.8B-Base** 为底座，沿用其分词器，用小说原文做 LoRA 训练。从头训练项目继续使用上面的模型预设。

```powershell
python -m pip install -r requirements-pretrain.txt
```

1. 上传 TXT 或 EPUB，点击「开始处理」。预处理预留每本书最后约一成正文作为验证集。
2. 点击「开始训练」。默认跑约一轮训练语料，也可填写总步数。停止后可从最近一次评估保存的断点续训。
3. 用「用原始底座生成」和「生成」分别试续写。训练中使用最近一次保存的 LoRA 检查点，首次评估保存后即可试用。续写走 CPU，会比 GPU 慢。训练结束后，「生成」使用验证 loss 最低时保存的 LoRA 权重。

首次处理会缓存分词器，首次训练或用底座生成时会下载模型权重。重新处理追加的小说后，训练从已保存的最佳 LoRA 权重开始，并按新语料重新计步和评估。

命令行可对面板创建的继续预训练项目运行同样的流程。

```powershell
python prepare_data.py --project novel
python train.py --project novel --steps 100
python generate.py --project novel --base-only --prompt "夜色渐深，"
python generate.py --project novel --prompt "夜色渐深，"
```

---

## 模型预设

语料越少，模型应越小；选大了容易过拟合，选小了学不到位。

| 预设 | 参数量 | 推荐语料量 | 层 / 头 / 维度 | 训练峰值显存* |
|------|--------|------------|----------------|---------------|
| `micro` | ~7M | < 5 MB | 4 / 4 / 256 | ~2 GB |
| `tiny` | ~17M | 5～30 MB | 6 / 6 / 384 | ~2.5 GB |
| `small` | ~33M | 30～150 MB | 8 / 8 / 512 | ~3 GB |
| `medium` | ~70M | > 150 MB | 12 / 10 / 640 | ~5 GB |

\*显存列为切换混合架构前的参考值，测试配置为 RTX 4060 Ti、`bfloat16`、`batch_size=16`、`block_size=512` 和 AdamW。把 `batch_size` 调到 8/4 可降低占用。

拿不准就选小的。也可运行 `python recommend.py` 查看推荐（命令行模式下扫描 `data/` 目录）。

### 试用 8 层小模型

新建项目后，可在面板手动选择 `tiny-deep`。它用 8 层、8,192 词表，约 15.74M 参数；`tiny` 用 6 层、16,000 词表，约 15.59M 参数。选择后处理语料，再从头训练。

可以用自己的语料比较不同深度的混合模型。脚本先留出每部 TXT 或 EPUB 小说最后约一成的章节（没有章节标题时按行切分），仅用其余语料训练分词器，然后在同一训练时长和显存上限下运行 `tiny`、`tiny-deep` 和启用 QK-Norm 的 `tiny-deep`。报告记录验证集每字节损失（BPB，越低越好）、吞吐、峰值显存和固定开头的续写样例。

```powershell
python compare_presets.py projects/我的项目/data --seconds 180 --vram-gib 4 --output projects/hybrid-depth-comparison.json
```

### 升级已有项目

所有预设交替使用门控因果短卷积与全局 GQA。短卷积处理当前和前两个 token，全局注意力层可以访问完整的前文。6 层 `tiny` 使用 3 层短卷积和 3 层全局 GQA，设计参考了 LFM3 的短卷积分支。[LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)

原 `tiny-hybrid` 项目会显示为 `tiny`，已有混合模型可以继续训练和续写。原全注意力项目点击「开始训练」后，旧检查点及训练日志会归档到项目 `out/legacy-*` 目录，然后用已有分词数据从第 0 步训练混合模型。

---

## 命令行用法（可选）

面板底层调用的就是下面这些脚本，也支持直接命令行操作。

将 `.txt` 或 `.epub` 小说放入 `projects/<项目名>/data/`，再运行预处理。

```powershell
# 数据处理（训练 BPE 分词器 + 编码）
python prepare_data.py --project 我的项目名

# 训练（支持断点续训、早停）
python train.py --project 我的项目名

# 续写（默认读写根目录 data/ 与 out/，多项目建议用面板生成）
python generate.py --prompt "夜色渐深，" --tokens 300 --temp 0.8
```

不传 `--project` 时，使用 `config.py` 里默认的 `data/`、`out/` 路径（单项目 / 旧版用法）。

---

## 项目结构

```
tiny-novel-gpt/
├── dashboard.py          # 面板后端
├── dashboard.html        # 面板前端
├── config.py             # 全局超参与预设定义
├── model.py              # GPT 模型
├── prepare_data.py       # 数据预处理
├── novel_text.py         # TXT 和 EPUB 正文读取
├── train.py              # 训练
├── generate.py           # 命令行续写
├── recommend.py          # 按语料推荐预设
├── smoke_test.py         # 环境自检
├── projects/             # 多项目目录（面板创建）
│   └── <项目名>/
│       ├── project.json  # 预设、处理状态等元信息
│       ├── data/         # 上传的 TXT 和 EPUB
│       └── out/          # 分词器、训练数据、模型、日志
├── 1_安装依赖.bat
└── 2_启动面板.bat
```

从旧版（根目录 `data/` + `out/`）迁移到多项目，可运行：

```powershell
python migrate_to_projects.py
```

---

## 效果预期

**优先看验证 loss（val loss）**，不要只盯训练 loss。

| 验证 loss | 大致水平 |
|-----------|----------|
| ~9.7 | 未训练（随机基线） |
| 5～6 | 及格，句子开始通顺 |
| 4.5 左右 | 不错，可实用续写 |
| 4.0 左右 | 对本项目而言已经很好 |

若 **train loss 很低但 val loss 反弹**（如 train 1.x、val 6+），说明过拟合——换更小预设，或加语料，相信早停保存的最优 checkpoint。

生成质量最终以 **实际续写** 为准。小模型只会续写，不会对答，这是正常的。

### 提升效果的建议

1. **语料**：同风格、够量、干净，比盲目加大模型更有效
2. **预设**：与数据量匹配，有过拟合就降一档
3. **生成**：`temp` 0.7～0.85；给 20～50 字 prompt 作风格样例

---

## 调参速查（`config.py`）

| 想要 | 改什么 |
|------|--------|
| 显存不够（OOM，多见于 4GB 卡） | 调小 `batch_size`（如 8、4） |
| 训练更久 | 加大 `max_iters` |
| 更早/更晚停 | 调整 `patience`（配合 `eval_interval`） |
| 生成更保守 | 降低 `--temp`（如 0.6） |
| 生成更有创意 | 提高 `--temp`（如 1.0），或调 `top_k` |

更换词表后需要重新处理数据。更换模型结构后需要从头训练，词表一致时可以复用处理好的数据。已有混合模型断点的项目可以通过新建项目试用其它预设。

---

## 技术栈

- PyTorch + bf16 混合精度
- 混合架构：门控因果短卷积、全局 **GQA**（分组查询注意力）、**RoPE**、**RMSNorm** 和 **SwiGLU**
- AdamW、余弦退火学习率、梯度累积与裁剪
- Flash Attention（`scaled_dot_product_attention`）
- HuggingFace `tokenizers`（BPE）
- Flask 面板


---

## 许可

个人学习与研究使用。语料请确保你有权使用。
