# Verilog-GPT2

从零训练一个面向 Verilog 代码生成的 GPT-2：包含数据清洗、专用 BPE 分词器、领域预训练、合成指令数据、监督微调和可编译性评估。

> Train a 124M-parameter GPT-2 from scratch for Verilog generation, then instruction-tune and evaluate it with reproducible generation and compilation metrics.

## 项目亮点

- 完整训练链路，而不只是调用现成大模型 API
- 针对 Verilog 训练 32K Byte-level BPE 分词器
- 约 124M 参数 GPT-2 领域预训练与两阶段训练流程
- 使用外部代码模型构造指令数据，支持并发、失败重试、内容去重和可靠断点续传
- SFT 阶段屏蔽 prompt token，只在目标 Verilog 上计算语言模型损失
- 提供 Icarus Verilog 编译率、BLEU 和逐样本预测报告
- 路径、超参数和密钥均通过 CLI 或环境变量配置

## 系统流程

```mermaid
flowchart LR
    A["Raw Verilog JSONL"] --> B["Cleaning and deduplication"]
    B --> C["32K BPE tokenizer"]
    B --> D["GPT-2 domain pre-training"]
    B --> E["Instruction synthesis"]
    C --> D
    D --> F["Supervised fine-tuning"]
    E --> F
    F --> G["Generation evaluation"]
    G --> H["Compile rate / BLEU / reports"]
```

## 项目结构

```text
.
├── clean_data.py             # JSONL 清洗与训练语料构建
├── train_tokenizer.py        # Verilog Byte-level BPE
├── instruction_generate.py   # 合成指令数据
├── pre_train.py              # GPT-2 领域预训练
├── sft_train.py              # 指令微调
├── demo_cli.py               # 交互式生成演示
├── evaluate_model.py         # 生成与编译率评估
├── tests/                    # 轻量单元测试
└── .github/workflows/ci.yml  # 自动语法检查与测试
```

## 快速开始

### 1. 安装环境

建议使用 Python 3.10 或 3.11，以及支持 CUDA 的 PyTorch 环境。

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 准备与清洗数据

输入文件应为 JSONL，每行至少包含一个 `text` 字段：

```json
{"text": "module counter(...); ... endmodule"}
```

```bash
python clean_data.py \
  --input data/raw/verilog.jsonl \
  --target-count 60000
```

默认生成：

- `data/processed/verilog_corpus.txt`
- `data/processed/pretrain.csv`

使用公开数据前，请自行确认数据集许可证和再分发要求。

### 3. 训练专用分词器

```bash
python train_tokenizer.py \
  --corpus data/processed/verilog_corpus.txt \
  --output-dir artifacts/tokenizer
```

### 4. 领域预训练

```bash
python pre_train.py \
  --tokenizer artifacts/tokenizer \
  --dataset data/processed/pretrain.csv \
  --output-dir artifacts/pretrain \
  --precision auto
```

主要默认配置：12 层、768 hidden size、12 attention heads、1024 token context。所有训练超参数都可通过 `--help` 查看和覆盖。

### 5. 生成指令数据

先配置 API，切勿把真实 Key 写进源码：

```bash
# Linux/macOS
export LLM_API_KEY="your-key"

# Windows PowerShell
$env:LLM_API_KEY="your-key"
```

```bash
python instruction_generate.py \
  --input data/processed/pretrain.csv \
  --output data/processed/sft.csv
```

输出使用内容哈希作为 `sample_id`，因此任务中断后可以安全续传，异步请求完成顺序不会导致漏处理或重复处理。

### 6. 指令微调

```bash
python sft_train.py \
  --tokenizer artifacts/tokenizer \
  --model artifacts/pretrain/final \
  --dataset data/processed/sft.csv \
  --output-dir artifacts/sft \
  --precision auto
```

### 7. 交互演示

```bash
python demo_cli.py --model artifacts/sft/final
```

示例输入：

```text
Create an 8-bit synchronous counter with active-low reset and an overflow flag.
```

## 评估

准备一个至少包含 `instruction` 列的 CSV；如果同时包含 `output`，还会计算 BLEU。安装 [Icarus Verilog](https://steveicarus.github.io/iverilog/) 后自动计算语法编译通过率。

```bash
python evaluate_model.py \
  --model artifacts/sft/final \
  --dataset data/eval/verilog_eval.csv \
  --output reports/evaluation.json
```

建议在简历和 README 中报告以下指标：

| Model | Eval samples | Validation loss | Compile rate | Testbench pass rate |
|---|---:|---:|---:|---:|
| Pre-trained GPT-2 | 待复现实验 | 待复现实验 | 待复现实验 | 待复现实验 |
| + Instruction tuning | 待复现实验 | 待复现实验 | 待复现实验 | 待复现实验 |

仓库不虚构尚未复现的实验数字。完成训练后，请把 `reports/evaluation.json` 中的真实结果更新到此表，并补充训练硬件、耗时与随机种子。

## 测试

轻量测试不需要下载模型：

```bash
python -m unittest discover -s tests -v
```

GitHub Actions 会在每次 push 和 pull request 时执行语法检查与单元测试。

## 已知限制

- 代码生成质量依赖训练数据质量、去重策略和算力；当前仓库不包含数据集或模型权重。
- 编译成功只能证明语法和静态结构基本有效，不能替代 testbench 功能验证。
- 自动生成的指令可能包含噪声，正式实验应进行抽样审计或质量过滤。
- 当前模型上下文长度为 1024 token，不适合生成大型多模块设计。

## 安全说明

- API Key 只通过环境变量提供。
- `.env`、数据、模型权重和训练产物默认不会提交到 Git。
- 如果密钥曾经出现在 Git 历史中，应立即在服务商处吊销并轮换；只删除当前文件中的字符串并不能使旧密钥恢复安全。

## License

尚未指定开源许可证。在仓库所有者确认数据和代码授权范围前，请不要将本项目视为已授权再分发的软件。
