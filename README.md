# DocuMind-RAG

面向复杂长文档的 Agentic RAG 系统，以数学教材为落地场景，针对知识密集型文档中的语义碎片化、逻辑断裂和公式识别问题，构建覆盖公式修复、结构化分块、混合检索、上下文聚合与 Agent 编排的完整流程。

项目围绕数学教材中常见的定义、定理、命题、证明、例题、公式和习题等结构设计分块策略，并结合 BGE-M3 hybrid retrieval、rerank、Block 聚合和本地生成模型，实现更适合复杂知识问答场景的 RAG 流程。



## 项目特点

- 数学教材结构化分块：根据章、节、小节、主题、定义、定理、证明、例题、习题等结构生成语义块。
- 公式保护与修复：针对 Markdown/LaTeX 教材内容提供公式修复与预处理流程。
- 混合检索：基于 BGE-M3 同时生成 dense vector 与 sparse lexical weights，并写入 Qdrant。
- Rerank 重排：使用 BGE reranker 对 Top-K 检索结果进一步排序。
- Block 聚合：对被切分的长证明、长例题或逻辑块进行聚合，减少上下文割裂。
- 本地生成：通过 OpenAI-compatible 接口连接本地 llama.cpp/Qwen 服务。
- Agentic RAG：提供基于 LangGraph 的二元路由、自适应检索、自反思和 fallback 流程。
- 实验评测：包含检索阶段 MAP/MRR/Recall 评测，以及生成阶段 LLM-as-a-Judge 评测。

## 系统架构

```mermaid
flowchart LR
    A["Raw Markdown 教材"] --> B["公式修复"]
    B --> C["数学结构化分块"]
    C --> D["BGE-M3 Dense/Sparse 编码"]
    D --> E["Qdrant Hybrid Collection"]
    Q["用户问题"] --> F["Hybrid Top-K 检索"]
    E --> F
    F --> G["Rerank"]
    G --> H["Block 聚合"]
    H --> I["Qwen 本地生成"]
    I --> J["最终回答"]

    Q --> K["Agent Router"]
    K --> L["Fast-Track / Self-Refine / RAG"]
    L --> F
```

## 目录结构

```text
.
├── configs/
│   ├── config.yaml          # 主配置文件
│   └── fewShot.yaml         # 公式修复 few-shot 配置
├── Data/
│   ├── raw/                 # 原始教材 Markdown，默认不上传
│   └── processed/           # 修复后文本与 chunk 结果，默认不上传
├── model/                   # 本地 embedding/generator 模型，默认不上传
├── qdrant_storage/          # 本地 Qdrant 存储，默认不上传
├── src/
│   ├── rag/
│   │   ├── parser/          # 公式修复
│   │   ├── chunked/         # 数学结构化分块
│   │   ├── retriever/       # Qdrant 检索、rerank、Block 聚合
│   │   └── generator/       # OpenAI-compatible 生成接口
│   ├── pipeline/            # ingest / chat pipeline
│   ├── agent/               # LangGraph Agentic RAG
│   ├── evaluation/          # 评测模块
│   └── utils/               # 配置加载、Qdrant 入库
├── test/
│   ├── testset/             # 测试集
│   ├── result/              # 评测结果，默认不上传
│   ├── agentTest.py         # Agent 评测入口
│   ├── run_math_rag_v23_200.py
│   └── summary.py           # 结果汇总脚本
├── RAG_main.py              # RAG 全流程示例
├── example_agent.py         # Agent 示例
├── requirements.txt
└── requirements_agent.txt
```

## 环境准备

建议使用 Python 3.10 或 3.11。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果需要运行 Agent 示例，额外安装：

```bash
pip install -r requirements_agent.txt
```

## 配置

复制环境变量模板：

```bash
cp .env.example .env
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

主要配置项包括：

```env
SILICONFLOW_API_KEY=your_siliconflow_api_key
OPENAI_API_KEY=your_openai_api_key

QDRANT_HOST=localhost
QDRANT_PORT=6333

EMBEDDING_MODEL_PATH=./model/bge/BAAI/bge-m3
EMBEDDING_DEVICE=cpu

RERANK_URL=https://api.siliconflow.cn/v1/rerank
RERANK_MODEL_NAME=BAAI/bge-reranker-v2-m3

GENERATOR_MODEL_NAME=Qwen3-1.7B-Q8_0
GENERATOR_BASE_URL=http://127.0.0.1:8080/v1
GENERATOR_API_KEY=llama-cpp

OPENAI_JUDGE_URL=https://example.com/v1
OPENAI_JUDGE_MODEL=your_judge_model
```

`configs/config.yaml` 中保存默认配置，`.env` 中的敏感信息和本地运行参数会覆盖对应配置。

## 外部服务

运行完整系统前，需要准备以下服务或资源：

1. Qdrant

```bash
docker run -p 6333:6333 -v ./qdrant_storage:/qdrant/storage qdrant/qdrant
```

2. BGE-M3 embedding 模型

默认路径为：

```text
./model/bge/BAAI/bge-m3
```

可以通过 ModelScope、Hugging Face 或其他方式下载，并在 `.env` 中修改 `EMBEDDING_MODEL_PATH`。

3. 本地生成模型服务

项目默认通过 OpenAI-compatible 接口访问本地生成服务：

```text
http://127.0.0.1:8080/v1
```

默认生成模型名为：

```text
Qwen3-1.7B-Q8_0
```

可使用 llama.cpp server、vLLM 或其他兼容 OpenAI API 的服务。

## 数据准备

默认输入文件为：

```text
Data/raw/full.md
```

由于教材数据、模型文件、Qdrant 存储和评测结果通常体积较大或涉及版权，本仓库通过 `.gitignore` 默认排除了以下目录：

```text
Data/
model/
qdrant_storage/
test/result/
```

如果你 clone 本项目，需要自行准备教材 Markdown、embedding 模型和本地数据库。

## 运行 RAG 流程

执行完整 ingest + query 示例：

```bash
python RAG_main.py
```

该脚本包含两个步骤：

1. 公式修复、结构化分块、写入 Qdrant。
2. 对示例问题执行检索、重排、Block 聚合和生成。

也可以分别运行 ingest pipeline：

```bash
python -m src.pipeline.ingest_pipeline
```

运行后会生成：

```text
Data/processed/fixed.md
Data/processed/math_chunks.json
```

并写入默认 Qdrant collection：

```text
math_rag_hybrid
```

## 运行 Agent 示例

```bash
python example_agent.py
```

Agent 当前包含：

- Router：判断 Chat / Math 路径。
- PreRetrieve：对数学问题进行快速预检。
- MathSolver：尝试直接解答。
- ReflectiveGrader：对直接解答进行反思评分。
- QueryRewriter：检索不足时改写查询。
- Retrieve：执行 RAG 检索。
- Generate：基于上下文生成最终回答。
- Fallback：教材中未找到可靠依据时返回兜底回答。

## 评测

### 检索性能评测

检索评测关注 Top-20 检索与 Top-3 rerank 后是否命中人工标注目标 chunk，指标包括 MAP、MRR 和 Recall。

可通过 `src.evaluation.score.Score` 进行扩展，相关配置位于 `configs/config.yaml` 的 `test` 与 `retriever` 部分。

当前 200 条样本上的检索结果：

| 系统 | MAP | MRR | Recall |
|---|---:|---:|---:|
| Baseline Hybrid | 0.4416 | 0.5067 | 0.5331 |
| DocuMind-RAG | 0.7288 | 0.7608 | 0.8133 |

### 生成阶段评测

生成评测基于 200 条数学问答样本，采用 LLM-as-a-Judge，从 Correctness、Faithfulness、Answer Relevance 和 Context Relevance 四个维度评分。每项满分为 2 分。

运行全部生成评测：

```bash
python test/test.py
```

只运行 DocuMind-RAG v2.3：

```bash
python test/run_math_rag_v23_200.py
```

当前 200 条样本上的生成评测结果：

| 系统 | Correctness | Faithfulness | Answer Relevance | Context Relevance |
|---|---:|---:|---:|---:|
| Original | 0.8850 | 0.0000 | 1.6850 | 0.0000 |
| Baseline Hybrid RAG | 1.3250 | 1.0000 | 1.7750 | 1.8800 |
| DocuMind-RAG v2.3 RAG | 1.5700 | 1.2650 | 1.8700 | 1.9650 |

### Agent 评测

Agent 评测入口：

```bash
python test/agentTest.py
```

汇总 Agent 评测结果：

```bash
python test/summary.py --strict
python test/summary.py --per-field
```

Agent 评测结果默认输出到：

```text
test/result/v2.3/
```

## Baseline 与 DocuMind-RAG 对比

Baseline Hybrid 使用普通固定长度文本切分，默认 collection 为：

```text
baseline_hybrid
```

DocuMind-RAG 使用数学结构化分块，默认 collection 为：

```text
math_rag_hybrid
```

二者都采用 hybrid retrieval 与 rerank。主要区别在于检索单元的构造方式：

| 系统 | 检索单元 | 特点 |
|---|---|---|
| Baseline Hybrid | 固定长度 chunk | 简单通用，但容易切散定义、定理、证明和例题 |
| DocuMind-RAG | 数学语义/逻辑 chunk | 更贴合教材结构，并支持长逻辑块聚合 |

## 关键配置说明

| 配置路径 | 作用 |
|---|---|
| `fix` | 公式修复输入、输出、few-shot 与 API 配置 |
| `chunked` | 数学结构化分块配置 |
| `insert.math_rag_system` | DocuMind-RAG collection 入库配置 |
| `insert.baseline` | Baseline collection 入库配置 |
| `retriever` | 检索、rerank、Block 聚合配置 |
| `generator` | 本地生成模型配置 |
| `agent` | Agent 循环、自反思、fallback 与路由配置 |
| `test` | 测试集、输出路径和裁判模型配置 |

## 注意事项

- `.env` 不要上传 GitHub，仓库已默认忽略。
- `Data/`、`model/`、`qdrant_storage/` 和 `test/result/` 默认不上传。
- 首次运行需要保证 Qdrant 服务、embedding 模型和本地生成服务都已就绪。
- 如果只想复现实验结果，需要确保测试集、Qdrant collection、生成模型和 judge 模型配置与实验环境一致。
- 如果 rerank API 使用 SiliconFlow，需要配置 `SILICONFLOW_API_KEY`。

## License

目前尚未指定开源许可证。上传 GitHub 前建议根据实际需求添加 `LICENSE` 文件，例如 MIT、Apache-2.0 或仅用于学术研究的自定义许可。
