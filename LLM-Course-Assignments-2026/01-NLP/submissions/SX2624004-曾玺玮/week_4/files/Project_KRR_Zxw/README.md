# KRR 中文医疗知识问答

项目从自建的 Flask、中文 NER 和 Neo4j 医疗问答基线出发，增加了可切换的纯向量 RAG 与图谱融合 RAG。FastAPI Demo 提供多轮问答、长文档、引用回查、澄清与证据不足提示。 [01-NLP 实验报告](SX2624004-曾玺玮-01-NLP.md) · [任务清单](task_list.md)

## 环境和模型

在 Windows x64、Python 3.11.18、Ollama 0.40.16、Neo4j Community 5.26.33 上验证。将该项目目录放在 `KRR` 下，服务和两套依赖锁文件位于 `KRR` 根目录。按环境说明安装依赖、准备模型缓存并填写本机 `.env`。DeepSeek 凭据由原 Flask 服务读取本机凭据文件。 [KRR 环境说明](../ENVIRONMENT.md) · [配置示例](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/.env.example)

| 模块 | 配置 |
| --- | --- |
| RAG 生成 | 本地 `qwen3:4b-instruct-2507-q4_K_M`，温度 0，两种模式共用提示词 |
| 向量检索 | `BAAI/bge-small-zh-v1.5`、Chroma、余弦距离，召回 10，最多保留 5 块 |
| 图谱融合 | 原项目 RoBERTa-BiLSTM-CRF 权重、图谱全名与显式别名、Neo4j 一跳关系 |
| 原项目基线 | 原 Flask `/api/tryChat`、原 NER 与图谱、DeepSeek API `deepseek-flash` |

医疗百科语料来自华佗问答训练集的锁定版本 `2989899dd5bed83cf9bd17cf9fff9889705436e2`（Apache-2.0）。数据处理保留 5,300 条中文问答，分为 13,361 个向量块。评测集和材料定义已冻结，数据版本与去重验收见清单。 [数据卡](https://huggingface.co/datasets/FreedomIntelligence/huatuo_encyclopedia_qa) · [锁定数据文件](https://huggingface.co/datasets/FreedomIntelligence/huatuo_encyclopedia_qa/resolve/2989899dd5bed83cf9bd17cf9fff9889705436e2/train_datasets.jsonl) · [数据验收](rag/evaluation/stage6_rebuild.json)

## 从数据构建到运行

从 `KRR` 根目录启动依赖，下载的原始语料文件放在 `.runtime\medical-corpus\raw\train_datasets.jsonl`。专用 Neo4j 新库可用 `baseline/run_legacy.py --load-graph` 导入，参数和库校验见任务清单的阶段一。

```powershell
.\environment.ps1 -Action Start
.\environment.ps1 -Action Check
Set-Location .\Project_KRR_Zxw
$rag = '..\.venv\Scripts\python.exe'
& $rag -m rag.prepare_corpus
& $rag -m rag.build_index
& $rag -m rag.validate_stage2 --output ..\.runtime\stage2-replay.json
& $rag -m uvicorn rag.api:app --host 127.0.0.1 --port 8000
```

浏览器可打开 [本地 Demo](http://127.0.0.1:8000/) 和 [接口文档](http://127.0.0.1:8000/docs)。在 PowerShell 调用两种模式时，给请求体指定 `vector` 或 `hybrid`，省略 `mode` 时使用纯向量。

```powershell
$body = @{ question = '甲沟炎有哪些症状？'; mode = 'hybrid' } | ConvertTo-Json -Compress
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/chat -Method Post `
  -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

响应包含 `status`、`citations` 和检索追踪 `retrieval`。引用可通过 `/api/sources/{chunk_id}` 回查。多轮可传回上一轮的 `session_id`。长文档请求提供 `document.title` 和 `document.text`。图谱不可用时，可从 `retrieval.fallback_reason` 查看回退原因。

## 复跑阶段六

数据、索引和服务就绪后，从项目目录执行。评测脚本自行启动临时回环端口上的 FastAPI，基线通过原 Flask 路由调用配置的 DeepSeek API。`--mode all` 执行三组，`legacy`、`vector` 和 `hybrid` 可分别执行，`rag` 只执行两组本地 RAG。每次复跑指定一个新结果路径。

```powershell
$rag = '..\.venv\Scripts\python.exe'
& $rag -m rag.evaluate --mode all --output ..\.runtime\stage6-replay.json
& $rag -m rag.score_evaluation --runs rag/evaluation/stage6_legacy.json rag/evaluation/stage6_rag.json `
  --output ..\.runtime\stage6-metrics-replay.json
```

评分命令从归档回答和逐条审计重算指标。审计通过 SHA-256 绑定到具体交付文件，若重新生成的答案有变化，需按报告里的同一口径审核并生成绑定到新运行文件的新审计，然后经 `--audit` 传入。原项目基线无可取证的逐条引用，引用 F1 为 `N/A`。

### 在隔离目录重建

用环境说明里的同一 uv 和锁文件，将两个虚拟环境安装到独立目录。以下命令假定新的解释器位于 `.runtime\stage6-clean\rag-venv` 和 `.runtime\stage6-clean\legacy-venv`。独立索引比对仍读取当前已验证的主索引作为参考。

```powershell
$replay = '..\.runtime\stage6-clean'
$rag = "$replay\rag-venv\Scripts\python.exe"
& $rag -m rag.prepare_corpus --output-dir "$replay\corpus"
& $rag -m rag.build_index --work-dir "$replay\corpus" --index-dir "$replay\chroma"
& $rag -m rag.validate_stage2 --compare-work-dir "$replay\corpus" --compare-index-dir "$replay\chroma" `
  --output "$replay\data-validation.json"
& $rag -m rag.evaluate --mode all --work-dir "$replay\corpus" --index-dir "$replay\chroma" `
  --legacy-python "$replay\legacy-venv\Scripts\python.exe" --output "$replay\new-runs.json"
```

### 重新生成图表

单独的绘图环境使用 `matplotlib==3.10.8`。从项目目录运行下列命令，可生成准确率、阈值、证据流转和会话检索对照四张图。

```powershell
python -m rag.plot_evaluation --supplement rag/evaluation/stage6_supplement.json `
  --output-dir ..\.runtime\stage6-plots
```

## 原 NER 与目录

RAG 直接使用已有 NER 权重。本阶段没有 LoRA、SFT 或 NER 重训。原 NER 的可选训练入口为 `system/train.py`，预训练路径和标签设置见 `system/ner/source/config.py`。复跑原训练时，从 `system` 工作目录用旧环境执行 `..\..\.venv-legacy\Scripts\python.exe train.py`，先检查配置的训练数据、模型目录和输出路径。

| 路径 | 内容 |
| --- | --- |
| `rag/` | 语料、索引、FastAPI、检索与评测 |
| `rag/evaluation/` | 冻结评测集、源材料、逐题运行、审计、指标及图表 |
| `baseline/` | 旧流程验收、原 Flask 基线实验入口 |
| `data_import/` | 原医疗图谱数据和导入脚本 |
| `system/` | 原问答、NER 推理、训练和检查点 |
