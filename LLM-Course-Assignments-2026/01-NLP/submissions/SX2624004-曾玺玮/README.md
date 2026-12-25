# 中文医疗 RAG 问答系统 · 复现入口

曾玺玮（SX2624004）。[实验报告](SX2624004-曾玺玮-01-NLP.md) · [代码仓库](https://github.com/Xiwzeng/LLM-Course) · [正式指标](week_4/files/Project_KRR_Zxw/rag/evaluation/stage6_metrics.json)

## 四周源码

| 周次 | 内容 | 验证记录 |
| --- | --- | --- |
| [第 1 周](week_1/README.md) | Flask、NER、Neo4j 和 DeepSeek API 基线 | [首轮测试](week_1/files/Project_KRR_Zxw/baseline/stage1_results.json) · [药名补测](week_1/files/Project_KRR_Zxw/baseline/stage1_drug_check.json) |
| [第 2 周](week_2/README.md) | 语料、Chroma、纯向量 RAG 和证据回查 | [数据处理](week_2/files/Project_KRR_Zxw/rag/evaluation/stage2_validation.json) · [纯向量问答](week_2/files/Project_KRR_Zxw/rag/evaluation/stage3_validation.json) |
| [第 3 周](week_3/README.md) | 多轮、长文档和 FastAPI Demo | [会话、长文档与网页](week_3/files/Project_KRR_Zxw/rag/evaluation/stage4_validation.json) |
| [第 4 周](week_4/README.md) | 图谱融合、降级回退、正式评测及附加实验 | [图谱融合](week_4/files/Project_KRR_Zxw/rag/evaluation/stage5_validation.json) · [正式评测](week_4/files/Project_KRR_Zxw/rag/evaluation/stage6_metrics.json) |

## 组装与环境

在当前学生目录打开 PowerShell，将四周文件按顺序合并到一个新目录或空目录。复算报告中的指标和图表只需要归档数据及相应的 Python 依赖。

```powershell
$run = Join-Path $PWD 'KRR-复现'
.\week_1\assemble.ps1 -Week 4 -OutputDir $run
```

完整运行基线和图谱融合需要另行提供的 NER 模型附件。首次组装时在命令末尾加 `-AssetRoot '模型附件根目录'`，替换为包含 `Project_KRR_Zxw` 的附件目录。脚本会核对 SHA-256 并复制基线的 `ner_model.ckpt` 和融合的 `model.safetensors`。 [首周模型清单](week_1/assets.json) · [第四周模型清单](week_4/assets.json) · [环境与锁定模型下载](week_4/files/ENVIRONMENT.md)

按照环境说明恢复 Python 3.11.18 依赖与服务。原始华佗问答文件放在组装环境的 `.runtime/medical-corpus/raw/train_datasets.jsonl`。图谱导入使用项目内的固定 JSON，首次通过 `baseline/run_legacy.py --load-graph` 导入专用空库。联网复跑自建基线时，使用复现者本机授权的 DeepSeek API 凭据。 [锁定原始语料](https://huggingface.co/datasets/FreedomIntelligence/huatuo_encyclopedia_qa/resolve/2989899dd5bed83cf9bd17cf9fff9889705436e2/train_datasets.jsonl) · [构建与启动命令](week_4/files/Project_KRR_Zxw/README.md)

## 从归档复算结果

从组装后的项目目录执行。评分命令使用固定测试集、已归档逐题输出和审计记录。绘图命令用安装了 `matplotlib==3.10.8` 的 Python 执行，`--font` 可指定本机中文字体。

```powershell
Set-Location (Join-Path $run 'Project_KRR_Zxw')
$rag = '..\.venv\Scripts\python.exe'
& $rag -m rag.score_evaluation --runs rag/evaluation/stage6_legacy.json rag/evaluation/stage6_rag.json `
    --output ..\.runtime\stage6-metrics-recheck.json
python -m rag.plot_evaluation --supplement rag/evaluation/stage6_supplement.json `
    --output-dir ..\.runtime\stage6-figures
```

## 实际运行与补测

准备模型、索引、Ollama 和 Neo4j 后，从同一目录运行以下命令。全量评测调用已配置的 DeepSeek API。独立复跑的答案可按报告口径重新审计，正式报告的逐题记录随包提供。

```powershell
& $rag -m uvicorn rag.api:app --host 127.0.0.1 --port 8000
# 在另一个 PowerShell 中，从同一项目目录运行
$rag = '..\.venv\Scripts\python.exe'
& $rag -m rag.evaluate --mode all --output ..\.runtime\stage6-replay.json
& $rag -m rag.analyze_experiments --output ..\.runtime\supplement-replay.json
& $rag -m rag.run_multiturn --output ..\.runtime\multiturn-replay.json
& $rag -m rag.capture_report_demo --output-dir ..\.runtime\demo-figures
```

报告展示 [六轮对话](week_4/files/Project_KRR_Zxw/rag/evaluation/stage6_demo_six_turns.png)和 [长文档取证](week_4/files/Project_KRR_Zxw/rag/evaluation/stage6_demo_document_end.png)。运行后可访问 [本机 Demo](http://127.0.0.1:8000/) 和 [接口说明](http://127.0.0.1:8000/docs)。如需复跑原 NER 训练，请从组装项目的 `system/` 目录执行 `..\..\.venv-legacy\Scripts\python.exe train.py`，并按 [模型清单](week_1/assets.json)准备可选的预训练初始权重。
