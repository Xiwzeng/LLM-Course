# 第 1 周 · 自建医疗问答基线

曾玺玮（SX2624004）

本周实现课程项目的首个端到端基线。用 Flask 接收问题，通过 NER 提取实体，从 Neo4j 读取医疗图谱关系，再用 DeepSeek API 根据问题和图谱上下文生成回答。`files/` 包含接口、NER 推理及训练入口、图谱数据及导入脚本、旧网页、锁定依赖和回放记录。 [基线入口](files/Project_KRR_Zxw/system/app.py) · [基线验收](files/Project_KRR_Zxw/baseline/stage1_results.json)

| 周次 | 工作 |
| --- | --- |
| 第 1 周 | 实现并验证 Flask、NER、Neo4j 和 DeepSeek API 基线 |
| 第 2 周 | 清洗医疗语料，冻结评测集，构建向量库，接通纯向量 RAG 与引用 |
| 第 3 周 | 实现多轮追问、长文档和 Web Demo |
| 第 4 周 | 接入图谱融合与回退，用自建基线、纯向量和融合模式做正式对照 |

## 问题与解决方案

| 遇到的问题 | 解决方案与验证 |
| --- | --- |
| 在 Windows 接回已有 NER 检查点时，需要匹配 Transformers、PyTorch 和 CRF 版本 | 锁定基线依赖，加载本地检查点完成 CPU 实体推理，保留训练入口和对应模型配置 |
| 基线需要稳定取得医疗实体关系 | 在专用 Neo4j 实例导入并校验 3,333 个节点、9,921 条关系，回放验证疾病、药名、症状和无匹配实体四类输入 |
| 本地下载 DeepSeek 权重耗时 | 通过 DeepSeek API 完成生成调用，记录模型、状态和时延。密钥由本机 `api.txt` 提供 |
| NER 可能将药名截断，导致匹配失败 | 保留截断样例，并用另一个药名确认药物检索链路。将全名补全和别名匹配列为第 4 周的融合任务。 [药物补测](files/Project_KRR_Zxw/baseline/stage1_drug_check.json) |

## 按周上传与组装

每次把当周目录加入课程 Fork 的 `LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-曾玺玮/`，从 `week_1` 到 `week_4` 提交。各周 `files/` 保留项目的相对路径，后一周同名文件代表当周修改后的版本。组装脚本按周叠加，在新目录生成 `KRR` 布局。各周的 `.gitattributes` 用于保持归档文件的字节和校验值。

在 Fork 工作区提交第 1 周。后续每周换成对应目录和该周 README 中的提交标题。

```powershell
git add -- 'LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-曾玺玮/week_1'
git diff --cached --stat
git commit -m "week 1: implement and validate the medical QA baseline"
git push
```

从学生提交目录（包含 `week_1`）执行，`-Week` 选已上传的周数，`-OutputDir` 指向新目录或空目录。

```powershell
.\week_1\assemble.ps1 -Week 1 -OutputDir .\krr-week1
```

约 394 MiB 的原 NER 检查点超过 GitHub 普通 Git 的单文件限制，所以只在 [模型资产清单](assets.json) 记录路径、用途和 SHA-256。本机有原项目时可在组装命令后加 `-AssetRoot D:\KRR`，由脚本验证并放回对应路径。可选训练权重通过 `-IncludeTrainingWeights` 恢复。提供给复现者的模型可经课程认可的附件方式或 Git LFS 单独交付。密钥、`.env`、运行缓存、虚拟环境和本地重建的数据库留在工作机。 [GitHub 文件大小说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

## 本周复现

组装后按环境说明安装基线依赖，恢复 NER 检查点并启动 Neo4j。从 `Project_KRR_Zxw` 执行 `baseline/run_legacy.py --output ...` 回放。 [项目启动与命令](files/Project_KRR_Zxw/README.md) · [环境与模型](files/ENVIRONMENT.md)

