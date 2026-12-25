# [作业01-NLP] SX2624004 曾玺玮 - 领域特定RAG问答系统

## 作业与代码

- 学号 SX2624004，姓名 曾玺玮
- [课程 Fork](https://github.com/Xiwzeng/LLM-Course)
- 作业报告为 `SX2624004-曾玺玮-01-NLP.md`。提交目录为 `LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-曾玺玮/`。同时提交报告引用的图表、评测产物和项目链接。 [本地报告](SX2624004-曾玺玮-01-NLP.md)
- Demo 使用 FastAPI 本地运行，报告中附多轮与长文档截图。公开 Demo 链接如有可补充。

## 实现摘要

- 清洗并索引 5,300 条中文医疗百科问答，提供可回查引用、长文档和多轮改写。
- 同一问答入口支持纯向量和 Neo4j 图谱融合。图谱连接失败时保留纯向量证据。
- 在固定测试集上对照首周自建基线、纯向量与图谱融合。报告给出可复算指标、失败案例和拒答阈值曲线。

## 本地验证

已在锁定依赖的新虚拟环境中重建语料和索引，复核 13,361 个向量块与固定输入哈希。三组共运行 36 次，逐条输出与审计随报告提供。启动及复跑步骤在项目 README。

提交时按课程 Fork 当前的 PR 模板填写必填字段。 [课程提交要求](https://github.com/CAI-testbooks/LLM-Course/blob/main/LLM-Course-Assignments-2026/01-NLP/README.md)
