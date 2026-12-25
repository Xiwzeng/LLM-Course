# 医疗 RAG 问答系统任务清单

本清单以 `Project_KRR_Zxw` 的实体识别、Neo4j 医疗知识图谱和 Ollama 接口为基础，对照课程 `01-NLP` 作业要求。Demo 面向中文医疗知识科普，首批覆盖疾病概念、症状、检查和就诊科室。先完成可引用、可拒答的文档 RAG，再验证多轮、长上下文和图谱融合的效果。[01-NLP 作业说明](https://github.com/CAI-testbooks/LLM-Course/blob/main/LLM-Course-Assignments-2026/01-NLP/README.md)

## 执行顺序与里程碑

| 顺序 | 阶段 | 完成标志 |
| --- | --- | --- |
| 1 | 环境、基线与长上下文预检 | **已完成**。专用图谱已导入，旧流程基线可复跑，长上下文预检实测 34,616 tokens |
| 2 | 语料、评测集与向量索引 | **已完成**。5,300 条原始问答，24 条固定评测用例，13,361 个向量块，独立重建及溯源验证通过 |
| 3 | 纯向量问答、引用与拒答 | **已完成**。真实 HTTP 问答、引用回查、澄清、证据不足及冲突拒答、服务故障均通过验收 |
| 4 | 多轮、长上下文与 Web Demo | **已完成**。浏览器流程通过。长文档前、中、后证据均正确回查，近上限实测 39,628 tokens |
| 5 | 图谱融合 | **已完成**。API 和 Demo 可切换模式。Neo4j 不可用时回退，3 道图谱开发题均答对并回查了引用 |
| 6 | 正式评测与作业提交 | **本地评测与复现已验证**。三组逐题结果、署名报告和图表已归档 |

阶段 1 的长上下文预检可以和阶段 2 的数据工作并行。此清单中的文件和命令属于拟实现的接口，随对应阶段落地后再勾选。

## 现有模块复用

| 模块 | 复用方式 | 相关任务 |
| --- | --- | --- |
| [Flask 问答入口](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/Project_KRR_Zxw/system/app.py) | 记录旧问答结果作为原项目基线。抽出 Ollama 调用和图谱查询的可复用逻辑 | 阶段 1、3、5 |
| [NER 推理](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/Project_KRR_Zxw/system/predict_ner.py) 与 [现有模型配置](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/Project_KRR_Zxw/system/ner/output/model/config.json) | 复用检查点和标签映射。按进程缓存模型、tokenizer 和标签，产出供检索使用的多个候选实体 | 阶段 5 |
| [图谱导入脚本](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/Project_KRR_Zxw/data_import/data_import.py) 与 [图谱数据](https://github.com/Xiwzeng/LLM-Course/tree/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/Project_KRR_Zxw/data_import/graph_data) | 延用疾病、科室、检查、药品和症状及其关系。将导入运行在专用实验库，使用只读配置执行问答查询 | 阶段 1、5 |
| [训练入口](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/Project_KRR_Zxw/system/train.py) 与 [CoNLL 评估](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/Project_KRR_Zxw/system/ner/source/conlleval.py) | 用于可选的 NER 改进。现有 NER F1 作为实体识别指标，另建问答与引用评测 | 阶段 6、可选任务 |
| [旧聊天界面](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/Project_KRR_Zxw/system/chat/index.html) | 参考现有的消息列表、输入框和清空交互。在 FastAPI 下新增可维护的页面与证据卡片 | 阶段 4 |

## 1. 建立环境并冻结基线

- [x] 为新 RAG 模块建立 Python 3.11 虚拟环境，验证 FastAPI、Chroma、embedding 依赖可用，记录实际测试通过的依赖版本。单独记录旧 NER 检查点可运行的 Python、PyTorch 和 Transformers 组合。[环境说明](../ENVIRONMENT.md)
- [x] 加入统一配置与 `.env.example`，涵盖 Ollama 地址、模型标签、请求超时、上下文档位、向量库目录和 Neo4j 连接信息。实际凭据由运行环境提供。[配置示例](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/.env.example)
- [x] 冻结 Flask 入口、NER 检查点、提示词和图谱文件。验证疾病、药物、症状及无匹配实体四类问题，保存输入、实体、上下文、实际模型、回答和耗时。[首轮基线记录](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/Project_KRR_Zxw/baseline/stage1_results.json) · [药物补测记录](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_1/files/Project_KRR_Zxw/baseline/stage1_drug_check.json)
- [x] 核对 Bolt 监听进程属于 KRR 专用 Neo4j 5.26.33 实例。从空库以参数化方式导入 **3,333 个节点、9,921 条关系**，节点和关系逐项与源文件去重结果一致。已单独验证甲沟炎关联中医科、皮肤科。 [基线脚本](baseline/run_legacy.py)
- [x] 验证候选生成模型 `qwen3:4b-instruct-2507-q4_K_M`。短请求通过，`num_ctx=40960` 时实际处理 34,616 个输入 tokens，并正确取回开头的测试码。应用计数、耗时和答案可见环境验收记录。[环境说明](../ENVIRONMENT.md#配置验收)

**阶段一验收（2026-11-18）**

- Flask `/api/tryChat` 与 DeepSeek API 在全部五次测试中均返回 HTTP 200。疾病、症状和补测药物样题均获取了对应的一跳图谱关系，无匹配样题在空上下文下返回“未找到”。这些结果用于链路验收，正式问答质量在阶段 6 评估。
- 首轮药物样题中，NER 将“鱼石脂软膏”截成“脂软膏”，导致图谱上下文为空。这条错误已保留，供阶段 5 的实体匹配和检索回退对照。
- 当前基线使用官方 API 的 `deepseek-flash`，请求和响应均记录了该模型名称。原项目配置使用 Ollama 的 `deepseek-r1:latest`。对比实验需注明生成模型差异。基线 JSON 同时保存了代码、检查点和图谱关系文件的 SHA-256。[DeepSeek 模型说明](https://api-docs.deepseek.com/quick_start/pricing/)

从 `D:\KRR` 复跑基线时，先启动并检查本地服务，再生成新的结果文件。

```powershell
.\environment.ps1 -Action Start
.\environment.ps1 -Action Check
$output = ".\.runtime\stage1-replay-$(Get-Date -Format yyyyMMdd-HHmmss).json"
.\.venv-legacy\Scripts\python.exe .\Project_KRR_Zxw\baseline\run_legacy.py --output $output
```

专用实验库为空且已核实 7687 端口归属时，可给复跑命令加 `--load-graph` 完成首次导入。脚本使用 `MERGE` 写入，已导入时只读取并核验数据。传入 `--case drug_check` 可单独复跑补测。

## 2. 准备语料、固定评测集并构建索引

### 2.1 语料清洗与溯源

- [x] 锁定华佗医疗百科训练集版本 `2989899dd5bed83cf9bd17cf9fff9889705436e2`、Apache-2.0 许可和抽样种子 `20261118`。已下载原始 JSONL 并核验 SHA-256。[数据卡](https://huggingface.co/datasets/FreedomIntelligence/huatuo_encyclopedia_qa) · [锁定版本下载](https://huggingface.co/datasets/FreedomIntelligence/huatuo_encyclopedia_qa/resolve/2989899dd5bed83cf9bd17cf9fff9889705436e2/train_datasets.jsonl)
- [x] 从 362,420 条源记录中筛选疾病概念、症状、检查和就诊科室，清理异常文本并按规范化问题、意图规则、字符三元组近重复和答案去重。最终保留 **5,300 条不同的原始问答**。按主题抽查后，逐条比对了所有入库记录与原始行。[语料准备](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_2/files/Project_KRR_Zxw/rag/prepare_corpus.py)
- [x] 为每条记录生成稳定 `doc_id`，保存标题、正文、来源版本、训练集文件、从 1 开始的原始行号与答案序号。引用可以通过这些字段回到固定版本的数据集记录。[语料来源与筛选统计](rag/evaluation/stage6_rebuild.json)
- [x] 保存了各阶段记录数、筛选规则和主题配额。最终包含疾病概念 1,700、症状 2,000、检查 1,200、就诊科室 400 条。相同种子重新准备后的语料文件哈希一致。[验收报告](rag/evaluation/stage6_rebuild.json)

### 2.2 评测集划分

- [x] 固定开发集和测试集，各 **12 题**。在入库前按规范化问题、意图规则和三元组 Jaccard 阈值 `0.78` 筛查候选，验收时未发现入库问答与评测题在这些规则下重合。两组金标语料文档互不重叠，近重复筛查也通过了合成对照用例。[开发集](rag/evaluation/dev.jsonl) · [测试集](rag/evaluation/test.jsonl)
- [x] 评测 JSONL 已保存题目、参考答案、可接受证据 ID、预期状态和场景，适用题目附对话历史、长文档或缺失信息。逐题验证了金标证据 ID 及其支持内容。[验收脚本](rag/validate_stage2.py)
- [x] 两个分组均覆盖单轮、指代追问、话题切换、长文档、证据缺失、证据冲突和需澄清。两个合成长文档使用 Qwen tokenizer 实测为 34,504 和 34,501 tokens。合成材料随评测提供。[评测文档定义](rag/evaluation/context_documents.jsonl) · [验收报告](rag/evaluation/stage6_rebuild.json)

### 2.3 分块与向量数据库

- [x] 短问答保留整条，长记录优先在段落或句末分块。上限 320 个 BGE tokens，重叠 48 个，中间和末尾的字符偏移均已与语料核对。共生成 **13,361 块**。[索引脚本](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_2/files/Project_KRR_Zxw/rag/build_index.py)
- [x] 用 `bge-small-zh-v1.5` 编码并写入 `D:\KRR\.runtime\chroma` 中的 `medical-003a56251caa7a8b` 集合。每块保存 512 维归一化向量、`chunk_id`、`doc_id`、正文、段落/字符偏移和出处。模型权重和 tokenizer 校验值见重建记录的 `embedding.files_sha256` 字段。[索引重建记录](rag/evaluation/stage6_rebuild.json) · [BGE 模型卡](https://huggingface.co/BAAI/bge-small-zh-v1.5)
- [x] 校验了索引中的全部 ID、正文、出处、向量维度与归一化。三个疾病别名或口语化的开发集抽查中，预期证据均排第 1。单独重建了另一份 Chroma 索引，清单哈希和全部 13,361 块内容一致，抽查的 25 个向量一致。[验收报告](rag/evaluation/stage6_rebuild.json)

**阶段二验收**　5,300 条原始记录全部可以追溯，24 条评测样例的金标证据均可定位。语料清单、分块、索引与独立重建验证均通过。检索抽查基于开发集，正式问答评估在阶段 6 执行。

从 `D:\KRR\Project_KRR_Zxw` 执行以下命令。原始文件位于 `D:\KRR\.runtime\medical-corpus\raw\train_datasets.jsonl`，在新环境可从上面的锁定版本链接下载到该路径。

```powershell
$python = '..\.venv\Scripts\python.exe'
& $python -m rag.prepare_corpus
& $python -m rag.build_index
& $python -m rag.validate_stage2
```

独立重建时，给语料准备命令传入 `--output-dir ..\.runtime\medical-corpus\rebuild`，给索引命令传入 `--work-dir ..\.runtime\medical-corpus\rebuild --index-dir ..\.runtime\medical-corpus\rebuild\chroma`，再用 `rag.validate_stage2 --compare-work-dir ..\.runtime\medical-corpus\rebuild` 做对照。

## 3. 交付纯向量 RAG、引用和拒答

- [x] 接入阶段二 Chroma 集合，支持向量召回、候选去重和按 ID 回查。只用开发集做参数对照，确定首轮召回 10 条、最多选 5 块、证据正文预算 1,280 个 BGE tokens。候选余弦距离上限为 `0.40`，且最多比最近候选高 `0.025`。最终保留了 8/8 条可检索开发题的金标证据，唯一无证据开发题在过滤后无候选。 [检索实现](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_2/files/Project_KRR_Zxw/rag/retrieval.py) · [调参和验收报告](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_2/files/Project_KRR_Zxw/rag/evaluation/stage3_validation.json)
- [x] 使用本地 Ollama 的 `qwen3:4b-instruct-2507-q4_K_M` 生成结构化结果，区分证据支持、问题指代不清、证据缺失和相互冲突。 [生成实现](rag/generation.py)
- [x] 由后端校验本轮证据编号和连续原文引文，按校验后的来源生成引用编号、标题、摘录、原始行号和链接。引用或格式校验失败时只修复一次，仍失败则拒答。冲突时回传双方已校验的引文。 [服务编排](rag/service.py)
- [x] `answer`、`citations`、`status` 和 `reason` 已通过接口输出。索引不可用及模型连接失败返回 HTTP `503` 和不同错误码，模型超时返回 `504`，空问题返回 `422`，未知证据 ID 返回 `404`。
- [x] FastAPI 提供 `POST /api/chat` 和 `GET /api/sources/{chunk_id}`，真实 HTTP 联调已逐条回查回答中的引用，确认摘录和来源记录一致。 [API 入口](rag/api.py)
- [x] 验收覆盖正常回答及关键要点、指代澄清、空召回拒答、存在相关证据但缺少所问细节时拒答，以及冲突拒答。冲突用隔离的合成资料调用真实本地模型。另验证候选去重、非法引用编号修复、伪造引文拒答和依赖故障。 [验收脚本](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_2/files/Project_KRR_Zxw/rag/validate_stage3.py) · [验收报告](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_2/files/Project_KRR_Zxw/rag/evaluation/stage3_validation.json)

**阶段三验收（2026-11-19）**　纯向量单轮问答、引用回查和三类业务状态均已验证。调参和真实问答抽查使用开发集，阶段二冻结的测试集供阶段六评估。

启动本机 API 与接口文档时，可从 `D:\KRR` 执行以下命令。

```powershell
.\environment.ps1 -Action StartOllama
Set-Location .\Project_KRR_Zxw
..\.venv\Scripts\python.exe -m uvicorn rag.api:app --host 127.0.0.1 --port 8000
```

接口文档地址为 `http://127.0.0.1:8000/docs`。`POST /api/chat` 的请求体为 `{"question":"你的问题"}`。Ollama 启动后，可在项目目录运行 `..\.venv\Scripts\python.exe -m rag.validate_stage3` 复跑验收。脚本自行绑定临时端口。

## 4. 实现多轮、长上下文与 Web Demo

### 4.1 多轮对话

- [x] 服务端为会话分配 `session_id`，在进程内保存最近 6 轮及当前话题。支持 `POST /api/sessions` 分配和 `DELETE /api/sessions/{session_id}` 清空。会话空闲 2 小时后过期，服务重启后新建会话。 [会话实现](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_3/files/Project_KRR_Zxw/rag/sessions.py) · [API 入口](rag/api.py)
- [x] 判断追问并用最近话题改写为独立问题，保留已知的中文全称与缩写。每轮使用当前改写重新检索，交给生成模型的证据来自本轮。多个可能对象无法区分时返回澄清。 [会话编排](rag/service.py) · [追问改写](rag/generation.py)
- [x] 真实联调验证了两段连续对话、一次话题切换、两个会话的上下文隔离及指代歧义。清空后访问旧会话返回 `404`，新会话对无对象追问返回澄清。 [阶段四报告](rag/evaluation/stage4_validation.json)

### 4.2 长上下文

- [x] 长文档模式接受文档标题和正文。按本地 Qwen tokenizer 估算系统提示、历史、文档及本轮问题的总输入，40,960 tokens 窗口为回答预留 720 tokens、为模型模板预留 256 tokens，输入预算为 **39,984 tokens**。超预算时返回 `413` 并显示实际估算和可用上限。 [长文档预算实现](rag/generation.py)
- [x] 文档证据 ID 按会话隔离，保存原始字符偏移及行号范围。引用卡片可展开查看标题、位置和原文。已验证缺少会话、使用其他有效会话和清空会话后回查均返回 `404`。 [阶段四报告](rag/evaluation/stage4_validation.json)
- [x] 同一组合成长文档将证据置于前、中、后三处，每个请求实际送模均为 **37,342 tokens**，返回正确编号和可回查引文。逐例记录估算、实际输入、引用位置和耗时。 [阶段四报告](rag/evaluation/stage4_validation.json)
- [x] 在 Windows、Python 3.11.18、Ollama 0.40.16 及本地 `qwen3:4b-instruct-2507-q4_K_M` 上，近上限请求实际送模 **39,628 tokens**并正确引用，超过上限的 45,674 tokens 估算请求返回 `413`。长文档验收的 GPU 显存峰值采样为 **11,172 MiB**。模型、tokenizer 校验值、预算和耗时已存档。 [阶段四报告](rag/evaluation/stage4_validation.json)

### 4.3 FastAPI Demo

- [x] FastAPI 根路径提供本地聊天页，支持发送、等待、清空会话、引用卡片及粘贴文档。浏览器刷新将开启新会话，服务端原会话按空闲有效期清理。 [Demo 入口](rag/web/index.html)
- [x] 页面分别标记已答复、需要澄清、证据不足或冲突，以及接口错误。引用可展开核对节选、行号和来源。通过 390 px 视口的横向溢出检查。 [界面交互](rag/web/app.js)
- [x] 使用无窗口 Edge 通过真实本地 HTTP 完成首问、追问、引用核查、拒答、清空和长文档回答。另以模拟 HTTP `503` 核对页面错误状态。 [多轮截图](rag/evaluation/stage4_chat.png) · [长文档截图](rag/evaluation/stage4_document.png) · [验收脚本](https://github.com/Xiwzeng/LLM-Course/blob/ce32204942b9a6c176a440566ee1fdb4170f8d40/LLM-Course-Assignments-2026/01-NLP/submissions/SX2624004-%E6%9B%BE%E7%8E%BA%E7%8E%AE/week_3/files/Project_KRR_Zxw/rag/validate_stage4.py)

**阶段四验收（2026-11-19）**　真实浏览器流程、多轮会话隔离、三种长文档证据位置及接近输入上限的引用均已验证。 [阶段四报告](rag/evaluation/stage4_validation.json)

使用阶段三的启动命令，从浏览器打开 `http://127.0.0.1:8000/`。Ollama 启动后，可在项目目录运行 `..\.venv\Scripts\python.exe -m rag.validate_stage4` 复跑验收。脚本使用临时回环端口和无窗口 Edge，可通过 `KRR_BROWSER` 指向其他已安装的 Chromium 浏览器。

## 5. 接回 NER 与 Neo4j，验证图谱收益

- [x] 融合模式在进程内按需加载并缓存现有 NER 检查点、tokenizer 和标签映射，保留多个实体及原文起止位置。实体链接补充图谱全名匹配，修正旧 NER 的药名截断。实测长问题及无可链接实体时均回到纯向量检索。 [NER 封装](rag/ner.py) · [实体链接](rag/graph_retrieval.py)
- [x] Neo4j 使用参数化只读查询，由实体类型与问题意图选择关系，每个种子实体最多取两条一跳关系。可引用的关系需与本地图谱源文件一致。来源接口返回文件名、从 1 开始的三元组序号及文件 SHA-256。 [图谱检索](rag/graph_retrieval.py)
- [x] 用实体全名、别名和关系名称扩展向量检索，将可溯源的图谱事实与文档证据合并。接口返回实体、扩展查询、命中的关系、实际使用的模式和回退原因。用本地无监听端口触发真实 Bolt 连接失败，融合模式仍回答成功，证据 ID 与纯向量完全一致。纯向量请求未初始化 Neo4j 驱动。 [融合与回退](rag/hybrid_retrieval.py) · [验收报告](rag/evaluation/stage5_validation.json)
- [x] `POST /api/chat` 支持 `mode: "vector"`（默认）和 `mode: "hybrid"`，两种模式共用本地 Qwen、生成提示词、最多 5 条证据及 1,280 个 BGE tokens 的预算。真实浏览器验证了切换和图谱引用展开，阶段三的回答、澄清、拒答与引用校验回归通过。 [API 入口](rag/api.py) · [Demo](rag/web/index.html) · [验收脚本](rag/validate_stage5.py)

**阶段五验收（2026-11-19）**

| 开发集验证项 | 纯向量 | 图谱融合 |
| --- | --- | --- |
| 固定开发集有语料金标的题目命中证据 | 8/8 | 8/8 |
| 固定开发集缺失证据题的最终证据为空 | 1/1 | 1/1 |
| 补充图谱题答对且引用全部金标关系 | 0/3 | 3/3 |

三道补充题分别覆盖鱼石脂软膏的精确匹配、甲真菌病和灰指甲的别名匹配，以及两个疾病与同一科室的关系核对。融合模式的四处引用均回查到对应的图谱三元组。结果反映了这些图谱关系题的收益，固定开发集的语料证据命中数持平。阶段二冻结的开发集、测试集及评测文档 SHA-256 已核对。 [补充图谱开发题](rag/evaluation/stage5_graph_dev.jsonl) · [逐题报告](rag/evaluation/stage5_validation.json) · [别名来源](https://icdc.chinacdc.cn/sjd/sjzxxx/sjhydt/202509/t20250905_310245.html)

从 `D:\KRR` 启动本地 Ollama 和 Neo4j，再从项目目录复跑验收。脚本以临时端口验证图谱不可用场景。

```powershell
.\environment.ps1 -Action Start
Set-Location .\Project_KRR_Zxw
..\.venv\Scripts\python.exe -m rag.validate_stage5
```

## 6. 正式评测、复现与提交

- [x] `rag.evaluate` 在同一冻结测试集完成 **36 次**真实调用，保存每题答案、候选、引用、状态、延迟与实验配置。原项目走原 Flask、NER、Neo4j 和 DeepSeek API。两组 RAG 使用同一索引、Qwen 模型和提示词。 [评测入口](rag/evaluate.py) · [原项目结果](rag/evaluation/stage6_legacy.json) · [RAG 结果](rag/evaluation/stage6_rag.json)
- [x] 按参考要点审核答案和本轮事实断言，复算准确率、引用 F1、幻觉率、拒答精确率与召回率，以及回答覆盖率。旧接口缺少可核验的引用，引用 F1 为 `N/A`。逐题审计绑定到归档回答的 SHA-256。 [逐条审计](rag/evaluation/stage6_audit.json) · [指标](rag/evaluation/stage6_metrics.json)
- [x] 汇总单轮、多轮、长文档、不可回答组的适用样本数及指标，另列三种方法共同适用的 6 道单轮题。绘制准确率图和开发集拒答阈值曲线，记录冲突漏判、澄清失败、召回过滤和多余引用等误差。 [准确率图](rag/evaluation/stage6_accuracy.png) · [阈值曲线](rag/evaluation/stage6_threshold.png)
- [x] README 已写明环境、模型、固定语料、构建与启动命令、请求示例和 NER 训练入口。在独立的两个锁定 Python 环境中用缓存原始材料重建 5,300 条记录和 13,361 个向量块，核对索引，再用新索引启动服务并跑完评测。指标和两张图的重放 SHA-256 与归档版本一致。 [复现说明](README.md) · [独立重建验收](rag/evaluation/stage6_rebuild.json)
- [x] 完成曾玺玮（SX2624004）的课程 Markdown 报告，含方法、数据版本、防重合检查、评分口径、指标、图表、失败案例和 Demo 截图。 [课程报告](SX2624004-曾玺玮-01-NLP.md)
- [x] 按课程要求整理署名报告 `01-NLP/submissions/SX2624004-曾玺玮-01-NLP.md`，四周源码、图表和复现入口放在同级的 `SX2624004-曾玺玮/` 目录。[课程 Fork](https://github.com/Xiwzeng/LLM-Course)
- [ ] 向课程上游仓库提交 PR。[PR 草稿](01-NLP-PR.md) · [NLP 专项提交要求](https://github.com/CAI-testbooks/LLM-Course/blob/main/LLM-Course-Assignments-2026/01-NLP/README.md)

**阶段六本地验收（2026-11-19）**　自建基线答对 4/10 道适用题，纯向量和图谱融合均答对 6/12 道。共同单轮范围分别为 3/6、4/6、4/6。两组 RAG 均从超 32k tokens 的材料末尾提取到正确编号并回查了引文。图谱融合在固定测试集上与纯向量准确率持平，引用 F1 分别为 73.7% 和 77.8%。 [报告与失败案例](SX2624004-曾玺玮-01-NLP.md) · [阶段六复跑命令](README.md#复跑阶段六)

## 有实验依据时再做的优化

- [ ] **检索重排。** 如果开发集显示正确证据经常出现在候选列表尾部，加入重排并比较引用 F1 和延迟。
- [ ] **NER 重训。** 如果图谱检索主要受实体边界或类别错误影响，先修复现有验证集和测试集重合、训练集与验证集样本重复的问题，再复用原训练入口。将 NER F1 与下游检索收益一起报告。
- [ ] **LoRA / SFT。** 如果证据召回和引用校验已经达标，错误仍主要出现在证据综合或格式遵循上，再考虑微调。固定数据划分并保留微调前的结果作为对照。
