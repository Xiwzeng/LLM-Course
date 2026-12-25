# KRR 本地运行环境

以下命令在组装后的 `KRR` 根目录执行。项目源码位于该目录下的 `Project_KRR_Zxw`。

| 路径 | 用途 |
| --- | --- |
| `.venv` | Python 3.11.18 的 RAG 环境，含 FastAPI、Chroma、Neo4j 驱动、Datasets、PyTorch CPU 和 Transformers |
| `.venv-legacy` | Python 3.11.18 的原项目环境，含 Flask、py2neo、PyTorch CPU、Transformers 4.42.4 和 CRF |
| `.env` 和 `.env.example` | 本机服务地址、模型标签、向量库路径和数据库配置。`.env` 包含本地数据库密码，示例文件留空 |
| `requirements-*.in` 和 `requirements-*.lock.txt` | 两套环境的直接依赖及 Windows x64、Python 3.11 的完整版本锁定 |
| `.runtime` | uv、Python、Ollama 0.40.16、Temurin Java 21 和 Neo4j Community 5.26.33，以及模型、缓存、数据库文件和日志 |

## 启动与检查

```powershell
.\environment.ps1 -Action Start
.\environment.ps1 -Action Check
```

`Start` 在后台启动本机 Ollama 和 Neo4j。`Check` 检查两个解释器、本地生成模型、BGE 权重和 Neo4j 的 Bolt 登录。单独启动服务可使用 `StartOllama` 或 `StartNeo4j`。日志位于 `.runtime\logs`。

- Ollama API 为 `http://127.0.0.1:11434`。新 RAG 使用本地 `qwen3:4b-instruct-2507-q4_K_M`，模型存放在 `.runtime\ollama-models`。
- Neo4j Bolt 为 `bolt://127.0.0.1:7687`，管理界面为 `http://127.0.0.1:7474`。专用 Neo4j 实例和数据库文件位于 `.runtime\neo4j`。首次启动脚本根据 `.env` 设置密码，复现时按项目 README 使用专用实例导入图谱。
- 中文向量模型 `BAAI/bge-small-zh-v1.5` 可以从 `.runtime\embedding\bge-small-zh-v1.5` 离线加载。`.env` 中的 `KRR_CHROMA_PATH` 是后续 RAG 知识库目录，环境检查使用独立的测试索引。

启动原项目的 Flask 服务时执行以下命令。该命令加载根目录配置，并切到旧检查点所需的工作目录。

```powershell
.\environment.ps1 -Action Legacy
```

旧问答默认通过 DeepSeek 官方 API 调用 `deepseek-flash`。在 KRR 根目录的 `api.txt` 中仅保存一行纯文本密钥，或者将 `.env` 的 `KRR_DEEPSEEK_KEY_FILE` 指向该文件。Flask 读取密钥文件，本机的 `.env` 仅记录路径。旧问答若需改用本地 Qwen，将 `KRR_LEGACY_PROVIDER` 设为 `ollama`。记录实验结果时注明实际生成模型，便于比较。[DeepSeek API 官方文档](https://api-docs.deepseek.com/)

## 配置验收

- 两套 Python 依赖均通过 `uv pip check`。旧 NER 检查点完成了 CPU 推理，Flask 成功加载 `/api/tryChat` 路由。
- FastAPI 测试路由通过。本地 BGE 模型生成了 512 维向量，Chroma 持久化索引完成写入和查询。
- Neo4j 使用本地配置完成 Bolt 登录及 `RETURN 1` 查询。验收时图谱实验库为新建空库。
- Ollama 使用 RTX 4090 D 完成 Qwen 短请求和长上下文预检。长请求实际处理 **34,616 tokens**，准确返回输入起始处的测试码。记录见 `D:\KRR\.runtime\logs\ollama-smoke.json`。
- 旧 Flask `/api/tryChat` 使用 `api.txt` 中的凭据完成了一次真实的 DeepSeek API 连通性测试。凭据缺失时，接口提示检查密钥文件。DeepSeek 的本地下载已取消，未完成的权重已清理。

## 按锁定版本恢复 Python 环境

从组装后的 `KRR` 根目录执行以下命令恢复依赖。两个环境均安装 CPU 版 PyTorch，由 Ollama 单独负责 GPU 生成推理。

```powershell
$uv = (Get-ChildItem .runtime\uv -Recurse -Filter uv.exe | Select-Object -First 1).FullName
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD.Path '.runtime\python'
$env:UV_CACHE_DIR = Join-Path $PWD.Path '.runtime\uv-cache'
& $uv venv --python 3.11.18 .venv
& $uv venv --python 3.11.18 .venv-legacy
& $uv pip sync requirements-rag.lock.txt --python .venv\Scripts\python.exe --torch-backend cpu
& $uv pip sync requirements-legacy.lock.txt --python .venv-legacy\Scripts\python.exe --torch-backend cpu
```

### 新目录所需的运行文件

没有现成 `.runtime` 时，将 Ollama Windows x64 0.40.16、Temurin Java 21 和 Neo4j Community 5.26.33 压缩包分别解压到 `.runtime\ollama`、`.runtime\java` 和 `.runtime\neo4j`。把 uv 放在 `.runtime\uv`，用上面的命令安装 Python 环境。现有 NER 检查点需要随项目放在 `Project_KRR_Zxw\system\ner\output\model`，文件校验值见阶段六运行记录。 [uv 安装](https://docs.astral.sh/uv/getting-started/installation/) · [Ollama 0.40.16](https://github.com/ollama/ollama/releases/tag/v0.40.16) · [Neo4j 下载](https://neo4j.com/deployment-center/) · [Temurin 21](https://adoptium.net/temurin/releases/?version=21)

在 `KRR` 根目录执行以下命令准备生成与检索模型。Neo4j 首次启动后，按任务清单阶段一的导入方法写入专用空库。

```powershell
.\environment.ps1 -Action Start
$ollama = (Get-ChildItem .runtime\ollama -Recurse -Filter ollama.exe | Select-Object -First 1).FullName
& $ollama pull 'qwen3:4b-instruct-2507-q4_K_M'
.\.venv\Scripts\hf.exe download BAAI/bge-small-zh-v1.5 `
  config.json model.safetensors special_tokens_map.json tokenizer_config.json tokenizer.json vocab.txt `
  --revision 7999e1d3359715c523056ef9478215996d62a620 --local-dir .runtime/embedding/bge-small-zh-v1.5
.\.venv\Scripts\hf.exe download Qwen/Qwen3-4B-Instruct-2507 `
  config.json tokenizer_config.json tokenizer.json `
  --revision cdbee75f17c01a7cc42f958dc650907174af0554 --local-dir .runtime/embedding/qwen-tokenizer
.\environment.ps1 -Action Check
```

构建数据、运行 Demo 和评测的命令见 [项目 README](Project_KRR_Zxw/README.md)。 [Ollama 模型标签](https://ollama.com/library/qwen3:4b-instruct-2507-q4_K_M) · [锁定的 BGE 模型](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) · [锁定的 Qwen tokenizer](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
