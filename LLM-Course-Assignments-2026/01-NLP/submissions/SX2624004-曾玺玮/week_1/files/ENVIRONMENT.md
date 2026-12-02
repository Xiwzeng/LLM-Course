# 第 1 周基线环境

本周在 Windows x64、Python 3.11.18、Temurin Java 21 和 Neo4j Community 5.26.33 上运行。Python 依赖锁见 `requirements-legacy.lock.txt`，用于恢复 Flask、Transformers、PyTorch CPU、CRF 及 py2neo 环境。

## 恢复依赖与模型

将 uv 放置在 `.runtime/uv`，将 Temurin Java 与 Neo4j 的 Windows 压缩包分别解压到 `.runtime/java` 和 `.runtime/neo4j`。从组装后的 `KRR` 根目录执行以下命令。

```powershell
$uv = (Get-ChildItem .runtime\uv -Recurse -Filter uv.exe | Select-Object -First 1).FullName
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD '.runtime\python'
$env:UV_CACHE_DIR = Join-Path $PWD '.runtime\uv-cache'
& $uv venv --python 3.11.18 .venv-legacy
& $uv pip sync requirements-legacy.lock.txt --python .venv-legacy\Scripts\python.exe --torch-backend cpu
.\environment.ps1 -Action StartNeo4j
```

第 1 周的 `assets.json` 给出原始 NER 检查点的目标路径和 SHA-256。若本机有原项目，可在组装时使用 `-AssetRoot` 恢复。DeepSeek 账户密钥存放于组装目录的本地 `api.txt`，一行纯文本。`.env` 由环境脚本按示例初始化，包含专用 Neo4j 的连接设置。 [DeepSeek API 文档](https://api-docs.deepseek.com/)

首次图谱导入、回放基线和启动 Flask 的命令见 [项目说明](Project_KRR_Zxw/README.md)。图谱使用专用实例，回放报告保留服务状态、实体和匹配关系。
