# KRR 中文医疗知识问答 · 自建基线

第 1 周实现 Flask、NER、Neo4j 与 DeepSeek API 基线。Windows 依赖和模型准备见 [环境说明](../ENVIRONMENT.md)。NER 检查点按周包 `assets.json` 中的相对路径恢复，训练入口为 `system/train.py`。

在 `KRR` 根目录启动 Neo4j，然后回放基线。首次导入图谱使用专用的空实例。

```powershell
.\environment.ps1 -Action StartNeo4j
Set-Location .\Project_KRR_Zxw
..\.venv-legacy\Scripts\python.exe .\baseline\run_legacy.py --output ..\.runtime\legacy-week1.json
```

专用图谱为空时，在基线命令末尾加 `--load-graph` 首次导入。也可从 `KRR` 根目录运行 `.\environment.ps1 -Action Legacy`，启动 `/api/tryChat` 的 Flask 服务。 [基线验收](baseline/stage1_results.json) · [药物补测](baseline/stage1_drug_check.json)
