# KRR 中文医疗知识问答 · 多轮与长文档

第 3 周在纯向量问答上加入最近 6 轮会话、追问改写、40,960 tokens 长上下文和 Web Demo。Markdown 附两张真实浏览器验收截图。 [环境说明](../ENVIRONMENT.md) · [数据验收](rag/evaluation/stage2_validation.json) · [浏览器验收](rag/evaluation/stage4_validation.json)

准备好第 2 周的索引与本地 Ollama 后，在 `Project_KRR_Zxw` 执行以下命令。`rag.validate_stage4` 默认使用已安装的 Microsoft Edge，也可通过 `KRR_BROWSER` 指向其他 Chromium 浏览器。

```powershell
$rag = '..\.venv\Scripts\python.exe'
& $rag -m rag.validate_stage4
& $rag -m uvicorn rag.api:app --host 127.0.0.1 --port 8000
```

从 [本机 Demo](http://127.0.0.1:8000/) 发起问题或粘贴文档，展开引用核对原文。API 多轮请求传上一轮的 `session_id`，长文档请求传 `document.title` 和 `document.text`。 [API 文档](http://127.0.0.1:8000/docs)
