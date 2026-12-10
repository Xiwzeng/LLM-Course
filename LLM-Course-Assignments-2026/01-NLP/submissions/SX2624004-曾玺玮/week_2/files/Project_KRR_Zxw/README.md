# KRR 中文医疗知识问答 · 纯向量 RAG

第 2 周新增语料清洗、固定评测集、Chroma 索引、单轮问答、引用回查、澄清与拒答。将固定 `train_datasets.jsonl` 下载到组装目录的 `.runtime/medical-corpus/raw/`。脚本核对输入文件的 SHA-256。 [环境说明](../ENVIRONMENT.md) · [固定数据版本](https://huggingface.co/datasets/FreedomIntelligence/huatuo_encyclopedia_qa/resolve/2989899dd5bed83cf9bd17cf9fff9889705436e2/train_datasets.jsonl) · [数据验收](rag/evaluation/stage2_validation.json)

Ollama 启动后，在 `Project_KRR_Zxw` 运行以下命令。首次组装仍需构建语料与索引。

```powershell
$rag = '..\.venv\Scripts\python.exe'
& $rag -m rag.prepare_corpus
& $rag -m rag.build_index
& $rag -m rag.validate_stage3
& $rag -m uvicorn rag.api:app --host 127.0.0.1 --port 8000
```

打开 [本机 API 文档](http://127.0.0.1:8000/docs)。向 `/api/chat` 提交 `{"question":"远视眼的焦点在视网膜哪一侧？"}`。使用每条引用中的 `source_path` 回查原始证据。 [验收数据](rag/evaluation/stage3_validation.json)
