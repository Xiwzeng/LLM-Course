const element = (id) => document.getElementById(id);
const form = element('chat-form');
const question = element('question');
const messages = element('messages');
const sources = element('sources');
const statusLine = element('status');
const dialog = element('document-dialog');
const docText = element('document-text');
const docTitle = element('document-title');
const sendButton = element('send');
const openDocument = element('open-document');
const clearButton = element('clear');
const modePicker = element('retrieval-mode');
const defaultStatus = statusLine.textContent;

let sessionId = null;
let pendingDocument = null;
let activeTitle = '';
let request = null;

function showStatus(text, error = false) {
  statusLine.textContent = text;
  statusLine.classList.toggle('error', error);
}

function setBusy(busy) {
  sendButton.disabled = busy;
  sendButton.textContent = busy ? '正在检索…' : '发送问题';
  openDocument.disabled = busy;
  element('use-library').disabled = busy;
  modePicker.disabled = busy || Boolean(pendingDocument || activeTitle);
  form.setAttribute('aria-busy', String(busy));
}

function refreshAttachment() {
  const title = pendingDocument?.title || activeTitle;
  element('attachment').hidden = !title;
  element('attachment-title').textContent = title ? '文档 · ' + title : '';
  element('mode').textContent = title ? '文档模式' : '百科模式';
  modePicker.disabled = Boolean(request || title);
}

function scrollToMessage() {
  const container = element('conversation');
  container.scrollTop = container.scrollHeight;
}

function addMessage(role, content = '') {
  element('welcome').hidden = true;
  const node = document.createElement('article');
  node.className = 'message ' + role;
  node.textContent = content;
  messages.append(node);
  scrollToMessage();
  return node;
}

function emptySources() {
  const message = document.createElement('p');
  message.className = 'empty-source';
  message.textContent = '回答带有引用时，可在这里核对原文和出处。';
  sources.replaceChildren(message);
}

async function responseBody(response) {
  const body = await response.json();
  if (response.ok) return body;
  const detail = body.detail;
  const err = new Error(detail?.message || (response.status === 422 ? '请检查问题或文档的输入长度。' : '服务暂不可用，请稍后再试。'));
  err.code = detail?.code;
  throw err;
}

async function readSource(citation, card, location, original, link) {
  try {
    const url = new URL(citation.source_path, window.location.origin);
    if (url.origin !== window.location.origin || !url.pathname.startsWith('/api/sources/')) {
      throw new Error('来源地址无效。');
    }
    location.textContent = '正在读取原文…';
    const source = await responseBody(await fetch(url));
    if (source.source_split === 'session') {
      const end = source.paragraph_end === source.paragraph_start ? '' : '–' + source.paragraph_end;
      location.textContent = '会话文档 · 第 ' + source.paragraph_start + end + ' 行';
    } else if (source.source_type === 'graph') {
      location.textContent = '本地图谱 · ' + source.source_file + ' · 第 ' + source.source_line + ' 条三元组';
    } else {
      location.textContent = source.source_file + ' · 第 ' + source.source_line + ' 行 · 答案 ' + source.source_answer_index;
    }
    original.textContent = source.text;
    original.hidden = false;
    if (source.source_url) {
      const publicUrl = new URL(source.source_url);
      if (publicUrl.protocol === 'https:') {
        link.href = publicUrl.href;
        link.hidden = false;
      }
    }
    card.dataset.loaded = 'true';
  } catch (error) {
    location.textContent = error.message;
    card.dataset.loaded = '';
  }
}

function renderSources(citations, expanded) {
  if (!citations.length) {
    emptySources();
    return;
  }
  sources.replaceChildren();
  for (const citation of citations) {
    const card = document.createElement('details');
    card.className = 'citation-card';
    const summary = document.createElement('summary');
    summary.textContent = '[' + citation.number + '] ' + citation.title;
    const location = document.createElement('p');
    location.className = 'source-location';
    const original = document.createElement('div');
    original.className = 'source-text';
    original.hidden = true;
    const link = document.createElement('a');
    link.textContent = '打开数据集来源';
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.hidden = true;
    card.append(summary);
    for (const excerpt of citation.excerpts) {
      const quoted = document.createElement('blockquote');
      quoted.textContent = excerpt;
      card.append(quoted);
    }
    card.append(location, original, link);
    const load = () => {
      if (card.open && !card.dataset.loaded) {
        card.dataset.loaded = 'pending';
        void readSource(citation, card, location, original, link);
      }
    };
    card.addEventListener('toggle', load);
    sources.append(card);
    if (citation.number === expanded) {
      card.open = true;
      load();
      if (window.matchMedia('(max-width: 760px)').matches) card.scrollIntoView({block: 'nearest'});
      summary.focus({preventScroll: true});
    }
  }
}

function renderAnswer(node, result) {
  const statuses = {
    answered: '已答复',
    needs_clarification: '需要澄清',
    insufficient_evidence: result.reason === 'conflicting_evidence' ? '证据有冲突' : '证据不足',
  };
  node.dataset.status = result.status;
  const label = document.createElement('span');
  label.className = 'result-label';
  label.textContent = statuses[result.status] || result.status;
  const body = document.createElement('p');
  body.className = 'answer-text';
  let last = 0;
  for (const match of result.answer.matchAll(/\[(\d+)\]/g)) {
    body.append(document.createTextNode(result.answer.slice(last, match.index)));
    const ref = document.createElement('button');
    ref.type = 'button';
    ref.className = 'inline-cite';
    ref.textContent = match[0];
    ref.setAttribute('aria-label', '查看证据 ' + match[1]);
    ref.addEventListener('click', () => renderSources(result.citations, Number(match[1])));
    body.append(ref);
    last = match.index + match[0].length;
  }
  body.append(document.createTextNode(result.answer.slice(last)));
  node.replaceChildren(label, body);
  if (result.context) {
    const usage = document.createElement('p');
    usage.className = 'context-info';
    usage.textContent = '估算输入 ' + result.context.estimated_input_tokens.toLocaleString() +
      ' tokens · 实际送模 ' + result.context.model_input_tokens.toLocaleString() + ' tokens';
    node.append(usage);
  }
  renderSources(result.citations);
  scrollToMessage();
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const text = question.value.trim();
  if (!text || request) return;
  const controller = new AbortController();
  request = controller;
  const documentInput = pendingDocument;
  addMessage('user', text);
  const answer = addMessage('assistant', '正在检索和核对证据…');
  answer.dataset.status = 'waiting';
  question.value = '';
  setBusy(true);
  showStatus(documentInput || activeTitle ? '正在读取文档并检查上下文预算…' : '正在查找相关证据…');
  try {
    if (!sessionId) {
      const started = await responseBody(await fetch('/api/sessions', {method: 'POST'}));
      if (request !== controller) {
        await fetch('/api/sessions/' + encodeURIComponent(started.session_id), {method: 'DELETE'});
        return;
      }
      sessionId = started.session_id;
    }
    const response = await fetch('/api/chat', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, signal: controller.signal,
      body: JSON.stringify({question: text, session_id: sessionId, document: documentInput,
        use_document: Boolean(activeTitle), mode: modePicker.value}),
    });
    const result = await responseBody(response);
    if (request !== controller) return;
    sessionId = result.session_id;
    if (documentInput && result.document_title) pendingDocument = null;
    activeTitle = result.document_title || '';
    refreshAttachment();
    renderAnswer(answer, result);
    const fallback = result.retrieval?.fallback_reason;
    showStatus(fallback === 'graph_unavailable' || fallback === 'ner_unavailable' ?
      '图谱或实体识别服务暂不可用，本轮已使用纯向量检索。' : defaultStatus);
  } catch (error) {
    if (request !== controller || error.name === 'AbortError') return;
    answer.dataset.status = 'service_error';
    answer.textContent = error.message;
    if (error.code === 'session_not_found') {
      sessionId = null;
      activeTitle = '';
      refreshAttachment();
    }
    if (pendingDocument) {
      docTitle.value = pendingDocument.title;
      docText.value = pendingDocument.text;
      updateDocumentSize();
    }
    question.value = text;
    showStatus(error.message, true);
  } finally {
    if (request === controller) {
      request = null;
      setBusy(false);
      question.focus();
    }
  }
});

clearButton.addEventListener('click', async () => {
  clearButton.disabled = true;
  const oldSession = sessionId;
  request?.abort();
  request = null;
  try {
    if (oldSession) {
      const response = await fetch('/api/sessions/' + encodeURIComponent(oldSession), {method: 'DELETE'});
      if (!response.ok) await responseBody(response);
    }
    sessionId = null;
    pendingDocument = null;
    activeTitle = '';
    messages.replaceChildren();
    question.value = '';
    docText.value = '';
    docTitle.value = '会话文档';
    updateDocumentSize();
    refreshAttachment();
    emptySources();
    element('welcome').hidden = false;
    showStatus('新会话已开启。');
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    clearButton.disabled = false;
    setBusy(false);
    question.focus();
  }
});

document.querySelectorAll('[data-question]').forEach((button) => {
  button.addEventListener('click', () => {
    question.value = button.dataset.question;
    question.focus();
  });
});

function updateDocumentSize() {
  element('document-size').textContent = docText.value.length.toLocaleString() + ' 字符';
}

openDocument.addEventListener('click', () => dialog.showModal());
element('close-document').addEventListener('click', () => dialog.close());
docText.addEventListener('input', updateDocumentSize);
element('document-form').addEventListener('submit', (event) => {
  event.preventDefault();
  if (!docText.value.trim() || !docTitle.value.trim()) {
    docText.focus();
    return;
  }
  pendingDocument = {title: docTitle.value.trim(), text: docText.value.trim()};
  refreshAttachment();
  dialog.close();
  question.focus();
});
element('use-library').addEventListener('click', () => {
  pendingDocument = null;
  activeTitle = '';
  refreshAttachment();
  showStatus('已切换到百科检索。已发送的文档引用仍可查看。');
});
question.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!request) form.requestSubmit();
  }
});
