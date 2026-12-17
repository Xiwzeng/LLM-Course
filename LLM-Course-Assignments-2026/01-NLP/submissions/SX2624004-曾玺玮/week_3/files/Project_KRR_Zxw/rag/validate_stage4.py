"""Verify session isolation, full-context prompts and the local browser Demo."""

from base64 import b64decode
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep

from dotenv import dotenv_values
import httpx
from transformers import AutoTokenizer
import websocket

from .corpus import EVAL_DIR, KRR_DIR, config_path, read_jsonl, sha256, write_json
from .validate_stage3 import require, running_api


OUTPUT = EVAL_DIR
WORK = KRR_DIR / '.runtime' / 'stage4-browser'
CREATE_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


class Browser:
    def __init__(self, socket):
        self.socket = socket
        self.sequence = 0

    def call(self, method, **parameters):
        self.sequence += 1
        request_id = self.sequence
        self.socket.send(json.dumps({'id': request_id, 'method': method, 'params': parameters}, ensure_ascii=True))
        while True:
            result = json.loads(self.socket.recv())
            if result.get('id') != request_id:
                continue
            if 'error' in result:
                raise RuntimeError(f'Browser command failed: {method}: {result["error"]}')
            return result.get('result', {})

    def evaluate(self, expression):
        result = self.call('Runtime.evaluate', expression=expression, returnByValue=True)
        if 'exceptionDetails' in result:
            raise RuntimeError(f"Browser script failed: {result['exceptionDetails']}")
        return result['result'].get('value')

    def wait_for(self, expression, seconds=25):
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            if result := self.evaluate(expression):
                return result
            sleep(0.15)
        raise RuntimeError(f'Browser state did not appear: {expression}')

    def screenshot(self, path):
        path.write_bytes(b64decode(self.call('Page.captureScreenshot', format='png')['data']))


@contextmanager
def open_browser(base_url):
    edge = Path(os.environ.get(
        'KRR_BROWSER', r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
    ))
    require(edge.is_file(), 'Set KRR_BROWSER to an installed Chromium-based browser.')
    WORK.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='profile-', dir=WORK, ignore_cleanup_errors=True) as profile:
        arguments = [
            str(edge), '--headless=new', '--no-first-run', '--disable-extensions',
            '--disable-background-networking', '--no-proxy-server', '--remote-debugging-port=0',
            f'--user-data-dir={profile}', 'about:blank',
        ]
        process = subprocess.Popen(arguments, creationflags=CREATE_NO_WINDOW,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            port_file = Path(profile) / 'DevToolsActivePort'
            deadline = monotonic() + 20
            while not port_file.is_file() and monotonic() < deadline:
                sleep(0.1)
            require(port_file.is_file(), 'Could not start Chromium DevTools.')
            port = int(port_file.read_text(encoding='utf-8').splitlines()[0])
            with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=5, trust_env=False) as debugger:
                targets = debugger.get('/json/list').raise_for_status().json()
            page = next(target for target in targets if target['type'] == 'page')
            connection = websocket.create_connection(page['webSocketDebuggerUrl'], timeout=15, suppress_origin=True)
            try:
                browser = Browser(connection)
                browser.call('Emulation.setDeviceMetricsOverride', width=1440, height=960, deviceScaleFactor=1, mobile=False)
                browser.call('Page.navigate', url=str(base_url))
                browser.wait_for("Boolean(document.querySelector('#chat-form') && document.readyState === 'complete')")
                browser.evaluate("""(() => {
                  window.acceptanceResponses = [];
                  const originalFetch = window.fetch;
                  window.fetch = async (...args) => {
                    const response = await originalFetch(...args);
                    if (args[0] === '/api/chat') {
                      try {
                        const body = await response.clone().json();
                        window.acceptanceResponses.push({http: response.status, body});
                      } catch (_) { /* Capture JSON responses only. */ }
                    }
                    return response;
                  };
                })()""")
                yield browser
            finally:
                try:
                    browser.call('Browser.close')
                except (websocket.WebSocketException, OSError, RuntimeError):
                    pass
                connection.close()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def ask_browser(browser, question):
    prior = browser.evaluate('window.acceptanceResponses.length')
    browser.evaluate(f"""(() => {{
      document.querySelector('#question').value = {json.dumps(question)};
      document.querySelector('#chat-form').requestSubmit();
    }})()""")
    browser.wait_for(f"window.acceptanceResponses.length === {prior + 1} && !document.querySelector('#send').disabled", 320)
    return browser.evaluate(f'window.acceptanceResponses[{prior}]')


def open_citation(browser):
    browser.evaluate("document.querySelector('.message.assistant:last-child .inline-cite').click()")
    browser.wait_for("Boolean(document.querySelector('.citation-card[data-loaded=true]'))")
    return browser.evaluate("document.querySelector('.citation-card .source-location').textContent")


def clear_browser(browser):
    browser.evaluate("document.querySelector('#clear').click()")
    browser.wait_for("!document.querySelector('#welcome').hidden && !document.querySelector('#clear').disabled")
    require(browser.evaluate("document.querySelectorAll('#messages .message').length === 0"), 'Browser history was not cleared.')


def attach_browser(browser, title, text):
    browser.evaluate(f"""(() => {{
      document.querySelector('#open-document').click();
      document.querySelector('#document-title').value = {json.dumps(title)};
      const area = document.querySelector('#document-text');
      area.value = {json.dumps(text)};
      area.dispatchEvent(new Event('input'));
      document.querySelector('#document-form').requestSubmit();
    }})()""")
    browser.wait_for("document.querySelector('#mode').textContent === '文档模式'")


def ask(client, question, session_id=None, **parameters):
    response = client.post('/api/chat', json={'question': question, 'session_id': session_id, **parameters})
    require(response.status_code == 200, f'Chat returned HTTP {response.status_code}: {response.text}')
    return response.json()


def check_answer(body, expected_id):
    require(body['status'] == 'answered' and any(item['chunk_id'] == expected_id for item in body['citations']),
            f'Expected grounded answer for {expected_id}: {body}')


def multi_turn_checks(browser, client, dev):
    initial = ask_browser(browser, dev['dev-06']['standalone_question'])
    require(initial['http'] == 200, 'The first browser question failed.')
    first = initial['body']
    check_answer(first, dev['dev-06']['evidence_ids'][0])
    followup = ask_browser(browser, dev['dev-06']['question'])['body']
    check_answer(followup, dev['dev-06']['evidence_ids'][0])
    require(first['session_id'] == followup['session_id'] and '足底筋膜炎' in followup['retrieval_question'],
            f'The browser follow-up did not resolve its subject: {followup}')
    location = open_citation(browser)
    require('train_datasets.jsonl' in location and '行' in location, 'Corpus source location is not shown.')
    browser.screenshot(OUTPUT / 'stage4_chat.png')

    first_b = ask(client, dev['dev-02']['question'])
    b_id = first_b['session_id']
    follow_b = ask(client, dev['dev-07']['question'], b_id)
    check_answer(follow_b, dev['dev-07']['evidence_ids'][0])
    require('糖化血红蛋白' in follow_b['retrieval_question'], 'The second conversation lost its subject.')
    switched = ask(client, dev['dev-08']['question'], b_id)
    check_answer(switched, dev['dev-08']['evidence_ids'][0])
    switched_follow = ask(client, '它的骨吸收作用有什么变化？', b_id)
    check_answer(switched_follow, dev['dev-08']['evidence_ids'][0])
    a_id = first['session_id']
    require(a_id != b_id and '废用' in switched_follow['retrieval_question'], 'The topic was not updated.')
    separate = ask(client, dev['dev-06']['question'], a_id)
    check_answer(separate, dev['dev-06']['evidence_ids'][0])
    ambiguous = ask(client, dev['dev-12']['history'][0]['content'])
    ambiguous = ask(client, dev['dev-12']['question'], ambiguous['session_id'])
    require(ambiguous['status'] == 'needs_clarification', f'Ambiguous candidates were not clarified: {ambiguous}')
    refused = ask_browser(browser, dev['dev-10']['question'])
    require(refused['body']['status'] == 'insufficient_evidence', 'The browser did not display a refusal.')
    require(browser.evaluate("document.querySelector('.message.assistant:last-child .result-label').textContent") == '证据不足',
            'The refusal is not distinguished in the browser.')
    clear_browser(browser)
    old = client.post('/api/chat', json={'question': dev['dev-06']['question'], 'session_id': a_id})
    require(old.status_code == 404, 'Cleared session remained reachable.')
    fresh = ask_browser(browser, dev['dev-06']['question'])['body']
    require(fresh['session_id'] != a_id and fresh['status'] == 'needs_clarification', 'Clearing retained conversation context.')
    clear_browser(browser)
    return {'first_browser_question': first, 'browser_followup': followup, 'second_session_followup': follow_b,
            'topic_switch_followup': switched_follow, 'first_session_after_switch': separate,
            'ambiguous_status': ambiguous['status'], 'fresh_session_status': fresh['status'],
            'browser_refusal_status': refused['body']['status'], 'cleared_session_http': old.status_code}


def make_long_fixture(tokenizer, target, needle, position):
    rows = [f'培训附件 {number:04d}。虚构登记占位，仅记录材料目录顺序。' for number in range(1, 3901)]

    def render(count):
        index = {'front': 0, 'middle': count // 2, 'end': count}[position]
        return '\n'.join([*rows[:index], needle, *rows[index:count]])

    lower, upper = 0, len(rows)
    while lower < upper:
        middle = (lower + upper) // 2
        if len(tokenizer.encode(render(middle), add_special_tokens=False, verbose=False)) < target:
            lower = middle + 1
        else:
            upper = middle
    return render(lower)


def gpu_memory(used, stop):
    executable = shutil.which('nvidia-smi')
    if not executable:
        return
    while not stop.is_set():
        try:
            result = subprocess.run(
                [executable, '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=3, check=True, creationflags=CREATE_NO_WINDOW,
            )
            used.extend(int(line) for line in result.stdout.splitlines() if line.strip().isdigit())
        except (subprocess.SubprocessError, OSError):
            return
        stop.wait(0.5)


def long_checks(browser, client, dev, tokenizer):
    example = dev['dev-09']
    definition = next(item for item in read_jsonl(EVAL_DIR / 'context_documents.jsonl')
                      if item['document_id'] == 'evaldoc-dev-long')
    question = example['question']
    marker = example['reference_answer']
    title, needle = definition['title'], definition['evidence_text']
    cases = [('front', 34500), ('middle', 34500), ('end', 34500), ('end', 36650)]
    other_session = client.post('/api/sessions').raise_for_status().json()['session_id']
    results = []
    for position, target in cases:
        document = make_long_fixture(tokenizer, target, needle, position)
        require(document.count(marker) == 1, 'Expected exactly one needle in the document.')
        session = None
        samples, stop = [], Event()
        sampler = Thread(target=gpu_memory, args=(samples, stop), daemon=True)
        sampler.start()
        start = monotonic()
        try:
            if position == 'front':
                attach_browser(browser, title, document)
                response = ask_browser(browser, question)
                require(response['http'] == 200, f'The long browser request failed: {response}')
                answer = response['body']
            else:
                answer = ask(client, question, session, document={'title': title, 'text': document})
        finally:
            stop.set()
            sampler.join(timeout=4)
        context = answer['context'] or {}
        require(answer['status'] == 'answered' and marker in answer['answer']
                and context.get('model_input_tokens', 0) > 32768 and answer['citations'],
                f'Full context did not return the marker at {position} ({target}): {answer}')
        citation = answer['citations'][0]
        source = client.get(citation['source_path']).raise_for_status().json()
        require(source['source_split'] == 'session' and marker in source['text']
                and all(excerpt in source['text'] for excerpt in citation['excerpts']),
                f'Long document citation did not resolve: {citation}')
        require(document[source['char_start']:source['char_end']] == source['text'],
                'Source offsets differ from the submitted document.')
        session = answer['session_id']
        requests = [
            client.get(citation['source_path'].split('?')[0]),
            client.get(citation['source_path'].split('?')[0], params={'session_id': other_session}),
        ]
        require(all(response.status_code == 404 for response in requests), 'Document source was visible outside its session.')
        if position == 'front':
            location = open_citation(browser)
            require('会话文档' in location and '行' in location, 'Browser did not display the document location.')
            browser.screenshot(OUTPUT / 'stage4_document.png')
            clear_browser(browser)
        elif target != cases[-1][1]:
            require(client.delete(f'/api/sessions/{session}').status_code == 204, 'Could not clear the document session.')
        if target != cases[-1][1]:
            require(client.get(citation['source_path']).status_code == 404, 'Clearing kept the old document source.')
        results.append({
            'needle_position': position, 'target_document_tokens': target,
            'document_tokens': len(tokenizer.encode(document, add_special_tokens=False, verbose=False)),
            'wall_seconds': monotonic() - start, 'answer': answer['answer'], 'citation_verified': True,
            'line_start': source['paragraph_start'], 'line_end': source['paragraph_end'],
            'peak_sampled_gpu_used_mib': max(samples, default=None), **context,
        })
        print(f"{position} at {target}: {context['model_input_tokens']} model input tokens, citation verified.", flush=True)

    require(results[-1]['input_limit'] - results[-1]['estimated_input_tokens'] < 1600, 'The upper-budget test was too short.')
    oversized = make_long_fixture(tokenizer, 42300, needle, 'end')
    response = client.post('/api/chat', json={
        'question': question, 'session_id': session, 'document': {'title': title, 'text': oversized},
    })
    detail = response.json()['detail']
    require(response.status_code == 413 and detail['estimated_input_tokens'] > detail['input_limit'],
            'The oversized document did not return a budget explanation.')
    require(client.get(citation['source_path']).status_code == 200, 'Oversized submission lost existing citations.')
    require(client.delete(f'/api/sessions/{session}').status_code == 204
            and client.get(citation['source_path']).status_code == 404, 'Document was not removed from its session.')
    client.delete(f'/api/sessions/{other_session}').raise_for_status()
    return {'cases': results, 'oversized': {'http': response.status_code, **detail},
            'document_source_requires_same_session': True, 'cleared_document_source_http': 404,
            'tokenizer_sha256': sha256(config_path('KRR_QWEN_TOKENIZER', '.runtime/embedding/qwen-tokenizer') / 'tokenizer.json')}


def browser_error_and_layout(browser):
    browser.evaluate("""(() => {
      const underlying = window.fetch;
      window.fetch = async (...args) => args[0] === '/api/chat'
        ? new Response(JSON.stringify({detail: {code:'model_unavailable', message:'Ollama 模型服务暂不可用。'}}),
          {status: 503, headers: {'Content-Type': 'application/json'}})
        : underlying(...args);
      document.querySelector('#question').value = '服务错误状态检查';
      document.querySelector('#chat-form').requestSubmit();
    })()""")
    browser.wait_for("document.querySelector('.message.assistant:last-child')?.dataset.status === 'service_error'")
    require(browser.evaluate("document.querySelector('#status').classList.contains('error')"), 'No status for HTTP failure.')
    browser.call('Emulation.setDeviceMetricsOverride', width=390, height=844, deviceScaleFactor=1, mobile=True)
    require(browser.evaluate('document.documentElement.scrollWidth <= window.innerWidth'), 'Mobile layout overflows.')
    return {'service_error_status_rendered': True, 'mobile_viewport_width': 390, 'no_horizontal_overflow': True}


def main():
    settings = dotenv_values(KRR_DIR / '.env')
    with httpx.Client(base_url=settings['KRR_OLLAMA_URL'], timeout=5, trust_env=False) as ollama:
        ollama_version = ollama.get('/api/version').raise_for_status().json()['version']
    cases = {item['case_id']: item for item in read_jsonl(EVAL_DIR / 'dev.jsonl')}
    tokenizer = AutoTokenizer.from_pretrained(
        config_path('KRR_QWEN_TOKENIZER', '.runtime/embedding/qwen-tokenizer'), local_files_only=True,
    )
    with running_api() as api:
        require(api.get('/').status_code == 200, 'The Demo did not load.')
        with open_browser(api.base_url) as browser:
            dialogue = multi_turn_checks(browser, api, cases)
            print('Browser follow-up, topic switch, session isolation and clear passed.', flush=True)
            documents = long_checks(browser, api, cases, tokenizer)
            ui = browser_error_and_layout(browser)
    write_json(OUTPUT / 'stage4_validation.json', {
        'passed': True, 'recorded_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'ollama_version': ollama_version, 'python': os.sys.version.split()[0],
        'conversation': dialogue, 'long_context': documents, 'browser': ui,
        'screenshots': ['stage4_chat.png', 'stage4_document.png'],
    })
    print('Stage 4 passed. Report and browser screenshots saved.', flush=True)


if __name__ == '__main__':
    main()
