"""Capture the report figures using the live Demo and the archived dialogue fixtures."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .api import app
from .corpus import EVAL_DIR, KRR_DIR, read_jsonl, sha256
from .evaluate import frozen_hashes
from .validate_stage2 import materialize_documents
from .validate_stage3 import check_sources, require, running_api
from .validate_stage4 import ask_browser, attach_browser, clear_browser, open_browser, open_citation


def capture_dialogue(browser, client, output):
    fixture = EVAL_DIR / 'stage6_multiturn_cases.jsonl'
    archive = json.loads((EVAL_DIR / 'stage6_multiturn.json').read_text(encoding='utf-8'))
    require(sha256(fixture) == archive['fixture_sha256'], 'The dialogue differs from the report fixture.')
    turns = [case for case in read_jsonl(fixture) if case['session'] == 'A']
    require([case['turn'] for case in turns] == list(range(1, 7)), 'The six-turn dialogue is missing turns.')
    responses = [ask_browser(browser, turn['question']) for turn in turns]
    require(all(response['http'] == 200 for response in responses), 'A Demo dialogue request failed.')
    bodies = [response['body'] for response in responses]
    require(len({body['session_id'] for body in bodies}) == 1, 'The dialogue spans multiple sessions.')
    last = bodies[-1]
    gold = next(case['evidence_ids'] for case in read_jsonl(EVAL_DIR / 'dev.jsonl')
                if case['case_id'] == turns[-1]['gold_from'])
    require(last['status'] == 'answered' and turns[-1]['topic'] in (last['retrieval_question'] or '')
            and any(citation['chunk_id'] in gold for citation in last['citations']),
            'The Demo did not resolve the final reference to the first topic.')
    check_sources(client, last)
    require('train_datasets.jsonl' in open_citation(browser), 'The browser did not display the original corpus citation.')

    height = browser.evaluate("Math.max(960, 85 + window.innerHeight + document.querySelector('#messages').scrollHeight"
                              " - document.querySelector('#conversation').clientHeight)")
    browser.call('Emulation.setDeviceMetricsOverride', width=1440, height=height, deviceScaleFactor=1, mobile=False)
    browser.evaluate("document.querySelector('#conversation').scrollTop = 0")
    require(browser.evaluate("""(() => {
      const panel = document.querySelector('#conversation').getBoundingClientRect();
      const turns = document.querySelectorAll('#messages .message');
      return turns.length === 12 && turns[0].getBoundingClientRect().top >= panel.top &&
             turns[11].getBoundingClientRect().bottom <= panel.bottom;
    })()"""), 'The viewport clips the dialogue.')
    browser.screenshot(output / 'stage6_demo_six_turns.png')
    print(f"Figure 5: {len(bodies)} turns, statuses {[body['status'] for body in bodies]}, final citation verified.", flush=True)


def capture_document(browser, client, output):
    case = next(item for item in read_jsonl(EVAL_DIR / 'test.jsonl') if item['case_id'] == 'test-09')
    document_id, = case['context_document_ids']
    archived = json.loads((EVAL_DIR / 'stage6_rag.json').read_text(encoding='utf-8'))['documents'][document_id]
    spec = next(item for item in read_jsonl(EVAL_DIR / 'context_documents.jsonl') if item['document_id'] == document_id)
    with TemporaryDirectory(prefix='report-demo-', dir=KRR_DIR / '.runtime') as temporary:
        work = Path(temporary)
        document = materialize_documents(work, app.state.rag_service.generator.document_tokenizer)[document_id]
        require(document['sha256'] == archived['sha256'] and spec['position'] == 'end',
                'The long document differs from the archived end-of-document fixture.')
        text = (work / document['file']).read_text(encoding='utf-8')

    clear_browser(browser)
    browser.call('Emulation.setDeviceMetricsOverride', width=1440, height=750, deviceScaleFactor=1, mobile=False)
    attach_browser(browser, spec['title'], text)
    response = ask_browser(browser, case['question'])
    body = response['body']
    require(response['http'] == 200 and body['status'] == 'answered' and case['reference_answer'] in body['answer'],
            'The long document answer did not contain the expected identifier.')
    check_sources(client, body)
    source = client.get(body['citations'][0]['source_path']).raise_for_status().json()
    require(source['source_split'] == 'session' and case['reference_answer'] in source['text']
            and text[source['char_start']:source['char_end']] == source['text']
            and source['char_end'] == len(text), 'The citation does not point to the document tail.')
    tokens = body['context']['model_input_tokens']
    require(tokens > 32768 and '会话文档' in open_citation(browser), 'The Demo did not show the long document source.')
    browser.evaluate("""const source = document.querySelector('.citation-card .source-text');
                       source.scrollTop = source.scrollHeight;""")
    browser.screenshot(output / 'stage6_demo_document_end.png')
    print(f"Figure 6: {tokens:,} model input tokens, source lines {source['paragraph_start']}–{source['paragraph_end']}.",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    frozen_hashes()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with running_api() as client, open_browser(client.base_url) as browser:
        capture_dialogue(browser, client, args.output_dir)
        capture_document(browser, client, args.output_dir)


if __name__ == '__main__':
    main()
