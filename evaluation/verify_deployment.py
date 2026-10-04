"""Public deployment verification: GET endpoints, one Arena POST, and a 2-turn clarification chat.
Costs a few model calls.  python evaluation/verify_deployment.py --url https://YOUR-APP.onrender.com
"""
import argparse, json, uuid
from datetime import datetime, timezone
from pathlib import Path
import httpx
parser = argparse.ArgumentParser()
parser.add_argument('--url', required=True)
parser.add_argument('--out', default=str(Path(__file__).with_name('deployment_verification.json')))
args = parser.parse_args()
base = args.url.rstrip('/')
c = httpx.Client(timeout=90)
report = {'url': base, 'run_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'checks': {}}
health = c.get(base + '/health')
report['checks']['GET /health'] = {'status_code': health.status_code, 'body': health.json()}
manifest = c.get(base + '/arena/manifest').json()
report['checks']['GET /arena/manifest'] = {'agent_name': manifest['agent_name'], 'domain': manifest['domain'], 'arena_version': manifest['arena_version']}
report['checks']['GET /models'] = c.get(base + '/models').json()
for path in ('/', '/docs', '/openapi.json'):
    report['checks']['GET ' + path] = {'status_code': c.get(base + path).status_code}
arena = c.post(base + '/arena/run', json={'task': 'How much did we spend on transport in September 2026?',
                                          'external_context': [], 'arena_config': {'max_steps': 6, 'fault': 'none'}}).json()
report['checks']['POST /arena/run'] = {k: arena[k] for k in ('status', 'stop_reason', 'steps', 'final_response', 'tool_calls')}

session = 'verify-' + uuid.uuid4().hex
turns = ['Add my team lunch at Kolachi from yesterday to the ledger.', 'It was PKR 4,500, paid by card.',
         'What did I just add? Give me the entry id.']
chat = []
for task in turns:
    r = c.post(base + '/chat', json={'session_id': session, 'task': task, 'model': report['checks']['GET /models']['default']}).json()
    chat.append({'user': task, 'status': r['status'], 'stop_reason': r['stop_reason'], 'steps': r['steps'],
                 'tools': [(t['tool'], t['outcome']) for t in r['tool_calls']], 'agent': r['final_response'],
                 'history_messages_seen': next((e.get('history_messages') for e in r['events'] if e['event'] == 'run_start'), None)})
reset = c.delete(f'{base}/chat/{session}').json()
report['multi_turn_clarification'] = {'session_id': session, 'turns': chat, 'reset': reset,
    'pass': chat[0]['status'] == 'needs_clarification' and chat[1]['status'] == 'completed'
            and ('add_expense', 'success') in [tuple(t) for t in chat[1]['tools']]}
Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(report, indent=2, ensure_ascii=False)[:4000])
