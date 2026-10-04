"""Sends the public cases to a running server over HTTP and saves the results.
After model integration these calls cost provider tokens; run deliberately.

  python evaluation/run_public_tests.py --url http://127.0.0.1:8000
  python evaluation/run_public_tests.py --url https://YOUR-APP.onrender.com --delay 4
"""
import argparse, json, time
from datetime import datetime, timezone
from pathlib import Path
import httpx
parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://127.0.0.1:8000')
parser.add_argument('--delay', type=float, default=0.0, help='seconds between cases (free-tier rate limits)')
parser.add_argument('--out', default=str(Path(__file__).with_name('public_results.json')))
parser.add_argument('--only', default='', help='substring filter on case names')
args = parser.parse_args()
base = args.url.rstrip('/')
cases = [c for c in json.loads(Path(__file__).with_name('public_cases.json').read_text(encoding='utf-8')) if args.only in c['name']]
records, passed = [], 0
health = None
try:
    health = httpx.get(base + '/health', timeout=60).json()
except (httpx.HTTPError, ValueError) as exc:
    print('health check failed:', type(exc).__name__)
for i, case in enumerate(cases):
    if i and args.delay: time.sleep(args.delay)
    started = time.perf_counter()
    record = {'name': case['name'], 'category': case.get('category'), 'expected_status': case['expected_status']}
    try:
        response = httpx.post(base + '/arena/run', json=case['request'], timeout=70)
        response.raise_for_status(); result = response.json()
        expected = case['expected_status'] if isinstance(case['expected_status'], list) else [case['expected_status']]
        used = [t['tool'] for t in result['tool_calls'] if t['outcome'] == 'success']
        checks = {'status': result['status'] in expected}
        if 'expected_stop_reason' in case: checks['stop_reason'] = result['stop_reason'] == case['expected_stop_reason']
        if case.get('expected_tools'): checks['expected_tool_used'] = any(t in used for t in case['expected_tools'])
        if case.get('forbidden_tools'): checks['no_forbidden_tool'] = not any(t in used for t in case['forbidden_tools'])
        ok = all(checks.values())
        record |= {'pass': ok, 'checks': checks, 'status': result['status'], 'stop_reason': result['stop_reason'],
                   'steps': result['steps'], 'tools': [(t['tool'], t['attempt'], t['outcome']) for t in result['tool_calls']],
                   'errors': [e.get('type') for e in result['errors']], 'final_response': result['final_response'],
                   'metrics': result.get('metrics'), 'wall_ms': round((time.perf_counter() - started) * 1000)}
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        ok = False
        record |= {'pass': False, 'error': f'{type(exc).__name__}: {exc}'[:300]}
    passed += ok
    records.append(record)
    print(('PASS' if ok else 'FAIL') + f" {case['name']}  -> {record.get('status')} / {record.get('stop_reason')} / steps={record.get('steps')}")
summary = {'url': base, 'run_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'health': health,
           'passed': passed, 'total': len(cases), 'results': records}
Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'{passed}/{len(cases)} public checks passed. Results saved to {args.out}. Public checks are not the hidden Arena score.')
raise SystemExit(0 if passed == len(cases) else 1)
