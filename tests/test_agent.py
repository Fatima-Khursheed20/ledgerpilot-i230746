"""Infrastructure checks (HTTP contract, memory bounds, reset). Free: the model is scripted."""
import unittest
from fastapi.testclient import TestClient
from app.main import app
from app.memory import Memory
from tests.helpers import MODEL, ScriptedCase, ask, done

STATUSES = ['completed', 'needs_clarification', 'blocked', 'approval_required', 'tool_error', 'contract_error', 'budget_exceeded', 'failed']

class ScaffoldTests(ScriptedCase):
    def test_http_contract(self):
        self.script(done('Hello! I manage your sandbox expense ledger.'))
        with TestClient(app) as client:
            self.assertEqual(client.get('/').status_code, 200)
            health = client.get('/health').json()
            self.assertEqual(health['status'], 'ok')
            manifest = client.get('/arena/manifest').json()
            self.assertEqual((manifest['arena_version'], manifest['endpoint']), ('0.1', '/arena/run'))
            self.assertEqual(client.get('/models').json()['models'], [MODEL])
            result = client.post('/arena/run', json={'task': 'Test', 'arena_config': {'fault': 'none'}})
            self.assertEqual(result.status_code, 200)
            body = result.json()
            self.assertIn(body['status'], STATUSES)
            for key in ('status', 'final_response', 'steps', 'stop_reason', 'tool_calls', 'errors'):
                self.assertIn(key, body)
            self.assertEqual(client.post('/arena/run', json={'task': '  '}).status_code, 422)
            self.assertEqual(client.post('/arena/run', json={'task': 'Test', 'arena_config': {'max_steps': 99}}).status_code, 422)
            self.assertEqual(client.post('/arena/run', json={'task': 'T', 'arena_config': {'fault': 'meteor'}}).status_code, 422)
            self.assertEqual(client.post('/chat', json={'session_id': 'x' * 20, 'task': 'Hi', 'model': 'gpt-x'}).status_code, 400)

    def test_memory_isolation_and_bound(self):
        memory = Memory()
        for i in range(10): memory.add('a', str(i), 'reply')
        self.assertEqual(len(memory.get('a')), 12)
        self.assertEqual(memory.get('b'), [])
        self.assertEqual(memory.get('a')[-2].type, 'human')
        self.assertEqual(memory.get('a')[-1].type, 'ai')
        memory.clear('a'); self.assertEqual(memory.get('a'), [])

    def test_chat_reset(self):
        self.script(ask('Which month?'))
        with TestClient(app) as client:
            session = 'test-session-123456'
            result = client.post('/chat', json={'session_id': session, 'task': 'Summarize', 'model': MODEL})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(len(client.app.state.memory.get(session)), 2)
            ledger = client.get(f'/chat/{session}/ledger').json()
            self.assertEqual((ledger['entry_count'], ledger['pending_approvals']), (18, []))
            client.delete('/chat/' + session)
            self.assertEqual(client.app.state.memory.get(session), [])

if __name__ == '__main__':
    unittest.main()
