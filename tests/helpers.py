"""Shared helpers: scripted model + settings sandboxing. No network, no API cost."""
import json
import unittest
from app import agent
from app.config import settings
from app.llm import ScriptedClient

MODEL = 'scripted-model'

def decision(status, action=None, arguments=None, message=None, rationale='test'):
    return json.dumps({'status': status, 'action': action, 'arguments': arguments or {},
                       'user_message': message, 'rationale': rationale})

def act(action, **arguments):
    return decision('continue', action, arguments)

def done(message):
    return decision('completed', message=message)

def ask(message):
    return decision('needs_clarification', message=message)

class ScriptedCase(unittest.IsolatedAsyncioTestCase):
    """Configures a fake 'gemini' model whose client is a ScriptedClient."""
    overrides = {}
    def setUp(self):
        self._saved = {k: getattr(settings, k) for k in
                       ('model_provider', 'gemini_api_key', 'model_name', 'allowed_models', 'tool_timeout_seconds',
                        'max_run_tokens', 'rate_limit_per_minute')}
        settings.model_provider, settings.gemini_api_key, settings.model_name = 'gemini', 'test-key', MODEL
        settings.allowed_models = ''
        settings.tool_timeout_seconds = 0.05
        for k, v in self.overrides.items(): setattr(settings, k, v)
        self._factory = agent.client_factory
        self.client = None
        agent.SESSION_LEDGERS.clear()

    def tearDown(self):
        for k, v in self._saved.items(): setattr(settings, k, v)
        agent.client_factory = self._factory
        agent.SESSION_LEDGERS.clear()

    def script(self, *outputs):
        self.client = ScriptedClient(list(outputs), name=MODEL)
        agent.client_factory = lambda name: self.client if name == MODEL else None
        return self.client
