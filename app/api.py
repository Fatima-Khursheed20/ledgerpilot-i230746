import json
import os
from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import FileResponse
from app.config import ROOT, settings
from app.models import ArenaRequest, ArenaResponse, ChatRequest
from app.arena import execute
from app import agent
router = APIRouter()
@router.get('/')
def index(): return FileResponse(ROOT / 'app/static/index.html')
@router.get('/health')
def health():
    return {'status': 'ok', 'implementation': 'ledgerpilot-expense-ledger-agent',
            'model_configured': bool(settings.model_list), 'default_model': settings.model_name or None,
            'commit': os.getenv('RENDER_GIT_COMMIT', 'local')}
@router.get('/arena/manifest')
def manifest(): return json.loads((ROOT / 'arena_manifest.json').read_text(encoding='utf-8'))
@router.get('/models')
def models():
    # Only configured, allow-listed model identifiers; never keys or provider config.
    return {'models': settings.model_list or ['unconfigured'], 'default': settings.model_name or 'unconfigured'}
@router.post('/arena/run', response_model=ArenaResponse)
async def arena_run(payload: ArenaRequest, request: Request):
    admission = request.app.state.admission
    admission.check_rate(request)
    async with admission.slot():
        return await execute(payload, model=settings.model_name or 'unconfigured')
@router.post('/chat', response_model=ArenaResponse)
async def chat(payload: ChatRequest, request: Request):
    if payload.model not in models()['models']:
        raise HTTPException(400, 'Model is not enabled')
    admission = request.app.state.admission
    admission.check_rate(request)
    busy = request.app.state.busy
    if payload.session_id in busy: raise HTTPException(409, 'This chat is already running')
    busy.add(payload.session_id)
    memory = request.app.state.memory
    try:
        async with admission.slot():
            result = await execute(payload, memory.get(payload.session_id), payload.model)
        memory.add(payload.session_id, payload.task, result.final_response)
        return result
    finally:
        busy.discard(payload.session_id)
@router.get('/chat/{session_id}/ledger')
def ledger(session_id: str):
    # Read-only view of this chat's sandbox ledger for the demo UI (seed copy until the chat changes it).
    sandbox = agent.SESSION_LEDGERS.get(session_id) or agent.Sandbox.fresh()
    entries = sorted(sandbox.entries.values(), key=lambda e: (e.date, e.id), reverse=True)
    return {'entry_count': len(entries), 'total_pkr': round(sum(e.amount_pkr for e in entries), 2),
            'entries': [e.model_dump(mode='json') for e in entries[:30]],
            'pending_approvals': sandbox.pending_approvals[-10:], 'today': sandbox.today.isoformat()}
@router.delete('/chat/{session_id}')
def reset(session_id: str, request: Request):
    if session_id in request.app.state.busy: raise HTTPException(409, 'Chat is running')
    request.app.state.memory.clear(session_id)
    agent.reset_session(session_id)
    return {'status': 'cleared'}
