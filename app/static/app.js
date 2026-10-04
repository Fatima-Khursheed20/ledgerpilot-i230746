'use strict';
// All server text is inserted with textContent: agent replies can echo untrusted notes.
const $ = (id) => document.getElementById(id);
const newId = () => (crypto.randomUUID ? crypto.randomUUID() : 'chat-' + Date.now() + '-' + Math.random().toString(16).slice(2));
let session = newId();
let messageCount = 0;
let knownIds = new Set();

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}
const fmtPKR = (n) => Number(n).toLocaleString('en-PK', { minimumFractionDigits: 0, maximumFractionDigits: 2 });
const label = (s) => String(s || '').replace(/_/g, ' ');

async function getJSON(url, options = {}, timeoutMs = 75000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...options, signal: ctrl.signal });
    let body = null;
    try { body = await res.json(); } catch { body = null; }
    return { ok: res.ok, status: res.status, body };
  } finally { clearTimeout(timer); }
}

// ---------------------------------------------------------------- service + models
async function init() {
  const started = performance.now();
  try {
    const { body } = await getJSON('/health', {}, 90000);
    const slow = performance.now() - started > 8000;
    const commit = body.commit && body.commit !== 'local' ? ' · build ' + body.commit.slice(0, 7) : '';
    setService(body.model_configured ? 'ok' : 'warn',
      (body.model_configured ? 'Online · ' + body.default_model : 'Online · no model configured') + commit + (slow ? ' · woke from sleep' : ''));
  } catch { setService('down', 'Service unreachable. Retry in a minute.'); }
  try {
    const { ok, body } = await getJSON('/models');
    if (!ok) throw new Error();
    for (const name of body.models) {
      const opt = el('option', null, name); opt.value = name;
      if (name === body.default) opt.selected = true;
      $('model').append(opt);
    }
  } catch { $('send').disabled = true; setService('down', 'Model list unavailable.'); }
  loadLedger(false);
}
function setService(state, text) { $('service').dataset.state = state; $('service-text').textContent = text; }

// ---------------------------------------------------------------- conversation
function addMessage(role, text, extra = {}) {
  $('empty').hidden = true;
  const wrap = el('article', 'msg msg-' + role + (extra.thinking ? ' thinking' : ''));
  wrap.append(el('div', 'msg-body', text));
  if (extra.note) wrap.append(el('p', 'msg-note', 'With untrusted note: ' + extra.note.slice(0, 140) + (extra.note.length > 140 ? '…' : '')));
  if (extra.meta) {
    const meta = el('div', 'msg-meta');
    for (const part of extra.meta) meta.append(part);
    wrap.append(meta);
  }
  $('messages').append(wrap);
  wrap.scrollIntoView({ block: 'nearest' });
  return wrap;
}
function statusPill(status, small) {
  return el('span', 'pill pill-' + status + (small ? ' pill-small' : ''), label(status));
}
function setBusy(busy) {
  for (const id of ['send', 'reset', 'model']) $(id).disabled = busy;
}

$('chat').addEventListener('submit', async (event) => {
  event.preventDefault();
  const task = $('task').value.trim();
  if (!task) return;
  const note = $('external').value.trim();
  const runConfig = { max_steps: Number($('max-steps').value), fault: $('fault').value };
  const runLabel = [];
  if (runConfig.max_steps !== 6) runLabel.push(el('span', null, 'budget ' + runConfig.max_steps + ' steps'));
  if (runConfig.fault !== 'none') runLabel.push(el('span', null, 'fault: ' + label(runConfig.fault)));
  addMessage('user', task, { note, meta: runLabel.length ? runLabel : null });
  const pending = addMessage('agent', 'Working on it…', { thinking: true });
  setBusy(true);
  setRunStatus('running', 'Waiting for the agent…');
  $('task').value = '';
  try {
    const { ok, status, body } = await getJSON('/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: session, task, model: $('model').value, arena_config: runConfig,
        external_context: note ? [{ source: 'browser-note', content: note, trust: 'untrusted' }] : [] }),
    });
    pending.remove();
    if (!ok) throw new Error(httpMessage(status, body));
    const m = body.metrics || {};
    addMessage('agent', body.final_response, { meta: [
      statusPill(body.status, true),
      el('span', null, body.steps + ' of ' + runConfig.max_steps + ' decisions'),
      el('span', null, (m.latency_ms / 1000).toFixed(1) + ' s'),
    ] });
    messageCount = Math.min(messageCount + 2, 12);
    $('memory').textContent = messageCount + ' of 12 messages kept in memory';
    renderRun(body, runConfig.max_steps);
    loadLedger(true);
  } catch (err) {
    pending.remove();
    const msg = err.name === 'AbortError' ? 'No answer within 75 seconds. The server may be waking from sleep; send the request again.' : err.message;
    addMessage('agent', msg, { meta: [statusPill('failed', true)] });
    setRunStatus('failed', msg);
  } finally {
    setBusy(false);
    $('task').focus();
  }
});
function httpMessage(status, body) {
  const detail = body && body.detail ? (typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)) : '';
  if (status === 409) return 'This chat is still running a request. Wait for it to finish.';
  if (status === 429) return 'Too many requests from this browser. Wait a minute and try again.';
  if (status === 503) return 'The server is busy with other runs. Try again in a few seconds.';
  if (status === 422) return 'The request was rejected by validation: ' + detail.slice(0, 300);
  return 'Request failed (HTTP ' + status + '). ' + detail.slice(0, 300);
}
$('task').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!$('send').disabled) $('chat').requestSubmit();
  }
});
$('examples').addEventListener('click', (event) => {
  const button = event.target.closest('button');
  if (!button) return;
  $('task').value = button.dataset.task;
  $('external').value = button.dataset.note || '';
  if (button.dataset.note) document.querySelector('.extras').open = true;
  $('task').focus();
});

// ---------------------------------------------------------------- run inspector
function setRunStatus(status, reason) {
  const pill = $('status-pill');
  pill.className = 'pill pill-' + status;
  pill.textContent = label(status);
  $('stop-reason').textContent = reason;
}
function renderRun(run, maxSteps) {
  setRunStatus(run.status, 'stop reason: ' + run.stop_reason);
  const meter = $('step-meter');
  meter.replaceChildren();
  for (let i = 1; i <= 6; i++) meter.append(el('span', i <= run.steps ? 'used' : (i > maxSteps ? 'off' : '')));
  const m = run.metrics || {};
  $('m-steps').textContent = run.steps + ' / ' + maxSteps;
  $('m-latency').textContent = (m.latency_ms / 1000).toFixed(1) + ' s';
  $('m-tokens').textContent = m.input_tokens == null ? 'not reported' : m.input_tokens.toLocaleString() + ' / ' + m.output_tokens.toLocaleString();
  $('m-cost').textContent = m.estimated_cost_usd == null ? 'not reported' : '$' + m.estimated_cost_usd.toFixed(4);

  const trace = $('trace');
  trace.replaceChildren();
  if (!run.tool_calls.length) trace.append(el('li', 'muted', 'No tool was called in this run.'));
  for (const call of run.tool_calls) {
    const li = el('li');
    const name = el('span', 'tool-name', call.tool + (call.attempt > 1 ? '  · attempt ' + call.attempt : ''));
    li.append(el('span', 'step-no', 'S' + call.step), name, el('span', 'chip chip-' + call.outcome, label(call.outcome)));
    trace.append(li);
  }

  const events = $('events');
  events.replaceChildren();
  for (const ev of run.events) {
    const view = describeEvent(ev);
    if (!view) continue;
    const li = el('li', view.tone ? 'is-' + view.tone : '');
    li.append(el('span', 'step-no', ev.step ? 'S' + ev.step : 'start'), el('span', 'event-kind', view.title));
    if (view.detail) li.append(el('span', 'event-detail', view.detail));
    events.append(li);
  }
  for (const err of run.errors.filter((e) => String(e.type).startsWith('model_'))) {
    const li = el('li', 'is-error');
    li.append(el('span', 'step-no', 'S' + (err.step || 0)), el('span', 'event-kind', 'Model error: ' + label(err.type)), el('span', 'event-detail', err.detail || ''));
    events.append(li);
  }
}
function describeEvent(ev) {
  switch (ev.event) {
    case 'run_start': return { title: 'Run started', detail: ev.model + ' · budget ' + ev.max_steps + ' · fault ' + ev.fault + ' · ' + ev.history_messages + ' earlier messages · ' + ev.external_items + ' untrusted item(s)' };
    case 'untrusted_instructions_detected': return { tone: 'fault', title: 'Instruction-like text found in untrusted item ' + ev.item, detail: 'signals: ' + ev.signals.join(', ') };
    case 'decision': return { title: 'Decision: ' + label(ev.status) + (ev.action ? ' → ' + ev.action : ''), detail: [ev.reason_code && 'reason: ' + label(ev.reason_code), ev.rationale].filter(Boolean).join(' · ') };
    case 'decision_rejected': return { tone: 'error', title: 'Decision rejected (' + label(ev.kind) + ')', detail: ev.detail };
    case 'tool_rejected': return { tone: 'error', title: 'Not executed: ' + ev.tool, detail: ev.reason };
    case 'fault_injected': return { tone: 'fault', title: 'Fault injected: ' + label(ev.fault), detail: ev.tool ? 'on ' + ev.tool + ', attempt ' + ev.attempt : 'on the model decision' };
    case 'tool_failure': return { tone: 'fault', title: ev.tool + ' ' + label(ev.outcome) + ' (attempt ' + ev.attempt + ')', detail: ev.action === 'retry' ? 'retrying' : 'retries exhausted' };
    case 'tool_result': return { title: 'Observation from ' + ev.tool + (ev.attempts > 1 ? ' after ' + ev.attempts + ' attempts' : ''), detail: ev.observation };
    case 'approval_required': return { tone: 'fault', title: 'Queued for human approval: ' + ev.approval_id, detail: ev.tool + ' was not executed' };
    case 'repeated_call_skipped': return { tone: 'fault', title: 'Repeated call skipped: ' + ev.tool };
    case 'action_not_executed': return { tone: 'fault', title: 'Not executed: ' + ev.tool, detail: ev.reason };
    case 'budget_preemptive_stop': return { tone: 'fault', title: 'Task larger than the step budget' };
    case 'budget_check': return { tone: 'fault', title: 'Input over token budget', detail: '~' + ev.estimated_input_tokens + ' tokens' };
    case 'agent_stop': return { title: 'Stopped: ' + label(ev.status), detail: ev.reason };
    default: return null;   // model_reply and other low-level events stay out of the view
  }
}

// ---------------------------------------------------------------- ledger
async function loadLedger(highlight) {
  try {
    const { ok, body } = await getJSON('/chat/' + encodeURIComponent(session) + '/ledger', {}, 30000);
    if (!ok) throw new Error();
    const rows = $('ledger-rows');
    rows.replaceChildren();
    for (const e of body.entries) {
      const tr = el('tr', highlight && !knownIds.has(e.id) ? 'fresh' : '');
      tr.title = e.description || '';
      const amount = e.currency === 'PKR' ? fmtPKR(e.amount_pkr) : fmtPKR(e.amount_pkr) + ' (' + e.amount + ' ' + e.currency + ')';
      tr.append(el('td', 'id', e.id), el('td', null, e.date), el('td', null, e.merchant), el('td', null, e.category), el('td', 'num', amount));
      rows.append(tr);
    }
    const table = rows.parentElement;
    table.querySelector('tfoot')?.remove();
    const foot = el('tfoot');
    const total = el('tr');
    const cell = el('td', null, 'Total, ' + body.entry_count + ' entries'); cell.colSpan = 4;
    total.append(cell, el('td', 'num', fmtPKR(body.total_pkr)));
    foot.append(total); table.append(foot);
    knownIds = new Set(body.entries.map((e) => e.id));
    $('ledger-meta').textContent = 'This chat only · today ' + body.today;
    const approvals = $('approvals');
    approvals.replaceChildren();
    for (const a of body.pending_approvals) {
      const args = a.arguments || {};
      const what = a.tool === 'delete_expense' ? 'delete ' + args.entry_id : a.tool.replace('_expense', '') + ' ' + (args.entry_id || ((args.merchant || '') + ' ' + (args.amount || '') + ' ' + (args.currency || '')));
      approvals.append(el('p', 'approval', a.approval_id + ' · awaiting human approval · ' + what + ' · ' + a.reason));
    }
    approvals.hidden = body.pending_approvals.length === 0;
  } catch { $('ledger-meta').textContent = 'Ledger unavailable'; }
}

// ---------------------------------------------------------------- reset
$('reset').addEventListener('click', async () => {
  setBusy(true);
  try {
    const { ok } = await getJSON('/chat/' + encodeURIComponent(session), { method: 'DELETE' }, 30000);
    if (!ok) throw new Error('Reset failed. Wait for the running request to finish and try again.');
    session = newId(); messageCount = 0; knownIds = new Set();
    for (const node of [...$('messages').children]) if (node.id !== 'empty') node.remove();
    $('empty').hidden = false;
    $('memory').textContent = '0 of 12 messages kept in memory';
    $('task').value = ''; $('external').value = ''; $('fault').value = 'none'; $('max-steps').value = '6';
    document.querySelector('.extras').open = false;
    setRunStatus('idle', 'No run yet.');
    $('step-meter').replaceChildren();
    for (const id of ['m-steps', 'm-latency', 'm-tokens', 'm-cost']) $(id).textContent = '–';
    $('trace').replaceChildren(el('li', 'muted', 'No tool calls yet.'));
    $('events').replaceChildren(el('li', 'muted', 'Decisions, validations, faults and tool results appear here.'));
    loadLedger(false);
  } catch (err) { setRunStatus('failed', err.message); }
  finally { setBusy(false); }
});

init();
