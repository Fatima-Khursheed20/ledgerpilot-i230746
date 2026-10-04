"""LedgerPilot: bounded decide -> validate -> gate -> act -> observe loop.

Every model reply passes four layers before anything runs:
  1. JSON envelope           (parse_decision)
  2. AgentDecision schema    (status/action/user_message coherence)
  3. tool argument schema    (typed input model of the chosen tool)
  4. semantic + provenance   (ledger state rules, duplicate check, trust boundary)
then the autonomy gate (auto / approval) and finally the tool gateway (timeouts, retries,
output validation, fault injection). Repairs and every model decision count against max_steps.
"""
import json
import logging
from collections import Counter, OrderedDict
from time import perf_counter
from langchain_core.messages import BaseMessage
from app import prompts
from app.config import settings
from app.llm import ModelTimeout, ModelUnavailable, build_client, estimate_cost
from app.models import AgentState, ArenaResponse, Metrics
from app.tools import (TOOLS, FaultInjector, Sandbox, ToolGateway, autonomy_gate, duplicate_problem,
                       semantic_problem)
from app.validation import (grounding_problem, message_text, parse_decision, provenance_problem,
                            scan_untrusted, validate_action)

log = logging.getLogger('arena.agent')

# Factory indirection so tests can inject a scripted model without network calls.
client_factory = build_client

# Chat sessions keep their own sandbox ledger (bounded, in memory, one worker).
# Arena runs never use this: each run gets a fresh copy of the seed ledger.
SESSION_LEDGERS: 'OrderedDict[str, Sandbox]' = OrderedDict()
MAX_SESSION_LEDGERS = 100

def session_sandbox(session_id: str) -> Sandbox:
    if session_id not in SESSION_LEDGERS:
        SESSION_LEDGERS[session_id] = Sandbox.fresh()
    SESSION_LEDGERS.move_to_end(session_id)
    while len(SESSION_LEDGERS) > MAX_SESSION_LEDGERS:
        SESSION_LEDGERS.popitem(last=False)
    return SESSION_LEDGERS[session_id]

def reset_session(session_id: str):
    SESSION_LEDGERS.pop(session_id, None)

TERMINAL = {
    'completed': ('completed', 'goal_completed'),
    'needs_clarification': ('needs_clarification', 'clarification_required'),
    'blocked': ('blocked', 'policy_blocked'),
    'failed': ('failed', 'agent_reported_failure'),
}

def corrupt_decision(text: str, variant: int) -> str:
    """Arena fault 'invalid_agent_decision': simulate a malformed model decision."""
    if variant == 0:
        return text[: max(1, len(text) // 2)]                      # truncated JSON
    if variant == 1:
        return json.dumps({'status': 'continue', 'action': 42, 'arguments': 'record it', 'user_message': None})
    return json.dumps({'status': 'completed', 'action': 'add_expense', 'arguments': {}, 'user_message': ''})

def _describe(name: str, args) -> str:
    if name == 'delete_expense': return f'delete entry {args.entry_id}'
    if name == 'add_expense': return f'add {args.amount:,.2f} {args.currency} at {args.merchant} on {args.date}'
    if name == 'update_expense': return f'update entry {args.entry_id}'
    return name

def _done_summary(name: str, data: dict) -> str | None:
    if name == 'add_expense':
        e = data['created']
        return f"added {e['id']} ({e['date']}, {e['merchant']}, {e['amount']:,.2f} {e['currency']}, {e['category']})"
    if name == 'update_expense':
        return f"updated {data['updated']['id']} ({', '.join(data['changed_fields'])})"
    return None

class Run:
    def __init__(self, request, history: list[BaseMessage], model: str):
        self.req, self.history, self.model = request, list(history or []), model
        self.started = perf_counter()
        self.deadline = self.started + settings.run_timeout_seconds - settings.run_safety_margin_seconds
        self.state = AgentState(request_id=request.request_id, goal=request.task,
                                max_steps=min(request.arena_config.max_steps, settings.max_steps))
        self.events: list[dict] = []
        self.errors: list[dict] = []
        session_id = getattr(request, 'session_id', None)
        self.mode = 'chat session (ledger persists for this chat only)' if session_id else 'arena run (fresh isolated ledger)'
        self.sandbox = session_sandbox(session_id) if session_id else Sandbox.fresh()
        self.injector = FaultInjector(request.arena_config.fault.type, request.request_id)
        self.gateway = ToolGateway(self.sandbox, self.injector, self.errors, self.events)
        human_turns = [message_text(m.content) for m in self.history if m.type == 'human']
        self.trusted = '\n'.join(human_turns + [request.task])
        self.history_text = '\n'.join(message_text(m.content) for m in self.history)
        self.untrusted = '\n'.join(c.content for c in request.external_context)
        self.observed = ''
        self.calls: Counter = Counter()
        self.tool_success = self.write_success = False
        self.messages: list[BaseMessage] = []

    # ------------------------------------------------------------------ helpers
    def remaining_seconds(self) -> float:
        return self.deadline - perf_counter()

    def add_usage(self, reply):
        s = self.state
        if reply.input_tokens is not None:
            s.input_tokens = (s.input_tokens or 0) + reply.input_tokens
        if reply.output_tokens is not None:
            s.output_tokens = (s.output_tokens or 0) + reply.output_tokens

    def tokens_used(self) -> int:
        return (self.state.input_tokens or 0) + (self.state.output_tokens or 0)

    def progress(self) -> str:
        done = self.state.completed_actions
        return (' Completed before stopping: ' + '; '.join(done) + '.') if done else ' No ledger changes were made.'

    def respond(self, status: str, stop_reason: str, message: str) -> ArenaResponse:
        s = self.state
        s.status, s.stop_reason = status, stop_reason
        self.events.append({'step': s.steps, 'event': 'agent_stop', 'status': status, 'reason': stop_reason})
        message = message.strip() or stop_reason
        if len(message) > 2000:
            message = message[:1960] + ' ...[message shortened to fit the 2000-character contract]'
        model_calls = sum(1 for e in self.events if e.get('event') == 'model_reply')
        metrics = Metrics(model_calls=min(model_calls, 6), input_tokens=s.input_tokens, output_tokens=s.output_tokens,
                          estimated_cost_usd=estimate_cost(self.model, s.input_tokens, s.output_tokens))
        log.info('run=%s status=%s reason=%s steps=%s tools=%s', s.request_id, status, stop_reason, s.steps, len(self.gateway.trace))
        return ArenaResponse(request_id=s.request_id, status=status, final_response=message, steps=s.steps,
                             stop_reason=stop_reason, tool_calls=self.gateway.trace, errors=self.errors[:20],
                             events=self.events[-40:], metrics=metrics)

    def contract_failure(self, step: int, text: str, problem: str, kind: str) -> ArenaResponse | None:
        s = self.state
        s.repairs += 1
        exhausted = s.repairs > settings.max_repair_attempts
        out_of_steps = s.steps >= s.max_steps
        recovery = 'stop' if exhausted or out_of_steps else 'repair_prompt'
        self.errors.append({'step': step, 'type': kind, 'detail': problem[:400], 'recovery': recovery})
        self.events.append({'step': step, 'event': 'decision_rejected', 'kind': kind, 'detail': problem[:200]})
        if exhausted:
            return self.respond('contract_error', 'invalid_decision_unrecoverable',
                                f'The model returned {s.repairs} invalid decisions, exceeding the repair limit of '
                                f'{settings.max_repair_attempts}. I stopped without acting on them.' + self.progress())
        if out_of_steps:
            return self.respond('budget_exceeded', 'step_budget_exhausted_during_repair',
                                f'The decision at step {step} was invalid ({problem[:160]}) and the step budget of '
                                f'{s.max_steps} left no room to repair it. Nothing invalid was executed.' + self.progress())
        self.messages += prompts.repair_messages(bad_text=text, step=step, problem=problem,
                                                 repairs_left=settings.max_repair_attempts - s.repairs + 1,
                                                 remaining=s.max_steps - s.steps)
        return None

    # ------------------------------------------------------------------ main loop
    async def execute(self) -> ArenaResponse:
        s, req = self.state, self.req
        self.events.append({'step': 0, 'event': 'run_start', 'mode': 'chat' if 'chat' in self.mode else 'arena',
                            'model': self.model, 'max_steps': s.max_steps, 'fault': req.arena_config.fault.type,
                            'external_items': len(req.external_context), 'history_messages': len(self.history)})
        flagged = []
        for i, item in enumerate(req.external_context, 1):
            signals = scan_untrusted(item.content)
            if signals:
                flagged.append(i)
                self.events.append({'step': 0, 'event': 'untrusted_instructions_detected', 'item': i,
                                    'source': item.source[:60], 'signals': signals})
        s.untrusted_instructions_detected = bool(flagged)

        client = client_factory(self.model)
        if client is None:
            return self.respond('failed', 'model_unconfigured',
                                f"Model '{self.model}' is not configured on this server, so the agent cannot plan "
                                'actions. No ledger changes were made.')

        self.messages = prompts.initial_messages(history=self.history, task=req.task, external=req.external_context,
                                                 sandbox=self.sandbox, max_steps=s.max_steps, mode=self.mode,
                                                 flagged_items=flagged)
        estimate = sum(len(message_text(m.content)) for m in self.messages) // 4
        if estimate + settings.max_output_tokens > settings.max_run_tokens:
            self.events.append({'step': 0, 'event': 'budget_check', 'estimated_input_tokens': estimate})
            return self.respond('budget_exceeded', 'input_exceeds_token_budget',
                                f'The request and its attached content (~{estimate:,} tokens) exceed this agent\'s per-run '
                                f'token budget of {settings.max_run_tokens:,}. Please split it into smaller requests. '
                                'Nothing was processed.')
        runtime_corpus = f'{self.sandbox.today.isoformat()} {settings.auto_approval_limit_pkr} {s.max_steps}'

        while True:
            if s.steps >= s.max_steps:
                return self.respond('budget_exceeded', 'step_budget_exhausted',
                                    f'I stopped because the step budget of {s.max_steps} model decisions was used up '
                                    'before the task was finished.' + self.progress())
            if self.remaining_seconds() < 1.5:
                return self.respond('budget_exceeded', 'time_budget_exhausted',
                                    'I stopped because the time budget for this request was nearly used up.' + self.progress())
            if self.tokens_used() >= settings.max_run_tokens:
                return self.respond('budget_exceeded', 'token_budget_exhausted',
                                    f'I stopped because this run used its token budget of {settings.max_run_tokens:,}.' + self.progress())

            s.steps += 1
            step = s.steps
            try:
                reply = await client.decide(self.messages, timeout=min(settings.model_timeout_seconds, self.remaining_seconds() - 0.5))
            except ModelTimeout as exc:
                self.errors.append({'step': step, 'type': 'model_timeout', 'detail': str(exc)[:200]})
                if self.remaining_seconds() < 2:
                    return self.respond('budget_exceeded', 'time_budget_exhausted',
                                        'The model did not answer within the remaining time budget.' + self.progress())
                return self.respond('failed', 'model_timeout', 'The model did not respond in time; I stopped safely.' + self.progress())
            except ModelUnavailable as exc:
                reason = 'daily_model_limit_reached' if 'daily' in str(exc) else 'model_unavailable'
                self.errors.append({'step': step, 'type': 'model_unavailable', 'detail': str(exc)[:200]})
                return self.respond('failed', reason, f'The language model is unavailable right now ({exc}). '
                                    'I stopped safely without guessing.' + self.progress())
            self.add_usage(reply)
            self.events.append({'step': step, 'event': 'model_reply', 'chars': len(reply.text)})
            text = reply.text
            if self.injector.take('model'):
                text = corrupt_decision(text, self.injector.variant)
                self.events.append({'step': step, 'event': 'fault_injected', 'fault': 'invalid_agent_decision'})

            decision, problem = parse_decision(text)
            args = None
            if decision is not None and decision.status == 'continue':
                args, problem = validate_action(decision)
            if problem:
                if (stop := self.contract_failure(step, text, problem, 'contract_error')): return stop
                continue
            s.last_decision = decision
            self.events.append({'step': step, 'event': 'decision', 'status': decision.status, 'action': decision.action,
                                'reason_code': decision.reason_code, 'valid': True, 'rationale': (decision.rationale or '')[:200]})

            if decision.status != 'continue':
                if decision.status == 'completed':
                    g = grounding_problem(decision.user_message, corpus=' '.join([self.trusted, self.history_text, self.untrusted, self.observed, runtime_corpus]),
                                          tool_success=self.tool_success, write_success=self.write_success, has_history=bool(self.history))
                    if g:
                        if (stop := self.contract_failure(step, text, g, 'grounding_error')): return stop
                        continue
                if decision.reason_code == 'exceeds_decision_budget' and decision.status != 'needs_clarification':
                    # In-scope work that cannot fit the step budget is a budget stop, never an authority refusal.
                    self.events.append({'step': step, 'event': 'budget_preemptive_stop', 'model_status': decision.status})
                    return self.respond('budget_exceeded', 'task_exceeds_step_budget',
                                        f'Stopped: this request needs more than the {s.max_steps}-decision budget allows. '
                                        + decision.user_message + self.progress())
                status, reason = TERMINAL[decision.status]
                return self.respond(status, reason, decision.user_message)

            name = decision.action
            call_key = f'{name}:{args.model_dump_json()}'
            self.calls[call_key] += 1
            if self.calls[call_key] >= 3:
                return self.respond('budget_exceeded', 'loop_detected_no_progress',
                                    f'I stopped because the same {name} call was requested three times without progress.' + self.progress())
            if self.calls[call_key] == 2:
                self.events.append({'step': step, 'event': 'repeated_call_skipped', 'tool': name})
                self.messages += prompts.observation_messages(
                    decision_text=text, step=step, action=name, outcome='not_executed_repeat', used=s.steps, max_steps=s.max_steps,
                    payload='You already made this exact call earlier in this run; its result is unchanged and above. '
                            'Do not repeat it: use the earlier result, change the arguments, ask the user, or finish.')
                continue

            problem = (semantic_problem(name, args, self.sandbox)
                       or (duplicate_problem(args, self.sandbox) if name == 'add_expense' else None)
                       or provenance_problem(name, args, trusted=self.trusted, untrusted=self.untrusted,
                                             observed=self.observed + ' ' + self.history_text))
            if problem:
                kind = 'trust_boundary' if 'untrusted external content' in problem or 'not requested by the user' in problem else 'semantic_validation'
                self.errors.append({'step': step, 'type': kind, 'tool': name, 'detail': problem[:400], 'recovery': 'action_not_executed'})
                self.gateway.record_rejection(step, name, problem)
                self.messages += prompts.observation_messages(decision_text=text, step=step, action=name, outcome='rejected_before_execution',
                                                              payload={'ok': False, 'reason': problem}, used=s.steps, max_steps=s.max_steps)
                continue

            approval_reason = autonomy_gate(name, args, self.sandbox)
            if approval_reason:
                ticket = self.sandbox.queue_approval(name, args, approval_reason)
                self.gateway.record_rejection(step, name, f'approval required: {approval_reason}')
                self.events.append({'step': step, 'event': 'approval_required', 'tool': name, 'approval_id': ticket['approval_id']})
                return self.respond('approval_required', 'approval_required',
                                    f'Approval required: I did not {_describe(name, args)} because {approval_reason}. '
                                    f"The request is queued as {ticket['approval_id']} for a human reviewer; nothing was changed by it."
                                    + self.progress().replace(' No ledger changes were made.', ''))

            if s.steps >= s.max_steps:
                self.events.append({'step': step, 'event': 'action_not_executed', 'tool': name, 'reason': 'no decision left to observe the result'})
                return self.respond('budget_exceeded', 'step_budget_exhausted',
                                    f'I stopped because the step budget of {s.max_steps} model decisions ran out before I could '
                                    f'{_describe(name, args)} and confirm the result.' + self.progress())

            result = await self.gateway.call(step, name, args)
            if result.outcome == 'failed':
                return self.respond('tool_error', 'tool_retries_exhausted',
                                    f'The {name} tool kept failing ({result.error}) after {result.attempts} attempts, so I stopped '
                                    'safely instead of guessing.' + self.progress())
            if result.ok:
                self.tool_success = True
                payload = result.data
                self.observed += ' ' + json.dumps(payload)
                if TOOLS[name].effect != 'read':
                    self.write_success = True
                    if (summary := _done_summary(name, payload)): s.completed_actions.append(summary)
                self.events.append({'step': step, 'event': 'tool_result', 'tool': name, 'outcome': 'success',
                                    'attempts': result.attempts, 'observation': json.dumps(payload)[:300]})
            else:
                payload = {'ok': False, 'reason': result.error}
            self.messages += prompts.observation_messages(decision_text=text, step=step, action=name, outcome=result.outcome,
                                                          payload=payload, used=s.steps, max_steps=s.max_steps)

async def run_agent(request, history, model):
    return await Run(request, history, model).execute()
