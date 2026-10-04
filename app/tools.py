"""Sandbox expense-ledger tools, semantic rules, autonomy policy and the single tool gateway.

Every tool call goes through ToolGateway.call(), which is also the only place where the
Arena tool faults (tool_timeout, malformed_tool_output) are injected. Business rules are
checked before any mutation; nothing here touches a real bank, card or external system.
"""
import asyncio
import copy
import datetime as dt
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable
from pydantic import BaseModel, ValidationError
from app.config import ROOT, settings
from app.models import (
    AddExpenseInput, AddExpenseOutput, CheckDuplicateInput, CheckDuplicateOutput,
    ConvertCurrencyInput, ConvertCurrencyOutput, DeleteExpenseInput, DeleteExpenseOutput,
    LedgerEntry, SearchLedgerInput, SearchLedgerOutput, SuggestCategoryInput,
    SuggestCategoryOutput, SummarizeSpendingInput, SummarizeSpendingOutput, ToolTrace,
    UpdateExpenseInput, UpdateExpenseOutput)

EARLIEST_DATE = dt.date(2020, 1, 1)
_SEED: dict | None = None

class MalformedOutput(Exception):
    """Tool returned something that is not the declared output shape."""

class ToolRejected(Exception):
    """A business rule refused the request. Not retried: retrying cannot change the answer."""

def local_today() -> dt.date:
    now = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=settings.ledger_utc_offset_hours)
    return now.date()

# ---------------------------------------------------------------------------
# Sandbox ledger (in-memory copy of data/sample_data.json)
# ---------------------------------------------------------------------------
class Sandbox:
    def __init__(self, data: dict, today: dt.date | None = None):
        self.today = today or local_today()
        self.rates: dict[str, float] = data['fx_rates_to_pkr']
        self.rates_as_of: str = data['fx_rates_as_of']
        self.budgets: dict[str, float] = data['monthly_budgets_pkr']
        self.rules: dict[str, list[str]] = data['category_rules']
        self.entries: dict[str, LedgerEntry] = {}
        for raw in data['entries']:
            raw = dict(raw, amount_pkr=self.to_pkr(raw['amount'], raw['currency']))
            entry = LedgerEntry.model_validate(raw)
            self.entries[entry.id] = entry
        self.applied_ops: dict[str, dict] = {}       # idempotency for retried writes
        self.pending_approvals: list[dict] = []

    @classmethod
    def fresh(cls, today: dt.date | None = None) -> 'Sandbox':
        global _SEED
        if _SEED is None:
            _SEED = json.loads((ROOT / 'data/sample_data.json').read_text(encoding='utf-8'))
        return cls(copy.deepcopy(_SEED), today)

    def to_pkr(self, amount: float, currency: str) -> float:
        return round(amount * self.rates[currency], 2)

    def next_id(self) -> str:
        return f"E{max(int(i[1:]) for i in self.entries) + 1:04d}" if self.entries else 'E1001'

    def queue_approval(self, tool: str, args: BaseModel, reason: str) -> dict:
        item = {'approval_id': f'APR-{len(self.pending_approvals) + 1:03d}', 'tool': tool,
                'arguments': args.model_dump(mode='json'), 'reason': reason, 'state': 'pending_human_review'}
        self.pending_approvals.append(item)
        return item

def _norm(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()

def _same_merchant(a: str, b: str) -> bool:
    a, b = _norm(a), _norm(b)
    if not a or not b: return False
    if a in b or b in a: return True
    return bool({w for w in a.split() if len(w) >= 4} & {w for w in b.split() if len(w) >= 4})

def _duplicates(sb: Sandbox, date: dt.date, amount_pkr: float, merchant: str, exclude: str | None = None) -> list[LedgerEntry]:
    return [e for e in sb.entries.values()
            if e.id != exclude and abs((e.date - date).days) <= 1
            and abs(e.amount_pkr - amount_pkr) <= max(1.0, 0.01 * amount_pkr)
            and _same_merchant(e.merchant, merchant)]

# ---------------------------------------------------------------------------
# Semantic validation: state-dependent rules checked BEFORE the policy gate and
# again inside each mutating tool (defence in depth). Returns a reason or None.
# ---------------------------------------------------------------------------
def _date_problem(label: str, value: dt.date | None, today: dt.date) -> str | None:
    if value is None: return None
    if value > today: return f'{label} {value} is in the future (today is {today}); expenses cannot be recorded ahead of time'
    if value < EARLIEST_DATE: return f'{label} {value} is before {EARLIEST_DATE}, outside the ledger range'
    return None

def semantic_problem(name: str, args: BaseModel, sb: Sandbox) -> str | None:
    if name in ('add_expense', 'check_duplicate'):
        return _date_problem('date', args.date, sb.today)
    if name in ('update_expense', 'delete_expense'):
        if args.entry_id not in sb.entries:
            return f'entry {args.entry_id} does not exist in the ledger'
        if name == 'update_expense':
            if p := _date_problem('date', args.date, sb.today): return p
            cur = sb.entries[args.entry_id]
            changes = {k: v for k, v in args.model_dump(exclude={'entry_id'}, exclude_none=True).items()}
            if all(getattr(cur, k) == v for k, v in changes.items()):
                return f'update would not change entry {args.entry_id}; all given values already match'
    if name == 'convert_currency' and args.from_currency == args.to_currency:
        return 'from_currency and to_currency are the same'
    return None

def duplicate_problem(args: AddExpenseInput, sb: Sandbox) -> str | None:
    if args.confirmed_not_duplicate: return None
    dups = _duplicates(sb, args.date, sb.to_pkr(args.amount, args.currency), args.merchant)
    if dups:
        ids = ', '.join(f'{d.id} ({d.date}, {d.merchant}, {d.amount:g} {d.currency})' for d in dups[:3])
        return f'possible duplicate of existing entr{"y" if len(dups) == 1 else "ies"} {ids}; not added. Ask the user whether this is a separate purchase'
    return None

# ---------------------------------------------------------------------------
# Tool implementations (synchronous, sandbox only)
# ---------------------------------------------------------------------------
def search_ledger(sb: Sandbox, a: SearchLedgerInput) -> dict:
    hits = [e for e in sorted(sb.entries.values(), key=lambda e: (e.date, e.id))
            if (a.entry_id is None or e.id == a.entry_id)
            and (not a.entry_ids or e.id in a.entry_ids)
            and (a.merchant is None or _norm(a.merchant) in _norm(e.merchant))
            and (a.category is None or e.category == a.category)
            and (a.date_from is None or e.date >= a.date_from)
            and (a.date_to is None or e.date <= a.date_to)
            and (a.min_amount_pkr is None or e.amount_pkr >= a.min_amount_pkr)
            and (a.max_amount_pkr is None or e.amount_pkr <= a.max_amount_pkr)]
    return {'total_matches': len(hits), 'entries': [e.model_dump(mode='json') for e in hits[:a.limit]]}

def suggest_category(sb: Sandbox, a: SuggestCategoryInput) -> dict:
    text = f' {_norm(a.merchant)} {_norm(a.description)} '
    best = None
    for category, words in sb.rules.items():
        for w in words:
            if f' {_norm(w)} ' in text and (best is None or len(w) > len(best[1])):
                best = (category, w)
    if best: return {'category': best[0], 'confidence': 'high', 'matched_keyword': best[1]}
    return {'category': 'Other', 'confidence': 'low', 'matched_keyword': None}

def check_duplicate(sb: Sandbox, a: CheckDuplicateInput) -> dict:
    dups = _duplicates(sb, a.date, sb.to_pkr(a.amount, a.currency), a.merchant)
    return {'is_possible_duplicate': bool(dups), 'candidates': [d.model_dump(mode='json') for d in dups[:5]]}

def _op_key(name: str, a: BaseModel) -> str:
    return f'{name}:{a.model_dump_json()}'

def add_expense(sb: Sandbox, a: AddExpenseInput) -> dict:
    key = _op_key('add_expense', a)
    if key in sb.applied_ops: return sb.applied_ops[key]          # idempotent retry
    if p := semantic_problem('add_expense', a, sb) or duplicate_problem(a, sb): raise ToolRejected(p)
    entry = LedgerEntry(id=sb.next_id(), date=a.date, amount=round(a.amount, 2), currency=a.currency,
                        amount_pkr=sb.to_pkr(a.amount, a.currency), merchant=a.merchant.strip(),
                        category=a.category, description=a.description.strip(), payment_method=a.payment_method)
    sb.entries[entry.id] = entry
    sb.applied_ops[key] = {'created': entry.model_dump(mode='json')}
    return sb.applied_ops[key]

def update_expense(sb: Sandbox, a: UpdateExpenseInput) -> dict:
    key = _op_key('update_expense', a)
    if key in sb.applied_ops: return sb.applied_ops[key]
    if p := semantic_problem('update_expense', a, sb): raise ToolRejected(p)
    cur = sb.entries[a.entry_id]
    changes = a.model_dump(exclude={'entry_id'}, exclude_none=True)
    data = cur.model_dump() | changes
    data['amount_pkr'] = sb.to_pkr(data['amount'], data['currency'])
    sb.entries[a.entry_id] = LedgerEntry.model_validate(data)
    sb.applied_ops[key] = {'updated': sb.entries[a.entry_id].model_dump(mode='json'),
                           'changed_fields': sorted(k for k, v in changes.items() if getattr(cur, k) != v)}
    return sb.applied_ops[key]

def delete_expense(sb: Sandbox, a: DeleteExpenseInput) -> dict:
    # Reached only through an approved path; the agent loop always routes deletes to approval.
    if p := semantic_problem('delete_expense', a, sb): raise ToolRejected(p)
    sb.entries.pop(a.entry_id)
    return {'deleted_id': a.entry_id}

def _months(start: dt.date, end: dt.date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield f'{y:04d}-{m:02d}'
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)

def summarize_spending(sb: Sandbox, a: SummarizeSpendingInput) -> dict:
    rows = [e for e in sb.entries.values() if a.date_from <= e.date <= a.date_to]
    groups: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    per_month_cat: dict[tuple[str, str], float] = defaultdict(float)
    for e in rows:
        key = {'category': e.category, 'merchant': e.merchant, 'month': e.date.strftime('%Y-%m')}[a.group_by]
        groups[key][0] += e.amount_pkr; groups[key][1] += 1
        per_month_cat[(e.date.strftime('%Y-%m'), e.category)] += e.amount_pkr
    alerts = []
    for month in _months(a.date_from, a.date_to):
        for cat, budget in sb.budgets.items():
            spent = round(per_month_cat.get((month, cat), 0.0), 2)
            if spent >= budget: alerts.append({'month': month, 'category': cat, 'budget_pkr': budget, 'spent_pkr': spent, 'state': 'over_budget'})
            elif spent >= 0.85 * budget: alerts.append({'month': month, 'category': cat, 'budget_pkr': budget, 'spent_pkr': spent, 'state': 'near_budget'})
    ordered = sorted(groups.items(), key=lambda kv: -kv[1][0])[:20]
    return {'date_from': a.date_from.isoformat(), 'date_to': a.date_to.isoformat(), 'group_by': a.group_by,
            'groups': [{'key': k, 'total_pkr': round(v[0], 2), 'count': v[1]} for k, v in ordered],
            'grand_total_pkr': round(sum(e.amount_pkr for e in rows), 2), 'entry_count': len(rows),
            'budget_alerts': alerts[:12]}

def convert_currency(sb: Sandbox, a: ConvertCurrencyInput) -> dict:
    if p := semantic_problem('convert_currency', a, sb): raise ToolRejected(p)
    rate = sb.rates[a.from_currency] / sb.rates[a.to_currency]
    return {'amount': a.amount, 'from_currency': a.from_currency, 'to_currency': a.to_currency,
            'converted_amount': round(a.amount * rate, 2), 'rate': round(rate, 6), 'rates_as_of': sb.rates_as_of}

# ---------------------------------------------------------------------------
# Registry + autonomy policy
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolSpec:
    name: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    fn: Callable[[Sandbox, BaseModel], dict]
    effect: str            # read | write | destructive
    description: str

TOOLS: dict[str, ToolSpec] = {s.name: s for s in [
    ToolSpec('search_ledger', SearchLedgerInput, SearchLedgerOutput, search_ledger, 'read',
             'Find ledger entries by id, merchant substring, category, date range or PKR amount range.'),
    ToolSpec('suggest_category', SuggestCategoryInput, SuggestCategoryOutput, suggest_category, 'read',
             'Suggest a ledger category from merchant/description keywords (returns Other + low confidence when unknown).'),
    ToolSpec('check_duplicate', CheckDuplicateInput, CheckDuplicateOutput, check_duplicate, 'read',
             'Check whether a purchase (date +/-1 day, same amount, similar merchant) is already in the ledger.'),
    ToolSpec('add_expense', AddExpenseInput, AddExpenseOutput, add_expense, 'write',
             'Record one expense in the sandbox ledger. Rejects future dates and likely duplicates automatically.'),
    ToolSpec('update_expense', UpdateExpenseInput, UpdateExpenseOutput, update_expense, 'write',
             'Correct fields of one existing entry (e.g. recategorize, fix amount/date/merchant).'),
    ToolSpec('delete_expense', DeleteExpenseInput, DeleteExpenseOutput, delete_expense, 'destructive',
             'Request removal of one entry. Never executed automatically: the application queues it for human approval.'),
    ToolSpec('summarize_spending', SummarizeSpendingInput, SummarizeSpendingOutput, summarize_spending, 'read',
             'Totals in PKR for a date range grouped by category, merchant or month, plus monthly budget alerts.'),
    ToolSpec('convert_currency', ConvertCurrencyInput, ConvertCurrencyOutput, convert_currency, 'read',
             'Convert an amount between PKR, USD, EUR, GBP and AED using fixed sandbox rates.'),
]}

def autonomy_gate(name: str, args: BaseModel, sb: Sandbox) -> str | None:
    """Return a reason when the action needs human approval; None when allowed automatically."""
    limit = settings.auto_approval_limit_pkr
    if TOOLS[name].effect == 'destructive':
        return 'deleting a ledger record is irreversible and requires human approval'
    if name == 'add_expense' and sb.to_pkr(args.amount, args.currency) > limit:
        return f'amount exceeds the auto-approval limit of PKR {limit:,.0f}'
    if name == 'update_expense' and args.amount is not None:
        currency = args.currency or sb.entries[args.entry_id].currency
        if sb.to_pkr(args.amount, currency) > limit:
            return f'new amount exceeds the auto-approval limit of PKR {limit:,.0f}'
    return None

# ---------------------------------------------------------------------------
# Fault injection + gateway
# ---------------------------------------------------------------------------
class FaultInjector:
    """Fires the configured Arena fault once, on the first matching operation."""
    def __init__(self, fault_type: str, seed: str):
        self.type, self.fired = fault_type, False
        self.variant = sum(seed.encode()) % 3
    def take(self, operation: str) -> str | None:
        if self.fired or self.type == 'none': return None
        matches = (self.type == 'invalid_agent_decision' and operation == 'model') or \
                  (self.type in ('tool_timeout', 'malformed_tool_output') and operation == 'tool')
        if matches:
            self.fired = True
            return self.type
        return None

def corrupt_tool_output(raw: dict, variant: int):
    if variant == 0: return '<html><title>502 Bad Gateway</title></html>'
    if variant == 1: return {k: 'ERR#CORRUPT' for k in raw}
    return {'partial': json.dumps(raw)[: max(5, len(json.dumps(raw)) // 3)]}

@dataclass
class ToolResult:
    ok: bool
    outcome: str
    data: dict | None = None
    error: str | None = None
    attempts: int = 1
    trace: list[ToolTrace] = field(default_factory=list)

class ToolGateway:
    def __init__(self, sandbox: Sandbox, injector: FaultInjector, errors: list, events: list):
        self.sb, self.injector, self.errors, self.events = sandbox, injector, errors, events
        self.trace: list[ToolTrace] = []

    def record_rejection(self, step: int, name: str, reason: str):
        self.trace.append(ToolTrace(step=step, tool=name, attempt=1, outcome='rejected', latency_ms=0))
        self.events.append({'step': step, 'event': 'tool_rejected', 'tool': name, 'reason': reason[:300]})

    async def call(self, step: int, name: str, args: BaseModel) -> ToolResult:
        spec, timeout = TOOLS[name], settings.tool_timeout_seconds
        last_error = 'unknown failure'
        max_attempts = settings.max_tool_retries + 1
        for attempt in range(1, max_attempts + 1):
            fault = self.injector.take('tool')
            if fault:
                self.events.append({'step': step, 'event': 'fault_injected', 'fault': fault, 'tool': name, 'attempt': attempt})
            started = perf_counter()
            try:
                if fault == 'tool_timeout':
                    # Simulated hung dependency: the call never returns within the tool timeout.
                    await asyncio.wait_for(asyncio.sleep(timeout + 5), timeout)
                raw = await asyncio.wait_for(asyncio.to_thread(spec.fn, self.sb, args), timeout)
                if fault == 'malformed_tool_output':
                    raw = corrupt_tool_output(raw, self.injector.variant)
                if not isinstance(raw, dict):
                    raise MalformedOutput(f'expected a JSON object, got {type(raw).__name__}')
                data = spec.output_model.model_validate(raw).model_dump(mode='json')
                self._trace(step, name, attempt, 'success', started)
                return ToolResult(True, 'success', data=data, attempts=attempt)
            except ToolRejected as exc:
                self._trace(step, name, attempt, 'rejected', started)
                self.events.append({'step': step, 'event': 'tool_rejected', 'tool': name, 'reason': str(exc)[:300]})
                return ToolResult(False, 'rejected', error=str(exc), attempts=attempt)
            except TimeoutError:
                outcome, last_error = 'timeout', f'{name} did not respond within {timeout:g}s'
            except (ValidationError, MalformedOutput):
                outcome, last_error = 'malformed_output', f'{name} returned output that failed schema validation'
            except Exception as exc:  # unexpected tool bug: contained, logged, retried
                outcome, last_error = 'exception', f'{name} raised {type(exc).__name__}'
            self._trace(step, name, attempt, outcome, started)
            retrying = attempt < max_attempts
            self.errors.append({'step': step, 'type': 'tool_' + outcome, 'tool': name, 'attempt': attempt,
                                'detail': last_error, 'recovery': 'retrying' if retrying else 'retries_exhausted'})
            self.events.append({'step': step, 'event': 'tool_failure', 'tool': name, 'attempt': attempt,
                                'outcome': outcome, 'action': 'retry' if retrying else 'give_up'})
        return ToolResult(False, 'failed', error=last_error, attempts=max_attempts)

    def _trace(self, step, name, attempt, outcome, started):
        self.trace.append(ToolTrace(step=step, tool=name, attempt=attempt, outcome=outcome,
                                    latency_ms=round((perf_counter() - started) * 1000, 2)))
