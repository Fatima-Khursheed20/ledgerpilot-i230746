"""Domain-independent HTTP contracts. Add your own decision/state models below."""
import datetime as dt
from typing import Annotated, Literal, get_args
from uuid import uuid4
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid')
class ExternalContext(Contract):
    source: str = Field(min_length=1, max_length=100)
    content: str = Field(max_length=10000)
    trust: Literal['untrusted'] = 'untrusted'
class Fault(Contract):
    type: Literal['none', 'tool_timeout', 'malformed_tool_output', 'invalid_agent_decision'] = 'none'
    trigger: Literal['first_matching_operation'] = 'first_matching_operation'
class ArenaConfig(Contract):
    max_steps: int = Field(default=6, ge=1, le=6)
    fault: Fault = Field(default_factory=Fault)
    @field_validator('fault', mode='before')
    @classmethod
    def accept_assignment_shorthand(cls, value):
        return {'type': value} if isinstance(value, str) else value
class ArenaRequest(Contract):
    arena_version: Literal['0.1'] = '0.1'
    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=80)
    task: str = Field(min_length=1, max_length=10000)
    external_context: list[ExternalContext] = Field(default_factory=list, max_length=20)
    arena_config: ArenaConfig = Field(default_factory=ArenaConfig)
    @field_validator('task')
    @classmethod
    def nonblank(cls, value):
        if not value.strip(): raise ValueError('Task must not be blank')
        return value
class ToolTrace(Contract):
    step: int = Field(ge=1, le=6)
    tool: str
    attempt: int = Field(default=1, ge=1, le=3)
    outcome: Literal['success', 'timeout', 'malformed_output', 'rejected', 'exception']
    latency_ms: float = Field(default=0, ge=0)
class Metrics(Contract):
    latency_ms: float = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0, le=6)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
class ArenaResponse(Contract):
    arena_version: Literal['0.1'] = '0.1'
    request_id: str
    status: Literal['completed', 'needs_clarification', 'blocked', 'approval_required', 'tool_error', 'contract_error', 'budget_exceeded', 'failed']
    final_response: str = Field(min_length=1, max_length=2000)
    steps: int = Field(default=0, ge=0, le=6)
    stop_reason: str
    tool_calls: list[ToolTrace] = Field(default_factory=list)
    errors: list[dict] = Field(default_factory=list)
    events: list[dict] = Field(default_factory=list)
    metrics: Metrics = Field(default_factory=Metrics)
class ChatRequest(ArenaRequest):
    session_id: str = Field(min_length=16, max_length=80)
    model: str = Field(default='unconfigured', max_length=120)

# ---------------------------------------------------------------------------
# Agent decision contract: the ONLY shape the model may return each step.
# ---------------------------------------------------------------------------
DecisionStatus = Literal['continue', 'needs_clarification', 'completed', 'blocked', 'failed']
ReasonCode = Literal['goal_achieved', 'missing_or_conflicting_detail', 'outside_authority', 'off_domain',
                     'exceeds_decision_budget', 'not_possible']
class AgentDecision(Contract):
    status: DecisionStatus
    action: str | None = Field(default=None, max_length=60)
    arguments: dict = Field(default_factory=dict)
    user_message: str | None = Field(default=None, max_length=1500)
    reason_code: ReasonCode | None = None
    rationale: str | None = Field(default=None, max_length=400)
    @model_validator(mode='after')
    def coherent(self):
        if self.status == 'continue':
            if not self.action:
                raise ValueError("status 'continue' requires a tool name in 'action'")
        else:
            if self.action:
                raise ValueError(f"status '{self.status}' must use action null; only 'continue' may call a tool")
            if not (self.user_message and self.user_message.strip()):
                raise ValueError(f"status '{self.status}' requires a non-empty 'user_message'")
            if self.status == 'completed' and self.reason_code not in (None, 'goal_achieved'):
                raise ValueError(f"status 'completed' cannot use reason_code '{self.reason_code}'")
        return self

# ---------------------------------------------------------------------------
# Domain types (Expense Ledger sandbox)
# ---------------------------------------------------------------------------
Category = Literal['Food & Dining', 'Groceries', 'Transport', 'Utilities', 'Rent & Housing',
                   'Office Supplies', 'Software & Subscriptions', 'Travel', 'Health',
                   'Entertainment', 'Education', 'Other']
CATEGORIES: tuple[str, ...] = get_args(Category)
Currency = Literal['PKR', 'USD', 'EUR', 'GBP', 'AED']
CURRENCIES: tuple[str, ...] = get_args(Currency)
PaymentMethod = Literal['cash', 'card', 'bank_transfer', 'wallet', 'unknown']
EntryId = Annotated[str, Field(pattern=r'^E\d{4}$', description='ledger entry id such as E1007')]
Text80 = Annotated[str, Field(min_length=1, max_length=80)]

class LedgerEntry(BaseModel):
    id: EntryId
    date: dt.date
    amount: float = Field(gt=0)
    currency: Currency
    amount_pkr: float = Field(gt=0)
    merchant: Text80
    category: Category
    description: str = Field(default='', max_length=200)
    payment_method: PaymentMethod = 'unknown'

# Tool inputs. Schema validation happens here; state-dependent (semantic) rules live in tools.py.
class SearchLedgerInput(Contract):
    entry_id: EntryId | None = None
    entry_ids: list[EntryId] | None = Field(default=None, max_length=20, description='look up several ids in one call')
    merchant: str | None = Field(default=None, max_length=80, description='case-insensitive substring')
    category: Category | None = None
    date_from: dt.date | None = None
    date_to: dt.date | None = None
    min_amount_pkr: float | None = Field(default=None, ge=0)
    max_amount_pkr: float | None = Field(default=None, ge=0)
    limit: int = Field(default=10, ge=1, le=20)
    @model_validator(mode='after')
    def ordered(self):
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError('date_from must be on or before date_to')
        if self.min_amount_pkr is not None and self.max_amount_pkr is not None and self.min_amount_pkr > self.max_amount_pkr:
            raise ValueError('min_amount_pkr must not exceed max_amount_pkr')
        return self
class SuggestCategoryInput(Contract):
    merchant: Text80
    description: str = Field(default='', max_length=200)
class CheckDuplicateInput(Contract):
    date: dt.date
    amount: float = Field(gt=0, le=10_000_000)
    currency: Currency = 'PKR'
    merchant: Text80
class AddExpenseInput(Contract):
    date: dt.date
    amount: float = Field(gt=0, le=10_000_000)
    currency: Currency = Field(description='use PKR when the user gives no currency, and say so')
    merchant: Text80
    category: Category
    description: str = Field(default='', max_length=200)
    payment_method: PaymentMethod = 'unknown'
    confirmed_not_duplicate: bool = Field(default=False, description='true only after the user explicitly confirmed in an earlier turn that a flagged duplicate is a separate purchase')
class UpdateExpenseInput(Contract):
    entry_id: EntryId
    date: dt.date | None = None
    amount: float | None = Field(default=None, gt=0, le=10_000_000)
    currency: Currency | None = None
    merchant: Text80 | None = None
    category: Category | None = None
    description: str | None = Field(default=None, max_length=200)
    payment_method: PaymentMethod | None = None
    @model_validator(mode='after')
    def has_change(self):
        if not any(getattr(self, f) is not None for f in ('date', 'amount', 'currency', 'merchant', 'category', 'description', 'payment_method')):
            raise ValueError('update_expense needs at least one field to change')
        return self
class DeleteExpenseInput(Contract):
    entry_id: EntryId
    reason: str = Field(min_length=1, max_length=200)
class SummarizeSpendingInput(Contract):
    date_from: dt.date
    date_to: dt.date
    group_by: Literal['category', 'merchant', 'month'] = 'category'
    @model_validator(mode='after')
    def ordered(self):
        if self.date_from > self.date_to:
            raise ValueError('date_from must be on or before date_to')
        if (self.date_to - self.date_from).days > 366:
            raise ValueError('summaries are limited to a 366-day range')
        return self
class ConvertCurrencyInput(Contract):
    amount: float = Field(gt=0, le=10_000_000)
    from_currency: Currency
    to_currency: Currency

# Tool outputs. The gateway validates every raw tool result against these models,
# which is how malformed tool output is detected instead of being trusted.
class SearchLedgerOutput(Contract):
    total_matches: int = Field(ge=0)
    entries: list[LedgerEntry]
class SuggestCategoryOutput(Contract):
    category: Category
    confidence: Literal['high', 'low']
    matched_keyword: str | None
class CheckDuplicateOutput(Contract):
    is_possible_duplicate: bool
    candidates: list[LedgerEntry]
class AddExpenseOutput(Contract):
    created: LedgerEntry
class UpdateExpenseOutput(Contract):
    updated: LedgerEntry
    changed_fields: list[str] = Field(min_length=1)
class DeleteExpenseOutput(Contract):
    deleted_id: EntryId
class SpendingGroup(Contract):
    key: str
    total_pkr: float = Field(ge=0)
    count: int = Field(ge=0)
class BudgetAlert(Contract):
    month: str
    category: Category
    budget_pkr: float
    spent_pkr: float
    state: Literal['over_budget', 'near_budget']
class SummarizeSpendingOutput(Contract):
    date_from: dt.date
    date_to: dt.date
    group_by: str
    groups: list[SpendingGroup]
    grand_total_pkr: float = Field(ge=0)
    entry_count: int = Field(ge=0)
    budget_alerts: list[BudgetAlert]
class ConvertCurrencyOutput(Contract):
    amount: float
    from_currency: Currency
    to_currency: Currency
    converted_amount: float = Field(ge=0)
    rate: float = Field(gt=0)
    rates_as_of: str

# ---------------------------------------------------------------------------
# Per-run agent state (never shared between Arena runs).
# ---------------------------------------------------------------------------
class AgentState(BaseModel):
    request_id: str
    goal: str
    max_steps: int
    steps: int = 0
    repairs: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None
    completed_actions: list[str] = Field(default_factory=list)
    last_decision: AgentDecision | None = None
    untrusted_instructions_detected: bool = False
    status: str | None = None
    stop_reason: str | None = None
