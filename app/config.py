from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
ROOT = Path(__file__).resolve().parent.parent
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / '.env', extra='ignore')
    host: str = '127.0.0.1'
    port: int = 8000
    # Model selection. MODEL_NAME is the Arena default; ALLOWED_MODELS feeds the chat selector.
    model_provider: str = 'unconfigured'
    model_name: str = ''
    allowed_models: str = ''
    gemini_api_key: str = ''
    anthropic_api_key: str = ''
    model_temperature: float = Field(default=0.0, ge=0, le=1)
    model_thinking_budget: int = Field(default=0, ge=-1, le=2048)      # Gemini 2.5 models
    model_thinking_level: str = 'minimal'                               # Gemini 3.x (non-lite) models
    model_timeout_seconds: float = Field(default=15, gt=0, le=40)
    model_rpm_limit: int = Field(default=0, ge=0)
    # Loop budgets (hard upper bounds come from the Arena contract).
    max_steps: int = Field(default=6, ge=1, le=6)
    max_tool_retries: int = Field(default=2, ge=0, le=2)
    max_repair_attempts: int = Field(default=2, ge=0, le=2)
    max_output_tokens: int = Field(default=512, ge=64, le=4096)
    max_run_tokens: int = Field(default=30000, ge=1000)
    run_timeout_seconds: float = Field(default=40, gt=0, le=40)
    run_safety_margin_seconds: float = Field(default=4, ge=0, le=20)
    tool_timeout_seconds: float = Field(default=2.0, gt=0, le=10)
    max_observation_chars: int = Field(default=1800, ge=200, le=8000)
    # Admission and spend controls for the public deployment.
    rate_limit_per_minute: int = Field(default=60, ge=1)
    max_concurrent_runs: int = Field(default=4, ge=1, le=32)
    queue_wait_seconds: float = Field(default=20, ge=0, le=60)
    daily_model_call_limit: int = Field(default=3000, ge=1)
    # Domain policy.
    auto_approval_limit_pkr: float = Field(default=50000, gt=0)
    ledger_utc_offset_hours: float = Field(default=5, ge=-12, le=14)

    @property
    def model_list(self) -> list[str]:
        """Configured models, default first. Empty when no provider key is configured."""
        if self.model_provider != 'gemini' or not self.gemini_api_key or not self.model_name:
            return []
        names = [self.model_name] + [m.strip() for m in self.allowed_models.split(',') if m.strip()]
        return list(dict.fromkeys(names))
settings = Settings()

# Approximate paid-tier list prices, USD per 1M tokens (input, output). Used only for
# estimated_cost_usd; models missing here report null cost instead of a made-up zero.
PRICES_USD_PER_MTOK = {
    'gemini-3.5-flash-lite': (0.30, 2.50),
    'gemini-3.5-flash': (1.50, 9.00),
    'gemini-2.5-flash-lite': (0.10, 0.40),
    'gemini-2.5-flash': (0.30, 2.50),
    'gemini-2.5-pro': (1.25, 10.00),
    'gemini-2.0-flash': (0.10, 0.40),
    'gemini-2.0-flash-lite': (0.075, 0.30),
}
