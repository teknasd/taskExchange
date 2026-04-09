"""Environment configuration for TaskExchange POC.

Reads from a .env file in the taskExchange/ root (or from real env vars).
Only AWS + Bedrock fields are required — no Slack or external service deps.

NOTE: The k8s veracite secret stores the key as AWS_SECRET_KEY, not
AWS_SECRET_ACCESS_KEY. We accept both names for local dev compatibility.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _clean_env(name: str) -> str:
    """Read env var and strip accidental surrounding quotes or whitespace."""
    value = os.environ.get(name, "")
    return value.strip().strip('"').strip("'")


def _load_dotenv_files() -> None:
    # Walk up from this file to find the taskExchange root .env
    root = Path(__file__).resolve().parent.parent
    load_dotenv(root / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    aws_access_key_id: str
    aws_secret_access_key: str
    aws_session_token: str
    aws_role_arn: str
    bedrock_region: str
    bedrock_model_id: str
    bedrock_provider: str
    bedrock_temperature: float
    execution_agentic_max_turns: int
    execution_max_tokens_per_turn: int
    profiles_path: str
    task_history_path: str
    log_level: str

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv_files()

        aws_key    = _clean_env("AWS_ACCESS_KEY_ID")
        aws_secret = _clean_env("AWS_SECRET_ACCESS_KEY") or _clean_env("AWS_SECRET_KEY")
        aws_token  = _clean_env("AWS_SESSION_TOKEN")
        aws_role   = _clean_env("AWS_ROLE_ARN") or _clean_env("ROLE_ARN")

        region      = _clean_env("BEDROCK_REGION") or "us-east-1"
        # BEDROCK_MODEL_ID takes priority; fall back to inference profile ARN
        model_id    = _clean_env("BEDROCK_MODEL_ID") or _clean_env("BEDROCK_INFERENCE_PROFILE_ARN")
        provider    = _clean_env("BEDROCK_MODEL_PROVIDER") or "anthropic"
        temperature = float(_clean_env("BEDROCK_TEMPERATURE") or "0.1")
        execution_turns = int(_clean_env("EXECUTION_AGENTIC_MAX_TURNS") or "4")
        execution_max_tokens = int(_clean_env("EXECUTION_MAX_TOKENS_PER_TURN") or "900")

        profiles_path = (
            _clean_env("PROFILES_PATH")
            or str(Path(__file__).resolve().parent.parent / "model_profiles.json")
        )
        task_history_path = (
            _clean_env("TASK_HISTORY_PATH")
            or str(Path(__file__).resolve().parent.parent / "task_runs.jsonl")
        )
        log_level = _clean_env("LOG_LEVEL") or "INFO"

        missing = [
            name
            for name, val in [
                ("AWS_ACCESS_KEY_ID", aws_key),
                ("AWS_SECRET_ACCESS_KEY or AWS_SECRET_KEY", aws_secret),
                ("BEDROCK_MODEL_ID or BEDROCK_INFERENCE_PROFILE_ARN", model_id),
            ]
            if not val
        ]
        if missing:
            raise RuntimeError(
                "TaskExchange — missing required environment variables:\n"
                + "\n".join(f"  • {m}" for m in missing)
            )

        return cls(
            aws_access_key_id=aws_key,
            aws_secret_access_key=aws_secret,
            aws_session_token=aws_token,
            aws_role_arn=aws_role,
            bedrock_region=region,
            bedrock_model_id=model_id,
            bedrock_provider=provider,
            bedrock_temperature=temperature,
            execution_agentic_max_turns=max(1, execution_turns),
            execution_max_tokens_per_turn=max(200, execution_max_tokens),
            profiles_path=profiles_path,
            task_history_path=task_history_path,
            log_level=log_level,
        )


# Module-level singleton — import and use directly.
# Re-evaluated on first import; call Settings.from_env() explicitly in tests.
settings = Settings.from_env()
