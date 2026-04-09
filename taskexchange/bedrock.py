"""Amazon Bedrock client — mirrored from veracite/slack_bot/agent/bedrock.py.

Explicit IAM credentials always passed; never falls back to the node role.
Supports both a raw boto3 bedrock-runtime client (for cheap bid calls) and
a LangChain ChatBedrockConverse wrapper (for full task execution).
"""

from __future__ import annotations

import logging

import boto3
from botocore.config import Config
from langchain_aws import ChatBedrockConverse
from langchain_core.language_models.chat_models import BaseChatModel

log = logging.getLogger(__name__)

boto_config = Config(
    retries={"max_attempts": 3},
    connect_timeout=5,
    read_timeout=150,
    max_pool_connections=50,
)

# Maps model_id prefix → Bedrock provider string required when model_id is an ARN.
_PROVIDER_MAP: dict[str, str] = {
    "anthropic.": "anthropic",
    "us.anthropic.": "anthropic",
    "meta.": "meta",
    "us.meta.": "meta",
    "amazon.": "amazon",
    "mistral.": "mistral",
    "openai.": "openai",
    "deepseek.": "deepseek",
    "qwen.": "qwen",
}


def detect_provider(model_id: str) -> str:
    """Infer the Bedrock provider string from the model_id prefix."""
    for prefix, provider in _PROVIDER_MAP.items():
        if model_id.startswith(prefix):
            return provider
    return "anthropic"


def validate_bedrock_config(
    *,
    aws_access_key_id: str,
    aws_secret_access_key: str,
    model_id: str,
) -> None:
    """Fail fast at startup if required Bedrock config is missing.

    NOTE: The k8s secret uses AWS_SECRET_KEY (not AWS_SECRET_ACCESS_KEY).
    config.py reads both names — always pass the resolved value here.
    """
    missing = []
    if not aws_access_key_id:
        missing.append("AWS_ACCESS_KEY_ID")
    if not aws_secret_access_key:
        missing.append("AWS_SECRET_ACCESS_KEY or AWS_SECRET_KEY")
    if not model_id:
        missing.append("BEDROCK_MODEL_ID or BEDROCK_INFERENCE_PROFILE_ARN")

    if missing:
        raise RuntimeError(
            "Bedrock startup validation failed — missing required config:\n"
            + "\n".join(f"  • {m}" for m in missing)
        )

    log.info(
        "Bedrock config validated — key=%s...%s  model=%s",
        aws_access_key_id[:6],
        aws_access_key_id[-4:],
        model_id,
    )


def verify_bedrock_model(*, bedrock_client, model_id: str) -> str:
    """Ping the model with a minimal request to confirm access before use."""
    response = bedrock_client.converse(
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": "Reply with exactly: pong"}]}],
        inferenceConfig={"maxTokens": 16, "temperature": 0.0},
    )
    output = response.get("output", {}).get("message", {}).get("content", [])
    return " ".join(b.get("text", "") for b in output if "text" in b).strip()


def assume_role(
    *,
    aws_access_key_id: str,
    aws_secret_access_key: str,
    aws_session_token: str,
    aws_role_arn: str,
) -> dict:
    """Assume an IAM role and return temporary credentials."""
    sts_kwargs: dict = {
        "aws_access_key_id": aws_access_key_id,
        "aws_secret_access_key": aws_secret_access_key,
        "config": boto_config,
    }
    if aws_session_token:
        sts_kwargs["aws_session_token"] = aws_session_token

    sts = boto3.client("sts", **sts_kwargs)
    response = sts.assume_role(RoleArn=aws_role_arn, RoleSessionName="taskexchange-session")
    creds = response["Credentials"]
    return {
        "aws_access_key_id": creds["AccessKeyId"],
        "aws_secret_access_key": creds["SecretAccessKey"],
        "aws_session_token": creds["SessionToken"],
    }


def build_bedrock_client(
    *,
    region_name: str,
    aws_access_key_id: str,
    aws_secret_access_key: str,
    aws_session_token: str = "",
    aws_role_arn: str = "",
):
    """Return a raw boto3 bedrock-runtime client.

    Used for cheap, low-latency bid calls (raw converse with maxTokens=150).
    """
    source_creds: dict = {
        "aws_access_key_id": aws_access_key_id,
        "aws_secret_access_key": aws_secret_access_key,
    }
    if aws_session_token:
        source_creds["aws_session_token"] = aws_session_token

    creds = (
        assume_role(
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            aws_role_arn=aws_role_arn,
        )
        if aws_role_arn
        else source_creds
    )

    return boto3.client("bedrock-runtime", region_name=region_name, config=boto_config, **creds)


def build_chat_model(
    *,
    region_name: str,
    model_id: str,
    provider: str = "",
    temperature: float = 0.1,
    aws_access_key_id: str,
    aws_secret_access_key: str,
    aws_session_token: str = "",
    system_prompt: str = "",
) -> tuple[BaseChatModel, object]:
    """Build (ChatBedrockConverse, raw_boto3_client) for a single agent profile.

    - raw_client: used for bid calls (cheap, fast, low maxTokens)
    - chat_model: used for full task execution

    If system_prompt is provided it is injected via bind_tools / with_config
    as a HumanMessage prefix. Callers can also pass it directly in the invoke
    messages list — whichever fits the task dispatch pattern.
    """
    log.info(
        "Building Bedrock client — key=%s...%s  model=%s",
        aws_access_key_id[:6],
        aws_access_key_id[-4:],
        model_id,
    )

    creds: dict = {
        "aws_access_key_id": aws_access_key_id,
        "aws_secret_access_key": aws_secret_access_key,
    }
    if aws_session_token:
        creds["aws_session_token"] = aws_session_token

    raw_client = boto3.client("bedrock-runtime", region_name=region_name, config=boto_config, **creds)

    resolved_provider = provider or detect_provider(model_id)

    kwargs: dict = {
        "model": model_id,
        "region_name": region_name,
        "temperature": temperature,
        "config": boto_config,
        **creds,
    }
    # provider kwarg is required by langchain-aws when model is an ARN
    if model_id.startswith("arn:"):
        kwargs["provider"] = resolved_provider

    chat_model = ChatBedrockConverse(**kwargs)

    return chat_model, raw_client
