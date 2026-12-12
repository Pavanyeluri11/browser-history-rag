"""Chat-model factory. The only module that knows which LLM provider is in use.

    LLM_PROVIDER=ollama | openai | anthropic | bedrock

Provider packages are imported lazily, so only the one you use must be installed.
"""

# ⚠ config first — truststore must patch ssl before any provider SDK builds a client.
from config import LLM_PROVIDER, AWS_REGION, OLLAMA_BASE_URL  # noqa: E402

from typing import Any


def chat_model(model: str, *, name: str | None = None, deterministic: bool = False) -> Any:
    """A LangChain chat model for `model` on the configured provider.

    `deterministic` asks for temperature 0 where the provider accepts it. Recent
    OpenAI and Anthropic models reject non-default sampling parameters, so there
    it is ignored rather than sent.
    """
    extra: dict[str, Any] = {"name": name} if name else {}

    if LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        if deterministic:
            extra["temperature"] = 0
        return ChatOllama(model=model, base_url=OLLAMA_BASE_URL, **extra)

    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, **extra)

    if LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic

        # Thinking tokens count toward max_tokens; a low cap truncates the answer.
        return ChatAnthropic(model=model, max_tokens=8192, **extra)

    if LLM_PROVIDER == "bedrock":
        from langchain_aws import ChatBedrockConverse

        if deterministic:
            extra["temperature"] = 0
        return ChatBedrockConverse(model=model, region_name=AWS_REGION, **extra)

    raise ValueError(f"Unknown LLM_PROVIDER {LLM_PROVIDER!r}")


def text(message: Any) -> str:
    """The text of a chat response.

    `.content` is a plain string for most providers but a list of blocks when the
    model also returns thinking or tool blocks (Anthropic), so read text blocks only.
    """
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in content
        if isinstance(block, str) or block.get("type") == "text"
    )
