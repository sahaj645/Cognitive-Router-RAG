"""Factory for creating LLM instances with provider abstraction.

Supports OpenAI, Groq, and Ollama backends via configuration.
"""

import logging

from langchain_core.language_models import BaseChatModel

from app.config import (
    GROQ_API_KEY,
    LLM_MODEL,
    LLM_PROVIDER,
    OPENAI_API_KEY,
)

logger = logging.getLogger(__name__)


def get_llm() -> BaseChatModel:
    """Get LLM instance for configured provider.

    Returns:
        BaseChatModel configured for the active LLM_PROVIDER.

    Raises:
        ValueError: If provider is unknown or required API key is missing.
    """
    if LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError(
                "OpenAI provider selected but OPENAI_API_KEY not in environment"
            )
        from langchain_openai import ChatOpenAI

        logger.info("Selected OpenAI provider with model: %s", LLM_MODEL)
        return ChatOpenAI(model=LLM_MODEL, temperature=0.7)

    elif LLM_PROVIDER == "groq":
        if not GROQ_API_KEY:
            raise ValueError("Groq provider selected but GROQ_API_KEY not in environment")
        from langchain_groq import ChatGroq

        logger.info("Selected Groq provider with model: %s", LLM_MODEL)
        return ChatGroq(model=LLM_MODEL, temperature=0.7)

    elif LLM_PROVIDER == "ollama":
        from langchain_community.chat_models import ChatOllama

        logger.info("Selected Ollama provider with model: %s", LLM_MODEL)
        return ChatOllama(model=LLM_MODEL)

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")


def get_llm_json() -> BaseChatModel:
    """Get LLM instance configured for JSON output mode.

    Returns:
        BaseChatModel with JSON output mode enabled (OpenAI/Groq only).

    Raises:
        ValueError: If provider does not support JSON mode.
    """
    if LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError(
                "OpenAI provider selected but OPENAI_API_KEY not in environment"
            )
        from langchain_openai import ChatOpenAI

        logger.info("Selected OpenAI JSON mode with model: %s", LLM_MODEL)
        return ChatOpenAI(model=LLM_MODEL, temperature=0.7, response_format={"type": "json_object"})

    elif LLM_PROVIDER == "groq":
        if not GROQ_API_KEY:
            raise ValueError("Groq provider selected but GROQ_API_KEY not in environment")
        from langchain_groq import ChatGroq

        logger.info("Selected Groq JSON mode with model: %s", LLM_MODEL)
        return ChatGroq(model=LLM_MODEL, temperature=0.7)

    elif LLM_PROVIDER == "ollama":
        from langchain_community.chat_models import ChatOllama

        logger.info("Selected Ollama with model: %s", LLM_MODEL)
        return ChatOllama(model=LLM_MODEL)

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")
