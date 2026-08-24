"""
app/models/llm.py

Thin wrapper around LangChain's ChatOpenAI, supporting both LM Studio and OpenAI API.

Model Role System
-----------------
Three semantic roles are defined: PLANNER, WRITER, CRITIC.
Each role has independent model and temperature configuration read from
environment variables (PLANNER_MODEL, WRITER_MODEL, CRITIC_MODEL,
PLANNER_TEMPERATURE, WRITER_TEMPERATURE, CRITIC_TEMPERATURE).
All unset roles fall back to the global LLM_MODEL / LLM_TEMPERATURE settings.

Usage:
    from app.models.llm import get_llm, ModelRole

    planner_llm = get_llm(ModelRole.PLANNER)
    writer_llm  = get_llm(ModelRole.WRITER)
    critic_llm  = get_llm(ModelRole.CRITIC)
    default_llm = get_llm()                    # or get_llm(ModelRole.DEFAULT)
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
import openai
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache

from app.config import settings

logger = logging.getLogger(__name__)

# Enable SQLite caching for all LangChain LLM calls
cache_path = settings.cache_dir / ".langchain_llm.db"
set_llm_cache(SQLiteCache(database_path=str(cache_path)))

DEFAULT_SYSTEM_PROMPT = (
    "You are a meticulous research assistant. "
    "Answer ONLY using the provided context. "
    "If the context does not contain the answer, say so explicitly instead "
    "of guessing or using outside knowledge."
)


class ModelRole(str, Enum):
    """
    Semantic roles for LLM instances used throughout the pipeline.
    """
    PLANNER = "planner"
    WRITER = "writer"
    CRITIC = "critic"
    DEFAULT = "default"


_ROLE_SYSTEM_PROMPTS: dict[str, str] = {
    ModelRole.PLANNER: (
        "You are a research query analyst. "
        "Analyze questions and decide the optimal retrieval strategy. "
        "Output ONLY valid JSON — no markdown fences, no preamble, no explanation."
    ),
    ModelRole.WRITER: (
        "You are a precise research writer. "
        "Synthesize answers ONLY from provided context. "
        "Tag every claim with its source number. "
        "Never use knowledge outside the provided context. "
        "Output your answer in markdown, followed by your sources and confidence wrapped in <metadata> JSON tags."
    ),
    ModelRole.CRITIC: (
        "You are a rigorous quality evaluator for AI-generated research answers. "
        "Assess grounding, completeness, relevance, and hallucination risk. "
        "Output ONLY valid JSON — no markdown fences, no preamble, no explanation."
    ),
    ModelRole.DEFAULT: DEFAULT_SYSTEM_PROMPT,
}


def get_llm(role: ModelRole = ModelRole.DEFAULT) -> "LLM":
    """
    Factory that returns a role-configured LLM instance.
    """
    if role == ModelRole.PLANNER:
        return LLM(
            model=settings.planner_model,
            temperature=settings.planner_temperature,
            system_prompt=_ROLE_SYSTEM_PROMPTS[ModelRole.PLANNER],
        )
    if role == ModelRole.WRITER:
        return LLM(
            model=settings.writer_model,
            temperature=settings.writer_temperature,
            system_prompt=_ROLE_SYSTEM_PROMPTS[ModelRole.WRITER],
        )
    if role == ModelRole.CRITIC:
        return LLM(
            model=settings.critic_model,
            temperature=settings.critic_temperature,
            system_prompt=_ROLE_SYSTEM_PROMPTS[ModelRole.CRITIC],
        )
    return LLM()


class LLM:
    """
    LLM client backed by ChatOpenAI. Supports caching automatically via Langchain.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: Optional[float] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        self.model = model or settings.llm_model
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self.system_prompt = system_prompt
        
        provider = settings.llm_provider.lower()
        
        if provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            self.base_url = None
            self.api_key = settings.gemini_api_key
            self.client = ChatGoogleGenerativeAI(
                model=self.model,
                temperature=self.temperature,
                google_api_key=self.api_key,
            )
        else:
            if provider == "openai":
                self.base_url = None
                self.api_key = settings.openai_api_key
            else:
                self.base_url = base_url or settings.lm_studio_base_url
                self.api_key = api_key or settings.lm_studio_api_key

            kwargs = {
                "model": self.model,
                "temperature": self.temperature,
                "api_key": self.api_key,
            }
            
            if self.base_url:
                kwargs["base_url"] = self.base_url

            self.client = ChatOpenAI(**kwargs)
            
        logger.debug("LLM initialized: model=%s provider=%s", self.model, provider)

    @retry(
        retry=retry_if_exception_type((openai.APIConnectionError, openai.APIError)),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def generate(self, question: str, context: str, system_prompt: Optional[str] = None) -> str:
        """Answer `question` using only `context`."""
        try:
            messages = [
                SystemMessage(content=system_prompt or self.system_prompt),
                HumanMessage(content=f"Context:\n{context}\n\nQuestion:\n{question}"),
            ]
            response = self.client.invoke(messages)
            
            if isinstance(response.content, str):
                return response.content
            elif isinstance(response.content, list):
                text_parts = []
                for part in response.content:
                    if isinstance(part, dict) and 'text' in part:
                        text_parts.append(part['text'])
                    elif isinstance(part, str):
                        text_parts.append(part)
                return "".join(text_parts)
            return str(response.content)
        except openai.APIConnectionError as e:
            logger.error("Could not reach LLM provider. (%s)", e)
            raise

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generic single-turn completion."""
        try:
            messages = [
                SystemMessage(content=system_prompt or self.system_prompt),
                HumanMessage(content=prompt),
            ]
            
            kwargs = {}
            if max_tokens is not None:
                if settings.llm_provider.lower() == "gemini":
                    kwargs["max_output_tokens"] = max_tokens
                else:
                    kwargs["max_tokens"] = max_tokens
            if temperature is not None and temperature != self.temperature:
                client = self.client.bind(temperature=temperature)
            else:
                client = self.client

            response = client.invoke(messages, **kwargs)
            
            if isinstance(response.content, str):
                return response.content
            elif isinstance(response.content, list):
                text_parts = []
                for part in response.content:
                    if isinstance(part, dict) and 'text' in part:
                        text_parts.append(part['text'])
                    elif isinstance(part, str):
                        text_parts.append(part)
                return "".join(text_parts)
            return str(response.content)
        except openai.APIConnectionError as e:
            logger.error("Could not reach LLM provider. (%s)", e)
            raise

    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        """Generic single-turn completion that yields chunks."""
        try:
            messages = [
                SystemMessage(content=system_prompt or self.system_prompt),
                HumanMessage(content=prompt),
            ]
            
            kwargs = {}
            if max_tokens is not None:
                if settings.llm_provider.lower() == "gemini":
                    kwargs["max_output_tokens"] = max_tokens
                else:
                    kwargs["max_tokens"] = max_tokens
            if temperature is not None and temperature != self.temperature:
                client = self.client.bind(temperature=temperature)
            else:
                client = self.client

            for chunk in client.stream(messages, **kwargs):
                if isinstance(chunk.content, str):
                    yield chunk.content
                elif isinstance(chunk.content, list):
                    for part in chunk.content:
                        if isinstance(part, dict) and 'text' in part:
                            yield part['text']
                        elif isinstance(part, str):
                            yield part
        except openai.APIConnectionError as e:
            logger.error("Could not reach LLM provider during stream. (%s)", e)
            raise
