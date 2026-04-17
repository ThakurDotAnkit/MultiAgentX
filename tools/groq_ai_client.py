"""
Groq API client wrapper with retry logic and usage tracking.
"""

import asyncio
import os
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq
from loguru import logger

from config import settings

# Load environment variables
load_dotenv()


class GroqClient:
    """
    Wrapper for Groq API with retry logic and usage tracking.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Groq API key not found. Set GROQ_API_KEY in .env file"
            )

        # Initialize client
        self.client = Groq(api_key=self.api_key)

        # Load settings
        self.model = settings.llm.model #or "llama3-8b-8192"
        self.temperature = settings.llm.temperature
        self.max_tokens = settings.llm.max_tokens
        self.timeout = settings.llm.timeout
        self.max_retries = settings.llm.max_retries
        self.retry_delay = settings.llm.retry_delay

        # Usage tracking
        self.total_tokens = 0

        logger.info(f"Groq client initialized with model: {self.model}")

    # -------------------------------
    # Retry Handling
    # -------------------------------
    def _handle_retry(self, attempt: int, error: Exception) -> None:
        if attempt < self.max_retries:
            wait_time = self.retry_delay * (2 ** attempt)
            logger.warning(
                f"Request failed (attempt {attempt + 1}/{self.max_retries}): {error}. "
                f"Retrying in {wait_time}s..."
            )
            time.sleep(wait_time)
        else:
            logger.error(f"Request failed after {self.max_retries} retries: {error}")
            raise error

    async def _handle_retry_async(self, attempt: int, error: Exception) -> None:
        if attempt < self.max_retries:
            wait_time = self.retry_delay * (2 ** attempt)
            logger.warning(
                f"Request failed (attempt {attempt + 1}/{self.max_retries}): {error}. "
                f"Retrying in {wait_time}s..."
            )
            await asyncio.sleep(wait_time)
        else:
            logger.error(f"Request failed after {self.max_retries} retries: {error}")
            raise error

    # -------------------------------
    # Chat Completion (Sync)
    # -------------------------------
    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Any:

        model = self.model
        temperature = temperature if temperature is not None else self.temperature
        max_tokens = max_tokens or self.max_tokens

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs
                )

                # Usage tracking (if available)
                if hasattr(response, "usage") and response.usage:
                    total = response.usage.total_tokens
                    self.total_tokens += total

                    logger.debug(f"Tokens used: {total}")

                return response

            except Exception as e:
                self._handle_retry(attempt, e)

        raise RuntimeError("Should not reach here")

    # -------------------------------
    # Async (Simulated)
    # -------------------------------
    async def chat_completion_async(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Any:

        # Groq doesn't support async → run sync in thread
        loop = asyncio.get_event_loop()

        return await loop.run_in_executor(
            None,
            lambda: self.chat_completion(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
        )

    # -------------------------------
    # Helpers
    # -------------------------------
    def extract_content(self, response: Any) -> str:
        return response.choices[0].message.content or ""

    def get_usage_stats(self) -> Dict[str, Any]:
        return {
            "total_tokens": self.total_tokens,
        }

    def reset_usage_stats(self) -> None:
        self.total_tokens = 0
        logger.info("Usage stats reset")


# Singleton instance
_client: Optional[GroqClient] = None


def get_groq_client() -> GroqClient:
    global _client
    if _client is None:
        _client = GroqClient()
    return _client

# from groq import Groq
# import os
#
# client = Groq(api_key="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")
#
# models = client.models.list()
#
# for model in models.data:
#     print(model.id)