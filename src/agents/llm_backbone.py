import os, time, json, logging
from typing import Optional, Dict, Any
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

class LLMBackbone(ABC):
    @abstractmethod
    def complete(self, prompt: str, temperature: float = 0.7,
                 max_tokens: int = 1024, stop=None) -> str: ...
    @abstractmethod
    def embed(self, text: str) -> list: ...

class OpenAIBackbone(LLMBackbone):
    def __init__(self, model="gpt-4", api_key=None):
        import openai
        self.model = model
        openai.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._client = openai

    def complete(self, prompt, temperature=0.7, max_tokens=1024, stop=None):
        for attempt in range(3):
            try:
                resp = self._client.ChatCompletion.create(
                    model=self.model,
                    messages=[{"role":"user","content":prompt}],
                    temperature=temperature, max_tokens=max_tokens, stop=stop)
                return resp.choices[0].message.content
            except Exception as e:
                logger.warning(f"Attempt {attempt}: {e}")
                time.sleep(2 ** attempt)
        raise RuntimeError("LLM call failed after retries")

    def embed(self, text):
        resp = self._client.Embedding.create(model="text-embedding-3-small", input=text)
        return resp.data[0].embedding

class ClaudeBackbone(LLMBackbone):
    def __init__(self, model="claude-3-sonnet-20240229", api_key=None):
        import anthropic
        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))

    def complete(self, prompt, temperature=0.7, max_tokens=1024, stop=None):
        msg = self._client.messages.create(
            model=self.model, max_tokens=max_tokens, temperature=temperature,
            messages=[{"role":"user","content":prompt}])
        return msg.content[0].text

    def embed(self, text):
        raise NotImplementedError("Claude does not provide embeddings; use a separate model")

class QwenBackbone(LLMBackbone):
    def __init__(self, model="qwen-plus", api_key=None, base_url=None):
        import openai
        self.model = model
        self._client = openai.OpenAI(
            api_key=api_key or os.getenv("DASHSCOPE_API_KEY"),
            base_url=base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1")

    def complete(self, prompt, temperature=0.7, max_tokens=1024, stop=None):
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role":"user","content":prompt}],
            temperature=temperature, max_tokens=max_tokens)
        return resp.choices[0].message.content

    def embed(self, text):
        resp = self._client.embeddings.create(model="text-embedding-v2", input=text)
        return resp.data[0].embedding

class BackboneRegistry:
    _MAP = {
        'gpt-4': OpenAIBackbone,
        'gpt-3.5-turbo': lambda: OpenAIBackbone(model='gpt-3.5-turbo'),
        'claude-3-sonnet': ClaudeBackbone,
        'qwen-2.5-72b': lambda: QwenBackbone(model='qwen-plus'),
    }
    @classmethod
    def get(cls, name, **kw):
        factory = cls._MAP.get(name)
        if factory is None:
            raise ValueError(f"Unknown backbone: {name}")
        if callable(factory) and not isinstance(factory, type):
            return factory()
        return factory(**kw)
