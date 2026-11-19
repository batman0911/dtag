"""Chat model construction. The only place that knows how providers are configured."""

from typing import TypeVar

from config import Settings
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def build_chat_model(settings: Settings, model: str) -> BaseChatModel:
    """Chat model for `model` on the configured provider. Both providers speak the OpenAI API."""
    base_url = settings.openrouter_base_url if settings.llm_provider == "openrouter" else settings.llm_base_url
    return init_chat_model(  # type: ignore[return-value]  # no configurable_fields -> BaseChatModel
        model=model,
        model_provider="openai",
        base_url=base_url,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        max_retries=settings.llm_max_retries,
    )

class LLM:
    def __init__(self,
                 model: str,
                 base_url: str,
                 api_key: str,
                 temperature: float = 0.1,
                 timeout: int = 60,
                 max_retries: int = 2,
                 kwargs: dict | None = None):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_config = kwargs
        
        # init_chat_model is typed as `BaseChatModel | _ConfigurableModel`; the latter
        # resolves attributes via __getattr__, so the IDE can't see with_structured_output.
        # We never pass configurable_fields, so this is always a BaseChatModel.
        self.chat: BaseChatModel = init_chat_model(  # type: ignore[assignment]
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key,
            temperature=self.temperature,
            timeout=self.timeout,
            max_retries=self.max_retries,
            **(self.extra_config or {})
        )
        
    def _text(self, content) -> str:
        return content if isinstance(content, str) else "".join(str(p) for p in content)
    
    
    def _messages(self, system_prompt: str, user_prompt: str) -> list[BaseMessage]:
        return [SystemMessage(system_prompt), HumanMessage(user_prompt)]
    
    
    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        messsages = self._messages(system_prompt, user_prompt)
        res = await self.chat.ainvoke(messsages)
        content = res.content
        return self._text(content)
    
    
    # async def complete_schema(self, system_prompt: str, user_prompt: str, schema: type[T]) -> T:
    #     for _ in range(self.max_retries + 1):
    #         try:
    #             self.chat.with_structured_output(
    #                 schema=schema,
    #                 include_raw=True
    #             )
            
    #         except Exception as e:
    #             raise RuntimeError(e)