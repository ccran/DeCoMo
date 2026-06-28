from openai import AsyncOpenAI
from dataclasses import dataclass
from tenacity import retry, stop_after_attempt, stop_after_delay, wait_fixed
import asyncio
import os

@dataclass
class LLMConfig:
    base_url: str = os.getenv("OPENAI_BASE_URL", "http://localhost:9012/v1")
    api_key: str = os.getenv("OPENAI_API_KEY", "none")
    model: str = os.getenv("OPENAI_MODEL", "qwen3.5-9b")


class OpenAIUtil:
    def __init__(self, llm_config: LLMConfig ,max_workers: int = 20):
        self.max_workers = max_workers
        self.llm_config = llm_config
        self.client = AsyncOpenAI(
            base_url=llm_config.base_url, api_key=llm_config.api_key
        )

    @retry(stop=stop_after_delay(600) | stop_after_attempt(1), wait=wait_fixed(1))
    async def chat(self, msg, tools=None):
        if tools is None:
            response = await self.client.chat.completions.create(
                model=self.llm_config.model, messages=msg,temperature=0.0
            )
            content = response.choices[0].message.content
            reasoning_content = response.choices[0].message.model_extra.get(
                "reasoning_content", ""
            )
            return content
        else:
            response = await self.client.chat.completions.create(
                model=self.llm_config.model,
                messages=msg,
                tools=tools,
                tool_choice="auto",
            )
            return response.choices[0].message.tool_calls

    async def mul_chat(self, msgs, tools=None):
        sem = asyncio.Semaphore(self.max_workers)

        async def _wrapped(m):
            async with sem:
                return await self.chat(m, tools)

        return await asyncio.gather(*[_wrapped(m) for m in msgs])


async def test_for_openai():
    tool = OpenAIUtil(LLMConfig())
    msgs = [[{"role": "user", "content": f"1 + {i} = ?"}] for i in range(3)]
    msgs.insert(
        0,
        [
            {
                "role": "user",
                "content": "The answer to life, the universe, and everything is?",
            }
        ],
    )
    all_rsps = await tool.mul_chat(msgs)
    for i, rsp in enumerate(all_rsps):
        print(f"rsp {i}:\n {rsp.strip()}")


if __name__ == "__main__":
    asyncio.run(test_for_openai())
