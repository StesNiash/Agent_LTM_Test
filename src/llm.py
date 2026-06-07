from openai import OpenAI
from src.config import config


class LLM:
    def __init__(self):
        self.client = OpenAI(
            api_key=config.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://github.com/StesNiash/Agent_LTM_Test",
                "X-Title": "Agent LTM Test",
            },
        )
        self.model = config.openrouter_model

    def chat(self, messages: list[dict], temperature: float = 0.7) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        return resp.choices[0].message.content or ""
