from openai import OpenAI


class LocalLLMClient:
    def __init__(self):
        self.client = OpenAI(
            base_url="http://127.0.0.1:59827/v1",
            api_key="not-needed"
        )

        self.model_name = "Phi-4-mini-instruct-generic-gpu:5"

    def ask(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful local RAG assistant. "
                        "Answer using only the provided document context."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content