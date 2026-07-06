from openai import OpenAI

class LocalLLMClient:
    def __init__(self):
        self.client = OpenAI(
            base_url="http://127.0.0.1:62952/v1",
            api_key="dummy"
        )
        self.model = "Phi-4-mini-instruct-generic-gpu:5"

    def ask(self, question: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "user", "content": question}
            ]
        )

        return response.choices[0].message.content