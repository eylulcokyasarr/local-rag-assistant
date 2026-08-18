import os
import re
import subprocess

from openai import OpenAI


MODEL_NAME = "Phi-4-mini-instruct-generic-gpu:5"


def get_foundry_base_url():
    configured_url = os.getenv("FOUNDRY_BASE_URL")
    if configured_url:
        return configured_url.rstrip("/")

    try:
        result = subprocess.run(
            ["foundry", "service", "status"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Foundry Local CLI was not found. Install Foundry Local or set "
            "FOUNDRY_BASE_URL to your local OpenAI-compatible endpoint."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Foundry Local service is not running. Start Phi-4 Mini, then refresh the app."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "Foundry Local did not respond in time. Start or restart Foundry Local, "
            "then refresh the app."
        ) from exc

    output = result.stdout + result.stderr
    match = re.search(r"http://127\.0\.0\.1:(\d+)", output)

    if not match:
        raise RuntimeError("Foundry Local is running, but its API port was not found.")

    return f"http://127.0.0.1:{match.group(1)}/v1"


class LocalLLMClient:
    def __init__(self):
        self.client = OpenAI(
            base_url=get_foundry_base_url(),
            api_key="not-needed"
        )

        self.model_name = MODEL_NAME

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
