from groq import Groq  # type: ignore[reportMissingImports]
import json
import time

from app.config.settings import settings


class LLMService:
    """Service responsible for communication with Groq."""

    def __init__(self) -> None:

        self.client = Groq(
            api_key=settings.groq_api_key,
            timeout=15.0,
            max_retries=1,
        )

        self.model = "openai/gpt-oss-20b"

    def generate(
        self,
        prompt: str,
    ) -> str:
        """
        Generate a response from the Groq LLM.
        """

        for attempt in range(3):

            try:

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a reliable AI assistant. "
                                "Use the provided evidence carefully "
                                "and do not invent unsupported facts."
                            ),
                        },
                        {
                            "role": "user",
                            "content": prompt,
                        },
                    ],
                    temperature=0.1,
                    max_tokens=500,
                )

                return response.choices[0].message.content or ""

            except Exception as e:

                if "429" in str(e) and attempt < 2:

                    time.sleep(1)

                    continue

                raise

    def generate_json(
        self,
        prompt: str,
    ) -> dict:
        """
        Generate a structured JSON response from Groq.
        """

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a reliable AI system. "
                        "Return only valid JSON. "
                        "Do not include markdown or explanations "
                        "outside the JSON object."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0.0,
            response_format={
                "type": "json_object"
            },
            max_tokens=500,
        )

        content = (
            response.choices[0].message.content
            or "{}"
        )

        return json.loads(content)