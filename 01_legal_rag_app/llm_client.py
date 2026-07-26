from openai import OpenAI
import config


class LLMClient:
    def __init__(self):
        self.client = OpenAI(
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
        )

    def stream_response(self, user_query: str, context: list[str]):
        formatted_context = "\n\n---\n\n".join(context)

        user_prompt = f"""CONTEXTE JURIDIQUE:
          {formatted_context}

          SITUATION DE L'USAGER:
          {user_query}

          Réponse :"""

        messages = [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = self.client.chat.completions.create(
                model=config.LLM_MODEL, messages=messages, stream=True, temperature=0.3
            )

            for chunk in response:
                content = chunk.choices[0].delta.content
                if content is not None:
                    yield content

        except Exception as e:
            yield f"\n\n*Erreur lors de la génération : {type(e).__name__} - {str(e)}*"
