import os
import asyncio
from typing import List
from dotenv import load_dotenv
from google import genai


class EmbeddingModel:
    def __init__(self, embeddings_model_name: str = "text-embedding-004"):
        load_dotenv()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")

        if self.gemini_api_key is None:
            raise ValueError(
                "GEMINI_API_KEY environment variable is not set. Please set it to your Gemini API key."
            )

        # Initialize standard and async Google GenAI clients
        self.client = genai.Client(api_key=self.gemini_api_key)
        self.async_client = self.client.aio
        self.embeddings_model_name = embeddings_model_name

    async def async_get_embeddings(self, list_of_text: List[str]) -> List[List[float]]:
        # Process items concurrently using the async client
        tasks = [self.async_get_embedding(text) for text in list_of_text]
        return await asyncio.gather(*tasks)

    async def async_get_embedding(self, text: str) -> List[float]:
        response = await self.async_client.models.embed_content(
            model=self.embeddings_model_name,
            contents=text,
        )
        return response.embeddings[0].values

    def get_embeddings(self, list_of_text: List[str]) -> List[List[float]]:
        # Synchronous batching
        results = []
        for text in list_of_text:
            results.append(self.get_embedding(text))
        return results

    def get_embedding(self, text: str) -> List[float]:
        response = self.client.models.embed_content(
            model=self.embeddings_model_name,
            contents=text,
        )
        return response.embeddings[0].values


if __name__ == "__main__":
    embedding_model = EmbeddingModel()
    print(asyncio.run(embedding_model.async_get_embedding("Hello, world!")))
    print(
        asyncio.run(
            embedding_model.async_get_embeddings(["Hello, world!", "Goodbye, world!"])
        )
    )
