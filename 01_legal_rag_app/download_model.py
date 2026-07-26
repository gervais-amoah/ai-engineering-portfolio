# download_model.py
from sentence_transformers import SentenceTransformer
import config

print(f"Téléchargement du modèle d'embedding {config.EMBEDDING_MODEL}...")
# This downloads and caches the model in ~/.cache/huggingface/
SentenceTransformer(config.EMBEDDING_MODEL)
print("Modèle prêt !")
