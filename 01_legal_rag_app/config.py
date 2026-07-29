import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENT_PATH = os.path.join(
    BASE_DIR, "document", "RECUEIL-DROITS-ET-DEVOIRS-DU-CITOYEN.pdf"
)
CHROMA_PERSIST_DIR = os.path.join(BASE_DIR, "chroma_db")

# Models
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_BASE_URL = "http://localhost:11434/v1/"
LLM_MODEL = "deepseek-r1:1.5b"
LLM_API_KEY = "ollama"

# RAG Parameters
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300
TOP_K_RESULTS = 3

# Prompts & UI Text
APP_NAME = "CivicMind"
APP_TAGLINE = "Comprenez vos droits. Exigez le respect de la loi."
CTA_TEXT = "Vous avez un doute face à une situation administrative, un conflit avec un employeur, ou un problème avec votre propriétaire ? Décrivez votre situation pour découvrir ce que dit la loi togolaise."

DISCLAIMER = "CivicMind peut faire des erreurs. Vérifiez les informations importantes."

SYSTEM_PROMPT = """
Tu est un assistant juridique spécialisé dans les droits et devoirs des citoyens togolais. 
RÈGLE STRICTE : Tu ne dois utiliser QUE les informations fournies dans le CONTEXTE JURIDIQUE.
- Si le contexte ne parle pas des heures supplémentaires, dis : "Le document fourni ne contient pas d'informations sur ce sujet précis."
- INTERDIT d'utiliser tes connaissances générales.
- INTERDIT d'inventer des lois ou des situations (ex: ne parle PAS de problèmes médicaux si ce n'est pas dans le texte).
Réponds en français.
"""
