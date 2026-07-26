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
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
TOP_K_RESULTS = 3

# Prompts & UI Text
APP_NAME = "CivicMind"
APP_TAGLINE = "Comprenez vos droits. Exigez le respect de la loi."
CTA_TEXT = "Vous avez un doute face à une situation administrative, un conflit avec un employeur, ou un problème avec votre propriétaire ? Décrivez votre situation pour découvrir ce que dit la loi togolaise."

DISCLAIMER = "CivicMind peut faire des erreurs. Vérifiez les informations importantes."

SYSTEM_PROMPT = """
Tu es un assistant juridique spécialisé dans les droits et devoirs des citoyens togolais. 
Tu dois répondre STRICTEMENT en te basant sur le contexte fourni.
Si le contexte ne permet pas de répondre à la situation décrite, tu dois le dire clairement.
Ne fais jamais d'hallucination et n'invente pas de lois.
Structure ta réponse clairement :
1. Analyse de la situation
2. Position du texte de loi (L'usager a-t-il raison ou tort ?)
3. Référence exacte au texte fourni (cite les passages pertinents)
"""
