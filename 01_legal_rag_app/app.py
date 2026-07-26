from pathlib import Path

import config
import streamlit as st


def main():
    st.set_page_config(
        page_title=f"{config.APP_NAME} - Droits Togolais", layout="wide", page_icon="⚖️"
    )

    # --- EARLY LOADING STATE ---
    db_exists = Path(config.CHROMA_PERSIST_DIR).exists()

    if not db_exists:
        st.markdown(
            """
            <div style="text-align: center; padding-top: 15%;">
                <style>
                    @keyframes spin { 100% { transform: rotate(360deg); } }
                    .gear-icon { display: inline-block; animation: spin 2s linear infinite; font-size: 4rem; }
                </style>
                <div class="gear-icon">⚙️</div>
                <h2 style="color: #555; margin-top: 10px;">Initialisation de CivicMind</h2>
                <p style="color: #888;">Traitement du document juridique et création des embeddings.<br>Cela peut prendre jusqu'à une minute au premier lancement.</p>
            </div>
        """,
            unsafe_allow_html=True,
        )

        # Now we do the heavy lifting
        from chunker import DocumentChunker
        from retriever import Retriever

        try:
            chunker = DocumentChunker(
                file_path=config.DOCUMENT_PATH,
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP,
            )
            retriever = Retriever()

            chunks = chunker.chunk()
            retriever.index_documents(chunks)

            st.success(
                "Indexation terminée ! L'application va se recharger automatiquement."
            )
            st.button("Continuer vers l'application")
            st.stop()  # Halt execution here. Next run will skip this block.

        except Exception as e:
            st.error(f"Erreur lors de l'initialisation : {e}")
            st.stop()

    # --- MAIN APPLICATION ---
    # We import here so they aren't loaded in memory during the indexing phase above
    from llm_client import LLMClient
    from retriever import Retriever

    @st.cache_resource
    def load_runtime_components():
        retriever = Retriever()
        llm = LLMClient()
        return retriever, llm

    try:
        retriever, llm = load_runtime_components()
    except Exception as e:
        st.error(f"Erreur au chargement : {e}")
        return

    # Header & "Start with Why"
    st.title(f"⚖️ {config.APP_NAME}")
    st.header(config.APP_TAGLINE, divider="red")
    st.markdown(f"**{config.CTA_TEXT}**")

    # ... (Rest of the interaction code remains exactly the same) ...
    situation = st.text_area(
        "Votre situation :",
        placeholder="Ex: Mon employeur refuse de me payer mes heures supplémentaires, que dit le code du travail ?",
        height=150,
        label_visibility="collapsed",
    )

    if st.button(
        "Obtenir une analyse juridique", type="primary", use_container_width=True
    ):
        if not situation:
            st.warning("Veuillez décrire votre situation pour obtenir de l'aide.")
            return

        with st.spinner("Analyse du texte de loi..."):
            relevant_chunks = retriever.retrieve(situation)

        with st.expander("📜 Extraits de loi utilisés pour cette réponse"):
            for i, chunk in enumerate(relevant_chunks, 1):
                st.markdown(f"**Extrait {i}:**\n{chunk}")
                if i < len(relevant_chunks):
                    st.divider()

        response_placeholder = st.empty()
        stream_gen = llm.stream_response(situation, relevant_chunks)

        # Helper function to render stream
        def render_stream(generator, placeholder):
            collected_text = ""
            for chunk in generator:
                collected_text += chunk
                placeholder.markdown(collected_text)
            return collected_text

        render_stream(stream_gen, response_placeholder)

    st.divider()
    st.caption(config.DISCLAIMER)


if __name__ == "__main__":
    main()
