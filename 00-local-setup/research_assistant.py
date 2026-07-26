import streamlit as st
from openai import OpenAI
import PyPDF2
from typing import Generator

# --- Core Logic (Framework Agnostic) ---


class ResearchAssistant:
    def __init__(self, base_url: str, model: str):
        # Dependency injection allows us to swap models/configs easily
        self.client = OpenAI(
            api_key="ollama",  # Required by OpenAI SDK, ignored by Ollama
            base_url=base_url,
        )
        self.model = model

    def extract_text(self, uploaded_file) -> str:
        """Extracts text robustly from PDF or plain text."""
        if uploaded_file.type == "application/pdf":
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            text = "".join(page.extract_text() or "" for page in pdf_reader.pages)
        else:
            # .read() moves the cursor; we use getvalue() for safety if it's a buffer,
            # but standard st.file_uploader requires .read()
            text = uploaded_file.read().decode("utf-8", errors="replace")
        return text.strip()

    def stream_analysis(
        self, text: str, query: str, max_context_chars: int = 4000
    ) -> Generator[str, None, None]:
        """Yields chunks of the LLM response. Handles truncation explicitly."""

        truncated_text = text[:max_context_chars]
        context_warning = ""
        if len(text) > max_context_chars:
            context_warning = f"\n\n[Note: Document was truncated to first {max_context_chars} characters for this analysis.]"

        prompt = f"""Analyze this text and answer the following query:
Text: {truncated_text}{context_warning}
Query: {query}

Provide:
1. Direct answer to the query
2. Supporting evidence
3. Key findings
4. Limitations of the analysis
"""

        # Note: Fixed "eser" to "user"
        messages = [
            {
                "role": "system",
                "content": "You are a research assistant skilled in legal documents.",
            },
            {"role": "user", "content": prompt},
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
            )

            for chunk in response:
                content = chunk.choices[0].delta.content
                if content is not None:
                    yield content

        except Exception as e:
            # Yielding the error allows the UI layer to render it in the same stream box
            yield f"\n\n*⚠️ Error during generation: {type(e).__name__} - {str(e)}*"


# --- UI Layer (Streamlit) ---


def render_stream(generator: Generator[str, None, None], placeholder):
    """Consumes a generator and renders it to a Streamlit placeholder."""
    collected_text = ""
    for chunk in generator:
        collected_text += chunk
        placeholder.markdown(collected_text)
    return collected_text


def main():
    st.set_page_config(page_title="Research Assistant", layout="wide")
    st.title("📚 Research Document Analyzer")

    # Initialize assistant (in a real app, this config would come from env vars/secrets)
    assistant = ResearchAssistant(
        base_url="http://localhost:11434/v1/", model="deepseek-r1:1.5b"
    )

    # --- State Management ---
    # Prevent re-extracting text on every UI interaction
    if "extracted_texts" not in st.session_state:
        st.session_state.extracted_texts = {}

    with st.sidebar:
        st.header("Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload research documents",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="file_uploader",  # Force Streamlit to track this widget properly
        )

    # Main content area
    if uploaded_files:
        # Extract new texts if files have changed
        for file in uploaded_files:
            if file.name not in st.session_state.extracted_texts:
                with st.spinner(f"Extracting text from {file.name}..."):
                    st.session_state.extracted_texts[file.name] = (
                        assistant.extract_text(file)
                    )

        st.write(f"📎 {len(uploaded_files)} documents processed and ready.")

        query = st.text_area(
            "What would you like to know about these documents?",
            placeholder="Example: What are the main findings regarding climate change impact?",
            height=100,
        )

        if st.button("Analyze", type="primary"):
            if not query:
                st.warning("Please enter a query first.")
                return

            for file in uploaded_files:
                text = st.session_state.extracted_texts[file.name]

                if not text:
                    st.warning(f"Could not extract text from {file.name}. Skipping.")
                    continue

                st.write(f"### Analysis of {file.name}")
                tab1, tab2, tab3 = st.tabs(["Main Analysis", "Key Points", "Summary"])

                # Create distinct placeholders for each tab
                with tab1:
                    p1 = st.empty()
                    render_stream(assistant.stream_analysis(text, query), p1)

                with tab2:
                    p2 = st.empty()
                    render_stream(
                        assistant.stream_analysis(
                            text, "Extract key points and findings"
                        ),
                        p2,
                    )

                with tab3:
                    p3 = st.empty()
                    render_stream(
                        assistant.stream_analysis(text, "Provide a brief summary"), p3
                    )

        # Placeholder for future cross-document analysis
        if len(uploaded_files) > 1:
            st.write("### Cross-Document Analysis")
            st.info(
                "Cross-document comparison logic can be implemented here by combining texts."
            )


if __name__ == "__main__":
    main()
