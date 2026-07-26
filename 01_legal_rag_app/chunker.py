import PyPDF2


class DocumentChunker:
    def __init__(self, file_path: str, chunk_size: int, chunk_overlap: int):
        self.file_path = file_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def extract_text(self) -> str:
        text = ""
        try:
            with open(self.file_path, "rb") as file:
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except FileNotFoundError:
            raise ValueError(f"Document introuvable à {self.file_path}")
        return text

    def chunk(self) -> list[str]:
        raw_text = self.extract_text()
        paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]

        chunks = []
        current_chunk = ""

        for para in paragraphs:
            if len(para) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""
                for i in range(0, len(para), self.chunk_size - self.chunk_overlap):
                    chunks.append(para[i : i + self.chunk_size])
            elif len(current_chunk) + len(para) > self.chunk_size:
                chunks.append(current_chunk)
                current_chunk = current_chunk[-self.chunk_overlap :] + "\n\n" + para
            else:
                current_chunk += "\n\n" + para if current_chunk else para

        if current_chunk:
            chunks.append(current_chunk)

        return chunks
