from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(file_path: str) -> list[Document]:
    """Extract text from a PDF and return as LangChain Documents.

    Each page becomes one Document with metadata:
        - page: 1-indexed page number
        - source: absolute path to the original PDF

    Pages with no extractable text (e.g. image-only pages) are skipped
    silently so the rest of the document is still usable.
    """
    docs = []
    reader = PdfReader(file_path)

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"page": page_num + 1, "source": file_path}
            ))

    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    """Split documents into smaller chunks for embedding.

    Uses RecursiveCharacterTextSplitter with:
        chunk_size=800   — balances context richness vs. retrieval precision
        chunk_overlap=100 — prevents losing meaning at chunk boundaries
    Each chunk inherits the parent page's metadata so citations stay accurate.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "]
    )
    return splitter.split_documents(docs)
