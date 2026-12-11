"""Step 1: load documents from disk into plain text 'pages'."""
from pathlib import Path
from pypdf import PdfReader


def load_pdf(path: Path) -> list[dict]:
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"text": text, "source": path.name, "page": i})
    return pages


def load_text(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [{"text": text, "source": path.name, "page": 1}] if text else []


def load_documents(data_dir: Path) -> list[dict]:
    """Load every supported file in data_dir. Returns a list of page dicts."""
    docs = []
    for path in sorted(data_dir.iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            docs.extend(load_pdf(path))
        elif suffix in {".txt", ".md"}:
            docs.extend(load_text(path))
    return docs