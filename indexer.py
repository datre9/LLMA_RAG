from pathlib import Path
import shutil
import pymupdf
import json

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from transformers import AutoTokenizer

# Config
BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "pdfs"
DB_DIR = BASE_DIR / "chroma_czech_db"
CHUNKS_FILE = BASE_DIR / "chunks.jsonl"
CHUNK_SIZE_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 50
EMBEDDING_MODEL = "BAAI/bge-m3"


# 0. Delete existing database
if DB_DIR.exists():
    shutil.rmtree(DB_DIR)
    print(f"Deleted old vector store: {DB_DIR}")


# 1. Load PDFs
pdf_paths = sorted(PDF_DIR.glob("*.pdf"))

if not pdf_paths:
    raise FileNotFoundError(f"No PDF files found in {PDF_DIR}")

docs = []


def build_section_map(pdf):
    outline = sorted(
        (
            entry
            for entry in pdf.get_toc(simple=True)
            if 1 <= entry[2] <= len(pdf)
        ),
        key=lambda item: item[2],
    )

    if not outline:
        return {}

    section_by_page = {}
    stack = {}
    outline_index = 0

    for page_number in range(1, len(pdf) + 1):
        while (
            outline_index < len(outline)
            and outline[outline_index][2] <= page_number
        ):
            level, title, _ = outline[outline_index]
            stack[level] = title
            for deeper_level in list(stack):
                if deeper_level > level:
                    del stack[deeper_level]
            outline_index += 1

        section_by_page[page_number] = (
            " > ".join(stack[level] for level in sorted(stack))
            if stack
            else "Neuvedeno"
        )

    return section_by_page


for pdf_path in pdf_paths:
    with pymupdf.open(pdf_path) as pdf:
        title = pdf.metadata.get("title") or pdf_path.stem
        total_pages = len(pdf)
        section_by_page = build_section_map(pdf)

        for page in pdf:
            text = page.get_text("text", sort=True)

            if not text.strip():
                continue

            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page.number + 1,
                        "total_pages": total_pages,
                        "title": title,
                        "section": section_by_page.get(page.number + 1, "Neuvedeno"),
                    },
                )
            )

print(f"Loaded {len(docs)} pages from {len(pdf_paths)} PDF(s)")


# 2. Split text
tokenizer = AutoTokenizer.from_pretrained(
    EMBEDDING_MODEL,
    local_files_only=True,
)

def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE_TOKENS,
    chunk_overlap=CHUNK_OVERLAP_TOKENS,
    length_function=count_tokens,
)

chunks = text_splitter.split_documents(docs)

counters = {}

for c in chunks:
    key = (c.metadata["source"], c.metadata["page"])
    counters[key] = counters.get(key, 0) + 1
    c.metadata["chunk"] = counters[key]

    header = (
        f"[Název: {c.metadata['title']} | "
        f"Zdroj: {c.metadata['source']} | "
        f"Strana: {c.metadata['page']}/{c.metadata['total_pages']} | "
        f"Sekce: {c.metadata['section']} | "
        f"Chunk: {c.metadata['chunk']}]"
    )
    c.page_content = f"{header}\n\n{c.page_content}"

print(f"Created {len(chunks)} chunks")


# 3. Embeddings
embeddings = OllamaEmbeddings(model="bge-m3", base_url="http://localhost:11434")


# 4. Create vector store
vector_db = Chroma(
    embedding_function=embeddings,
    persist_directory=str(DB_DIR),
)

# 5. Add documents to vector store in batches
batch_size = 128

for i in range(0, len(chunks), batch_size):
    batch = chunks[i : i + batch_size]
    vector_db.add_documents(batch)

    print(f"Added batch {i // batch_size + 1} " f"({len(batch)} chunks)")


# 6. Persist vector store
with CHUNKS_FILE.open("w", encoding="utf-8") as f:
    for c in chunks:
        f.write(
            json.dumps(
                {"page_content": c.page_content, "metadata": c.metadata},
                ensure_ascii=False,
            )
            + "\n"
        )

print(f"Saved {len(chunks)} chunks to {CHUNKS_FILE}")

print("Indexing completed!")