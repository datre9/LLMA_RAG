import json
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from sentence_transformers import CrossEncoder
from langchain_classic.retrievers import EnsembleRetriever

# Config
BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "chroma_czech_db"
CHUNKS_FILE = BASE_DIR / "chunks.jsonl"


# 1. Embeddings & Chunks
embeddings = OllamaEmbeddings(model="bge-m3", base_url="http://localhost:11434")

if not DB_DIR.exists():
    raise FileNotFoundError("Vector database not found. Run indexer.py first.")

if not CHUNKS_FILE.exists():
    raise FileNotFoundError(f"{CHUNKS_FILE} not found. Run updated indexer.py first.")


def load_chunks(path: Path) -> list[Document]:
    loaded = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            loaded.append(
                Document(
                    page_content=row["page_content"],
                    metadata=row["metadata"],
                )
            )
    return loaded


def czech_tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)


chunks = load_chunks(CHUNKS_FILE)


# 2. Load existing vector store
vector_db = Chroma(
    embedding_function=embeddings,
    persist_directory=str(DB_DIR),
)


# 3. LLM
llm = ChatOllama(model="qwen2.5", temperature=0.1, base_url="http://localhost:11434")


# 4. Prompt & Formatting
prompt_template = """Odpovězte na otázku uživatele na základě následujícího kontextu.
Pokud odpověď neznáte, řekněte, že ji v textu nemůžete najít.
Odpovídejte výhradně v češtině.

Historie rozhovoru:
{chat_history}

Kontext:
{context}

Otázka: {question}

Odpověď:"""

prompt = PromptTemplate.from_template(prompt_template)

query_rewrite_template = """Přepište aktuální uživatelskou otázku jako jednu samostatnou
českou vyhledávací otázku vhodnou pro vyhledávání v PDF dokumentech.

Použijte historii rozhovoru pouze tehdy, pokud je nutná pro pochopení
aktuální otázky. Neodpovídejte na otázku a nepřidávejte nové informace.
Odstraňte zájmena a doplňte podstatný kontext z historie.
Pokud historie není potřeba, vraťte upravenou aktuální otázku.

Historie rozhovoru:
{chat_history}

Aktuální otázka:
{question}

Samostatná vyhledávací otázka:"""

query_rewrite_prompt = PromptTemplate.from_template(query_rewrite_template)


def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata['source']}, s. {d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )


# 5. Hybrid Retriever (BM25 + Dense MMR via EnsembleRetriever)
bm25_retriever = BM25Retriever.from_documents(
    chunks,
    preprocess_func=czech_tokenize,
)
bm25_retriever.k = 15

dense_retriever = vector_db.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 15, "fetch_k": 30, "lambda_mult": 0.7},
)

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.35, 0.65],
)


# 6. Reranker
reranker_model = CrossEncoder("BAAI/bge-reranker-base")


def rerank_documents(inputs):
    question = inputs["question"]
    retrieved_docs = inputs["docs"]

    if not retrieved_docs:
        return []

    pairs = [[question, doc.page_content] for doc in retrieved_docs]
    scores = reranker_model.predict(pairs).tolist()

    scored_docs = list(zip(retrieved_docs, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    TOP_K_FINAL = 5
    reranked_docs = [doc for doc, _ in scored_docs[:TOP_K_FINAL]]

    for doc, score in scored_docs[:TOP_K_FINAL]:
        print(
            f"Reranked doc: {doc.metadata['source']}, "
            f"page {doc.metadata['page']}, score {score:.4f}"
        )

    return reranked_docs


# 7. Interactive chat
def format_chat_history(history):
    if not history:
        return "(Žádná předchozí konverzace)"
    return "\n".join(
        f"Uživatel: {question}\nAsistent: {answer}"
        for question, answer in history
    )


def rewrite_query(question, chat_history):
    rewritten = (
        query_rewrite_prompt
        | llm
        | StrOutputParser()
    ).invoke(
        {
            "question": question,
            "chat_history": format_chat_history(chat_history[-6:]),
        }
    )

    rewritten = rewritten.strip().strip('"')
    return rewritten or question


def deduplicate_documents(documents):
    seen = set()
    unique_documents = []

    for doc in documents:
        identity = (
            doc.metadata.get("source"),
            doc.metadata.get("page"),
            doc.metadata.get("chunk"),
        )
        if identity not in seen:
            seen.add(identity)
            unique_documents.append(doc)

    return unique_documents


def ask(question, chat_history):
    search_query = rewrite_query(question, chat_history)
    print(f"Vyhledávací dotaz: {search_query}")

    retrieved_docs = hybrid_retriever.invoke(search_query)
    retrieved_docs = deduplicate_documents(retrieved_docs)
    reranked_docs = rerank_documents(
        {
            "question": search_query,
            "docs": retrieved_docs,
        }
    )

    answer = (
        prompt
        | llm
        | StrOutputParser()
    ).invoke(
        {
            "context": format_docs(reranked_docs),
            "question": question,
            "chat_history": format_chat_history(chat_history),
        }
    )

    return answer, reranked_docs


def main():
    chat_history = []

    print("RAG chat připraven. Zadejte 'exit', 'quit' nebo 'konec' pro ukončení.")

    while True:
        try:
            question = input("\nOtázka: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nUkončuji chat.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "konec"}:
            print("Ukončuji chat.")
            break

        try:
            answer, sources = ask(question, chat_history)
        except Exception as exc:
            print(f"Chyba při generování odpovědi: {exc}")
            continue

        print(f"\nOdpověď:\n{answer}")

        if sources:
            print("\nZdroje (po re-rankingu):")
            for doc in sources:
                print(
                    f"  - {doc.metadata['source']}, "
                    f"strana {doc.metadata['page']}, "
                    f"chunk {doc.metadata['chunk']}"
                )

        chat_history.append((question, answer))


if __name__ == "__main__":
    main()