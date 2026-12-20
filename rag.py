import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_ollama import ChatOllama, OllamaEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_classic.retrievers import EnsembleRetriever

# Config
BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "chroma_czech_db"
CHUNKS_FILE = BASE_DIR / "chunks.jsonl"

# Reranker
RETRIEVER_K = 20
RERANK_CANDIDATES = 30
FINAL_K = 5
MAX_HISTORY_TURNS = 3
MAX_HISTORY_CHARS = 2000
MAX_HISTORY_ITEM_CHARS = 800
MIN_SCORE = 0.1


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
    return [t[:6] for t in re.findall(r"[^\W_]+", text.lower())]


class CzechBM25Retriever(BaseRetriever):
    vectorizer: Any
    docs: list[Document]
    k: int = 4
    preprocess_func: Callable[[str], list[str]]

    @classmethod
    def from_documents(
        cls,
        documents: Iterable[Document],
        *,
        preprocess_func: Callable[[str], list[str]],
        k: int = 4,
    ) -> "CzechBM25Retriever":
        docs = list(documents)
        vectorizer = BM25Okapi(
            [preprocess_func(doc.page_content) for doc in docs]
        )
        return cls(
            vectorizer=vectorizer,
            docs=docs,
            preprocess_func=preprocess_func,
            k=k,
        )

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.vectorizer.get_top_n(
            self.preprocess_func(query), self.docs, n=self.k
        )


chunks = load_chunks(CHUNKS_FILE)


# 2. Load existing vector store
vector_db = Chroma(
    embedding_function=embeddings,
    persist_directory=str(DB_DIR),
)


# 3. LLM
llm = ChatOllama(model="qwen2.5", temperature=0.0, base_url="http://localhost:11434")


# 4. Prompt & Formatting
prompt_template = """Odpovězte na otázku uživatele na základě následujícího kontextu.
Pokud se odpověď v textu nenachází nebo ji nevíte, řekněte "NEVÍM".
Odpovídejte výhradně v češtině.

Historie rozhovoru:
{chat_history}

Kontext:
{context}

Otázka: {question}

Odpověď:"""

prompt = PromptTemplate.from_template(prompt_template)

rewrite_prompt = PromptTemplate.from_template(
    """Z historie a poslední otázky vytvoř samostatný dotaz pro vyhledávání
v dokumentech. Pokud otázka navazuje na historii, doplň potřebný kontext.
Pokud je nezávislá, ponech její význam beze změny. Zachovej přesně jména,
čísla, kódy a odkazy na paragrafy. Na otázku neodpovídej.
Vrať pouze výsledný dotaz v češtině.

<historie>
{chat_history}
</historie>

<posledni_otazka>
{question}
</posledni_otazka>

Samostatný dotaz:"""
)
rewrite_chain = rewrite_prompt | llm | StrOutputParser()

answer_chain = prompt | llm | StrOutputParser()


def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata['source']}, s. {d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )


# 5. Hybrid Retriever (BM25 + Dense MMR via EnsembleRetriever)
bm25_retriever = CzechBM25Retriever.from_documents(
    chunks,
    preprocess_func=czech_tokenize,
    k=RETRIEVER_K,
)

dense_retriever = vector_db.as_retriever(
    search_type="similarity",
    search_kwargs={"k": RETRIEVER_K, "fetch_k": 40, "lambda_mult": 0.7},
)

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.35, 0.65],
)


# 6. Reranker
reranker_model = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=1024)


def deduplicate_documents(docs):
    unique_docs = []
    seen = set()

    for doc in docs:
        metadata = doc.metadata
        identity = (
            metadata.get("source"),
            metadata.get("page"),
            metadata.get("chunk"),
        )

        if identity != (None, None, None):
            key = ("metadata", *identity)
        else:
            key = ("content", doc.page_content)

        if key in seen:
            continue

        seen.add(key)
        unique_docs.append(doc)

    return unique_docs

def strip_header(text: str) -> str:
    return text.split("\n\n", 1)[1] if text.startswith("[Název:") else text

def rerank_documents(inputs):
    question = inputs["question"]
    retrieved_docs = inputs["docs"]

    if not retrieved_docs:
        return []

    candidate_docs = deduplicate_documents(retrieved_docs)[:RERANK_CANDIDATES]

    pairs = [[question, strip_header(doc.page_content)] for doc in candidate_docs]
    scores = reranker_model.predict(pairs).tolist()

    scored_docs = list(zip(candidate_docs, scores))
    scored_docs = [(d, s) for d, s in scored_docs if s >= MIN_SCORE]
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    reranked_docs = [doc for doc, _ in scored_docs[:FINAL_K]]

    for doc, score in scored_docs[:FINAL_K]:
        print(
            f"Reranked doc: {doc.metadata['source']}, "
            f"page {doc.metadata['page']}, score {score:.4f}"
        )

    return reranked_docs


# 7. Interactive chat
def format_chat_history(history):
    if not history:
        return "(Žádná předchozí konverzace)"

    turns = [
        (
            question[:MAX_HISTORY_ITEM_CHARS],
            answer[:MAX_HISTORY_ITEM_CHARS],
        )
        for question, answer in history[-MAX_HISTORY_TURNS:]
    ]

    while len(turns) > 1:
        formatted = "\n".join(
            f"Uživatel: {question}\nAsistent: {answer}"
            for question, answer in turns
        )
        if len(formatted) <= MAX_HISTORY_CHARS:
            break
        turns.pop(0)

    return "\n".join(
        f"Uživatel: {question}\nAsistent: {answer}"
        for question, answer in turns
    )


def ask(question, chat_history):
    history_text = format_chat_history(chat_history)
    search_query = question

    if chat_history:
        search_query = rewrite_chain.invoke(
            {
                "chat_history": history_text,
                "question": question,
            }
        ).strip()
        if not search_query:
            raise ValueError("Přepis dotazu pro vyhledávání je prázdný.")

    queries = list(dict.fromkeys([question, search_query]))
    retrieved_by_query = [
        hybrid_retriever.invoke(query)
        for query in queries
    ]
    retrieved_docs = [
        docs[rank]
        for rank in range(max(map(len, retrieved_by_query), default=0))
        for docs in retrieved_by_query
        if rank < len(docs)
    ]

    reranked_docs = rerank_documents({"question": search_query, "docs": retrieved_docs})
    if not reranked_docs:
        return "NEVÍM", []

    answer = answer_chain.invoke(
        {
            "context": format_docs(reranked_docs),
            "question": question,
            "chat_history": history_text,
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