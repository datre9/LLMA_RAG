CO POTREBUJETE:
nainstalovat ollama

pouzivaji se tyto model (pokud vam to neutahne, tak si muzete stahnout menis)
    - ollama pull qwen2.5
    - ollama pull bge-m3

stahnout python knihovny (snad jsem na zadne nezapomel)
    pip install langchain langchain-classic langchain-ollama chromadb pypdf fontTools pymupdf sentence_transformers rank_bm25


JAK TO ROZJET
    - nejdrive spustit indexer.py -> vytvori embedingy vsech souboru ve slozce pdfs
        - staci spustit, jen kdyz se obsah slozky zmeni
    - spustit rag.py (dole si muzete zmenit otazku)

EVALUACE
    python evaluate_rag.py

Testovací sada je v evaluation_dataset.jsonl. Každý řádek obsahuje question,
volitelné expected_source, expected_page, expected_chunk a reference_answer.
Otázky bez odpovědi v korpu označte jako "type":"chytak". Tyto položky se
nepočítají do retrieval metrik ani do faithfulness/relevance a hodnotí se zvlášť
pomocí trap_accuracy.
Výsledky se zapisují do evaluation_results.csv.

LLM-as-judge se spustí dodatečným parametrem:
    python evaluate_rag.py --judge