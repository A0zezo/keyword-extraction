# keyword-extraction

Two dependency-free keyword extractors compared: TF-IDF over a small document set, and TextRank (PageRank over a word co-occurrence graph, window 4, damping 0.85, 30 iterations).

## Real output (python demo.py)

```
doc 0: RAG combines retrieval with generation. The retriever fetche...
  tfidf:    ['quality', 'retrieval', 'combines', 'conditions', 'documents']
  textrank: ['retrieval', 'quality', 'generation', 'conditions', 'retriever']
doc 1: Fine tuning updates all model weights on task data. It needs...
  tfidf:    ['data', 'fine', 'tuning', 'all', 'beats']
  textrank: ['data', 'tuning', 'fine', 'prompting', 'weights']
doc 2: Vector databases store embeddings and answer nearest neighbo...
  tfidf:    ['embeddings', 'approximate', 'come', 'databases', 'encoder']
  textrank: ['embeddings', 'answer', 'index', 'approximate', 'nearest']
```

## Honest limits

- Both recover the topic words (retrieval, fine tuning, embeddings), but neither does phrases: "fine tuning" comes out as two words. Real keyword extraction adds noun-phrase chunking.
- TF-IDF quality depends on the other documents in the set; TextRank works on one document alone.
- Stopword list is hand-written English; short words (<= 2 chars) are dropped.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 7 tests
```
