from keywords import load_stop, tfidf_keywords, textrank

docs = ["RAG combines retrieval with generation. The retriever fetches documents and the generator conditions on them. Retrieval quality limits answer quality.",
        "Fine tuning updates all model weights on task data. It needs labelled examples and a training budget. Fine tuning beats prompting when data is plentiful.",
        "Vector databases store embeddings and answer nearest neighbour queries. HNSW is a popular approximate index. Embeddings come from encoder models."]
for i, d in enumerate(docs):
    print(f"doc {i}: {d[:60]}...")
    print(f"  tfidf:    {[w for w, _ in tfidf_keywords(docs)[i]]}")
    print(f"  textrank: {[w for w, _ in textrank(d)]}")
