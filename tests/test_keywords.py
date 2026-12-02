from keywords import sentences, textrank, tfidf_keywords, words, load_stop


def test_sentences_split():
    assert sentences("One. Two! Three?") == ["One", "Two", "Three"]


def test_words_filters_stop_and_short():
    ws = words("The cat is on the mat", load_stop())
    assert "cat" in ws and "mat" in ws and "the" not in ws and "on" not in ws and "is" not in ws


def test_tfidf_picks_distinctive():
    docs = ["apple apple banana", "car truck car"]
    out = tfidf_keywords(docs, top=2)
    assert out[0][0][0] in ("apple", "banana")
    assert out[1][0][0] in ("car", "truck")


def test_tfidf_scores_descending():
    out = tfidf_keywords(["alpha beta beta gamma gamma gamma"], top=3)[0]
    vals = [s for _, s in out]
    assert vals == sorted(vals, reverse=True)


def test_textrank_finds_central_term():
    text = "neural networks train neural models and neural systems learn from neural data"
    top1 = textrank(text, top=1)
    assert top1 and top1[0][0] == "neural"


def test_textrank_empty():
    assert textrank("the and of", top=5) == []


def test_textrank_scores_positive_and_sorted():
    res = textrank("graph algorithms rank graph nodes and rank important graph edges")
    vals = [s for _, s in res]
    assert all(v > 0 for v in vals) and vals == sorted(vals, reverse=True)
