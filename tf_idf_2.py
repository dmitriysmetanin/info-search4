import os
import re
import math
from collections import Counter, defaultdict
from bs4 import BeautifulSoup
import pymorphy3

# -----------------------
# НАСТРОЙКИ
# -----------------------

PAGES_DIR = "pages_removed"
TOKENS_OUT = "tfidf_tokens2"
LEMMAS_OUT = "tfidf_lemmas2"

os.makedirs(TOKENS_OUT, exist_ok=True)
os.makedirs(LEMMAS_OUT, exist_ok=True)

morph = pymorphy3.MorphAnalyzer()

# стоп-слова
stopwords = {
    "и","в","во","не","что","он","на","я","с","со","как","а","то","все","она",
    "так","его","но","да","ты","к","у","же","вы","за","бы","по","только","ее",
    "мне","было","вот","от","меня","еще","нет","о","из","ему","теперь","когда",
    "даже","ну","вдруг","ли","если","уже","или","ни","быть","был","него","до"
}

# -----------------------
# 1. ИЗВЛЕЧЕНИЕ СЛОВ
# -----------------------

def extract_words(html):
    soup = BeautifulSoup(html, "html.parser")

    article = soup.find("div", class_="tm-article-body")

    if article:
        text = article.get_text(separator=" ")
    else:
        text = soup.get_text(separator=" ")

    words = re.findall(r"[а-яё]+", text.lower())
    words = [w.replace("ё", "е") for w in words]

    return words

# -----------------------
# 2. ЧТЕНИЕ ДОКУМЕНТОВ
# -----------------------

documents = []
doc_word_counts = []

for filename in sorted(os.listdir(PAGES_DIR)):
    if not filename.endswith(".txt"):
        continue

    with open(os.path.join(PAGES_DIR, filename), encoding="utf-8", errors="ignore") as f:
        html = f.read()

    words = extract_words(html)

    documents.append(words)
    doc_word_counts.append(Counter(words))

N = len(documents)

print(f'docs count: {N}')

# -----------------------
# 3. DF для слов
# -----------------------

df = defaultdict(int)

for words in documents:
    for word in set(words):
        df[word] += 1

print(f'df uniq {len(df)}')
# -----------------------
# 4. IDF для слов
# -----------------------

idf = {term: math.log(N / df_val) for term, df_val in df.items()}

# -----------------------
# 5. TF-IDF для слов
# -----------------------

for i, word_count in enumerate(doc_word_counts):

    total_words = sum(word_count.values())

    with open(f"{TOKENS_OUT}/page_{i+1}.txt", "w", encoding="utf-8") as f:
        for term, count in word_count.items():
            tf = count / total_words
            tfidf = tf * idf[term]

            f.write(f"{term} {idf[term]:.6f} {tfidf:.6f}\n")

# -----------------------
# 6. ЛЕММАТИЗАЦИЯ
# -----------------------

doc_lemma_counts = []
df_lemmas = defaultdict(int)

for words in documents:
    lemma_count = Counter()

    for word in words:
        lemma = morph.parse(word)[0].normal_form
        lemma = lemma.replace("ё", "е")

        lemma_count[lemma] += 1

    doc_lemma_counts.append(lemma_count)

    for lemma in set(lemma_count.keys()):
        df_lemmas[lemma] += 1

# -----------------------
# 7. IDF для лемм
# -----------------------

idf_lemmas = {
    lemma: math.log(N / df_val)
    for lemma, df_val in df_lemmas.items()
}

# -----------------------
# 8. TF-IDF для лемм
# -----------------------

for i, lemma_count in enumerate(doc_lemma_counts):

    total_words = sum(lemma_count.values())

    with open(f"{LEMMAS_OUT}/page_{i+1}.txt", "w", encoding="utf-8") as f:
        for lemma, count in lemma_count.items():
            tf = count / total_words
            tfidf = tf * idf_lemmas[lemma]

            f.write(f"{lemma} {idf_lemmas[lemma]:.6f} {tfidf:.6f}\n")

print("Готово ✅")