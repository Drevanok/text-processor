import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

CORPUS_FILE = 'corpus.txt'
RESP_FILE = 'respuestas.txt'

def load_file(path):
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    return []

def save_entry(corpus_text, respuesta_text):
    with open(CORPUS_FILE, 'a', encoding='utf-8') as f:
        f.write(corpus_text + '\n')
    with open(RESP_FILE, 'a', encoding='utf-8') as f:
        f.write(respuesta_text + '\n')


def tokenize(text):
    text = text.lower()
    
    tokens = re.findall(r'\b[a-záéíóúñü]+\b', text)
   
    stopwords = set([
        'de', 'la', 'que', 'el', 'en', 'y', 'a', 'los', 'del', 'se', 'las',
        'por', 'un', 'para', 'con', 'no', 'una', 'su', 'al', 'lo', 'como',
        'más', 'pero', 'sus', 'le', 'ya', 'o', 'este', 'sí', 'porque', 'esta'
    ])
    return [t for t in tokens if t not in stopwords]

def inicializar_vectorizer(corpus):
    vectorizer = TfidfVectorizer(tokenizer=tokenize)
    X = vectorizer.fit_transform(corpus)
    return vectorizer, X

def main():
    corpus = load_file(CORPUS_FILE)
    respuestas = load_file(RESP_FILE)

    if not corpus or not respuestas:
        print("Los archivos corpus.txt o respuestas.txt están vacíos o no existen.")
        return

    vectorizer, X_corpus = inicializar_vectorizer(corpus)

    while True:
        pregunta = input("Escribe tu pregunta (o 'salir' para terminar): ").strip()
        if pregunta.lower() == 'salir':
            break

        X_pregunta = vectorizer.transform([pregunta])
        similitudes = cosine_similarity(X_pregunta, X_corpus).flatten()
        max_idx = similitudes.argmax()
        porcentaje = similitudes[max_idx] * 100

        if porcentaje < 50:
            respuesta_nueva = input("No conozco la respuesta. Ingresa la respuesta correcta: ").strip()
            save_entry(pregunta, respuesta_nueva)
            print(f"[Aprendido] Respuesta guardada: {respuesta_nueva}")
            corpus = load_file(CORPUS_FILE)
            respuestas = load_file(RESP_FILE)
            vectorizer, X_corpus = inicializar_vectorizer(corpus)
        else:
            print(f"[Similitud: {porcentaje:.2f}%] Respuesta: {respuestas[max_idx]}")

if __name__ == "__main__":
    main()
