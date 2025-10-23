from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Загружаем модель
model = SentenceTransformer('all-MiniLM-L6-v2')

# Корпус: у каждого ответа есть несколько "примеров" (вариаций)
corpus = [
    {
        "answer": "Мошеннчество с кредитными продуктами физ лиц",
        "examples": [
            "Позвонили мошенники и сказали взять кредит",
            "Кто-то нашел мой телефон и взял кредит на мое имя",
        ]
    },
    {
        "answer": "ошибка сотрудника",
        "examples": [
            "не сверил подписи",
            "не выдали карту"
        ]
    },
    {
        "answer": "сбой систем",
        "examples": [
            "вылетело приложение",
            "не пришел смс код"
        ]
    }
]

# Создаём список всех примеров и их "ссылок" на основной ответ
example_texts = []
answer_links = []

for item in corpus:
    for ex in item["examples"]:
        example_texts.append(ex)
        answer_links.append(item["answer"])

# Считаем эмбеддинги для всех примеров
example_embeddings = model.encode(example_texts)

# Функция поиска
def retrieve_answer(question):
    question_emb = model.encode([question])
    sims = cosine_similarity(question_emb, example_embeddings)
    best_idx = np.argmax(sims)
    return answer_links[best_idx]

# Основной цикл
print("Мини-RAG с примерами запущен. Введите 'выход' для завершения.")
while True:
    question = input("\nВведите ваш вопрос: ")
    if question.lower() in ['выход', 'exit', 'quit']:
        print("Программа завершена.")
        break
    answer = retrieve_answer(question)
    print("Ответ:", answer)