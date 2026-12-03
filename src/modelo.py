"""Construccion de los modelos comparados en el proyecto."""
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

SEMILLA = 42


def naive_bayes_conteo():
    return make_pipeline(CountVectorizer(), MultinomialNB())


def naive_bayes_tfidf():
    return make_pipeline(TfidfVectorizer(), MultinomialNB())


def regresion_logistica_conteo():
    return make_pipeline(CountVectorizer(), LogisticRegression(max_iter=1000))


def regresion_logistica_tfidf():
    return make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))


def arbol_decision():
    return make_pipeline(CountVectorizer(), DecisionTreeClassifier(random_state=SEMILLA))


def bosque(n_estimadores: int = 200):
    return make_pipeline(CountVectorizer(),
                         RandomForestClassifier(n_estimators=n_estimadores,
                                                random_state=SEMILLA, n_jobs=-1))


MODELOS = {
    "Naive Bayes + conteo": naive_bayes_conteo,
    "Naive Bayes + TF-IDF": naive_bayes_tfidf,
    "Reg. logistica + conteo": regresion_logistica_conteo,
    "Reg. logistica + TF-IDF": regresion_logistica_tfidf,
    "Arbol de decision": arbol_decision,
    "Bosque 200 arboles": bosque,
}

MODELO_SELECCIONADO = "Naive Bayes + conteo"
