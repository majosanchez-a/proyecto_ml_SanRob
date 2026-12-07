"""Construccion de los modelos comparados en el proyecto."""
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

SEMILLA = 42


def naive_bayes_conteo():
    """Naive Bayes sobre conteo de palabras. Es el modelo seleccionado."""
    return make_pipeline(CountVectorizer(), MultinomialNB())


def naive_bayes_tfidf():
    """Naive Bayes sobre TF-IDF, para comparar contra el conteo simple."""
    return make_pipeline(TfidfVectorizer(), MultinomialNB())


def regresion_logistica_conteo():
    """Regresion logistica sobre conteo de palabras."""
    return make_pipeline(CountVectorizer(), LogisticRegression(max_iter=1000))


def regresion_logistica_tfidf():
    """Regresion logistica sobre TF-IDF."""
    return make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))


def arbol_decision():
    """Arbol de decision sobre conteo de palabras, con semilla fija."""
    return make_pipeline(CountVectorizer(), DecisionTreeClassifier(random_state=SEMILLA))


def bosque(n_estimadores: int = 200):
    """Bosque aleatorio sobre conteo de palabras; n_estimadores = numero de arboles."""
    return make_pipeline(CountVectorizer(),
                         RandomForestClassifier(n_estimators=n_estimadores,
                                                random_state=SEMILLA, n_jobs=-1))


# Nombre que se muestra en las tablas -> funcion que construye el modelo
MODELOS = {
    "Naive Bayes + conteo": naive_bayes_conteo,
    "Naive Bayes + TF-IDF": naive_bayes_tfidf,
    "Reg. logistica + conteo": regresion_logistica_conteo,
    "Reg. logistica + TF-IDF": regresion_logistica_tfidf,
    "Arbol de decision": arbol_decision,
    "Bosque 200 arboles": bosque,
}

# Cambiar este nombre es lo unico necesario para usar otro modelo
MODELO_SELECCIONADO = "Naive Bayes + conteo"
