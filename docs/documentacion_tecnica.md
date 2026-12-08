# Detector de SMS spam con Machine Learning

## 1. Problema
Los mensajes SMS no deseados (spam) llegan con ofertas, premios falsos o intentos de que la persona llame o responda a un número. Quien revisa mensajes reportados no puede leerlos todos. El modelo recibe el texto de un mensaje y predice si es spam o legítimo (ham). La predicción sirve para decidir qué mensajes se marcan como spam y cuáles revisa una persona.

## 2. Datos y su origen
- **Fuente:** SMS Spam Collection, UCI Machine Learning Repository (Almeida y Hidalgo, 2011). https://archive.ics.uci.edu/dataset/228/sms+spam+collection (DOI: https://doi.org/10.24432/C5CC84).
- **Fecha de obtención:** 25 de octubre de 2026.
- **Licencia:** CC BY 4.0. Permite compartir y adaptar el conjunto con crédito a los autores. El CSV del repositorio se publica con ese crédito.
- **Procedencia:** UCI indica que los mensajes spam se extrajeron del sitio Grumbletext (foro del Reino Unido) y que los legítimos vienen sobre todo del NUS SMS Corpus, de estudiantes en Singapur que sabían que sus mensajes serían públicos.
- **Tamaño:** UCI declara 5,574 mensajes. Nuestra lectura del archivo cargó 5,572 filas; la diferencia de 2 no se investigó. Tras quitar 403 duplicados quedaron **5,169 mensajes: 653 spam (12.6 %) y 4,516 ham (87.4 %)**.
- **Columnas del CSV limpio:** `etiqueta` (ham o spam), `texto`, `spam` (0 o 1, la variable objetivo), `longitud` y `n_palabras`. El modelo solo usa `texto` para predecir y `spam` como respuesta. `etiqueta` repite la respuesta y no se usa, para evitar fuga de información.
- **Datos personales:** son mensajes reales. Se vieron nombres propios dentro de algunos mensajes, y 356 de los 5,169 mensajes contienen secuencias de 10 o más dígitos seguidos (355 son spam y 1 es legítimo); algunas podrían ser números de teléfono, pero no se revisaron una por una. No se anonimizó nada ni se agregaron datos: se usó el conjunto público con su licencia y el modelo solo usa la columna `texto`.

## 3. Preparación
- Se leyó el archivo original (texto separado por tabuladores, sin encabezado).
- Se eliminaron los 403 duplicados (filas idénticas) y no había valores faltantes. Se hizo antes de dividir los datos, para que un mismo mensaje no esté a la vez en entrenamiento y en prueba.
- La etiqueta se convirtió a número: spam = 1 y ham = 0.
- `longitud` y `n_palabras` se calcularon para explorar los datos; no entran al modelo.
- El texto se convierte en números con `CountVectorizer` (minúsculas y conteo de palabras) o `TfidfVectorizer`, dentro de un `Pipeline`. Así el vocabulario se aprende solo con los datos de entrenamiento de cada pliegue.
- **División:** 80/20 estratificada con semilla 42 (`src/datos.py`) y validación cruzada de 5 pliegues estratificados, con mezcla y semilla 42 (`src/evaluacion.py`).

## 4. Modelos probados
| Modelo | Texto a números | Clasificador | Hiperparámetros | Por qué se probó |
|---|---|---|---|---|
| Naive Bayes + conteo | CountVectorizer | MultinomialNB | alpha = 1.0 (por defecto) | Referencia clásica para texto, rápido |
| Naive Bayes + TF-IDF | TfidfVectorizer | MultinomialNB | alpha = 1.0 | Ver si dar más peso a palabras raras ayuda |
| Reg. logística + conteo | CountVectorizer | LogisticRegression | max_iter = 1000 | Modelo lineal para contrastar con Naive Bayes |
| Reg. logística + TF-IDF | TfidfVectorizer | LogisticRegression | max_iter = 1000 | Igual, con TF-IDF |
| Árbol de decisión | CountVectorizer | DecisionTreeClassifier | random_state = 42 | Reglas fáciles de leer |
| Bosque 200 árboles | CountVectorizer | RandomForestClassifier | n_estimators = 200, random_state = 42 | Ensamble, suele mejorar a un árbol solo |

No se ajustaron otros hiperparámetros: el resto quedó con los valores por defecto de scikit-learn.

## 5. Resultados
Validación cruzada de 5 pliegues, clase spam:

| Modelo | Exactitud | Precisión | Recall | F1 | Desv. F1 | Seg. de entrenamiento |
|---|---|---|---|---|---|---|
| Naive Bayes + conteo | 0.9853 | 0.9694 | 0.9127 | **0.9401** | 0.0068 | 0.0365 |
| Reg. logística + conteo | 0.9793 | 0.9771 | 0.8561 | 0.9124 | 0.0218 | 0.0520 |
| Bosque 200 árboles | 0.9756 | 0.9945 | 0.8117 | 0.8936 | 0.0122 | 0.2836 |
| Árbol de decisión | 0.9679 | 0.8958 | 0.8439 | 0.8688 | 0.0313 | 0.1212 |
| Reg. logística + TF-IDF | 0.9665 | 0.9862 | 0.7458 | 0.8490 | 0.0122 | 0.0499 |
| Naive Bayes + TF-IDF | 0.9540 | 1.0000 | 0.6356 | 0.7769 | 0.0190 | 0.0376 |

**Modelo seleccionado: Naive Bayes + conteo**, con F1 = 0.9401 ± 0.0068. Razones: tiene el mejor F1 y el mejor recall, es el más estable entre pliegues (desviación más baja) y es el más rápido de entrenar. La métrica principal es el F1 de la clase spam, porque el 87 % de los mensajes son ham y la exactitud sola engaña.

**Matriz de confusión** (predicciones de los 5 pliegues juntas; filas = real, columnas = predicho):

| | Predicho ham | Predicho spam |
|---|---|---|
| Real ham | 4,497 | 19 |
| Real spam | 57 | 596 |

Recall del spam: 596 / 653 = 0.9127. Precisión: 596 / 615 = 0.969.

Con una sola partición 80/20 el modelo seleccionado obtuvo exactitud 0.9816, precisión 0.959, recall 0.8931 y F1 0.9249. Es otra forma de medir y por eso no coincide con la validación cruzada. La cifra principal es 0.9401.

TF-IDF empeoró a los dos modelos. No se probó por qué.

## 6. Limitaciones
- **Errores:** 57 falsos negativos (8.7 % del spam, no detectado) y 19 falsos positivos (0.42 % de los mensajes legítimos, marcados como spam).
- **Spam que se escapa** (ejemplos, texto truncado): "FreeMsg Hey there darling it's been 3 week's now and no word back! I'd like some fun you up for it still?...", "Did you hear about the new "Divorce Barbie"? It comes with all of Ken's stuff!" y "Will u meet ur dream partner soon? Is ur career off 2 a flyng start? 2 find out free, txt HORO...". Los dos primeros suenan a conversación personal o a chiste, con pocas palabras de oferta. El tercero sí menciona "free" y "txt" y aun así se escapó, así que esa explicación no sirve para los tres. No se comprobó ninguna causa.
- **Legítimos marcados como spam** (ejemplos): "No calls..messages..missed calls", "Finally the match heading towards draw as your prediction." y "Fighting with the world is easy, u either win or lose bt fightng with some1 who is close to u is dificult if u los..." (texto truncado). Los dos primeros son cortos y el tercero es largo, una frase motivacional, así que no se encontró un rasgo común. Para el primero, una posible causa es que palabras como "call" aparecen mucho en el spam de entrenamiento. No se comprobó.
- **Datos que el modelo no vio:** el conjunto está en inglés y los archivos son de 2011. No se probó con mensajes en español ni recientes; es probable que rinda peor, pero no se midió. La demo (`notebooks/demo.ipynb`) acepta mensajes en español porque los traduce al inglés con un modelo de Hugging Face antes de clasificarlos; esa combinación (traducción más clasificador) no se evaluó, así que no hay ninguna métrica para español.
- **Suposiciones:** el modelo cuenta palabras e ignora su orden, y las etiquetas se toman como verdad sin revisarlas.
- **Evaluación:** todas las métricas salen de un solo conjunto de datos; no hay prueba con mensajes de otra fuente.


## 7. Riesgos éticos y sesgo

Un detector de spam puede equivocarse de dos maneras y cada error daña de forma distinta. Con validación cruzada de 5 pliegues, el modelo final (Naive Bayes + conteo) produjo 19 falsos positivos y 57 falsos negativos (sección 5).

### 7.1 Falsos positivos: mensajes legítimos marcados como spam

- **Qué se midió:** 19 de 4,516 mensajes legítimos (0.42 %) se marcaron como spam.
- **Riesgo:** perder información importante sin darse cuenta. Por ejemplo (caso hipotético, no está en el dataset), si el banco envía una alerta sobre un movimiento que la persona no reconoce y el modelo la marca como spam, la persona podría no enterarse a tiempo.

### 7.2 Falsos negativos: spam que no se detectó

- **Qué se midió:** 57 de 653 mensajes spam (8.7 %) no se detectaron.
- **Riesgo:** poner en riesgo al usuario. Si recibe un mensaje de fraude que el modelo dejó pasar, puede creer que es confiable, entrar a un enlace o compartir información personal y terminar siendo víctima de una estafa.

### 7.3 Sesgo y límites de los datos

- **Época:** el dataset se creó en 2011 (se publicó en UCI en 2012) con mensajes anteriores. Desde entonces cambió la forma de comunicarse y la forma en que se hacen los fraudes, y el modelo no conoce los fraudes actuales. No se probó con spam reciente.
- **Idioma y origen:** todos los mensajes están en inglés y se recopilaron principalmente en el Reino Unido y Singapur. El modelo podría tener dificultades para identificar spam en español, sobre todo por las expresiones y abreviaciones que se usan hoy. No se probó con mensajes en español: la demo los traduce al inglés antes de clasificar, pero ni la traducción ni el resultado se midieron, y una mala traducción puede cambiar la predicción.
- **Consecuencia:** los errores podrían ser más frecuentes con mensajes distintos a los de entrenamiento. Esto no se midió, es una limitación conocida y no un resultado.

### 7.4 Qué error es más grave

El falso negativo. Si el modelo deja pasar un mensaje fraudulento, el usuario podría confiar en él y terminar perdiendo dinero o exponiendo su información personal. Un falso positivo también tiene un costo (7.1), pero es más fácil de corregir si el mensaje queda disponible para revisarlo. Por eso el recall de la clase spam (0.9127 en el modelo seleccionado, el más alto de los seis) pesa en la selección del modelo junto con el F1.

### 7.5 Personas afectadas

Cualquier persona que reciba SMS. Los más expuestos son los adultos mayores y quienes dependen de notificaciones bancarias, médicas o laborales, porque un error puede hacerles perder un aviso importante o creer un fraude.

### 7.6 Control humano recomendado

Los mensajes que el modelo marque como spam no deben eliminarse automáticamente. Deben ir a una carpeta de spam donde el usuario pueda revisarlos y decidir si el modelo se equivocó. El modelo ayuda a filtrar, pero la decisión final sobre un mensaje la toma la persona.

## 8. Uso responsable

**Para qué sí debe usarse:**
- Como apoyo para filtrar SMS en inglés parecidos a los del dataset, enviando los mensajes marcados como spam a una carpeta que una persona pueda revisar.
- Como ejemplo de un flujo completo de Machine Learning reproducible.

**Para qué no debe usarse:**
- No debe eliminar mensajes automáticamente (ver 7.6).
- No debe ser la única defensa contra el fraude: en la validación cruzada deja pasar el 8.7 % del spam (57 de 653).
- No debe interpretarse un resultado "HAM" como garantía de que el mensaje es seguro.
- No debe usarse con mensajes en español ni contra fraudes recientes sin volver a entrenarlo y evaluarlo, porque no se probó con ellos. La opción de español de la demo es solo una muestra: traduce al inglés y no tiene una métrica que la respalde.

**Quién es responsable:** la persona o la organización que decida usar el modelo es responsable de las decisiones que se tomen con sus resultados; el modelo solo sugiere una clasificación y puede equivocarse. Las autoras son responsables de documentar sus límites, como se hace en las secciones 6 y 7.

## 9. Trabajo futuro

1. **Reentrenar y evaluar con mensajes recientes y en español.** Es la prioridad más alta porque el dataset se creó en 2011 y es solo en inglés (7.3); sin esto, el modelo no es confiable para mensajes de hoy.
2. **Reducir los falsos negativos.** Probar cambiar el umbral de decisión del modelo para subir el recall de la clase spam y medir cuántos falsos positivos adicionales cuesta, porque el falso negativo es el error más grave (7.4).
3. **Vigilar cuándo el modelo se desactualiza.** Revisar cada cierto tiempo los mensajes que los usuarios corrijan en la carpeta de spam (7.6) y reentrenar cuando aumenten los errores.

## 10. Reproducción

**En local (Windows, PowerShell):**

    git clone https://github.com/majosanchez-a/proyecto_ml_SanRob.git
    cd proyecto_ml_SanRob
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m src.prueba_rapida

El último comando compara los seis modelos con validación cruzada de 5 pliegues y muestra la tabla.

**En Colab:** [Abrir en Colab](https://colab.research.google.com/github/majosanchez-a/proyecto_ml_SanRob/blob/main/notebooks/proyecto_final.ipynb) y ejecutar con "Ejecutar todo". Se necesita una cuenta de Google.

**Demostración en vivo:** [Abrir la demo en Colab](https://colab.research.google.com/github/majosanchez-a/proyecto_ml_SanRob/blob/main/notebooks/demo.ipynb) (`notebooks/demo.ipynb`). Entrena el modelo seleccionado y abre una aplicación con Gradio para clasificar un SMS en inglés o español. Con "Ejecutar todo" descarga un modelo de traducción de unos 300 MB, así que la primera ejecución tarda más.

**Resultado esperado:** F1 de la clase spam = 0.9401 en validación cruzada de 5 pliegues.
