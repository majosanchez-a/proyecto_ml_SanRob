# Detector de SMS spam con Machine Learning

**Autoras:** María José Sánchez (GitHub: majosanchez-a) y Julia Robledo Esparza (GitHub: juliarob888)

Programa en Python que lee un mensaje SMS y decide si es spam o legítimo (ham).
Se entrenó con 5,169 mensajes ya etiquetados (653 spam y 4,516 ham) del dataset público
SMS Spam Collection (UCI). El modelo final es Naive Bayes sobre conteo de palabras.

## Estructura
- `data/`: datos limpios (`datos_limpios.csv`)
- `src/`: código reutilizable (`datos.py`, `modelo.py`, `evaluacion.py`, `prueba_rapida.py`)
- `notebooks/`: cuaderno de Colab (`proyecto_final.ipynb`) y demo en vivo (`demo.ipynb`)
- `docs/`: documentación técnica y presentación
- `requirements.txt`: librerías con versión fija

## Ejecutar en local
1. Instala Python 3.11 o superior.
2. Instala las dependencias: `pip install -r requirements.txt`
3. Desde la raíz del proyecto: `python -m src.prueba_rapida`

Compara seis modelos con validación cruzada de 5 pliegues y muestra la tabla.

## Ejecutar en Colab
Cuaderno: [Abrir en Colab](https://colab.research.google.com/github/majosanchez-a/proyecto_ml_SanRob/blob/main/notebooks/proyecto_final.ipynb)

Demo en vivo (Gradio): [Abrir en Colab](https://colab.research.google.com/github/majosanchez-a/proyecto_ml_SanRob/blob/main/notebooks/demo.ipynb)

## Resultado
Validación cruzada de 5 pliegues, clase spam: F1 = 0.9401 (precisión 0.9694, recall 0.9127).
Con una partición 80/20 el F1 es 0.9249. Las cifras pueden variar un poco según la versión de scikit-learn.

## Documentación
Limitaciones, riesgos éticos y uso responsable: `docs/documentacion_tecnica.md`


Para ejecutar el cuaderno se necesita una cuenta de Google. El cuaderno clona este repositorio y tarda alrededor de un minuto en correr completo.
