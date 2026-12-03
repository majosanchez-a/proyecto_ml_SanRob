from src import datos, modelo, evaluacion

F1_AVANCE3 = 0.9401   # F1 de Naive Bayes + conteo en el avance 3

df = datos.cargar("data/datos_limpios.csv")
X = df[datos.COLUMNA_TEXTO]
y = df[datos.COLUMNA_OBJETIVO]

resultados = {}
for nombre, constructor in modelo.MODELOS.items():
    resultados[nombre] = evaluacion.validacion_cruzada(constructor(), X, y)
    print("listo:", nombre)

tabla = evaluacion.tabla_comparativa(resultados)
print()
print(tabla.to_string())

f1 = tabla.loc[modelo.MODELO_SELECCIONADO, "f1"]
print(f"\nF1 de {modelo.MODELO_SELECCIONADO}: {f1:.4f} | avance 3: {F1_AVANCE3} "
      f"| diferencia: {abs(f1 - F1_AVANCE3):.4f}")

X_train, X_test, y_train, y_test = datos.separar(df)
m = modelo.MODELOS[modelo.MODELO_SELECCIONADO]()
m.fit(X_train, y_train)
print("Particion 80/20 del modelo seleccionado:",
      evaluacion.evaluar_clasificacion(m, X_test, y_test))
