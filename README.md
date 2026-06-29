# Proyecto IA1 - Parte III

Aplicacion web para demostrar la experimentacion del proyecto de Inteligencia Artificial 1 usando el dataset `california_housing.csv`.

## Que muestra la aplicacion

- Carga y exploracion inicial del dataset.
- Verificacion de valores nulos y estadisticas descriptivas.
- Entrenamiento de varios modelos vistos en clase:
  - Regresion Lineal Multiple.
  - Regresion Polinomica grado 2.
  - Arbol de Decision Regressor.
  - Random Forest Regressor.
  - KNN Regressor.
  - Red Neuronal ANN / MLPRegressor.
- Comparacion con R2, MAE, MSE, RMSE y tiempo de entrenamiento.
- Metricas ampliadas para defensa: R2 ajustado, MedAE, MAPE y varianza explicada.
- Interpretacion del mejor modelo.
- Importancia de variables cuando el mejor modelo es basado en arboles.
- Prediccion manual mediante una interfaz.

## Como ejecutar

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Nota para la defensa

El proyecto utiliza un dataset tabular de regresion, por eso no se aplica una CNN como modelo principal. Las redes convolucionales son apropiadas especialmente para imagenes o datos con estructura espacial directa. Para cubrir redes neuronales en este problema se incluye una ANN mediante `MLPRegressor`, que si es compatible con datos tabulares.
