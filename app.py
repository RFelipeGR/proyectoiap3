import time

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor


FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET = "MedHouseVal"

FEATURE_LABELS = {
    "MedInc": "Ingreso medio del sector",
    "HouseAge": "Edad promedio de las viviendas",
    "AveRooms": "Promedio de habitaciones",
    "AveBedrms": "Promedio de dormitorios",
    "Population": "Poblacion del sector",
    "AveOccup": "Ocupacion promedio por vivienda",
    "Latitude": "Latitud geografica",
    "Longitude": "Longitud geografica",
}

FEATURE_HELP = {
    "MedInc": "Nivel de ingreso medio del sector registrado en el dataset.",
    "HouseAge": "Antiguedad promedio de las viviendas de la zona.",
    "AveRooms": "Cantidad promedio de habitaciones por vivienda.",
    "AveBedrms": "Cantidad promedio de dormitorios por vivienda.",
    "Population": "Numero de habitantes registrados en el sector.",
    "AveOccup": "Promedio de ocupantes por vivienda.",
    "Latitude": "Ubicacion norte-sur del sector.",
    "Longitude": "Ubicacion este-oeste del sector.",
}


st.set_page_config(
    page_title="Proyecto IA1 - Prediccion de viviendas",
    page_icon="🏠",
    layout="wide",
)


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def train_models(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Regresion Lineal Multiple": LinearRegression(),
        "Regresion Polinomica grado 2": Pipeline(
            [
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Arbol de Decision Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
        ),
        "KNN Regressor": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsRegressor(n_neighbors=5)),
            ]
        ),
        "Red Neuronal ANN / MLPRegressor": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        solver="adam",
                        max_iter=600,
                        random_state=42,
                        early_stopping=True,
                    ),
                ),
            ]
        ),
    }

    trained = {}
    rows = []
    n_test = len(y_test)
    p_features = X_test.shape[1]
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        elapsed = time.perf_counter() - start
        r2 = r2_score(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        adjusted_r2 = 1 - (1 - r2) * (n_test - 1) / (n_test - p_features - 1)
        mape = np.mean(np.abs((y_test - preds) / y_test)) * 100
        rows.append(
            {
                "Modelo": name,
                "R2": r2,
                "R2_ajustado": adjusted_r2,
                "MAE": mean_absolute_error(y_test, preds),
                "MedAE": median_absolute_error(y_test, preds),
                "MSE": mse,
                "RMSE": np.sqrt(mse),
                "MAPE_%": mape,
                "Varianza_explicada": explained_variance_score(y_test, preds),
                "Tiempo_s": elapsed,
            }
        )
        trained[name] = {"model": model, "preds": preds}

    results = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
    best_name = results.iloc[0]["Modelo"]
    best_model = trained[best_name]["model"]
    best_preds = trained[best_name]["preds"]

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "results": results,
        "trained": trained,
        "best_name": best_name,
        "best_model": best_model,
        "best_preds": best_preds,
    }


def money_label(value):
    return f"{value * 100000:,.0f} USD aprox."


st.title("Sistema de apoyo para la prediccion del valor de viviendas")
st.caption("Proyecto IA1 - Parte III | California Housing | Regresion supervisada")

df = load_data("california_housing.csv")
experiment = train_models(df)
results = experiment["results"]

best = results.iloc[0]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Registros", f"{df.shape[0]:,}")
col2.metric("Variables predictoras", len(FEATURES))
col3.metric("Mejor modelo", best["Modelo"])
col4.metric("R2 mejor modelo", f"{best['R2']:.4f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Dataset",
        "Resultados",
        "Interpretacion",
        "Prediccion manual",
        "Conclusiones",
    ]
)

with tab1:
    st.subheader("Exploracion inicial")
    st.write(
        "El dataset contiene variables habitacionales, demograficas y geograficas. "
        "La variable objetivo es `MedHouseVal`, que representa el valor medio de la vivienda."
    )
    st.dataframe(df.head(20), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Valores nulos por columna**")
        st.dataframe(df.isna().sum().rename("Nulos"), use_container_width=True)
    with c2:
        st.markdown("**Estadisticas descriptivas**")
        st.dataframe(df.describe().T, use_container_width=True)

with tab2:
    st.subheader("Comparacion de modelos")
    st.write(
        "Todos los modelos usan la misma division 80/20, el mismo `random_state = 42` "
        "y las mismas metricas: R2, R2 ajustado, MAE, MedAE, MSE, RMSE, MAPE, "
        "varianza explicada y tiempo."
    )
    formatted = results.copy()
    for col in [
        "R2",
        "R2_ajustado",
        "MAE",
        "MedAE",
        "MSE",
        "RMSE",
        "MAPE_%",
        "Varianza_explicada",
        "Tiempo_s",
    ]:
        formatted[col] = formatted[col].map(lambda x: f"{x:.4f}")
    st.dataframe(formatted, use_container_width=True, hide_index=True)

    with st.expander("Que significa cada metrica"):
        st.markdown(
            """
            - **R2:** porcentaje de variacion de `MedHouseVal` explicado por el modelo.
            - **R2 ajustado:** version de R2 que considera la cantidad de variables predictoras.
            - **MAE:** promedio de errores absolutos. Es facil de interpretar porque usa la escala del precio.
            - **MedAE:** mediana de errores absolutos. Ayuda cuando existen errores extremos.
            - **MSE:** promedio de errores al cuadrado. Penaliza mas los errores grandes.
            - **RMSE:** raiz del MSE. Vuelve a la escala original de la variable objetivo.
            - **MAPE:** error porcentual absoluto medio.
            - **Varianza explicada:** mide cuanta variabilidad de la variable objetivo captura el modelo.
            - **Tiempo_s:** costo computacional de entrenamiento y prediccion.
            """
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**R2 por modelo**")
        st.bar_chart(results.set_index("Modelo")["R2"])
    with c2:
        st.markdown("**RMSE por modelo**")
        st.bar_chart(results.set_index("Modelo")["RMSE"])

with tab3:
    st.subheader("Interpretacion del mejor modelo")
    st.write(
        f"El mejor modelo fue **{experiment['best_name']}**. "
        f"Su R2 fue **{best['R2']:.4f}**, por lo que explico aproximadamente "
        f"el **{best['R2'] * 100:.2f}%** de la variacion del valor medio de vivienda."
    )
    st.write(
        f"Su RMSE fue **{best['RMSE']:.4f}**, equivalente a un error aproximado de "
        f"**{money_label(best['RMSE'])}** en la escala original del dataset."
    )
    st.write(
        f"Su MAE fue **{best['MAE']:.4f}**, es decir, un error absoluto promedio "
        f"aproximado de **{money_label(best['MAE'])}**. Su MAPE fue "
        f"**{best['MAPE_%']:.2f}%**, lo que permite interpretar el error en porcentaje."
    )

    best_model = experiment["best_model"]
    if hasattr(best_model, "feature_importances_"):
        importances = pd.DataFrame(
            {
                "Variable": FEATURES,
                "Importancia": best_model.feature_importances_,
            }
        ).sort_values("Importancia", ascending=False)
        st.markdown("**Importancia de variables**")
        st.dataframe(importances, use_container_width=True, hide_index=True)
        st.bar_chart(importances.set_index("Variable")["Importancia"])
    else:
        st.info(
            "La importancia directa de variables se muestra cuando el mejor modelo "
            "es un arbol o ensamble basado en arboles."
        )

    comparison = pd.DataFrame(
        {
            "Valor real": experiment["y_test"].values[:80],
            "Valor predicho": experiment["best_preds"][:80],
        }
    )
    st.markdown("**Primeras predicciones del conjunto de prueba**")
    st.line_chart(comparison)

with tab4:
    st.subheader("Prediccion manual")
    st.write(
        "Modifica las variables y presiona el boton para estimar el valor medio de vivienda. "
        "Los valores iniciales corresponden a la mediana del dataset."
    )

    medians = df[FEATURES].median()
    c1, c2 = st.columns(2)
    user_values = {}
    for i, feature in enumerate(FEATURES):
        container = c1 if i < 4 else c2
        with container:
            user_values[feature] = st.number_input(
                FEATURE_LABELS[feature],
                value=float(medians[feature]),
                min_value=float(df[feature].min()),
                max_value=float(df[feature].max()),
                help=FEATURE_HELP[feature],
            )

    if st.button("Predecir valor de vivienda"):
        user_df = pd.DataFrame([user_values])
        prediction = experiment["best_model"].predict(user_df)[0]
        st.success(
            f"Prediccion con {experiment['best_name']}: "
            f"{prediction:.4f} unidades del dataset, equivalente a {money_label(prediction)}."
        )

with tab5:
    st.subheader("Conclusiones de la experimentacion")
    st.write(
        "La hipotesis del proyecto se acepta parcialmente: las variables del dataset "
        "si permiten construir un modelo predictivo util, pero el rendimiento depende "
        "del algoritmo seleccionado."
    )
    st.write(
        "Los modelos no lineales superaron a la Regresion Lineal Multiple, lo que indica "
        "que la relacion entre ingreso, ubicacion, ocupacion y valor de vivienda no es "
        "completamente lineal."
    )
    st.write(
        "Para futuras investigaciones se recomienda optimizar hiperparametros, aplicar "
        "validacion cruzada, comparar con Gradient Boosting/XGBoost e incluir variables "
        "externas como seguridad, servicios cercanos y dinamica inmobiliaria actual."
    )
