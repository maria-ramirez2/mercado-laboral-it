import os

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class PredictorMercado:
    """
    Entrena un modelo Random Forest para analizar
    los salarios publicados en el mercado laboral.
    """

    def __init__(
        self,
        random_state: int = 42,
    ) -> None:
        self.random_state = random_state

        self.ruta_procesados = os.path.join(
            "data",
            "processed",
        )

        self.ruta_modelo = os.path.join(
            self.ruta_procesados,
            "modelo_salarios.joblib",
        )

        self.ruta_metricas = os.path.join(
            self.ruta_procesados,
            "metricas_modelo.csv",
        )

        self.ruta_importancia = os.path.join(
            self.ruta_procesados,
            "impacto_variables.csv",
        )

        self.ruta_predicciones = os.path.join(
            self.ruta_procesados,
            "predicciones_modelo.csv",
        )

        self.modelo = None

    def _crear_pipeline(
        self,
        columnas_categoricas: list[str],
    ) -> Pipeline:
        """
        Crea el pipeline de preprocesamiento y predicción.
        """

        preprocesador = ColumnTransformer(
            transformers=[
                (
                    "categoricas",
                    Pipeline(
                        steps=[
                            (
                                "imputador",
                                SimpleImputer(
                                    strategy="most_frequent"
                                ),
                            ),
                            (
                                "codificador",
                                OneHotEncoder(
                                    handle_unknown="ignore",
                                    sparse_output=False,
                                ),
                            ),
                        ]
                    ),
                    columnas_categoricas,
                ),
            ],
            remainder="drop",
        )

        regresor = RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_split=3,
            min_samples_leaf=2,
            random_state=self.random_state,
            n_jobs=-1,
        )

        return Pipeline(
            steps=[
                (
                    "preprocesamiento",
                    preprocesador,
                ),
                (
                    "modelo",
                    regresor,
                ),
            ]
        )

    def _guardar_metricas(
        self,
        mae: float,
        r2: float,
        rmse: float,
        registros_entrenamiento: int,
        registros_prueba: int,
    ) -> None:
        """
        Guarda las métricas para Power BI.
        """

        metricas = pd.DataFrame(
            [
                {
                    "metrica": "R2",
                    "valor": r2,
                },
                {
                    "metrica": "R2_porcentaje",
                    "valor": r2 * 100,
                },
                {
                    "metrica": "MAE",
                    "valor": mae,
                },
                {
                    "metrica": "RMSE",
                    "valor": rmse,
                },
                {
                    "metrica": (
                        "Registros_entrenamiento"
                    ),
                    "valor": registros_entrenamiento,
                },
                {
                    "metrica": "Registros_prueba",
                    "valor": registros_prueba,
                },
            ]
        )

        metricas.to_csv(
            self.ruta_metricas,
            index=False,
            encoding="utf-8-sig",
            sep=";",
            decimal=",",
        )

        print(
            f"[ML] Métricas guardadas en "
            f"'{self.ruta_metricas}'."
        )

    def _guardar_predicciones(
        self,
        x_prueba: pd.DataFrame,
        y_real: pd.Series,
        y_predicho: np.ndarray,
    ) -> None:
        """
        Guarda valores reales y predichos.
        """

        predicciones = x_prueba.copy()

        predicciones[
            "salario_real"
        ] = y_real.to_numpy()

        predicciones[
            "salario_predicho"
        ] = y_predicho

        predicciones[
            "error_absoluto"
        ] = np.abs(
            predicciones["salario_real"]
            - predicciones["salario_predicho"]
        )

        predicciones.to_csv(
            self.ruta_predicciones,
            index=False,
            encoding="utf-8-sig",
            sep=";",
            decimal=",",
        )

        print(
            f"[ML] Predicciones guardadas en "
            f"'{self.ruta_predicciones}'."
        )

    def _guardar_importancia(
        self,
    ) -> None:
        """
        Extrae la importancia de las variables
        del modelo Random Forest.
        """

        if self.modelo is None:
            return

        preprocesador = self.modelo.named_steps[
            "preprocesamiento"
        ]

        regresor = self.modelo.named_steps[
            "modelo"
        ]

        try:
            nombres_variables = (
                preprocesador
                .get_feature_names_out()
            )

            importancias = (
                regresor.feature_importances_
            )

            df_importancia = pd.DataFrame(
                {
                    "variable": nombres_variables,
                    "importancia": importancias,
                }
            )

            df_importancia["variable"] = (
                df_importancia["variable"]
                .str.replace(
                    "categoricas__",
                    "",
                    regex=False,
                )
            )

            df_importancia = (
                df_importancia
                .sort_values(
                    "importancia",
                    ascending=False,
                )
                .reset_index(drop=True)
            )

            df_importancia[
                "importancia_porcentaje"
            ] = (
                df_importancia["importancia"]
                * 100
            )

            df_importancia.to_csv(
                self.ruta_importancia,
                index=False,
                encoding="utf-8-sig",
                sep=";",
                decimal=",",
            )

            print(
                "[ML] Importancia de variables "
                f"guardada en "
                f"'{self.ruta_importancia}'."
            )

        except Exception as error:
            print(
                f"[ALERTA ML] No se pudo generar "
                f"la importancia de variables: {error}"
            )

    def entrenar_modelo(
        self,
        df_limpio: pd.DataFrame,
    ) -> tuple:
        """
        Entrena el modelo únicamente con salarios reales.

        Retorna:
            mae, r2, rmse
        """

        print("\n" + "=" * 60)
        print(
            "[MÁQUINA DE APRENDIZAJE] "
            "INICIANDO ENTRENAMIENTO"
        )
        print("=" * 60)

        os.makedirs(
            self.ruta_procesados,
            exist_ok=True,
        )

        if df_limpio is None or df_limpio.empty:
            print(
                "[ALERTA ML] El dataset está vacío."
            )
            return None, None, None

        columnas_requeridas = [
            "tecnologia",
            "experiencia",
            "zona",
            "fuente_origen",
            "salario_final",
            "tipo_salario",
        ]

        faltantes = [
            columna
            for columna in columnas_requeridas
            if columna not in df_limpio.columns
        ]

        if faltantes:
            print(
                "[ALERTA ML] Faltan columnas: "
                + ", ".join(faltantes)
            )
            return None, None, None

        df_modelo = df_limpio.copy()

        df_modelo["salario_final"] = (
            pd.to_numeric(
                df_modelo["salario_final"],
                errors="coerce",
            )
        )

        df_modelo["tipo_salario"] = (
            df_modelo["tipo_salario"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        df_modelo = df_modelo[
            df_modelo["tipo_salario"].eq("real")
            & df_modelo["salario_final"].notna()
            & df_modelo["salario_final"].between(
                400,
                15000,
            )
        ].copy()

        print(
            f"[ML] Salarios reales disponibles: "
            f"{len(df_modelo)}"
        )

        if len(df_modelo) < 10:
            print(
                "[ALERTA ML] Se necesitan al menos "
                "10 salarios reales para entrenar."
            )
            return None, None, None

        columnas_categoricas = [
            "tecnologia",
            "experiencia",
            "zona",
            "fuente_origen",
        ]

        x = df_modelo[
            columnas_categoricas
        ].copy()

        y = df_modelo[
            "salario_final"
        ].astype(float)

        tamaño_prueba = max(
            2,
            int(round(len(df_modelo) * 0.20)),
        )

        tamaño_prueba = min(
            tamaño_prueba,
            len(df_modelo) - 5,
        )

        x_entrenamiento, x_prueba, y_entrenamiento, y_prueba = (
            train_test_split(
                x,
                y,
                test_size=tamaño_prueba,
                random_state=self.random_state,
            )
        )

        print(
            f"[ML] Entrenando con "
            f"{len(x_entrenamiento)} registros "
            f"y validando con "
            f"{len(x_prueba)} registros."
        )

        self.modelo = self._crear_pipeline(
            columnas_categoricas
        )

        self.modelo.fit(
            x_entrenamiento,
            y_entrenamiento,
        )

        y_predicho = self.modelo.predict(
            x_prueba
        )

        mae = mean_absolute_error(
            y_prueba,
            y_predicho,
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_prueba,
                y_predicho,
            )
        )

        if len(y_prueba) >= 2:
            r2 = r2_score(
                y_prueba,
                y_predicho,
            )
        else:
            r2 = 0.0

        print(
            f"[MÉTRICAS] R²: {r2:.4f}"
        )

        print(
            f"[MÉTRICAS] MAE: "
            f"${mae:.2f} USD"
        )

        print(
            f"[MÉTRICAS] RMSE: "
            f"${rmse:.2f} USD"
        )

        self._guardar_metricas(
            mae=mae,
            r2=r2,
            rmse=rmse,
            registros_entrenamiento=(
                len(x_entrenamiento)
            ),
            registros_prueba=len(x_prueba),
        )

        self._guardar_predicciones(
            x_prueba=x_prueba,
            y_real=y_prueba,
            y_predicho=y_predicho,
        )

        self._guardar_importancia()

        joblib.dump(
            self.modelo,
            self.ruta_modelo,
        )

        print(
            "[ÉXITO ML] Modelo guardado "
            "correctamente."
        )

        return (
            float(mae),
            float(r2),
            float(rmse),
        )