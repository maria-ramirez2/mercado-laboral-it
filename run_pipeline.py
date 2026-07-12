import os
import sys

import pandas as pd

from src.extractor import ExtractorDatos
from src.transformer import TransformadorDatos
from src.model import PredictorMercado
from src.llm_analyzer import AnalistaLLM


RUTA_PROCESADOS = os.path.join(
    "data",
    "processed",
)

RUTA_DATASET = os.path.join(
    RUTA_PROCESADOS,
    "mercado_laboral_limpio.csv",
)

RUTA_RESUMEN = os.path.join(
    RUTA_PROCESADOS,
    "resumen_ejecutivo.txt",
)


def corregir_salarios(
    df_limpio: pd.DataFrame,
) -> pd.DataFrame:
    """
    Conserva únicamente salarios reales y válidos.

    Los salarios que no fueron publicados se mantienen
    como valores vacíos para evitar que Power BI los
    interprete como salarios reales.
    """

    df = df_limpio.copy()

    if "salario_final" not in df.columns:
        df["salario_final"] = pd.NA

    if "tipo_salario" not in df.columns:
        df["tipo_salario"] = "No publicado"

    df["salario_final"] = pd.to_numeric(
        df["salario_final"],
        errors="coerce",
    )

    # Elimina valores iguales o menores que cero.
    df.loc[
        df["salario_final"].fillna(0).le(0),
        "salario_final",
    ] = pd.NA

    # Rango mensual razonable para las vacantes analizadas.
    mascara_fuera_rango = (
        df["salario_final"].notna()
        & ~df["salario_final"].between(
            400,
            15000,
        )
    )

    df.loc[
        mascara_fuera_rango,
        "salario_final",
    ] = pd.NA

    df["tipo_salario"] = (
        df["tipo_salario"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Solo se consideran salarios publicados realmente.
    mascara_no_real = (
        df["tipo_salario"].ne("real")
        | df["salario_final"].isna()
    )

    df.loc[
        mascara_no_real,
        "salario_final",
    ] = pd.NA

    df.loc[
        df["salario_final"].notna(),
        "tipo_salario",
    ] = "Real"

    df.loc[
        df["salario_final"].isna(),
        "tipo_salario",
    ] = "No publicado"

    # Columna visual para Power BI.
    df["salario_mostrado"] = df[
        "salario_final"
    ].apply(
        lambda valor: (
            "No especificado"
            if pd.isna(valor)
            else f"${float(valor):,.2f}"
        )
    )

    return df


def guardar_dataset(
    df_limpio: pd.DataFrame,
) -> None:
    """
    Guarda el archivo principal utilizado en Power BI.
    """

    os.makedirs(
        RUTA_PROCESADOS,
        exist_ok=True,
    )

    df_limpio.to_csv(
        RUTA_DATASET,
        index=False,
        encoding="utf-8-sig",
        sep=";",
        decimal=",",
        na_rep="",
    )

    print(
        f"[ÉXITO] Dataset guardado en "
        f"'{RUTA_DATASET}'."
    )


def mostrar_diagnostico(
    df_limpio: pd.DataFrame,
) -> None:
    """
    Muestra información de calidad del dataset.
    """

    print("\n" + "=" * 60)
    print("[DIAGNÓSTICO DE CALIDAD DE DATOS]")
    print("=" * 60)

    print(
        f"[DIAGNÓSTICO] Total de ofertas: "
        f"{len(df_limpio)}"
    )

    print(
        f"[DIAGNÓSTICO] Total de columnas: "
        f"{len(df_limpio.columns)}"
    )

    print("\n[DIAGNÓSTICO] Columnas disponibles:")
    print(", ".join(df_limpio.columns))

    if "fuente_origen" in df_limpio.columns:
        print("\n[DIAGNÓSTICO] Fuentes:")
        print(
            df_limpio["fuente_origen"]
            .value_counts(dropna=False)
            .to_string()
        )

    if "zona" in df_limpio.columns:
        print("\n[DIAGNÓSTICO] Zonas:")
        print(
            df_limpio["zona"]
            .value_counts(dropna=False)
            .to_string()
        )

    if "tipo_salario" in df_limpio.columns:
        print("\n[DIAGNÓSTICO] Tipos de salario:")
        print(
            df_limpio["tipo_salario"]
            .value_counts(dropna=False)
            .to_string()
        )

    if "salario_final" in df_limpio.columns:
        salarios_reales = df_limpio[
            df_limpio["salario_final"].notna()
        ].copy()

        print(
            f"\n[DIAGNÓSTICO] Salarios reales: "
            f"{len(salarios_reales)}"
        )

        if not salarios_reales.empty:
            print(
                "\n[DIAGNÓSTICO] Estadísticas "
                "de salarios reales:"
            )

            print(
                salarios_reales["salario_final"]
                .describe()
                .to_string()
            )

            columnas_mostrar = [
                columna
                for columna in [
                    "puesto",
                    "empresa",
                    "tecnologia",
                    "experiencia",
                    "zona",
                    "salario_final",
                ]
                if columna in salarios_reales.columns
            ]

            print(
                "\n[DIAGNÓSTICO] Salarios "
                "reales más altos:"
            )

            print(
                salarios_reales
                .sort_values(
                    "salario_final",
                    ascending=False,
                )
                .head(10)[columnas_mostrar]
                .to_string(index=False)
            )

    nulos = df_limpio.isna().sum()
    nulos = nulos[nulos > 0]

    print("\n[DIAGNÓSTICO] Valores nulos:")

    if nulos.empty:
        print("No hay valores nulos.")
    else:
        print(nulos.to_string())

    print("=" * 60)


def generar_resumen_llm(
    analista_llm: AnalistaLLM,
    df_limpio: pd.DataFrame,
    mae: float,
    r2: float,
) -> None:
    """
    Genera y guarda el resumen ejecutivo mediante Gemini.
    """

    try:
        print("\n" + "=" * 60)
        print(
            "[MÓDULO LLM] EJECUTANDO "
            "ANÁLISIS DE LENGUAJE NATURAL"
        )
        print("=" * 60)

        resumen = (
            analista_llm.generar_resumen_ejecutivo(
                df_limpio=df_limpio,
                mae=mae,
                r2=r2,
            )
        )

        if not resumen:
            resumen = (
                "No fue posible generar el resumen "
                "ejecutivo mediante el modelo de lenguaje."
            )

        os.makedirs(
            RUTA_PROCESADOS,
            exist_ok=True,
        )

        with open(
            RUTA_RESUMEN,
            "w",
            encoding="utf-8",
        ) as archivo:
            archivo.write(str(resumen))

        print(
            f"[ÉXITO LLM] Resumen guardado en "
            f"'{RUTA_RESUMEN}'."
        )

    except Exception as error:
        print(
            f"[ALERTA LLM] No se pudo generar "
            f"el resumen: {error}"
        )


def main() -> None:
    """
    Ejecuta el pipeline completo:

    1. Extracción web.
    2. Transformación y limpieza.
    3. Validación salarial.
    4. Almacenamiento.
    5. Machine Learning.
    6. Análisis mediante LLM.
    """

    print("\n" + "=" * 60)
    print("[PIPELINE] INICIO DEL PROCESAMIENTO")
    print("=" * 60)

    try:
        extractor = ExtractorDatos(
            paginas_computrabajo=int(os.getenv("PAGINAS_COMPUTRABAJO", "5")),
            paginas_konzerta=int(os.getenv("PAGINAS_KONZERTA", "5")),
            paginas_mitradel=int(os.getenv("PAGINAS_MITRADEL", "5")),
            pausa=float(os.getenv("PAUSA_SOLICITUDES", "1.0")),
        )
        transformador = TransformadorDatos()
        predictor = PredictorMercado()

        # El LLM se inicializa de manera independiente.
        # Si no existe una API key, el resto del pipeline
        # podrá ejecutarse normalmente.
        analista_llm = None

        try:
            analista_llm = AnalistaLLM()
        except Exception as error_llm:
            print(
                f"[ALERTA LLM] El módulo LLM no pudo "
                f"inicializarse: {error_llm}"
            )

        # 1. Extracción
        vacantes_crudas = (
            extractor.extraer_vacantes_web()
        )

        if (
            vacantes_crudas is None
            or vacantes_crudas.empty
        ):
            raise ValueError(
                "La extracción no produjo registros."
            )

        print(
            f"[EXTRACCIÓN] Registros obtenidos: "
            f"{len(vacantes_crudas)}"
        )

        # 2. Transformación
        df_limpio = (
            transformador.transformar_y_cruzar(
                vacantes_crudas,
                None,
            )
        )

        if (
            df_limpio is None
            or df_limpio.empty
        ):
            raise ValueError(
                "La transformación produjo "
                "un dataset vacío."
            )

        # 3. Corrección de salarios
        df_limpio = corregir_salarios(
            df_limpio
        )

        # 4. Guardado principal
        guardar_dataset(
            df_limpio
        )

        mostrar_diagnostico(
            df_limpio
        )

        total_ofertas = len(df_limpio)

        salarios_reales = int(
            df_limpio["salario_final"]
            .notna()
            .sum()
        )

        salarios_no_publicados = (
            total_ofertas - salarios_reales
        )

        print(
            f"\n[DATOS] Ofertas procesadas: "
            f"{total_ofertas}"
        )

        print(
            f"[DATOS] Salarios publicados: "
            f"{salarios_reales}"
        )

        print(
            f"[DATOS] Salarios no especificados: "
            f"{salarios_no_publicados}"
        )

        # 5. Machine Learning
        mae, r2, rmse = (
            predictor.entrenar_modelo(
                df_limpio
            )
        )

        if mae is None:
            print(
                "[ALERTA] No existen suficientes "
                "salarios reales para entrenar "
                "el modelo."
            )

            print("\n" + "=" * 60)
            print("[PIPELINE] PROCESAMIENTO FINALIZADO")
            print("=" * 60)
            return

        print("\n[RESUMEN DEL MODELO]")
        print(f"R²: {r2:.4f}")
        print(f"R² porcentual: {r2 * 100:.2f}%")
        print(f"MAE: ${mae:.2f}")
        print(f"RMSE: ${rmse:.2f}")

        # 6. LLM
        if analista_llm is not None:
            generar_resumen_llm(
                analista_llm=analista_llm,
                df_limpio=df_limpio,
                mae=mae,
                r2=r2,
            )
        else:
            print(
                "\n[ALERTA LLM] Se omitió el resumen "
                "ejecutivo porque Gemini no se inicializó."
            )

        print("\n" + "=" * 60)
        print("[PIPELINE] PROCESAMIENTO FINALIZADO")
        print("=" * 60)

        print("\nArchivos principales generados:")
        print(
            "- data/processed/"
            "mercado_laboral_limpio.csv"
        )
        print(
            "- data/processed/"
            "metricas_modelo.csv"
        )
        print(
            "- data/processed/"
            "impacto_variables.csv"
        )
        print(
            "- data/processed/"
            "predicciones_modelo.csv"
        )

        if analista_llm is not None:
            print(
                "- data/processed/"
                "resumen_ejecutivo.txt"
            )

    except KeyboardInterrupt:
        print(
            "\n[INTERRUMPIDO] "
            "El proceso fue detenido."
        )
        sys.exit(1)

    except Exception as error:
        print(
            f"\n[ERROR GENERAL] {error}"
        )
        raise


if __name__ == "__main__":
    main()