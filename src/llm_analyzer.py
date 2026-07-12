import os
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
)


class AnalistaLLM:
    """
    Genera análisis ejecutivos utilizando Google Gemini.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        modelo: Optional[str] = None,
    ) -> None:
        load_dotenv()

        self.api_key = (
            api_key
            or os.getenv("GOOGLE_API_KEY")
        )

        if not self.api_key:
            raise ValueError(
                "No se encontró GOOGLE_API_KEY. "
                "Agregue la clave en el archivo .env."
            )

        self.nombre_modelo = (
            modelo
            or os.getenv(
                "GEMINI_MODEL",
                "gemini-3-flash-preview",
            )
        )

        self.llm = ChatGoogleGenerativeAI(
            model=self.nombre_modelo,
            google_api_key=self.api_key,
            temperature=0.2,
        )

        print(
            f"[LLM] Modelo "
            f"'{self.nombre_modelo}' "
            f"inicializado correctamente."
        )

    @staticmethod
    def _obtener_contenido(
        respuesta,
    ) -> str:
        """
        Convierte la respuesta del modelo a texto.
        """

        contenido = getattr(
            respuesta,
            "content",
            respuesta,
        )

        if isinstance(contenido, str):
            return contenido.strip()

        if isinstance(contenido, list):
            partes = []

            for elemento in contenido:
                if isinstance(elemento, dict):
                    texto = elemento.get(
                        "text",
                        "",
                    )

                    if texto:
                        partes.append(texto)
                else:
                    partes.append(
                        str(elemento)
                    )

            return "\n".join(partes).strip()

        return str(contenido).strip()

    @staticmethod
    def _calcular_estadisticas(
        df_limpio: pd.DataFrame,
    ) -> dict:
        """
        Calcula estadísticas verificables antes de
        enviarlas al modelo de lenguaje.
        """

        total_vacantes = len(df_limpio)

        salarios = pd.to_numeric(
            df_limpio.get(
                "salario_final",
                pd.Series(dtype="float64"),
            ),
            errors="coerce",
        ).dropna()

        if salarios.empty:
            salario_promedio = 0.0
            salario_mediano = 0.0
            salarios_publicados = 0
        else:
            salario_promedio = float(
                salarios.mean()
            )

            salario_mediano = float(
                salarios.median()
            )

            salarios_publicados = len(
                salarios
            )

        salarios_no_publicados = (
            total_vacantes
            - salarios_publicados
        )

        if (
            "tecnologia" in df_limpio.columns
            and not df_limpio["tecnologia"]
            .dropna()
            .empty
        ):
            tecnologia_principal = (
                df_limpio["tecnologia"]
                .mode()
                .iloc[0]
            )
        else:
            tecnologia_principal = (
                "No determinada"
            )

        if (
            "zona" in df_limpio.columns
            and not df_limpio["zona"]
            .dropna()
            .empty
        ):
            zona_principal = (
                df_limpio["zona"]
                .mode()
                .iloc[0]
            )
        else:
            zona_principal = (
                "No determinada"
            )

        return {
            "total_vacantes": total_vacantes,
            "salario_promedio": salario_promedio,
            "salario_mediano": salario_mediano,
            "salarios_publicados": (
                salarios_publicados
            ),
            "salarios_no_publicados": (
                salarios_no_publicados
            ),
            "tecnologia_principal": (
                tecnologia_principal
            ),
            "zona_principal": zona_principal,
        }

    def generar_resumen_ejecutivo(
        self,
        df_limpio: pd.DataFrame,
        mae: float,
        r2: float,
    ) -> str:
        """
        Genera un resumen académico de máximo
        tres párrafos.
        """

        print(
            "\n[LLM] Generando resumen "
            "ejecutivo automático..."
        )

        estadisticas = (
            self._calcular_estadisticas(
                df_limpio
            )
        )

        prompt = f"""
Actúa como un analista de datos especializado en el
mercado laboral tecnológico de Panamá.

Redacta un resumen ejecutivo académico, profesional y
directo, con un máximo de tres párrafos.

Utiliza exclusivamente los siguientes resultados:

- Vacantes analizadas:
  {estadisticas["total_vacantes"]}

- Vacantes con salario publicado:
  {estadisticas["salarios_publicados"]}

- Vacantes sin salario publicado:
  {estadisticas["salarios_no_publicados"]}

- Salario mensual promedio de las ofertas que
  publicaron salario:
  ${estadisticas["salario_promedio"]:.2f} USD

- Salario mensual mediano:
  ${estadisticas["salario_mediano"]:.2f} USD

- Categoría tecnológica más frecuente:
  {estadisticas["tecnologia_principal"]}

- Zona con mayor concentración de vacantes:
  {estadisticas["zona_principal"]}

- Error absoluto medio del modelo:
  ${mae:.2f} USD

- Coeficiente de determinación R²:
  {r2:.4f}, equivalente a {r2 * 100:.2f}%

Reglas:
1. No inventes cifras ni empresas.
2. Indica que el salario promedio se calculó solamente
   con ofertas que publicaron un salario.
3. Explica con prudencia el rendimiento del modelo.
4. No presentes los salarios no publicados como cero.
5. No uses listas; redacta párrafos completos.
"""

        respuesta = self.llm.invoke(
            prompt
        )

        return self._obtener_contenido(
            respuesta
        )

    def consulta_lenguaje_natural(
        self,
        df_limpio: pd.DataFrame,
        pregunta_usuario: str,
    ) -> str:
        """
        Responde preguntas utilizando un resumen
        estadístico verificable del DataFrame.

        Esta implementación no ejecuta código generado
        automáticamente por el LLM.
        """

        estadisticas = (
            self._calcular_estadisticas(
                df_limpio
            )
        )

        resumen_tecnologias = ""

        if "tecnologia" in df_limpio.columns:
            resumen_tecnologias = (
                df_limpio["tecnologia"]
                .value_counts()
                .head(10)
                .to_string()
            )

        resumen_zonas = ""

        if "zona" in df_limpio.columns:
            resumen_zonas = (
                df_limpio["zona"]
                .value_counts()
                .head(10)
                .to_string()
            )

        prompt = f"""
Eres un analista de datos del mercado laboral
tecnológico de Panamá.

Pregunta:
{pregunta_usuario}

Información verificada:
- Total de vacantes:
  {estadisticas["total_vacantes"]}
- Salario promedio publicado:
  ${estadisticas["salario_promedio"]:.2f}
- Salario mediano publicado:
  ${estadisticas["salario_mediano"]:.2f}
- Vacantes con salario:
  {estadisticas["salarios_publicados"]}
- Vacantes sin salario:
  {estadisticas["salarios_no_publicados"]}

Frecuencias por tecnología:
{resumen_tecnologias}

Frecuencias por zona:
{resumen_zonas}

Responde únicamente con base en esta información.
Cuando los datos no permitan responder, indícalo
claramente.
"""

        respuesta = self.llm.invoke(
            prompt
        )

        return self._obtener_contenido(
            respuesta
        )