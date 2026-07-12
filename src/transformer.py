import re
import unicodedata
from typing import Optional

import pandas as pd


class TransformadorDatos:
    """Limpia y clasifica vacantes sin completar datos ausentes artificialmente."""

    def __init__(self) -> None:
        self.columnas_finales = [
            "puesto", "empresa", "ubicacion", "descripcion", "url_oferta",
            "tecnologia", "experiencia", "zona", "pais", "fuente_origen",
            "salario_texto", "salario_final", "tipo_salario",
        ]

    @staticmethod
    def _limpiar_texto(valor) -> str:
        if valor is None:
            return ""
        try:
            if pd.isna(valor):
                return ""
        except (TypeError, ValueError):
            pass
        texto = unicodedata.normalize("NFKC", str(valor))
        return re.sub(r"\s+", " ", texto).strip()

    @classmethod
    def _texto_sin_tildes(cls, texto: str) -> str:
        normalizado = unicodedata.normalize("NFD", cls._limpiar_texto(texto))
        return "".join(c for c in normalizado if unicodedata.category(c) != "Mn").lower()

    @staticmethod
    def _numero_salario(texto: str) -> list[float]:
        numeros = []
        for bruto in re.findall(r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d{3,6}(?:[.,]\d{1,2})?", texto):
            limpio = bruto.strip()
            if "," in limpio and "." in limpio:
                if limpio.rfind(",") > limpio.rfind("."):
                    limpio = limpio.replace(".", "").replace(",", ".")
                else:
                    limpio = limpio.replace(",", "")
            elif "," in limpio:
                partes = limpio.split(",")
                limpio = "".join(partes) if len(partes[-1]) == 3 else limpio.replace(",", ".")
            try:
                numeros.append(float(limpio))
            except ValueError:
                continue
        return numeros

    def _extraer_salario(self, salario_texto, descripcion) -> Optional[float]:
        salario = self._limpiar_texto(salario_texto)
        if not salario:
            # Solo buscar en descripción cuando aparece símbolo o moneda explícita.
            descripcion_limpia = self._limpiar_texto(descripcion)
            if not re.search(r"(?:B/\.?|USD|US\$|\$)", descripcion_limpia, re.I):
                return None
            salario = descripcion_limpia
        numeros = [n for n in self._numero_salario(salario) if 400 <= n <= 15000]
        if not numeros:
            return None
        # Cuando la oferta publica un rango, se usa su punto medio como variable analítica.
        return sum(numeros[:2]) / min(len(numeros), 2)

    def _clasificar_tecnologia(self, puesto: str, descripcion: str) -> str:
        texto = self._texto_sin_tildes(f"{puesto} {descripcion}")
        categorias = {
            "Desarrollo": ["desarrollador", "developer", "programador", "software engineer", "full stack", "frontend", "backend", "java", "python", "javascript", ".net", "php", "mobile", "android", "kotlin"],
            "Data": ["data", "datos", "business intelligence", "power bi", "sql", "base de datos", "database", "analytics"],
            "Ciberseguridad": ["ciberseguridad", "cybersecurity", "seguridad informatica", "soc"],
            "Redes y Telecomunicaciones": ["redes", "network", "telecomunicaciones", "cisco", "conectividad", "cableado"],
            "Cloud y DevOps": ["cloud", "aws", "azure", "devops", "docker", "kubernetes", "ci/cd"],
            "QA y Pruebas": ["quality assurance", "qa", "tester", "testing", "pruebas de software"],
            "Soporte e Infraestructura": ["soporte", "help desk", "service desk", "mesa de ayuda", "infraestructura", "tecnico informatico", "mantenimiento de equipos"],
            "Gestión TI": ["project manager", "gerente de tecnologia", "coordinador de proyecto", "jefe de tecnologia", "scrum master", "product owner", "auditor de sistemas"],
        }
        for categoria, palabras in categorias.items():
            if any(p in texto for p in palabras):
                return categoria
        return "Otros IT"

    def _clasificar_experiencia(self, puesto: str, descripcion: str) -> str:
        texto = self._texto_sin_tildes(f"{puesto} {descripcion}")
        if any(p in texto for p in ["senior", "sr.", "gerente", "director", "jefe", "lider", "lead", "manager", "arquitecto", "5 anos", "6 anos", "7 anos"]):
            return "Senior"
        if any(p in texto for p in ["junior", "jr.", "practicante", "pasante", "trainee", "sin experiencia", "1 ano"]):
            return "Junior"
        return "Intermedio"

    def _normalizar_zona(self, ubicacion: str, descripcion: str) -> str:
        texto = self._texto_sin_tildes(f"{ubicacion} {descripcion}")
        zonas = {
            "Remoto": ["remoto", "remote", "teletrabajo", "home office"],
            "Ciudad de Panamá": ["ciudad de panama", "panama, panama", "panama city", "distrito de panama"],
            "Panamá Oeste": ["panama oeste"], "Colón": ["colon"],
            "Arraiján": ["arraijan"], "La Chorrera": ["chorrera"],
            "Veraguas": ["veraguas", "santiago"], "Chiriquí": ["chiriqui", "david", "bugaba"],
            "Coclé": ["cocle", "penonome", "aguadulce"], "Herrera": ["herrera", "chitre"],
            "Los Santos": ["los santos"], "Bocas del Toro": ["bocas del toro"], "Darién": ["darien"],
            "San Miguelito": ["san miguelito"], "Panamá Pacífico": ["panama pacifico"],
            "Costa del Este": ["costa del este"], "Obarrio": ["obarrio"],
        }
        for zona, palabras in zonas.items():
            if any(p in texto for p in palabras):
                return zona
        return "No especificada"

    def transformar_y_cruzar(self, df_vacantes: pd.DataFrame, df_secundario: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        print("[Transformador] Iniciando normalización y limpieza")
        if df_vacantes is None or df_vacantes.empty:
            return pd.DataFrame(columns=self.columnas_finales)
        dataframes = [df_vacantes.copy()]
        if df_secundario is not None and not df_secundario.empty:
            dataframes.append(df_secundario.copy())
        df = pd.concat(dataframes, ignore_index=True)
        for columna in ["puesto", "empresa", "ubicacion", "descripcion", "salario_texto", "fuente_origen", "url_oferta"]:
            if columna not in df.columns:
                df[columna] = ""
            df[columna] = df[columna].map(self._limpiar_texto)
        df = df[df["puesto"].ne("")].copy()
        df["tecnologia"] = df.apply(lambda f: self._clasificar_tecnologia(f["puesto"], f["descripcion"]), axis=1)
        df["experiencia"] = df.apply(lambda f: self._clasificar_experiencia(f["puesto"], f["descripcion"]), axis=1)
        df["zona"] = df.apply(lambda f: self._normalizar_zona(f["ubicacion"], f["descripcion"]), axis=1)
        df["pais"] = "Panamá"
        df["salario_final"] = df.apply(lambda f: self._extraer_salario(f["salario_texto"], f["descripcion"]), axis=1)
        df["salario_final"] = pd.to_numeric(df["salario_final"], errors="coerce")
        df["tipo_salario"] = df["salario_final"].notna().map({True: "Real", False: "No publicado"})
        clave = df.apply(lambda f: "|".join([self._texto_sin_tildes(f["puesto"]), self._texto_sin_tildes(f["empresa"]), self._texto_sin_tildes(f["ubicacion"]), self._texto_sin_tildes(f["url_oferta"])]), axis=1)
        df = df.loc[~clave.duplicated(), self.columnas_finales].reset_index(drop=True)
        print(f"[Transformador] {len(df)} filas listas para analítica")
        return df
