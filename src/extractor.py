import json
import os
import re
import time
import unicodedata
from typing import Any, Iterable, Optional
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup, Tag
from dotenv import load_dotenv


class ExtractorDatos:
    """Extrae vacantes tecnológicas reales publicadas para Panamá.

    Fuentes principales del proyecto:
    - Computrabajo Panamá.
    - Konzerta Panamá.
    - Empleos Panamá, plataforma del MITRADEL.

    El extractor no crea vacantes, empresas, ubicaciones ni salarios.
    Cuando una fuente no publica un dato, el campo permanece vacío.
    """

    URL_COMPUTRABAJO = (
        "https://pa.computrabajo.com/empleos-de-informatica-y-telecom"
    )
    URL_KONZERTA = (
        "https://www.konzerta.com/"
        "empleos-area-tecnologia-sistemas-y-telecomunicaciones.html"
    )
    URL_MITRADEL = "https://empleospanama.gob.pa/"

    COLUMNAS = [
        "puesto", "empresa", "ubicacion", "descripcion",
        "salario_texto", "fuente_origen", "url_oferta",
    ]

    PALABRAS_TECNOLOGICAS = [
        "software", "sistemas", "informatica", "tecnologia", "developer",
        "desarrollador", "programador", "frontend", "backend", "full stack",
        "python", "java", "javascript", "typescript", "react", "angular",
        "vue", "node", "php", ".net", "kotlin", "android", "ios", "mobile",
        "data", "datos", "sql", "database", "base de datos", "power bi",
        "business intelligence", "analytics", "machine learning",
        "inteligencia artificial", "cloud", "aws", "azure", "devops",
        "docker", "kubernetes", "qa", "tester", "ciberseguridad",
        "cybersecurity", "seguridad informatica", "redes", "network",
        "telecomunicaciones", "soporte tecnico", "help desk", "service desk",
        "it support", "sysadmin", "administrador de sistemas", "scrum",
        "product owner", "project manager", "arquitecto de software",
        "auditor de sistemas", "auditor it", "infraestructura tecnologica",
        "transformacion digital", "sap", "oracle", "programacion",
        "computacion", "tecnico informatico", "mesa de ayuda",
    ]

    UBICACIONES_PANAMA = [
        "panama", "ciudad de panama", "panama city", "panama oeste", "colon",
        "chiriqui", "veraguas", "cocle", "herrera", "los santos",
        "bocas del toro", "darien", "arraijan", "la chorrera",
        "san miguelito", "david", "santiago", "chitre", "aguadulce",
        "penonome", "bugaba", "tocumen", "pacora", "albrook",
        "costa del este", "obarrio", "calle 50", "via espana",
        "el dorado", "panama pacifico", "ciudad del saber", "remoto",
    ]

    def __init__(
        self,
        paginas_computrabajo: int = 5,
        paginas_konzerta: int = 5,
        paginas_mitradel: int = 5,
        pausa: float = 1.0,
        timeout: int = 30,
    ) -> None:
        load_dotenv()
        self.paginas_computrabajo = max(1, int(paginas_computrabajo))
        self.paginas_konzerta = max(1, int(paginas_konzerta))
        self.paginas_mitradel = max(1, int(paginas_mitradel))
        self.pausa = max(0.0, float(pausa))
        self.timeout = max(5, int(timeout))
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": os.getenv(
                "SCRAPER_USER_AGENT",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/150.0.0.0 Safari/537.36",
            ),
            "Accept-Language": "es-PA,es;q=0.9,en;q=0.7",
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
        })

    @staticmethod
    def _normalizar_texto(valor: Optional[Any]) -> str:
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
    def _texto_sin_tildes(cls, valor: Optional[Any]) -> str:
        texto = unicodedata.normalize("NFD", cls._normalizar_texto(valor))
        return "".join(c for c in texto if unicodedata.category(c) != "Mn").lower()

    @classmethod
    def _html_a_texto(cls, valor: Optional[Any]) -> str:
        texto = cls._normalizar_texto(valor)
        if not texto:
            return ""
        return cls._normalizar_texto(BeautifulSoup(texto, "html.parser").get_text(" ", strip=True))

    @classmethod
    def _es_tecnologica(cls, puesto: str, descripcion: str = "") -> bool:
        texto = cls._texto_sin_tildes(f"{puesto} {descripcion}")
        return any(cls._texto_sin_tildes(p) in texto for p in cls.PALABRAS_TECNOLOGICAS)

    @classmethod
    def _menciona_panama(cls, texto: str) -> bool:
        normalizado = cls._texto_sin_tildes(texto)
        return any(cls._texto_sin_tildes(u) in normalizado for u in cls.UBICACIONES_PANAMA)


    @staticmethod
    def _limpiar_titulo(titulo: str) -> str:
        """Elimina textos de interfaz que no forman parte del cargo."""
        titulo = ExtractorDatos._normalizar_texto(titulo)
        if not titulo:
            return ""
        patrones = [
            r"\bPostulado\b", r"\bVista\b", r"\bPostular\b",
            r"\bGuardar en Mis favoritos\b", r"\bDenunciar empleo\b",
            r"\bOcultar oferta\b", r"\bOferta oculta\b",
            r"\bMostrar oferta\b", r"\bPostulación rápida\b",
            r"^(?:Publicado|Actualizado)\s+(?:hace\s+[^|]+|ayer|hoy)\s+",
        ]
        for patron in patrones:
            titulo = re.sub(patron, " ", titulo, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", titulo).strip(" -|")

    @staticmethod
    def _extraer_salario_texto(texto: str) -> str:
        """Extrae salarios completos sin recortar miles.

        Evita errores como convertir "1,100.00 $" en "100.00 $"
        o "3,000.00 $" en "000.00 $".
        """
        texto = str(texto or "")
        moneda = r"(?:B/\.?|USD|US\$|\$)"
        numero = r"(?:\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d{3,6}(?:[.,]\d{1,2})?)"
        patrones = [
            rf"(?<![\d.,]){moneda}\s*{numero}\s*(?:-|a|hasta)\s*{moneda}?\s*{numero}(?![\d.,])",
            rf"(?<![\d.,]){numero}\s*(?:-|a|hasta)\s*{numero}\s*{moneda}(?![\d.,])",
            rf"(?<![\d.,]){moneda}\s*{numero}(?![\d.,])",
            rf"(?<![\d.,]){numero}\s*{moneda}(?![\d.,])",
        ]
        for patron in patrones:
            m = re.search(patron, texto, flags=re.IGNORECASE)
            if m:
                return re.sub(r"\s+", " ", m.group(0)).strip()
        return ""

    def _get_soup(self, url: str) -> Optional[BeautifulSoup]:
        try:
            respuesta = self.session.get(url, timeout=self.timeout)
            respuesta.raise_for_status()
            return BeautifulSoup(respuesta.text, "html.parser")
        except requests.RequestException as error:
            print(f"[ALERTA] No se pudo consultar {url}: {error}")
            return None

    @staticmethod
    def _primer_texto(elemento: Tag, selectores: Iterable[str]) -> str:
        for selector in selectores:
            nodo = elemento.select_one(selector)
            if nodo:
                texto = nodo.get_text(" ", strip=True)
                if texto:
                    return texto
        return ""

    @staticmethod
    def _primer_enlace(elemento: Tag, base_url: str) -> str:
        enlace = elemento.select_one("a[href]")
        return urljoin(base_url, enlace.get("href", "")) if enlace else ""

    @classmethod
    def _registro_valido(cls, registro: dict) -> bool:
        puesto = cls._normalizar_texto(registro.get("puesto"))
        if not puesto:
            return False

        puesto_norm = cls._texto_sin_tildes(puesto)
        exclusiones = [
            "electrico con licencia", "electricidad residencial",
            "instalacion de tuberia", "chapisteria", "mecanica automotriz",
            "ingenieria civil", "arquitectura",
        ]
        if any(x in puesto_norm for x in exclusiones):
            return False

        if not cls._es_tecnologica(puesto, registro.get("descripcion", "")):
            return False

        ubicacion = f"{registro.get('ubicacion','')} {registro.get('descripcion','')}"
        return cls._menciona_panama(ubicacion) or registro.get("fuente_origen") in {
            "Computrabajo", "Konzerta", "MITRADEL - Empleos Panamá"
        }

    @classmethod
    def _desde_jsonld(cls, soup: BeautifulSoup, fuente: str, base_url: str) -> list[dict]:
        registros: list[dict] = []

        def recorrer(obj: Any) -> None:
            if isinstance(obj, list):
                for item in obj:
                    recorrer(item)
                return
            if not isinstance(obj, dict):
                return
            tipo = obj.get("@type")
            if isinstance(tipo, list):
                es_job = "JobPosting" in tipo
            else:
                es_job = tipo == "JobPosting"
            if es_job:
                org = obj.get("hiringOrganization") or {}
                if isinstance(org, str):
                    empresa = org
                else:
                    empresa = org.get("name", "")
                loc = obj.get("jobLocation") or obj.get("applicantLocationRequirements") or {}
                ubicaciones = []
                if not isinstance(loc, list):
                    loc = [loc]
                for item in loc:
                    if not isinstance(item, dict):
                        continue
                    direccion = item.get("address", item)
                    if isinstance(direccion, str):
                        ubicaciones.append(direccion)
                    elif isinstance(direccion, dict):
                        partes = [direccion.get(k, "") for k in ("addressLocality", "addressRegion", "addressCountry")]
                        ubicaciones.append(", ".join(p for p in partes if p))
                salario = obj.get("baseSalary", "")
                salario_texto = ""
                if isinstance(salario, dict):
                    moneda = salario.get("currency", "")
                    valor = salario.get("value", "")
                    if isinstance(valor, dict):
                        minimo = valor.get("minValue")
                        maximo = valor.get("maxValue")
                        unidad = valor.get("unitText", "")
                        if minimo is not None and maximo is not None:
                            salario_texto = f"{moneda} {minimo} - {maximo} {unidad}".strip()
                        elif valor.get("value") is not None:
                            salario_texto = f"{moneda} {valor.get('value')} {unidad}".strip()
                descripcion = cls._html_a_texto(obj.get("description", ""))
                registro = {
                    "puesto": cls._limpiar_titulo(obj.get("title") or obj.get("name")),
                    "empresa": cls._normalizar_texto(empresa),
                    "ubicacion": cls._normalizar_texto("; ".join(ubicaciones)),
                    "descripcion": descripcion,
                    "salario_texto": cls._normalizar_texto(salario_texto) or cls._extraer_salario_texto(descripcion),
                    "fuente_origen": fuente,
                    "url_oferta": cls._normalizar_texto(obj.get("url") or base_url),
                }
                if cls._registro_valido(registro):
                    registros.append(registro)
            for value in obj.values():
                if isinstance(value, (dict, list)):
                    recorrer(value)

        for script in soup.select('script[type="application/ld+json"]'):
            try:
                recorrer(json.loads(script.string or script.get_text()))
            except (json.JSONDecodeError, TypeError):
                continue
        return registros

    @classmethod
    def _inferir_ubicacion_desde_texto(cls, texto: str) -> str:
        partes = [cls._normalizar_texto(p) for p in str(texto or "").split("|")]
        for parte in partes:
            if cls._menciona_panama(parte) and len(parte) <= 120:
                return parte
        return ""

    def _extraer_tarjetas(
        self,
        soup: BeautifulSoup,
        fuente: str,
        base_url: str,
        selectores_tarjeta: list[str],
        selectores_puesto: list[str],
        selectores_empresa: list[str],
        selectores_ubicacion: list[str],
    ) -> list[dict]:
        tarjetas: list[Tag] = []
        for selector in selectores_tarjeta:
            candidatas = soup.select(selector)
            if candidatas:
                tarjetas = candidatas
                break
        registros = []
        for tarjeta in tarjetas:
            descripcion = self._normalizar_texto(tarjeta.get_text(" | ", strip=True))
            puesto = self._normalizar_texto(self._primer_texto(tarjeta, selectores_puesto))
            empresa = self._normalizar_texto(self._primer_texto(tarjeta, selectores_empresa))
            ubicacion = self._normalizar_texto(self._primer_texto(tarjeta, selectores_ubicacion))
            if not ubicacion or self._texto_sin_tildes(ubicacion) == self._texto_sin_tildes(empresa):
                ubicacion = self._inferir_ubicacion_desde_texto(descripcion)
            registro = {
                "puesto": self._limpiar_titulo(puesto),
                "empresa": empresa,
                "ubicacion": ubicacion,
                "descripcion": descripcion,
                "salario_texto": self._extraer_salario_texto(descripcion),
                "fuente_origen": fuente,
                "url_oferta": self._primer_enlace(tarjeta, base_url),
            }
            if self._registro_valido(registro):
                registros.append(registro)
        return registros

    @staticmethod
    def _deduplicar(registros: list[dict]) -> list[dict]:
        vistos = set()
        salida = []
        for registro in registros:
            clave = "|".join([
                ExtractorDatos._texto_sin_tildes(registro.get("puesto")),
                ExtractorDatos._texto_sin_tildes(registro.get("empresa")),
                ExtractorDatos._texto_sin_tildes(registro.get("ubicacion")),
                ExtractorDatos._texto_sin_tildes(registro.get("url_oferta")),
            ])
            if clave in vistos:
                continue
            vistos.add(clave)
            salida.append(registro)
        return salida

    def _extraer_computrabajo(self) -> pd.DataFrame:
        print("[Fuente 1] Computrabajo Panamá")
        registros = []
        for pagina in range(1, self.paginas_computrabajo + 1):
            url = self.URL_COMPUTRABAJO if pagina == 1 else f"{self.URL_COMPUTRABAJO}?p={pagina}"
            soup = self._get_soup(url)
            if soup is None:
                continue
            pagina_registros = self._desde_jsonld(soup, "Computrabajo", url)
            if not pagina_registros:
                pagina_registros = self._extraer_tarjetas(
                    soup, "Computrabajo", "https://pa.computrabajo.com",
                    ["article.box_offer", "article[data-id]", ".box_offer", "article"],
                    ["h1", "h2", "h3", ".fs18", "[class*='title']"],
                    ["[class*='company']", "[class*='business']", ".fs16"],
                    ["[class*='location']", "[class*='place']", "p.fs16"],
                )
            print(f"[Computrabajo] Página {pagina}: {len(pagina_registros)} vacantes válidas")
            registros.extend(pagina_registros)
            if self.pausa: time.sleep(self.pausa)
        return pd.DataFrame(self._deduplicar(registros), columns=self.COLUMNAS)

    def _extraer_konzerta(self) -> pd.DataFrame:
        print("[Fuente 2] Konzerta Panamá")
        registros: list[dict] = []
        urls_vistas: set[str] = set()

        for pagina in range(1, self.paginas_konzerta + 1):
            url = self.URL_KONZERTA if pagina == 1 else f"{self.URL_KONZERTA}?page={pagina}"
            soup = self._get_soup(url)
            if soup is None:
                continue

            enlaces_detalle = []
            for enlace in soup.select('a[href*="/empleos/"]'):
                href = urljoin("https://www.konzerta.com", enlace.get("href", ""))
                if not re.search(r"/empleos/.+-\d+\.html(?:$|\?)", href):
                    continue
                if href in urls_vistas:
                    continue
                urls_vistas.add(href)
                enlaces_detalle.append(href)

            pagina_registros: list[dict] = []
            for detalle_url in enlaces_detalle[:25]:
                detalle = self._get_soup(detalle_url)
                if detalle is None:
                    continue

                encontrados = self._desde_jsonld(detalle, "Konzerta", detalle_url)
                if encontrados:
                    pagina_registros.extend(encontrados)
                    if self.pausa:
                        time.sleep(self.pausa)
                    continue

                puesto = self._limpiar_titulo(self._primer_texto(detalle, ["h1"]))
                empresa = self._primer_texto(
                    detalle,
                    [
                        "a[href*='/empresas/']",
                        "[data-testid*='company']",
                        "[class*='company']", "[class*='Company']",
                    ],
                )
                ubicacion = self._primer_texto(
                    detalle,
                    [
                        "a[href*='empleos-en-ciudad']",
                        "a[href*='empleos-en-panama']",
                        "[data-testid*='location']",
                        "[class*='location']", "[class*='Location']",
                    ],
                )
                descripcion = self._normalizar_texto(detalle.get_text(" | ", strip=True))
                if not ubicacion:
                    ubicacion = self._inferir_ubicacion_desde_texto(descripcion)

                registro = {
                    "puesto": puesto,
                    "empresa": self._normalizar_texto(empresa),
                    "ubicacion": self._normalizar_texto(ubicacion),
                    "descripcion": descripcion,
                    "salario_texto": self._extraer_salario_texto(descripcion),
                    "fuente_origen": "Konzerta",
                    "url_oferta": detalle_url,
                }
                if self._registro_valido(registro):
                    pagina_registros.append(registro)
                if self.pausa:
                    time.sleep(self.pausa)

            print(f"[Konzerta] Página {pagina}: {len(pagina_registros)} vacantes válidas")
            registros.extend(pagina_registros)

        return pd.DataFrame(self._deduplicar(registros), columns=self.COLUMNAS)

    def _extraer_mitradel(self) -> pd.DataFrame:
        print("[Fuente 3] MITRADEL - Empleos Panamá")
        registros = []

        # La ruta antigua /lista-de-empleos/ fue retirada. La portada vigente
        # publica enlaces de detalle con el patrón /wpverinfo?...
        soup = self._get_soup(self.URL_MITRADEL)
        if soup is None:
            return pd.DataFrame(columns=self.COLUMNAS)

        enlaces = {
            urljoin(self.URL_MITRADEL, a.get("href", ""))
            for a in soup.select('a[href*="wpverinfo"]')
            if a.get("href")
        }

        if not enlaces:
            print(
                "[MITRADEL] La portada no expuso vacantes en el HTML inicial; "
                "el portal las carga dinámicamente. No se inventaron registros."
            )
            return pd.DataFrame(columns=self.COLUMNAS)

        limite = self.paginas_mitradel * 20
        for url in list(enlaces)[:limite]:
            detalle = self._get_soup(url)
            if detalle is None:
                continue

            texto = self._normalizar_texto(detalle.get_text(" | ", strip=True))
            puesto = self._primer_texto(
                detalle,
                [
                    "h1", "h2", "h3",
                    "[class*='vacante']", "[class*='title']",
                    "[class*='puesto']",
                ],
            )
            empresa = self._primer_texto(
                detalle,
                ["[class*='empresa']", "[class*='company']", "[class*='nombre']"],
            )
            ubicacion = self._primer_texto(
                detalle,
                ["[class*='ubicacion']", "[class*='location']", "[class*='provincia']"],
            )

            registro = {
                "puesto": self._limpiar_titulo(puesto),
                "empresa": self._normalizar_texto(empresa),
                "ubicacion": self._normalizar_texto(ubicacion),
                "descripcion": texto,
                "salario_texto": self._extraer_salario_texto(texto),
                "fuente_origen": "MITRADEL - Empleos Panamá",
                "url_oferta": url,
            }
            if self._registro_valido(registro):
                registros.append(registro)
            if self.pausa:
                time.sleep(self.pausa)

        registros = self._deduplicar(registros)
        print(f"[MITRADEL] Vacantes válidas: {len(registros)}")
        return pd.DataFrame(registros, columns=self.COLUMNAS)

    def _limpiar_final(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=self.COLUMNAS)
        df = df.copy()
        for columna in self.COLUMNAS:
            if columna not in df.columns:
                df[columna] = ""
            df[columna] = df[columna].fillna("").map(self._normalizar_texto)
        df = df[df["puesto"].ne("")].copy()
        df = df[df.apply(lambda f: self._es_tecnologica(f["puesto"], f["descripcion"]), axis=1)]
        clave = df.apply(lambda f: "|".join([
            self._texto_sin_tildes(f["puesto"]), self._texto_sin_tildes(f["empresa"]),
            self._texto_sin_tildes(f["ubicacion"]), self._texto_sin_tildes(f["url_oferta"]),
        ]), axis=1)
        return df.loc[~clave.duplicated(), self.COLUMNAS].reset_index(drop=True)

    def extraer_vacantes_web(self) -> pd.DataFrame:
        print("[Data Ingestion] Extracción multifuente de vacantes reales de Panamá")
        dataframes = [
            self._extraer_computrabajo(),
            self._extraer_konzerta(),
            self._extraer_mitradel(),
        ]
        validos = [df for df in dataframes if not df.empty]
        if not validos:
            print("[ALERTA] Las fuentes no devolvieron vacantes válidas")
            return pd.DataFrame(columns=self.COLUMNAS)
        resultado = self._limpiar_final(pd.concat(validos, ignore_index=True))
        print(f"[ÉXITO] Total consolidado: {len(resultado)} vacantes reales")
        if not resultado.empty:
            print(resultado["fuente_origen"].value_counts().to_string())
        return resultado


if __name__ == "__main__":
    df = ExtractorDatos().extraer_vacantes_web()
    print(df[["puesto", "empresa", "ubicacion", "salario_texto", "fuente_origen"]].head(30).to_string(index=False))