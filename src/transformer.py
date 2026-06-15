import pandas as pd
import json

class DataTransformer:
    """Clase encargada de limpiar, transformar y enriquecer las vacantes (Módulo de Transformación)."""

    def __init__(self):
        # Catálogo para mapear habilidades específicas según palabras clave en el texto
        self.catalogo_habilidades = {
            "python": ["Python", "Pandas", "Scikit-Learn", "Data Science"],
            "java": ["Java", "Spring Boot", "Maven", "Backend"],
            "react": ["React", "JavaScript", "HTML/CSS", "Frontend"],
            "node.js": ["Node.js", "Express", "JavaScript", "Backend"],
            "sql": ["SQL", "PostgreSQL", "Database"],
            "aws": ["AWS", "Cloud Computing", "DevOps"],
            "docker": ["Docker", "Containers", "DevOps"],
            "angular": ["Angular", "TypeScript", "Frontend"],
            "typescript": ["TypeScript", "JavaScript", "Frontend"]
        }

    def procesar_con_llm_simulado(self, descripcion_cruda: str) -> dict:
        """
        Simula la extracción estructurada que haría un LLM a partir de un texto plano.
        Identifica habilidades y estima el salario base según el perfil detectado.
        """
        descripcion_lower = descripcion_cruda.lower()
        habilidades_detectadas = []
        
        # Simulación de extracción de entidades (Habilidades)
        for clave, lista_hab in self.catalogo_habilidades.items():
            if clave in descripcion_lower:
                habilidades_detectadas.extend(lista_hab)
                
        # Asegurar que no haya duplicados en las habilidades extraídas
        habilidades_detectadas = list(set(habilidades_detectadas)) if habilidades_detectadas else ["General IT"]

        # Simulación de extracción de variables numéricas (Salarios) y categorías (Experiencia)
        nivel_experiencia = "No especificado"
        if "junior" in descripcion_lower:
            nivel_experiencia = "Junior"
        elif "intermediate" in descripcion_lower or "pleno" in descripcion_lower:
            nivel_experiencia = "Intermediate"
        elif "senior" in descripcion_lower:
            nivel_experiencia = "Senior"

        return {
            "habilidades_extraidas": habilidades_detectadas,
            "nivel_experiencia": nivel_experiencia
        }

    def transformar_y_cruzar(self, ofertas_crudas: list, df_salarios: pd.DataFrame) -> pd.DataFrame:
        """Transforma las fuentes independientes, extrae variables con IA y genera el dataset final."""
        registros_procesados = []

        for oferta in ofertas_crudas:
            # 1. Enriquecimiento con la extracción del "LLM"
            meta_ia = self.procesar_con_llm_simulado(oferta["html_descripcion_cruda"])
            
            # 2. Encontrar la tecnología principal para cruzar con la Fuente 2
            tech_principal = "SQL" # Valor por defecto
            for tech in df_salarios["tecnologia_clave"]:
                if tech.lower() in oferta["titulo_puesto"].lower():
                    tech_principal = tech
                    break
            
            # Obtener el salario base de referencia de la Fuente 2
            datos_referencia = df_salarios[df_salarios["tecnologia_clave"] == tech_principal].iloc[0]
            salario_base = datos_referencia["salario_base_promedio"]
            region = datos_referencia["region_cobertura"]

            # Ajustar el salario de forma predictiva según el nivel de experiencia extraído por el LLM
            if meta_ia["nivel_experiencia"] == "Junior":
                salario_calculado = salario_base * 0.75
            elif meta_ia["nivel_experiencia"] == "Senior":
                salario_calculado = salario_base * 1.40
            else:
                salario_calculado = salario_base

            # Consolidar toda la información estructurada
            registro = {
                "id_vacante": oferta["id_vacante"],
                "titulo_puesto": oferta["titulo_puesto"],
                "nivel_experiencia": meta_ia["nivel_experiencia"],
                "habilidades": ", ".join(meta_ia["habilidades_extraidas"]),
                "salario_estimado": round(salario_calculado, 2),
                "region": region,
                "fecha_publicacion": oferta["fecha_extraccion"]
            }
            registros_procesados.append(registro)

        return pd.DataFrame(registros_procesados)