import pandas as pd
import random
from datetime import datetime, timedelta

class DataExtractor:
    """Clase encargada de la ingesta del pipeline de datos (Módulo de Extracción)."""
    
    def __init__(self):
        # Tecnologías comunes en el mercado laboral de TI en Panamá
        self.tecnologias = ['Python', 'Java', 'React', 'Node.js', 'SQL', 'AWS', 'Docker', 'Angular', 'TypeScript']
        self.niveles = ['Junior', 'Intermediate', 'Senior', 'No especificado']

    def extract_source_1_web_scraped(self, num_ofertas: int = 20) -> list:
        """
        Fuente 1: Simulación de extracción automatizada (Scraping) de vacantes de portales de empleo.
        Devuelve texto no estructurado tal como se obtendría de un scraping crudo de HTML.
        """
        ofertas_crudas = []
        fecha_base = datetime.now()
        
        for i in range(num_ofertas):
            tech = random.choice(self.tecnologias)
            nivel = random.choice(self.niveles)
            dias_atras = random.randint(0, 10)
            fecha_publicacion = (fecha_base - timedelta(days=dias_atras)).strftime("%Y-%m-%d")
            
            # Texto crudo e informal simulando la descripción de la vacante en el HTML del portal
            descripcion_cruda = (
                f"Buscamos un Ingeniero de Software perfil {nivel} con experiencia sólida comprobable en "
                f"desarrollo utilizando {tech} y tecnologías en la nube. Ofrecemos estabilidad laboral, "
                f"seguro privado y un excelente ambiente en nuestras oficinas de Ciudad de Panamá."
            )
            
            oferta = {
                "id_vacante": f"VAC-2026-{i+1:03d}",
                "titulo_puesto": f"Desarrollador / Ingeniero {tech}",
                "html_descripcion_cruda": descripcion_cruda,
                "fecha_extraccion": fecha_publicacion
            }
            ofertas_crudas.append(oferta)
            
        return ofertas_crudas

    def extract_source_2_salary_matrix(self) -> pd.DataFrame:
        """
        Fuente 2: Datos de referencia y tabuladores salariales del INEC/Contraloría o mercado tecnológico en Panamá.
        Esta fuente se cruza con la primera para calibrar el análisis.
        """
        # Matriz base de salarios promedio de referencia en el mercado IT panameño
        datos_salarios = {
            "tecnologia_clave": ['Python', 'Java', 'React', 'Node.js', 'SQL', 'AWS', 'Docker', 'Angular', 'TypeScript'],
            "salario_base_promedio": [2200.00, 2100.00, 1950.00, 2000.00, 1600.00, 2600.00, 2400.00, 1900.00, 2050.00],
            "region_cobertura": ['Panamá Centro', 'Panamá Centro', 'Remoto / Panamá', 'Panamá Centro', 'Panamá Centro', 'Remoto / Panamá', 'Panamá Centro', 'Panamá Centro', 'Remoto / Panamá']
        }
        return pd.DataFrame(datos_salarios)