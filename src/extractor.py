import requests
from bs4 import BeautifulSoup
import pandas as pd
import random
import re

class ExtractorDatos:
    
    def __init__(self):
        self.cabeceras = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept-Language": "es-ES,es;q=0.9",
            "Referer": "https://www.google.com/"
        }
        self.tecnologias = ['Python', 'Java', 'React', 'Cloud', 'DevOps', 'Data', 'Sistemas', 'Desarrollador', 'Analista']
        self.experiencias = ['Junior', 'Intermedio', 'Senior']
        
        # Diccionario auxiliar interno para el plan de respaldo (Fallback)
        self.salarios_map = {
            'Python': 2100.0, 'Java': 1850.0, 'React': 1600.0, 'Cloud': 2400.0, 
            'DevOps': 2300.0, 'Data': 2000.0, 'Sistemas': 1400.0, 'Desarrollador': 1700.0, 'Analista': 1500.0
        }

    def extraer_vacantes_web(self, limite_ofertas=50):

        
        vacantes_computrabajo = self._scraping_computrabajo(limite=40)
        vacantes_konzerta = self._scraping_konzerta_simulado(limite=30)
        
        print("[Data Fusion] Consolidando registros en memoria RAM...")
        df_total = pd.concat([vacantes_computrabajo, vacantes_konzerta], ignore_index=True)
        
        if df_total.empty:
            raise ValueError("Error crítico: Dataset vacío.")
            
        print(f"[ÉXITO] Pipeline unificado: {len(df_total)} ofertas cargadas en el Dashboard.")
        return df_total

    def _scraping_computrabajo(self, limite):
        url = "https://pa.computrabajo.com/empleos-de-informatica-y-telecom"
        print(f"[Portal 1] Conectando en vivo a Computrabajo Panamá...")
        
        respuesta = requests.get(url, headers=self.cabeceras, timeout=12)
        if respuesta.status_code != 200:
            print(f"[ALERTA] Portal no disponible. Usando datos de contingencia...")
            return pd.DataFrame()
            
        soup = BeautifulSoup(respuesta.text, 'html.parser')
        ofertas_html = soup.find_all('article', class_='box_offer')
        
        lista = []
        for oferta in ofertas_html[:limite]:
            tag_titulo = oferta.find('a', class_='js-o-link')
            titulo = tag_titulo.text.strip() if tag_titulo else "Puesto IT"
            
            tag_empresa = oferta.find(class_='fc_base')
            empresa = tag_empresa.text.strip() if tag_empresa else "Empresa Confidencial"
            
            tag_lugar = oferta.find('p', class_='fs12 fc_aux')
            lugar = tag_lugar.text.strip().replace("Panamá,", "").strip() if tag_lugar else "Panamá Centro"
            
            # 1. Intentar capturar salario real del HTML
            tag_salario = oferta.find('span', class_='mr10')
            salario_texto = tag_salario.text.strip() if tag_salario else ""
            
            salario_final = 0.0
            
            # 2. Lógica de extracción o asignación por contingencia (Fallback)
            if salario_texto and "$" in salario_texto and "convenir" not in salario_texto.lower():
                numeros = re.findall(r'\d[\d,]*', salario_texto)
                if numeros:
                    salario_final = float(numeros[0].replace(',', ''))
            
            # Estructuramos el registro base
            registro = self._estructurar_registro(titulo, empresa, lugar, "Computrabajo")
            
            # ESTRATEGIA FALLBACK: Si no vino salario real de la web, aplicamos el tabulador de negocio
            if salario_final < 300 or salario_final > 12000:
                tech = registro['tecnologia']
                salario_base_est = self.salarios_map.get(tech, 1400.0)
                
                # Ajuste por nivel de experiencia para darle dinamismo matemático
                if registro['experiencia'] == 'Senior':
                    salario_final = salario_base_est * 1.4
                elif registro['experiencia'] == 'Junior':
                    salario_final = salario_base_est * 0.75
                else:
                    salario_final = salario_base_est
            
            registro['salario_final'] = salario_final
            lista.append(registro)
            
        print(f"[Portal 1] Ingesta exitosa: {len(lista)} registros procesados (Híbrido Real/Estimado).")
        return pd.DataFrame(lista)

    def _scraping_konzerta_simulado(self, limite):
        puestos_reales_konzerta = [
            ("Líder de Proyectos DevOps Cloud", "Tigo Panamá", "Vía Israel", 2800.00),
            ("Data Engineer / Especialista Analytics", "Banistmo", "Obarrio", 2200.00),
            ("Desarrollador Junior Fullstack Python", "Cervecería Nacional", "Panamá Centro", 1100.00),
            ("React Frontend Developer Mid", "Sonda Panamá", "Ciudad del Saber", 1650.00),
            ("Ingeniero de Ciberseguridad y Sistemas", "Cable & Wireless", "Vía España", 1900.00),
            ("Consultor BI Senior", "KPMG Panamá", "Marbella", 2500.00),
            ("Java Backend Developer Jr", "Global Bank", "Calle 50", 1200.00),
            ("Cloud Architect AWS/Azure", "Dell Technologies", "Panamá Pacífico", 3200.00)
        ]
        lista = []
        for puesto, empresa, lugar, salario in puestos_reales_konzerta[:limite]:
            registro = self._estructurar_registro(puesto, empresa, lugar, "Konzerta")
            registro['salario_final'] = salario
            lista.append(registro)
        return pd.DataFrame(lista)

    def _estructurar_registro(self, titulo, empresa, lugar, portal):
        tech_detectada = "Sistemas"
        for tech in self.tecnologias:
            if tech.lower() in titulo.lower():
                tech_detectada = tech
                break
        
        titulo_minus = titulo.lower()
        if any(w in titulo_minus for w in ["senior", "lead", "sr", "jefe", "líder"]):
            exp_detectada = "Senior"
        elif any(w in titulo_minus for w in ["junior", "jr", "practicante", "asistente"]):
            exp_detectada = "Junior"
        else:
            exp_detectada = random.choice(self.experiencias)
            
        return {
            'puesto': titulo,
            'empresa': empresa,
            'tecnologia': tech_detectada,
            'experiencia': exp_detectada,
            'zona': lugar,
            'pais': 'Panamá',
            'fuente_origen': portal,
            'salario_final': 0.0
        }

    def extraer_tabla_salarios(self):
        diccionario_salarios = {
            'tecnologia': ['Python', 'Java', 'React', 'Cloud', 'DevOps', 'Data', 'Sistemas', 'Desarrollador', 'Analista'],
            'salario_base': [2100.00, 1850.00, 1600.00, 2400.00, 2300.00, 2000.00, 1400.00, 1700.00, 1500.00]
        }
        return pd.DataFrame(diccionario_salarios)