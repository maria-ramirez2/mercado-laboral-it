import pandas as pd

class TransformadorDatos:
    
    def __init__(self):
        pass
        
    def transformar_y_cruzar(self, df_vacantes, df_salarios):
        print("[Transformador] Iniciando fase de normalización y limpieza...")
        
        # AJUSTE ANTI-NONETYPE: Si por algún motivo el extractor envía un None, lo convertimos en tabla vacía
        if df_vacantes is None:
            print("[ALERTA TRANSFORMADOR] Se detectó un objeto NoneType en las vacantes. Corrigiendo...")
            df_vacantes = pd.DataFrame(columns=['puesto', 'empresa', 'tecnologia', 'experiencia', 'zona', 'pais', 'fuente_origen', 'salario_final'])
            
        if df_salarios is None:
            df_salarios = pd.DataFrame(columns=['tecnologia', 'salario_base'])

        # Ahora la validación de .empty nunca fallará
        if df_vacantes.empty:
            print("[ALERTA TRANSFORMADOR] El set de vacantes web llegó vacío.")
            return df_vacantes

        # Asegurar que las columnas clave existan y no tengan nulos
        df_vacantes['tecnologia'] = df_vacantes['tecnologia'].fillna('Sistemas')
        df_vacantes['experiencia'] = df_vacantes['experiencia'].fillna('Intermedio')
        df_vacantes['salario_final'] = df_vacantes['salario_final'].fillna(0.0)
        
        # Forzar tipos de datos correctos antes de ir al modelo de Machine Learning
        df_vacantes['salario_final'] = df_vacantes['salario_final'].astype(float)
        
        print(f"[Transformador] Procesamiento finalizado. {len(df_vacantes)} filas listas para analítica.")
        return df_vacantes