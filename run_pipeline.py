import os
import pandas as pd
from src.extractor import ExtractorDatos
from src.transformer import TransformadorDatos
from src.model import PredictorMercado

def main():
    
    # 1. Instanciación de los componentes modulares
    extractor = ExtractorDatos()
    transformador = TransformadorDatos()
    predictor = PredictorMercado()
    
    # 2. Fase de Ingesta y Extracción (Aseguramos llamar al método correcto)
    print("\n[PASO 1] Iniciando extracción desde la plataforma web...")
    vacantes_crudas = extractor.extraer_vacantes_web()
    tabla_salarios = extractor.extraer_tabla_salarios()
    
    # 3. Fase de Transformación y Limpieza
    print("\n[PASO 2] Transfiriendo datos a la capa de normalización...")
    df_limpio = transformador.transformar_y_cruzar(vacantes_crudas, tabla_salarios)
    
    # Persistencia de los datos procesados para el Dashboard
    os.makedirs('data/processed', exist_ok=True)
    df_limpio.to_csv('data/processed/mercado_laboral_limpio.csv', index=False)
    print("Dataset estructurado guardado en: data/processed/mercado_laboral_limpio.csv")
    
    # 4. Fase de Machine Learning (Entrenamiento con Random Forest)
    print("\n[PASO 3] Transfiriendo muestras al motor de Inteligencia Artificial...")
    mae, r2 = predictor.entrenar_modelo(df_limpio)
    

if __name__ == "__main__":
    main()