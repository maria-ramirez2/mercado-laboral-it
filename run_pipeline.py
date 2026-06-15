import pandas as pd
from src.extractor import DataExtractor
from src.transformer import DataTransformer
from src.model import MarketPredictor

def main():
    print("="*60)
    print("EJECUTANDO PIPELINE COMPLETO + ANÁLISIS DE ML")
    print("="*60)
    
    # 1. FASE DE EXTRACCIÓN (2 Fuentes)
    extractor = DataExtractor()
    print("\n[Extractor] Obteniendo datos de vacantes y salarios...")
    vacantes_crudas = extractor.extract_source_1_web_scraped(num_ofertas=40) # Aumentamos la muestra para ML
    df_salarios_ref = extractor.extract_source_2_salary_matrix()
    
    # 2. FASE DE TRANSFORMACIÓN (Enriquecimiento con "LLM")
    print("[Transformer] Procesando texto y abstrayendo entidades con IA...")
    transformer = DataTransformer()
    df_limpio = transformer.transformar_y_cruzar(vacantes_crudas, df_salarios_ref)
    
    # Guardar dataset procesado
    ruta_destino = "data/processed/mercado_laboral_limpio.csv"
    df_limpio.to_csv(ruta_destino, index=False)
    print(f"Dataset estructurado guardado en: {ruta_destino}")
    
    # 3. FASE DE MACHINE LEARNING (Predicción y Tendencias)
    print("\n[Machine Learning] Entrenando modelo predictivo de salarios...")
    predictor = MarketPredictor()
    
    # Preparar matrices matemáticas
    X, y = predictor.preparar_datos(df_limpio)
    
    # Entrenar y obtener métricas
    r2, mae, df_importancia = predictor.entrenar_y_evaluar(X, y)
    
    print("\nMÉTRICAS DE RENDIMIENTO DEL MODELO:")
    print(f"   - Coeficiente de Determinación ($R^2$): {r2:.4f}")
    print(f"   - Error Absoluto Medio (MAE): ${mae:.2f} USD")
    
    print("\nANÁLISIS DE HABILIDADES CON MAYOR IMPACTO SALARIAL (Emergentes):")
    print(df_importancia.head(5).to_string(index=False))
    
    print("\n" + "="*60)
    print("¡PIPELINE Y COMPONENTE DE ML COMPLETADOS CON ÉXITO!")
    print("="*60)

if __name__ == "__main__":
    main()