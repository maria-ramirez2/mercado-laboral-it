import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

class PredictorMercado:
    
    def __init__(self):
        # Inicializamos el regresor con hiperparámetros estables para datasets pequeños
        self.modelo = RandomForestRegressor(n_estimators=100, random_state=42)
        self.features = ['tecnologia', 'experiencia', 'zona']
        
    def entrenar_modelo(self, df_limpio):
        print("\n============================================================")
        print("[MÁQUINA DE APRENDIZAJE] INICIANDO ENTRENAMIENTO AUTOMÁTICO")
        print("============================================================")
        
        if df_limpio.empty or len(df_limpio) < 3:
            print("[ALERTA ML] Registros insuficientes para calcular métricas de entrenamiento confiables.")
            return None, None
            
        # 1. Preprocesamiento de variables cualitativas (One-Hot Encoding)
        # Convertimos texto (Python, Senior, Obarrio) en vectores numéricos binarios
        df_encoded = pd.get_dummies(df_limpio[self.features])
        X = df_encoded
        y = df_limpio['salario_final']
        
        # Guardamos las columnas exactas del entrenamiento para la etapa de inferencia
        self.columnas_entrenamiento = X.columns.tolist()
        
        print(f"[ML] Entrenando Random Forest con {len(X)} instancias analíticas...")
        self.modelo.fit(X, y)
        
        # 2. Evaluación del modelo en el set de entrenamiento
        predicciones = self.modelo.predict(X)
        mae = mean_absolute_error(y, predicciones)
        r2 = r2_score(y, predicciones)
        
        print(f"[MÉTRICAS] Coeficiente de Determinación R²: {r2:.4f}")
        print(f"[MÉTRICAS] Error Absoluto Medio (MAE): ${mae:.2f} USD")
        
        # 3. Persistencia del modelo (Serialización)
        os.makedirs('data/model', exist_ok=True)
        joblib.dump(self.modelo, 'data/model/random_forest_mercado.pkl')
        joblib.dump(self.columnas_entrenamiento, 'data/model/columnas_modelo.pkl')
        print("[ÉXITO ML] Artefactos binarios .pkl guardados en 'data/model/'.")
        
        return mae, r2