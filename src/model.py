import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

class MarketPredictor:
    """Clase encargada de entrenar el modelo de Machine Learning para analizar el mercado IT."""
    
    def __init__(self):
        # Usamos Random Forest Regressor para capturar relaciones no lineales entre tecnologías y salarios
        self.model = RandomForestRegressor(n_estimators=50, random_state=42)
        self.features_columns = []

    def preparar_datos(self, df: pd.DataFrame):
        """Transforma variables categóricas de texto en variables numéricas (One-Hot Encoding)."""
        # 1. Expandir las habilidades (que están separadas por coma) en columnas binarias
        df_habilidades = df['habilidades'].str.get_dummies(sep=', ')
        
        # 2. Convertir el nivel de experiencia en columnas numéricas binarias (Dummies)
        df_experiencia = pd.get_dummies(df['nivel_experiencia'], drop_first=True)
        
        # Unificar todas las características (Features)
        X = pd.concat([df_habilidades, df_experiencia], axis=1)
        self.features_columns = X.columns.tolist()
        
        # Variable objetivo (Target): El salario a predecir
        y = df['salario_estimado']
        
        return X, y

    def entrenar_y_evaluar(self, X, y):
        """Divide los datos, entrena el modelo y calcula las métricas de rendimiento."""
        # División académica estándar: 80% entrenamiento, 20% pruebas
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Entrenar algoritmo
        self.model.fit(X_train, y_train)
        
        # Predicciones de prueba
        y_pred = self.model.predict(X_test)
        
        # Métricas de calidad de software/datos
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        # Extraer la importancia de cada habilidad en el salario (Habilidades emergentes/más valoradas)
        importancias = self.model.feature_importances_
        df_importancia = pd.DataFrame({
            'Habilidad/Variable': self.features_columns,
            'Importancia': importancias
        }).sort_values(by='Importancia', ascending=False)
        
        return r2, mae, df_importancia