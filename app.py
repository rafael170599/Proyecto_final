from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# CARGAR EL MODELO AL INICIAR
try:
    model = joblib.load('pipeline_obesidad_rf.joblib')
    print("Modelo cargado correctamente.")
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    model = None

@app.route('/')
def home():
    return "API de predicción activa"

# DEFINIR LA RUTA DE PREDICCIÓN
@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'El modelo no está cargado'}), 500
    
    try:
        # A) Obtener el JSON enviado por el usuario
        data = request.json
        
        # B) Convertir JSON a DataFrame (Pandas)
        if isinstance(data, dict):
            data = [data] 
            
        df_input = pd.DataFrame(data)
        
        # C) Predicciones
        prediccion_clase = model.predict(df_input)
        prediccion_proba = model.predict_proba(df_input)
        
        # D) Formatear respuesta
        resultado = []
        for i in range(len(prediccion_clase)):
            clase = int(prediccion_clase[i])
            # La probabilidad de la clase 1 es Riesgo/Obesidad
            probabilidad = float(prediccion_proba[i][1]) 
            
            resultado.append({
                'prediccion_clase': clase,
                'mensaje': 'Alto Riesgo / Obesidad' if clase == 1 else 'Bajo Riesgo / Sano',
                'probabilidad_riesgo': round(probabilidad, 4)
            })
            
        return jsonify({'status': 'success', 'resultados': resultado})

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    # Ejecutar en el puerto 5000
    app.run(debug=True, port=5000)