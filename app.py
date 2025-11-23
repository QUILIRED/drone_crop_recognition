import cv2
import numpy as np
import torch
from flask import Flask, request, jsonify, send_file
from PIL import Image
import io
import base64
from model import create_segmentation_model, load_model
from main import process_image
import os

app = Flask(__name__)

# Configuración
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_path = "best_model.pth"
num_classes = 6

# Cargar modelo
try:
    model = load_model(create_segmentation_model, model_path, num_classes=num_classes)
    model.to(device)
    model_loaded = True
except:
    print("Modelo no encontrado. Usando modelo sin entrenar.")
    model = create_segmentation_model(num_classes=num_classes).to(device)
    model_loaded = False

# Clases
CLASSES = ['background', 'crop', 'soil', 'water', 'biomass', 'infrastructure']

@app.route('/')
def home():
    return """
    <h1>Drone Crop Recognition API</h1>
    <p>API para reconocimiento de cultivos desde imágenes de drone.</p>
    <p>Endpoints:</p>
    <ul>
        <li>POST /process_image - Procesar imagen</li>
        <li>GET /status - Estado del modelo</li>
    </ul>
    """

@app.route('/status')
def status():
    return jsonify({
        'model_loaded': model_loaded,
        'device': str(device),
        'classes': CLASSES
    })

@app.route('/process_image', methods=['POST'])
def process_drone_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    file = request.files['image']

    # Leer imagen
    image = Image.open(io.BytesIO(file.read()))
    image = np.array(image)

    # Procesar imagen (usando la función existente)
    try:
        # Guardar temporalmente la imagen
        temp_path = "temp_image.jpg"
        cv2.imwrite(temp_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

        # Procesar
        result = process_image(temp_path)

        # Limpiar archivo temporal
        os.remove(temp_path)

        # Convertir resultado a base64 para respuesta
        result_image = Image.fromarray(result.astype('uint8'))
        buffer = io.BytesIO()
        result_image.save(buffer, format='PNG')
        result_b64 = base64.b64encode(buffer.getvalue()).decode()

        # Calcular estadísticas
        unique, counts = np.unique(result, return_counts=True)
        stats = {}
        total_pixels = result.size

        for cls_id, count in zip(unique, counts):
            class_name = CLASSES[cls_id] if cls_id < len(CLASSES) else f'class_{cls_id}'
            stats[class_name] = {
                'pixels': int(count),
                'percentage': float(count / total_pixels * 100)
            }

        return jsonify({
            'success': True,
            'segmentation_mask': result_b64,
            'statistics': stats,
            'classes': CLASSES
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/train', methods=['POST'])
def train_endpoint():
    # Endpoint para reentrenar el modelo (simulado)
    return jsonify({
        'message': 'Entrenamiento iniciado. Esto puede tomar tiempo.',
        'status': 'training'
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)