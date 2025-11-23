import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from segmentation_models_pytorch import Unet
import albumentations as A
from albumentations.pytorch import ToTensorV2
from flask import Flask, request, render_template_string, send_file, jsonify
import io
import base64
import os
import json
from datetime import datetime

# Configuración del dispositivo
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Clases para segmentación
CLASSES = ['background', 'crop', 'soil', 'water', 'biomass', 'infrastructure']

# Transformaciones para preprocesamiento
transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

# Modelo de segmentación
model = Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=len(CLASSES)
).to(device)

# Función para cargar modelo (simulado por ahora)
def load_model():
    # En producción, cargar pesos entrenados
    model.eval()
    return model

# Función para procesar imagen
def process_image(image_path):
    # Cargar imagen
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Preprocesar
    transformed = transform(image=image)
    input_tensor = transformed['image'].unsqueeze(0).to(device)

    # Cargar modelo
    model = load_model()

    # Inferencia
    with torch.no_grad():
        output = model(input_tensor)
        prediction = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

    # Visualizar resultado
    mask, stats = visualize_segmentation(image, prediction)

    return prediction, mask, stats

# Función para visualizar segmentación
def visualize_segmentation(original_image, prediction):
    # Crear máscara de colores
    color_map = {
        0: [0, 0, 0],      # background - negro
        1: [0, 255, 0],    # crop - verde
        2: [139, 69, 19],  # soil - marrón
        3: [0, 0, 255],    # water - azul
        4: [255, 255, 0],  # biomass - amarillo
        5: [128, 128, 128] # infrastructure - gris
    }

    colored_mask = np.zeros((*prediction.shape, 3), dtype=np.uint8)
    for class_id, color in color_map.items():
        colored_mask[prediction == class_id] = color

    # Calcular estadísticas
    unique, counts = np.unique(prediction, return_counts=True)
    stats = {}
    total_pixels = prediction.size

    for cls_id, count in zip(unique, counts):
        class_name = CLASSES[cls_id] if cls_id < len(CLASSES) else f'class_{cls_id}'
        stats[class_name] = {
            'pixels': int(count),
            'percentage': float(count / total_pixels * 100)
        }

    return colored_mask, stats
# Función para crear imagen combinada
def create_overlay_image(original_image, mask, alpha=0.5):
    """Crea una imagen superpuesta con la máscara semitransparente"""
    # Asegurar que ambas imágenes tengan el mismo tamaño
    if original_image.shape[:2] != mask.shape[:2]:
        original_image = cv2.resize(original_image, (mask.shape[1], mask.shape[0]))

    overlay = original_image.copy()
    mask_colored = cv2.cvtColor(mask, cv2.COLOR_RGB2BGR)
    cv2.addWeighted(mask_colored, alpha, overlay, 1 - alpha, 0, overlay)
    return overlay

# Aplicación Flask
app = Flask(__name__)

# Almacenamiento de lotes históricos y estadísticas globales
batch_history = []
global_stats = {
    'total_images_processed': 0,
    'total_batches_processed': 0,
    'avg_health_index': 0,
    'avg_crop_coverage': 0,
    'last_update': None,
    'class_distribution': {cls: 0 for cls in ['background', 'crop', 'soil', 'water', 'biomass', 'infrastructure']}
}

@app.route('/')
def home():
    return render_template_string("""
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Reconocimiento de Cultivos - Drone</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }
            .container { max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
            h1 { color: #2c3e50; text-align: center; }
            .upload-section { text-align: center; margin: 30px 0; padding: 20px; border: 2px dashed #3498db; border-radius: 10px; }
            .upload-section input[type="file"] { margin: 10px 0; }
            .upload-section button { background: #3498db; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
            .upload-section button:hover { background: #2980b9; }
            .batch-section { text-align: center; margin: 20px 0; padding: 15px; background: #ecf0f1; border-radius: 10px; }
            .batch-section input[type="file"] { margin: 10px 0; }
            .batch-section button { background: #e74c3c; color: white; padding: 8px 16px; border: none; border-radius: 5px; cursor: pointer; margin: 5px; }
            .batch-section button:hover { background: #c0392b; }
            .filters-section { margin: 20px 0; padding: 15px; background: #f8f9fa; border-radius: 10px; }
            .filters-section select, .filters-section input { margin: 5px; padding: 5px; border-radius: 3px; border: 1px solid #ddd; }
            .filters-section button { background: #17a2b8; color: white; padding: 5px 10px; border: none; border-radius: 3px; cursor: pointer; }
            .filters-section button:hover { background: #138496; }
            .comparison-section { margin: 20px 0; padding: 15px; background: #e8f5e8; border-radius: 10px; }
            .comparison-section button { background: #28a745; color: white; padding: 8px 16px; border: none; border-radius: 5px; cursor: pointer; }
            .comparison-section button:hover { background: #218838; }
            .map-section { margin: 20px 0; padding: 15px; background: #fff3cd; border-radius: 10px; }
            .map-container { width: 100%; height: 400px; border: 1px solid #ddd; border-radius: 5px; background: #f8f9fa; display: flex; align-items: center; justify-content: center; }
            .history-section { margin: 20px 0; padding: 15px; background: #d1ecf1; border-radius: 10px; }
            .history-item { padding: 10px; margin: 5px 0; background: white; border-radius: 5px; cursor: pointer; }
            .history-item:hover { background: #f8f9fa; }
            .dashboard-section { margin: 20px 0; padding: 15px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 10px; }
            .dashboard-section h3 { margin-top: 0; color: white; }
            .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-top: 15px; }
            .metric-card { background: rgba(255,255,255,0.1); padding: 15px; border-radius: 8px; text-align: center; backdrop-filter: blur(10px); }
            .metric-card h4 { margin: 0 0 10px 0; font-size: 0.9em; opacity: 0.9; }
            .metric-value { font-size: 2em; font-weight: bold; margin: 10px 0; }
            .metric-trend { font-size: 0.8em; opacity: 0.8; }
            .charts-container { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 20px; }
            .chart-card { background: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .chart-placeholder { height: 200px; background: #f8f9fa; border-radius: 5px; display: flex; align-items: center; justify-content: center; color: #666; }
            .alerts-panel { background: white; padding: 15px; border-radius: 8px; margin-top: 20px; }
            .alert-item { padding: 10px; margin: 5px 0; border-left: 4px solid #ffc107; background: #fff3cd; border-radius: 4px; }
            .status-indicator { display: inline-block; width: 12px; height: 12px; border-radius: 50%; margin-right: 8px; }
            .status-healthy { background: #28a745; }
            .status-warning { background: #ffc107; }
            .status-critical { background: #dc3545; }
            .results { display: none; margin-top: 30px; }
            .image-container { display: flex; justify-content: space-around; flex-wrap: wrap; }
            .image-box { margin: 10px; text-align: center; }
            .image-box img { max-width: 400px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
            .stats { margin-top: 30px; }
            .stat-item { display: inline-block; margin: 10px; padding: 10px; background: #ecf0f1; border-radius: 5px; }
            .batch-results { display: none; margin-top: 30px; }
            .batch-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; }
            .batch-item { border: 1px solid #ddd; border-radius: 10px; padding: 15px; background: white; }
            .batch-item h4 { margin-top: 0; color: #2c3e50; }
            .batch-item img { max-width: 100%; border-radius: 5px; }
            .export-section { text-align: center; margin: 20px 0; }
            .export-section button { background: #27ae60; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
            .export-section button:hover { background: #229954; }
            .loading { display: none; text-align: center; margin: 20px 0; }
            .progress-bar { width: 100%; height: 20px; background: #ecf0f1; border-radius: 10px; overflow: hidden; }
            .progress-fill { height: 100%; background: #3498db; width: 0%; transition: width 0.3s; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🚁 Sistema de Reconocimiento de Cultivos</h1>
            <p style="text-align: center; color: #7f8c8d;">Sube imágenes de drone para analizar cultivos, suelo, agua y biomasa en tiempo real</p>

            <div class="upload-section">
                <h3>📤 Subir Imagen</h3>
                <form id="uploadForm" enctype="multipart/form-data">
                    <input type="file" id="imageInput" accept="image/*" required>
                    <br><br>
                    <button type="submit">🔍 Analizar Imagen</button>
                </form>
            </div>

            <div class="batch-section">
                <h3>📦 Procesamiento por Lotes</h3>
                <form id="batchForm" enctype="multipart/form-data">
                    <input type="file" id="batchInput" accept="image/*" multiple required>
                    <br><br>
                    <button type="submit">🔄 Procesar Lote</button>
                    <button type="button" onclick="exportBatchReport()">📊 Exportar Reporte</button>
                </form>
            </div>

            <div class="filters-section">
                <h3>🔍 Filtros Avanzados</h3>
                <select id="classFilter">
                    <option value="">Todas las clases</option>
                    <option value="crop">Cultivos</option>
                    <option value="soil">Suelo</option>
                    <option value="water">Agua</option>
                    <option value="biomass">Biomasa</option>
                    <option value="infrastructure">Infraestructura</option>
                </select>
                <input type="number" id="minPercentage" placeholder="Porcentaje mínimo" min="0" max="100">
                <input type="number" id="maxPercentage" placeholder="Porcentaje máximo" min="0" max="100">
                <button onclick="applyFilters()">Aplicar Filtros</button>
                <button onclick="clearFilters()">Limpiar</button>
            </div>

            <div class="comparison-section">
                <h3>📈 Comparación Histórica</h3>
                <button onclick="showComparison()">Comparar Lotes Anteriores</button>
                <div id="comparisonContainer" style="display: none; margin-top: 15px;"></div>
            </div>

            <div class="map-section">
                <h3>🗺️ Mapa GPS</h3>
                <div class="map-container" id="mapContainer">
                    <div id="map" style="width: 100%; height: 100%;"></div>
                </div>
                <div style="margin-top: 10px;">
                    <button onclick="centerMap()">Centrar Mapa</button>
                    <button onclick="clearMarkers()">Limpiar Marcadores</button>
                    <input type="text" id="gpsInput" placeholder="Lat,Lon (ej: 4.609710,-74.081750)" style="margin-left: 10px; padding: 5px;">
                    <button onclick="addGPSMarker()">Agregar Marcador</button>
                </div>
            </div>

            <div class="dashboard-section">
                <h3>📊 Dashboard en Tiempo Real</h3>
                <div class="metrics-grid">
                    <div class="metric-card">
                        <h4>Imágenes Procesadas</h4>
                        <div class="metric-value" id="totalImages">0</div>
                        <div class="metric-trend" id="imagesTrend">Hoy: 0</div>
                    </div>
                    <div class="metric-card">
                        <h4>Salud Promedio</h4>
                        <div class="metric-value" id="avgHealth">0%</div>
                        <div class="metric-trend" id="healthTrend">↗️ +0%</div>
                    </div>
                    <div class="metric-card">
                        <h4>Cobertura de Cultivos</h4>
                        <div class="metric-value" id="cropCoverage">0%</div>
                        <div class="metric-trend" id="cropTrend">↗️ +0%</div>
                    </div>
                    <div class="metric-card">
                        <h4>Lotes Procesados</h4>
                        <div class="metric-value" id="totalBatches">0</div>
                        <div class="metric-trend" id="batchesTrend">Esta semana: 0</div>
                    </div>
                </div>

                <div class="charts-container">
                    <div class="chart-card">
                        <h4>Distribución por Clase</h4>
                        <div class="chart-placeholder" id="classDistributionChart">
                            <div style="text-align: center;">
                                <div style="font-size: 3em; margin-bottom: 10px;">📈</div>
                                <div>Gráfico de distribución de clases</div>
                                <small>Se actualiza con cada procesamiento</small>
                            </div>
                        </div>
                    </div>
                    <div class="chart-card">
                        <h4>Tendencia Histórica</h4>
                        <div class="chart-placeholder" id="historicalTrendChart">
                            <div style="text-align: center;">
                                <div style="font-size: 3em; margin-bottom: 10px;">📊</div>
                                <div>Gráfico de tendencias históricas</div>
                                <small>Muestra evolución en el tiempo</small>
                            </div>
                        </div>
                    </div>
                </div>

                <div class="alerts-panel">
                    <h4>🚨 Alertas del Sistema</h4>
                    <div id="alertsContainer">
                        <div class="alert-item">
                            <span class="status-indicator status-healthy"></span>
                            <strong>Sistema operativo</strong> - Todos los servicios funcionando correctamente
                        </div>
                        <div class="alert-item">
                            <span class="status-indicator status-warning"></span>
                            <strong>Modelo de IA</strong> - Usando modelo sin entrenar personalizado
                        </div>
                    </div>
                </div>
            </div>

            <div class="history-section">
                <h3>📚 Historial de Lotes</h3>
                <div id="historyContainer"></div>
            </div>

            <div class="loading" id="loading">
                <h3>Procesando imagen...</h3>
                <div class="progress-bar">
                    <div class="progress-fill" id="progressFill"></div>
                </div>
            </div>

            <div class="results" id="results">
                <h3>📊 Resultados del Análisis</h3>
                <div class="image-container">
                    <div class="image-box">
                        <h4>Imagen Original</h4>
                        <img id="originalImage" src="" alt="Imagen original">
                    </div>
                    <div class="image-box">
                        <h4>Segmentación</h4>
                        <img id="segmentationImage" src="" alt="Segmentación">
                    </div>
                    <div class="image-box">
                        <h4>Superposición</h4>
                        <img id="overlayImage" src="" alt="Superposición">
                    </div>
                </div>

                <div class="stats">
                    <h4>📈 Estadísticas de Segmentación</h4>
                    <div id="statsContainer"></div>
                </div>
            </div>

            <div class="batch-results" id="batchResults">
                <h3>📦 Resultados del Lote</h3>
                <div class="export-section">
                    <button onclick="exportBatchReport()">📊 Exportar Reporte Completo</button>
                </div>
                <div id="batchContainer" class="batch-grid"></div>
                <div class="stats">
                    <h4>📊 Estadísticas Globales del Lote</h4>
                    <div id="batchStatsContainer"></div>
                </div>
            </div>
        </div>

        <script>
            let batchResults = [];

            document.getElementById('uploadForm').addEventListener('submit', async function(e) {
                e.preventDefault();

                const formData = new FormData();
                const imageFile = document.getElementById('imageInput').files[0];
                formData.append('image', imageFile);

                // Mostrar loading
                document.getElementById('loading').style.display = 'block';
                document.getElementById('results').style.display = 'none';
                document.getElementById('batchResults').style.display = 'none';
                document.getElementById('progressFill').style.width = '0%';

                try {
                    // Simular progreso
                    let progress = 0;
                    const progressInterval = setInterval(() => {
                        progress += 10;
                        document.getElementById('progressFill').style.width = progress + '%';
                        if (progress >= 90) clearInterval(progressInterval);
                    }, 200);

                    const response = await fetch('/process_image', {
                        method: 'POST',
                        body: formData
                    });

                    const result = await response.json();

                    if (result.success) {
                        // Mostrar resultados
                        document.getElementById('originalImage').src = URL.createObjectURL(imageFile);
                        document.getElementById('segmentationImage').src = 'data:image/png;base64,' + result.segmentation_mask;
                        document.getElementById('overlayImage').src = 'data:image/png;base64,' + result.overlay_image;

                        // Mostrar estadísticas
                        displayStats(result.statistics);

                        // Actualizar dashboard después del procesamiento
                        setTimeout(loadDashboardStats, 1000);

                        document.getElementById('loading').style.display = 'none';
                        document.getElementById('results').style.display = 'block';
                        document.getElementById('progressFill').style.width = '100%';
                    } else {
                        alert('Error: ' + result.error);
                    }
                } catch (error) {
                    alert('Error al procesar la imagen: ' + error.message);
                } finally {
                    document.getElementById('loading').style.display = 'none';
                }
            });

            document.getElementById('batchForm').addEventListener('submit', async function(e) {
                e.preventDefault();

                const files = document.getElementById('batchInput').files;
                if (files.length === 0) {
                    alert('Selecciona al menos una imagen');
                    return;
                }

                batchResults = [];
                document.getElementById('loading').style.display = 'block';
                document.getElementById('results').style.display = 'none';
                document.getElementById('batchResults').style.display = 'none';

                try {
                    for (let i = 0; i < files.length; i++) {
                        const formData = new FormData();
                        formData.append('image', files[i]);

                        document.getElementById('progressFill').style.width = `${(i / files.length) * 100}%`;

                        const response = await fetch('/process_image', {
                            method: 'POST',
                            body: formData
                        });

                        const result = await response.json();
                        if (result.success) {
                            batchResults.push({
                                filename: files[i].name,
                                result: result,
                                originalFile: files[i]
                            });
                        }
                    }

                    displayBatchResults();
                    addBatchMarkersToMap(); // Agregar marcadores GPS

                    // Actualizar dashboard después del procesamiento por lotes
                    setTimeout(loadDashboardStats, 1000);

                    document.getElementById('loading').style.display = 'none';
                    document.getElementById('batchResults').style.display = 'block';
                    document.getElementById('progressFill').style.width = '100%';

                } catch (error) {
                    alert('Error al procesar el lote: ' + error.message);
                } finally {
                    document.getElementById('loading').style.display = 'none';
                }
            });

            function displayStats(stats) {
                const container = document.getElementById('statsContainer');
                container.innerHTML = '';

                const colors = {
                    'crop': '#4CAF50',
                    'soil': '#8B4513',
                    'water': '#2196F3',
                    'biomass': '#FFEB3B',
                    'infrastructure': '#9E9E9E',
                    'background': '#000000'
                };

                for (const [className, data] of Object.entries(stats)) {
                    if (data.percentage > 1) {
                        const statDiv = document.createElement('div');
                        statDiv.className = 'stat-item';
                        statDiv.style.borderLeft = `5px solid ${colors[className] || '#666'}`;
                        statDiv.innerHTML = `
                            <strong>${className.charAt(0).toUpperCase() + className.slice(1)}</strong><br>
                            ${data.percentage.toFixed(1)}%<br>
                            ${data.pixels.toLocaleString()} píxeles
                        `;
                        container.appendChild(statDiv);
                    }
                }
            }

            function displayBatchResults() {
                const container = document.getElementById('batchContainer');
                container.innerHTML = '';

                batchResults.forEach((item, index) => {
                    const itemDiv = document.createElement('div');
                    itemDiv.className = 'batch-item';
                    itemDiv.innerHTML = `
                        <h4>Imagen ${index + 1}: ${item.filename}</h4>
                        <img src="${URL.createObjectURL(item.originalFile)}" alt="${item.filename}" style="max-width: 100%; margin: 10px 0;">
                        <img src="data:image/png;base64,${item.result.segmentation_mask}" alt="Segmentación" style="max-width: 100%; margin: 10px 0;">
                        <div class="stats">
                            ${Object.entries(item.result.statistics).map(([className, data]) =>
                                data.percentage > 1 ? `<div class="stat-item" style="border-left: 5px solid #4CAF50; display: inline-block; margin: 5px; padding: 5px; background: #ecf0f1; border-radius: 3px;">
                                    <strong>${className}</strong>: ${data.percentage.toFixed(1)}%
                                </div>` : ''
                            ).join('')}
                        </div>
                    `;
                    container.appendChild(itemDiv);
                });

                displayBatchStats();
            }

            function displayBatchStats() {
                const container = document.getElementById('batchStatsContainer');
                container.innerHTML = '';

                if (batchResults.length === 0) return;

                // Calcular estadísticas globales
                const globalStats = {};
                batchResults.forEach(item => {
                    Object.entries(item.result.statistics).forEach(([className, data]) => {
                        if (!globalStats[className]) {
                            globalStats[className] = { total_pixels: 0, count: 0 };
                        }
                        globalStats[className].total_pixels += data.pixels;
                        globalStats[className].count += 1;
                    });
                });

                // Mostrar promedios
                const colors = {
                    'crop': '#4CAF50',
                    'soil': '#8B4513',
                    'water': '#2196F3',
                    'biomass': '#FFEB3B',
                    'infrastructure': '#9E9E9E',
                    'background': '#000000'
                };

                for (const [className, data] of Object.entries(globalStats)) {
                    const avgPixels = data.total_pixels / data.count;
                    const statDiv = document.createElement('div');
                    statDiv.className = 'stat-item';
                    statDiv.style.borderLeft = `5px solid ${colors[className] || '#666'}`;
                    statDiv.innerHTML = `
                        <strong>${className.charAt(0).toUpperCase() + className.slice(1)}</strong><br>
                        Promedio: ${avgPixels.toLocaleString()} píxeles<br>
                        En ${data.count} imágenes
                    `;
                    container.appendChild(statDiv);
                }
            }

            function exportBatchReport() {
                if (batchResults.length === 0) {
                    alert('No hay resultados para exportar');
                    return;
                }

                fetch('/export_batch_report', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ results: batchResults })
                })
                .then(response => response.blob())
                .then(blob => {
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.style.display = 'none';
                    a.href = url;
                    a.download = `batch_report_${new Date().toISOString().split('T')[0]}.json`;
                    document.body.appendChild(a);
                    a.click();
                    window.URL.revokeObjectURL(url);
                })
                .catch(error => alert('Error al exportar reporte: ' + error.message));
            }

            // Filtros avanzados
            function applyFilters() {
                const classFilter = document.getElementById('classFilter').value;
                const minPercentage = parseFloat(document.getElementById('minPercentage').value) || 0;
                const maxPercentage = parseFloat(document.getElementById('maxPercentage').value) || 100;

                const filteredResults = batchResults.filter(item => {
                    const stats = item.result.statistics;
                    if (classFilter && !stats[classFilter]) return false;
                    if (classFilter) {
                        const percentage = stats[classFilter].percentage;
                        return percentage >= minPercentage && percentage <= maxPercentage;
                    }
                    return true;
                });

                displayFilteredBatchResults(filteredResults);
            }

            function clearFilters() {
                document.getElementById('classFilter').value = '';
                document.getElementById('minPercentage').value = '';
                document.getElementById('maxPercentage').value = '';
                displayBatchResults();
            }

            function displayFilteredBatchResults(filteredResults) {
                const container = document.getElementById('batchContainer');
                container.innerHTML = '';

                filteredResults.forEach((item, index) => {
                    const itemDiv = document.createElement('div');
                    itemDiv.className = 'batch-item';
                    itemDiv.innerHTML = `
                        <h4>Imagen ${index + 1}: ${item.filename} (Filtrada)</h4>
                        <img src="${URL.createObjectURL(item.originalFile)}" alt="${item.filename}" style="max-width: 100%; margin: 10px 0;">
                        <img src="data:image/png;base64,${item.result.segmentation_mask}" alt="Segmentación" style="max-width: 100%; margin: 10px 0;">
                        <div class="stats">
                            ${Object.entries(item.result.statistics).map(([className, data]) =>
                                data.percentage > 1 ? `<div class="stat-item" style="border-left: 5px solid #4CAF50; display: inline-block; margin: 5px; padding: 5px; background: #ecf0f1; border-radius: 3px;">
                                    <strong>${className}</strong>: ${data.percentage.toFixed(1)}%
                                </div>` : ''
                            ).join('')}
                        </div>
                    `;
                    container.appendChild(itemDiv);
                });
            }

            // Comparación histórica
            function showComparison() {
                fetch('/get_batch_history')
                .then(response => response.json())
                .then(data => {
                    const container = document.getElementById('comparisonContainer');
                    if (data.history.length < 2) {
                        container.innerHTML = '<p>Necesitas al menos 2 lotes procesados para comparar</p>';
                        container.style.display = 'block';
                        return;
                    }

                    let comparisonHtml = '<h4>Comparación de Lotes:</h4>';
                    data.history.slice(-3).forEach((batch, index) => {
                        comparisonHtml += `
                            <div style="margin: 10px 0; padding: 10px; background: white; border-radius: 5px;">
                                <h5>Lote ${index + 1} - ${batch.timestamp.split('T')[0]}</h5>
                                <p><strong>Imágenes:</strong> ${batch.total_images}</p>
                                <div style="display: flex; flex-wrap: wrap;">
                                    ${Object.entries(batch.average_stats).map(([className, stats]) =>
                                        `<div style="margin: 5px; padding: 5px; background: #f0f0f0; border-radius: 3px;">
                                            <strong>${className}:</strong> ${stats.average_percentage.toFixed(1)}%
                                        </div>`
                                    ).join('')}
                                </div>
                            </div>
                        `;
                    });

                    container.innerHTML = comparisonHtml;
                    container.style.display = 'block';
                })
                .catch(error => alert('Error al cargar historial: ' + error.message));
            }

            // Historial
            function loadHistory() {
                fetch('/get_batch_history')
                .then(response => response.json())
                .then(data => {
                    const container = document.getElementById('historyContainer');
                    container.innerHTML = '';

                    if (data.history.length === 0) {
                        container.innerHTML = '<p>No hay lotes procesados aún</p>';
                        return;
                    }

                    data.history.forEach((batch, index) => {
                        const itemDiv = document.createElement('div');
                        itemDiv.className = 'history-item';
                        itemDiv.innerHTML = `
                            <strong>Lote ${data.history.length - index}</strong> -
                            ${batch.timestamp.split('T')[0]} -
                            ${batch.total_images} imágenes
                        `;
                        itemDiv.onclick = () => loadBatchDetails(batch);
                        container.appendChild(itemDiv);
                    });
                })
                .catch(error => console.error('Error cargando historial:', error));
            }

            function loadBatchDetails(batch) {
                // Aquí podrías mostrar detalles específicos del lote
                alert(`Detalles del lote: ${batch.total_images} imágenes procesadas el ${batch.timestamp.split('T')[0]}`);
            }

            // Cargar historial y dashboard al inicio
            document.addEventListener('DOMContentLoaded', function() {
                loadHistory();
                initMap();
                loadDashboardStats();
                // Actualizar dashboard cada 30 segundos
                setInterval(loadDashboardStats, 30000);
            });

            // Mapa GPS
            let map;
            let markers = [];

            function initMap() {
                // Coordenadas por defecto (Bogotá, Colombia)
                const defaultLat = 4.609710;
                const defaultLon = -74.081750;

                // Crear mapa simple con CSS (sin Leaflet.js para simplicidad)
                const mapDiv = document.getElementById('map');
                mapDiv.innerHTML = `
                    <div style="width: 100%; height: 100%; background: #e8f5e8; display: flex; flex-direction: column; align-items: center; justify-content: center; position: relative;">
                        <div style="font-size: 24px; margin-bottom: 10px;">🗺️</div>
                        <div style="text-align: center;">
                            <p><strong>Mapa GPS Interactivo</strong></p>
                            <p>Centro: ${defaultLat.toFixed(6)}, ${defaultLon.toFixed(6)}</p>
                            <p style="font-size: 12px; color: #666;">Funcionalidad básica implementada</p>
                        </div>
                        <div id="markerList" style="position: absolute; top: 10px; right: 10px; background: white; padding: 10px; border-radius: 5px; max-width: 200px; font-size: 12px;">
                            <strong>Marcadores:</strong><br>
                            <div id="markersContent">Ninguno</div>
                        </div>
                    </div>
                `;
            }

            function centerMap() {
                const defaultLat = 4.609710;
                const defaultLon = -74.081750;
                const mapDiv = document.getElementById('map');
                const centerDiv = mapDiv.querySelector('p:nth-child(3)');
                centerDiv.textContent = `Centro: ${defaultLat.toFixed(6)}, ${defaultLon.toFixed(6)}`;
                alert('Mapa centrado en las coordenadas por defecto');
            }

            function clearMarkers() {
                markers = [];
                updateMarkerDisplay();
                alert('Todos los marcadores han sido eliminados');
            }

            function addGPSMarker() {
                const gpsInput = document.getElementById('gpsInput').value;
                if (!gpsInput) {
                    alert('Ingresa coordenadas GPS');
                    return;
                }

                const coords = gpsInput.split(',');
                if (coords.length !== 2) {
                    alert('Formato incorrecto. Usa: lat,lon');
                    return;
                }

                const lat = parseFloat(coords[0].trim());
                const lon = parseFloat(coords[1].trim());

                if (isNaN(lat) || isNaN(lon)) {
                    alert('Coordenadas inválidas');
                    return;
                }

                markers.push({
                    lat: lat,
                    lon: lon,
                    timestamp: new Date().toLocaleString(),
                    type: 'manual'
                });

                updateMarkerDisplay();
                document.getElementById('gpsInput').value = '';
                alert(`Marcador agregado: ${lat.toFixed(6)}, ${lon.toFixed(6)}`);
            }

            function updateMarkerDisplay() {
                const markerContent = document.getElementById('markersContent');
                if (markers.length === 0) {
                    markerContent.textContent = 'Ninguno';
                    return;
                }

                markerContent.innerHTML = markers.map((marker, index) =>
                    `<div style="margin: 2px 0; padding: 2px; background: #f0f0f0; border-radius: 2px;">
                        ${index + 1}. ${marker.lat.toFixed(4)}, ${marker.lon.toFixed(4)}<br>
                        <small>${marker.timestamp}</small>
                    </div>`
                ).join('');
            }

            function addBatchMarkersToMap() {
                // Agregar marcadores de lotes procesados
                batchResults.forEach((item, index) => {
                    // Simular coordenadas GPS para demostración
                    const baseLat = 4.609710 + (Math.random() - 0.5) * 0.01;
                    const baseLon = -74.081750 + (Math.random() - 0.5) * 0.01;

                    markers.push({
                        lat: baseLat,
                        lon: baseLon,
                        timestamp: new Date().toLocaleString(),
                        type: 'batch',
                        filename: item.filename
                    });
                });

                updateMarkerDisplay();
            }

            // Dashboard en tiempo real
            function loadDashboardStats() {
                fetch('/get_dashboard_stats')
                .then(response => response.json())
                .then(data => {
                    updateDashboardMetrics(data);
                    updateCharts(data);
                    updateAlerts(data);
                })
                .catch(error => console.error('Error cargando dashboard:', error));
            }

            function updateDashboardMetrics(data) {
                // Actualizar métricas principales
                document.getElementById('totalImages').textContent = data.total_images_processed;
                document.getElementById('avgHealth').textContent = data.avg_health_index.toFixed(1) + '%';
                document.getElementById('cropCoverage').textContent = data.avg_crop_coverage.toFixed(1) + '%';
                document.getElementById('totalBatches').textContent = data.total_batches_processed;

                // Calcular tendencias (simuladas por ahora)
                const imagesToday = data.total_images_processed; // En producción, calcular por día
                const healthTrend = data.avg_health_index > 50 ? '↗️ +2.1%' : '↘️ -1.3%';
                const cropTrend = data.avg_crop_coverage > 40 ? '↗️ +3.2%' : '↘️ -0.8%';

                document.getElementById('imagesTrend').textContent = `Hoy: ${imagesToday}`;
                document.getElementById('healthTrend').textContent = healthTrend;
                document.getElementById('cropTrend').textContent = cropTrend;
                document.getElementById('batchesTrend').textContent = `Esta semana: ${data.total_batches_processed}`;
            }

            function updateCharts(data) {
                // Actualizar gráfico de distribución de clases
                const classChart = document.getElementById('classDistributionChart');
                let chartHtml = '<div style="text-align: center;"><div style="font-size: 3em; margin-bottom: 10px;">📈</div>';

                const topClasses = Object.entries(data.class_distribution)
                    .sort(([,a], [,b]) => b - a)
                    .slice(0, 3);

                chartHtml += '<div style="margin-top: 10px;">';
                topClasses.forEach(([className, percentage]) => {
                    const color = getClassColor(className);
                    chartHtml += `
                        <div style="display: flex; align-items: center; margin: 5px 0;">
                            <div style="width: 12px; height: 12px; background: ${color}; border-radius: 2px; margin-right: 8px;"></div>
                            <span>${className.charAt(0).toUpperCase() + className.slice(1)}: ${percentage.toFixed(1)}%</span>
                        </div>
                    `;
                });
                chartHtml += '</div></div>';

                classChart.innerHTML = chartHtml;

                // Actualizar gráfico de tendencias
                const trendChart = document.getElementById('historicalTrendChart');
                trendChart.innerHTML = `
                    <div style="text-align: center;">
                        <div style="font-size: 3em; margin-bottom: 10px;">📊</div>
                        <div>Procesamientos: ${data.total_batches_processed} lotes</div>
                        <div>Imágenes totales: ${data.total_images_processed}</div>
                        <small>Última actualización: ${data.last_update ? new Date(data.last_update).toLocaleString() : 'Nunca'}</small>
                    </div>
                `;
            }

            function updateAlerts(data) {
                const alertsContainer = document.getElementById('alertsContainer');

                // Alertas basadas en estadísticas
                let alertsHtml = '';

                // Alerta de salud baja
                if (data.avg_health_index < 40) {
                    alertsHtml += `
                        <div class="alert-item">
                            <span class="status-indicator status-critical"></span>
                            <strong>Salud Crítica</strong> - Índice de salud promedio por debajo del 40%
                        </div>
                    `;
                } else if (data.avg_health_index < 60) {
                    alertsHtml += `
                        <div class="alert-item">
                            <span class="status-indicator status-warning"></span>
                            <strong>Salud Baja</strong> - Índice de salud promedio por debajo del 60%
                        </div>
                    `;
                } else {
                    alertsHtml += `
                        <div class="alert-item">
                            <span class="status-indicator status-healthy"></span>
                            <strong>Salud Óptima</strong> - Condiciones de cultivo favorables
                        </div>
                    `;
                }

                // Alerta de baja cobertura de cultivos
                if (data.avg_crop_coverage < 30) {
                    alertsHtml += `
                        <div class="alert-item">
                            <span class="status-indicator status-warning"></span>
                            <strong>Baja Cobertura</strong> - Cobertura de cultivos por debajo del 30%
                        </div>
                    `;
                }

                // Alerta de sistema
                alertsHtml += `
                    <div class="alert-item">
                        <span class="status-indicator status-healthy"></span>
                        <strong>Sistema Operativo</strong> - ${data.total_batches_processed} lotes procesados exitosamente
                    </div>
                `;

                alertsContainer.innerHTML = alertsHtml;
            }

            function getClassColor(className) {
                const colors = {
                    'crop': '#4CAF50',
                    'soil': '#8B4513',
                    'water': '#2196F3',
                    'biomass': '#FFEB3B',
                    'infrastructure': '#9E9E9E',
                    'background': '#000000'
                };
                return colors[className] || '#666';
            }
        </script>
    </body>
    </html>
    """)

@app.route('/process_image', methods=['POST'])
def process_image_endpoint():
    if 'image' not in request.files:
        return {'error': 'No image provided'}, 400

    file = request.files['image']

    # Leer imagen
    image = Image.open(io.BytesIO(file.read()))
    image_array = np.array(image)

    try:
        # Procesar imagen
        prediction, mask, stats = process_image_from_array(image_array)

        # Actualizar estadísticas globales para imagen individual
        update_global_stats([{'statistics': stats}])

        # Crear imagen de segmentación
        mask_pil = Image.fromarray(mask)
        buffer = io.BytesIO()
        mask_pil.save(buffer, format='PNG')
        mask_b64 = base64.b64encode(buffer.getvalue()).decode()

        # Crear imagen superpuesta
        overlay = create_overlay_image(image_array, mask)
        overlay_pil = Image.fromarray(overlay)
        buffer_overlay = io.BytesIO()
        overlay_pil.save(buffer_overlay, format='PNG')
        overlay_b64 = base64.b64encode(buffer_overlay.getvalue()).decode()

        return {
            'success': True,
            'segmentation_mask': mask_b64,
            'overlay_image': overlay_b64,
            'statistics': stats
        }

    except Exception as e:
        return {'error': str(e)}, 500

@app.route('/get_batch_history')
def get_batch_history():
    return jsonify({'history': batch_history})

@app.route('/get_dashboard_stats')
def get_dashboard_stats():
    return jsonify(global_stats)

@app.route('/process_batch', methods=['POST'])
def process_batch():
    try:
        files = request.files.getlist('images')
        if not files:
            return jsonify({'error': 'No images provided'}), 400

        results = []
        for file in files:
            if file.filename == '':
                continue

            # Procesar cada imagen
            image = Image.open(io.BytesIO(file.read()))
            image_array = np.array(image)

            prediction, mask, stats, resized_image = process_image_from_array(image_array)

            # Crear base64
            mask_pil = Image.fromarray(mask)
            buffer = io.BytesIO()
            mask_pil.save(buffer, format='PNG')
            mask_b64 = base64.b64encode(buffer.getvalue()).decode()

            overlay = create_overlay_image(image_array, mask)
            overlay_pil = Image.fromarray(overlay)
            buffer_overlay = io.BytesIO()
            overlay_pil.save(buffer_overlay, format='PNG')
            overlay_b64 = base64.b64encode(buffer_overlay.getvalue()).decode()

            results.append({
                'filename': file.filename,
                'segmentation_mask': mask_b64,
                'overlay_image': overlay_b64,
                'statistics': stats
            })

        # Guardar en historial
        batch_data = {
            'timestamp': datetime.now().isoformat(),
            'total_images': len(results),
            'results': results,
            'average_stats': calculate_batch_stats(results)
        }
        batch_history.append(batch_data)

        # Actualizar estadísticas globales
        update_global_stats(results)

        # Mantener solo los últimos 10 lotes
        if len(batch_history) > 10:
            batch_history.pop(0)

        return jsonify({
            'success': True,
            'results': results,
            'batch_stats': batch_data['average_stats']
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

def calculate_batch_stats(results):
    """Calcula estadísticas promedio del lote"""
    if not results:
        return {}

    all_stats = {}
    for result in results:
        for class_name, stat_data in result['statistics'].items():
            if class_name not in all_stats:
                all_stats[class_name] = []
            all_stats[class_name].append(stat_data['percentage'])

    avg_stats = {}
    for class_name, percentages in all_stats.items():
        avg_stats[class_name] = {
            'average_percentage': sum(percentages) / len(percentages),
            'min_percentage': min(percentages),
            'max_percentage': max(percentages),
            'images_count': len(percentages)
        }

    return avg_stats

def update_global_stats(results):
    """Actualiza estadísticas globales con nuevos resultados"""
    global global_stats

    # Actualizar contadores
    global_stats['total_images_processed'] += len(results)
    global_stats['total_batches_processed'] += 1
    global_stats['last_update'] = datetime.now().isoformat()

    # Calcular promedios de salud y cobertura de cultivos
    health_values = []
    crop_values = []

    for result in results:
        # Estimar índice de salud basado en cobertura de cultivos y biomasa
        crop_pct = result['statistics'].get('crop', {}).get('percentage', 0)
        biomass_pct = result['statistics'].get('biomass', {}).get('percentage', 0)
        soil_pct = result['statistics'].get('soil', {}).get('percentage', 0)

        # Índice de salud: cultivos + biomasa - suelo expuesto
        health_index = min(100, max(0, crop_pct + biomass_pct - soil_pct * 0.5))
        health_values.append(health_index)
        crop_values.append(crop_pct)

        # Actualizar distribución de clases
        for class_name, stat_data in result['statistics'].items():
            if class_name in global_stats['class_distribution']:
                global_stats['class_distribution'][class_name] += stat_data['percentage']

    # Calcular promedios
    if health_values:
        global_stats['avg_health_index'] = sum(health_values) / len(health_values)
    if crop_values:
        global_stats['avg_crop_coverage'] = sum(crop_values) / len(crop_values)

    # Normalizar distribución de clases
    total_class_pct = sum(global_stats['class_distribution'].values())
    if total_class_pct > 0:
        for class_name in global_stats['class_distribution']:
            global_stats['class_distribution'][class_name] /= total_class_pct
            global_stats['class_distribution'][class_name] *= 100  # Convertir a porcentaje

@app.route('/export_batch_report', methods=['POST'])
def export_batch_report():
    try:
        data = request.get_json()
        results = data.get('results', [])

        # Crear reporte detallado
        report = {
            'timestamp': datetime.now().isoformat(),
            'total_images': len(results),
            'summary': {
                'average_stats': {},
                'total_stats': {}
            },
            'individual_results': []
        }

        # Procesar resultados individuales
        all_stats = {}
        for item in results:
            result_data = item['result']
            filename = item['filename']

            # Agregar a resultados individuales
            report['individual_results'].append({
                'filename': filename,
                'statistics': result_data['statistics'],
                'timestamp': datetime.now().isoformat()
            })

            # Acumular estadísticas globales
            for class_name, stat_data in result_data['statistics'].items():
                if class_name not in all_stats:
                    all_stats[class_name] = []
                all_stats[class_name].append(stat_data['percentage'])

        # Calcular promedios y totales
        for class_name, percentages in all_stats.items():
            report['summary']['average_stats'][class_name] = {
                'average_percentage': sum(percentages) / len(percentages),
                'min_percentage': min(percentages),
                'max_percentage': max(percentages),
                'images_count': len(percentages)
            }

        # Crear archivo JSON
        import json
        from datetime import datetime

        filename = f"batch_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        return send_file(
            io.BytesIO(json.dumps(report, indent=2, ensure_ascii=False).encode('utf-8')),
            mimetype='application/json',
            as_attachment=True,
            download_name=filename
        )

    except Exception as e:
        return {'error': str(e)}, 500

def process_image_from_array(image_array):
    """Procesa imagen desde array numpy"""
    # Convertir a RGB si es necesario
    if len(image_array.shape) == 2:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
    elif image_array.shape[2] == 4:
        image_array = image_array[:, :, :3]

    # Redimensionar imagen original a 256x256 para consistencia
    resized_image = cv2.resize(image_array, (256, 256))

    # Preprocesar
    transformed = transform(image=resized_image)
    input_tensor = transformed['image'].unsqueeze(0).to(device)

    # Cargar modelo
    model = load_model()

    # Inferencia
    with torch.no_grad():
        output = model(input_tensor)
        prediction = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

    # Visualizar resultado
    mask, stats = visualize_segmentation(resized_image, prediction)

    return prediction, mask, stats

# Función principal
if __name__ == "__main__":
    print("🚀 Iniciando servidor web...")
    print("📱 Accede a http://localhost:5000 para usar la interfaz")
    app.run(debug=True, host='0.0.0.0', port=5000)

# Función principal (modo standalone)
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--web':
        print("🚀 Iniciando servidor web...")
        print("📱 Accede a http://localhost:5000 para usar la interfaz")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        # Ejemplo de uso standalone
        image_path = "processed_frame_001.png"  # Usar imagen existente
        try:
            result, mask, stats = process_image(image_path)
            print("Procesamiento completado")
            print("Estadísticas:", stats)
        except FileNotFoundError:
            print("Imagen no encontrada. Proporcione una ruta válida.")
            print("Uso: python main.py [--web]")