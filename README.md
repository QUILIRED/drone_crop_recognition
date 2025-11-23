# 🚁 Sistema de Reconocimiento de Cultivos con Drones

Una plataforma avanzada de agricultura de precisión que utiliza inteligencia artificial para analizar imágenes de drones y proporcionar insights detallados sobre cultivos, suelo, agua y biomasa.

## 📋 Tabla de Contenidos

- [Características](#-características)
- [Instalación](#-instalación)
- [Uso](#-uso)
- [API REST](#-api-rest)
- [Funcionalidades Avanzadas](#-funcionalidades-avanzadas)
- [Arquitectura](#-arquitectura)
- [Tecnologías](#-tecnologías)
- [Contribución](#-contribución)
- [Licencia](#-licencia)

## 🌟 Características

### ✅ **Dashboard en Tiempo Real**
- **Métricas principales**: Imágenes procesadas, salud promedio, cobertura de cultivos, lotes totales
- **Indicadores de tendencia**: Flechas direccionales con porcentajes de cambio
- **Gráficos visuales**: Distribución por clases y tendencias históricas
- **Sistema de alertas**: Estados críticos, advertencias y confirmaciones de salud
- **Actualización automática**: Cada 30 segundos sin recargar la página

### ✅ **Análisis en Tiempo Real**
- Procesamiento de imágenes individuales con resultados instantáneos
- Segmentación automática de cultivos, suelo, agua, biomasa e infraestructura
- Visualización de máscaras de colores y superposiciones

### ✅ **Procesamiento por Lotes**
- Análisis masivo de múltiples imágenes simultáneamente
- Interfaz de cuadrícula para comparación visual
- Estadísticas globales del lote completo
- Progreso visual durante el procesamiento

### ✅ **Filtros Avanzados**
- Filtrado por tipo de clase (cultivos, suelo, agua, biomasa, infraestructura)
- Rangos de porcentaje personalizables (mínimo/máximo)
- Aplicación de filtros en tiempo real sin recargar
- Resultados dinámicos y actualizaciones automáticas

### ✅ **Comparación Histórica**
- Historial persistente de los últimos 10 lotes procesados
- Comparación visual de estadísticas entre lotes
- Análisis de tendencias temporales
- Vista detallada de evolución por fecha

### ✅ **Integración GPS**
- Mapa interactivo con marcadores GPS automáticos
- Adición manual de coordenadas geográficas
- Visualización geográfica de áreas analizadas
- Lista de marcadores con timestamps
- Centro y control del mapa

### ✅ **Exportación de Reportes**
- Reportes JSON completos con metadatos detallados
- Estadísticas por imagen individual y promedios globales
- Descarga automática de archivos estructurados
- Información histórica y tendencias

### ✅ **API REST Completa**
- Endpoints para integración con aplicaciones móviles
- Respuestas JSON estructuradas y consistentes
- Compatible con `mobile_app_demo.py`
- Documentación completa de todos los endpoints

## 🛠️ Instalación

### Prerrequisitos
- Python 3.8+
- pip
- Git

### Instalación Paso a Paso

1. **Clona el repositorio:**
```bash
git clone https://github.com/tu-usuario/drone_crop_recognition.git
cd drone_crop_recognition
```

2. **Crea un entorno virtual:**
```bash
python3 -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

3. **Instala las dependencias:**
```bash
pip install -r requirements.txt
```

4. **Instala Flask adicionalmente:**
```bash
pip install flask
```

## 🚀 Uso

### Modo Interfaz Web
```bash
python main.py --web
```
Accede a `http://localhost:5000` en tu navegador.

### Modo Standalone
```bash
python main.py
```
Procesa una imagen específica desde el código.

## 📱 Interfaz Web

### Secciones Principales

#### 1. **Dashboard en Tiempo Real**
- **Métricas principales**: Contadores con indicadores de tendencia
- **Gráficos visuales**: Distribución de clases y tendencias históricas
- **Sistema de alertas**: Estados del sistema y recomendaciones
- **Actualización automática**: Datos frescos cada 30 segundos

#### 2. **Análisis Individual**
- Sube una imagen de drone con arrastrar y soltar
- Procesamiento instantáneo con barra de progreso
- Visualización triple: original, segmentación y superposición
- Estadísticas detalladas por clase con colores diferenciados

#### 3. **Procesamiento por Lotes**
- Selección múltiple de imágenes simultáneamente
- Procesamiento secuencial con progreso visual
- Vista de cuadrícula comparativa de resultados
- Estadísticas globales y por imagen individual

#### 4. **Filtros Avanzados**
- **Por clase**: Dropdown con todas las categorías disponibles
- **Por rango**: Controles deslizantes para porcentajes min/max
- **Aplicación en tiempo real**: Resultados filtrados instantáneamente
- **Limpieza**: Botón para resetear todos los filtros

#### 5. **Comparación Histórica**
- Historial visual de los últimos lotes procesados
- Comparación lado a lado de estadísticas
- Identificación automática de tendencias
- Detalles expandibles por lote

#### 6. **Mapa GPS Interactivo**
- Mapa visual con marcadores automáticos de procesamientos
- Entrada manual de coordenadas GPS
- Lista de ubicaciones con timestamps
- Controles de centrado y limpieza de marcadores

## 🔌 API REST

### Endpoints Disponibles

#### `GET /get_dashboard_stats`
Obtiene estadísticas globales del dashboard en tiempo real.
```json
{
  "total_images_processed": 25,
  "total_batches_processed": 3,
  "avg_health_index": 68.5,
  "avg_crop_coverage": 42.3,
  "class_distribution": {
    "crop": 45.2,
    "soil": 32.1,
    "water": 12.3,
    "biomass": 8.4,
    "infrastructure": 2.0
  },
  "last_update": "2025-10-28T19:31:00"
}
```

#### `POST /process_image`
Procesa una imagen individual y actualiza el dashboard.
```json
{
  "image": "file",
  "response": {
    "success": true,
    "segmentation_mask": "base64_string",
    "overlay_image": "base64_string",
    "statistics": {
      "crop": {"pixels": 150000, "percentage": 48.8},
      "soil": {"pixels": 120000, "percentage": 39.0},
      "water": {"pixels": 8000, "percentage": 2.6},
      "biomass": {"pixels": 12000, "percentage": 3.9},
      "infrastructure": {"pixels": 10000, "percentage": 3.2}
    }
  }
}
```

#### `POST /process_batch`
Procesa múltiples imágenes y actualiza estadísticas globales.
```json
{
  "images": ["file1", "file2", "file3", "file4", "file5"],
  "response": {
    "success": true,
    "results": [
      {
        "filename": "drone_image_001.jpg",
        "segmentation_mask": "base64_string",
        "overlay_image": "base64_string",
        "statistics": {...}
      }
    ],
    "batch_stats": {
      "average_percentage": 45.2,
      "min_percentage": 40.1,
      "max_percentage": 50.3,
      "images_count": 5
    }
  }
}
```

#### `GET /get_batch_history`
Obtiene historial completo de lotes procesados.
```json
{
  "history": [
    {
      "timestamp": "2025-10-28T19:00:00",
      "total_images": 5,
      "average_stats": {
        "crop": {"average_percentage": 45.2, "min_percentage": 40.1, "max_percentage": 50.3},
        "soil": {"average_percentage": 32.1, "min_percentage": 28.5, "max_percentage": 35.2}
      },
      "results": [...]
    }
  ]
}
```

#### `POST /export_batch_report`
Exporta reporte JSON completo del lote con metadatos.
```json
{
  "results": [...],
  "response": {
    "filename": "batch_report_20251028_193000.json",
    "download_url": "/download/batch_report_20251028_193000.json"
  }
}
```

## 🎯 Funcionalidades Avanzadas

### Filtros Inteligentes
- **Por clase**: Filtra imágenes que contengan porcentajes específicos de cultivos, suelo, etc.
- **Por rango**: Establece umbrales mínimo y máximo de cobertura
- **Tiempo real**: Los filtros se aplican sin recargar la página

### Comparación Histórica
- **Persistencia**: Los últimos 10 lotes se mantienen en memoria
- **Métricas**: Comparación de promedios, mínimos y máximos
- **Tendencias**: Identificación de cambios en la salud de cultivos

### Mapa GPS Interactivo
- **Marcadores automáticos**: Se agregan al procesar lotes
- **Entrada manual**: Agrega coordenadas específicas
- **Visualización**: Mapa simple con lista de ubicaciones

### Reportes Completos
- **JSON estructurado**: Incluye todas las estadísticas y metadatos
- **Por lote**: Estadísticas globales y por imagen
- **Históricas**: Comparaciones entre diferentes procesamientos

## 🏗️ Arquitectura

```
drone_crop_recognition/
├── main.py                 # Aplicación principal Flask
├── app.py                  # API REST adicional
├── mobile_app_demo.py      # Demo de app móvil
├── model.py               # Definición del modelo
├── train.py               # Entrenamiento del modelo
├── data_preparation.py    # Preparación de datos
├── demo_simulation.py     # Simulación de datos
├── drone_integration.py   # Integración con drones
├── requirements.txt       # Dependencias Python
├── README.md             # Esta documentación
└── processed_frame_*.png # Imágenes de ejemplo
```

### Componentes Principales

#### **main.py**
- Servidor Flask principal
- Interfaz web completa
- API REST para procesamiento
- Gestión de historial y filtros

#### **model.py**
- Definición del modelo U-Net
- Funciones de carga y guardado
- Arquitectura de segmentación

#### **mobile_app_demo.py**
- Simulación de aplicación móvil
- Dashboard en tiempo real
- Conexión simulada con drones

## 💻 Tecnologías

- **Backend**: Python 3.8+, Flask
- **IA/ML**: PyTorch, Segmentation Models Pytorch
- **Computer Vision**: OpenCV, Albumentations
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **API**: RESTful JSON
- **Visualización**: Matplotlib, PIL

### Dependencias Principales
```
torch>=2.0.0
torchvision>=0.15.0
segmentation-models-pytorch>=0.3.0
flask>=3.0.0
opencv-python>=4.8.0
albumentations>=1.3.0
numpy>=1.24.0
matplotlib>=3.7.0
```

## 📊 Clases de Segmentación

| Clase | Color | Descripción |
|-------|-------|-------------|
| Background | Negro | Fondo/área no clasificada |
| Crop | Verde | Cultivos agrícolas |
| Soil | Marrón | Suelo expuesto |
| Water | Azul | Cuerpos de agua |
| Biomass | Amarillo | Biomasa/residuos orgánicos |
| Infrastructure | Gris | Infraestructura (caminos, edificios) |

## 🔧 Configuración

### Variables de Entorno
```bash
export FLASK_ENV=development
export FLASK_DEBUG=1
```

### Configuración del Modelo
```python
# En main.py
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_path = "best_model.pth"  # Opcional
num_classes = 6
```

## 📈 Métricas y Estadísticas

### Dashboard en Tiempo Real
- **Imágenes procesadas**: Contador acumulativo total con tendencias diarias
- **Índice de salud promedio**: Cálculo inteligente (cultivos + biomasa - suelo_expuesto × 0.5)
- **Cobertura de cultivos**: Porcentaje promedio de área agrícola con indicadores de cambio
- **Lotes procesados**: Número total de lotes analizados con frecuencia semanal
- **Tendencias automáticas**: Flechas direccionales (↗️ mejora, ↘️ declive) con porcentajes
- **Actualización automática**: Datos frescos cada 30 segundos sin intervención

### Sistema de Alertas Inteligente
- **🟢 Saludable**: Índice de salud > 60% - Condiciones óptimas
- **🟡 Advertencia**: Índice de salud 40-60% - Monitoreo recomendado
- **🔴 Crítico**: Índice de salud < 40% - Acción inmediata requerida
- **Estado del sistema**: Información operativa y rendimiento del procesamiento

### Por Imagen Individual
- **Porcentaje por clase**: Cobertura precisa de cada tipo de terreno con colores diferenciados
- **Píxeles totales**: Conteo absoluto de píxeles por clase
- **Distribución visual**: Gráficos circulares y barras por categoría
- **Estadísticas normalizadas**: Porcentajes y métricas absolutas comparables

### Por Lote Completo
- **Promedios globales**: Estadísticas promedio de todas las imágenes del lote
- **Mínimos/máximos**: Rangos de variación entre imágenes con desviaciones
- **Desviación estándar**: Medida de consistencia y variabilidad del lote
- **Tendencias históricas**: Comparación automática con lotes anteriores
- **Distribución de clases**: Promedio global por tipo de terreno

### Análisis de Tendencias
- **Comparación temporal**: Evolución de métricas a lo largo del tiempo
- **Identificación de patrones**: Cambios significativos en salud y cobertura
- **Alertas predictivas**: Detección temprana de problemas potenciales
- **Reportes históricos**: Acceso a datos de procesamientos anteriores

## 🚀 Despliegue

### Desarrollo Local
```bash
python main.py --web
```

### Producción
```bash
gunicorn -w 4 -b 0.0.0.0:5000 main:app
```

### Docker
Para ejecutar la aplicación en un contenedor Docker:

1. **Construir la imagen:**
```bash
docker build -t drone-crop-recognition .
```

2. **Ejecutar el contenedor:**
```bash
docker run -p 5000:5000 drone-crop-recognition
```

3. **O usar Docker Compose:**
```bash
docker-compose up -d
```

Accede a `http://localhost:5000` en tu navegador.

### Despliegue en Producción
- **Heroku:** Compatible con buildpacks de Python
- **Railway:** Despliegue directo desde GitHub
- **Render:** Servicio de hosting gratuito para aplicaciones web
- **AWS/GCP/Azure:** Para despliegues escalables

### Variables de Entorno
```bash
export FLASK_ENV=production
export FLASK_DEBUG=0
export PORT=5000
```

## 🤝 Contribución

1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📝 Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para más detalles.

## 🙏 Agradecimientos

- **PyTorch** por el framework de deep learning
- **Segmentation Models Pytorch** por los modelos pre-entrenados
- **Flask** por el framework web
- **OpenCV** por las herramientas de computer vision

## 📞 Soporte

Para soporte técnico o preguntas:
- Abre un issue en GitHub
- Revisa la documentación en el wiki
- Contacta al equipo de desarrollo

## 🎯 Casos de Uso

### Para Agricultores
- **Monitoreo continuo** del estado de los cultivos
- **Detección temprana** de problemas de salud vegetal
- **Optimización de riego** basada en análisis de humedad
- **Planificación de fertilización** según necesidades del suelo
- **Seguimiento de rendimiento** por zonas del campo

### Para Técnicos Agrícolas
- **Análisis comparativo** entre diferentes variedades
- **Evaluación de tratamientos** y su efectividad
- **Mapeo de zonas problemáticas** para intervención
- **Reportes detallados** para clientes y stakeholders
- **Tendencias históricas** para planificación estratégica

### Para Empresas Agrícolas
- **Escalabilidad**: Procesamiento de grandes volúmenes de imágenes
- **Integración**: API REST para sistemas existentes
- **Automatización**: Procesos batch para monitoreo regular
- **Reportes**: Documentación completa para cumplimiento normativo
- **ROI medible**: Optimización de recursos y reducción de pérdidas

## 🔄 Flujo de Trabajo Típico

1. **Captura**: Imágenes tomadas por drones en campo
2. **Subida**: Archivos enviados vía web o API
3. **Procesamiento**: Análisis automático con IA
4. **Visualización**: Resultados en dashboard en tiempo real
5. **Análisis**: Filtros y comparación histórica
6. **Reportes**: Exportación de datos estructurados
7. **Acción**: Toma de decisiones basada en insights

## 🚀 Roadmap

### Próximas Funcionalidades
- [ ] **Modelos avanzados**: Integración con modelos de detección de plagas
- [ ] **Análisis temporal**: Series de tiempo y predicciones
- [ ] **Integración IoT**: Conexión con sensores de campo
- [ ] **Aplicación móvil nativa**: App dedicada para smartphones
- [ ] **Machine Learning**: Modelos personalizables por usuario
- [ ] **API GraphQL**: Consultas más flexibles y eficientes

### Mejoras Planificadas
- [ ] **Rendimiento**: Optimización para procesamiento masivo
- [ ] **Escalabilidad**: Arquitectura distribuida
- [ ] **Seguridad**: Autenticación y encriptación
- [ ] **Multilingual**: Soporte para múltiples idiomas
- [ ] **Offline**: Funcionalidad sin conexión a internet

---

**Desarrollado con ❤️ para la agricultura de precisión**

*Última actualización: Octubre 2025*