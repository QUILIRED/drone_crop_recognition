import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from PIL import Image
import io

# Simulación del funcionamiento de la app de reconocimiento de cultivos
class DroneCropRecognitionDemo:
    def __init__(self):
        self.classes = ['background', 'crop', 'soil', 'water', 'biomass', 'infrastructure']
        self.colors = {
            0: [0, 0, 0],        # background - negro
            1: [0, 255, 0],      # crop - verde
            2: [139, 69, 19],    # soil - marrón
            3: [0, 0, 255],      # water - azul
            4: [255, 255, 0],    # biomass - amarillo
            5: [128, 128, 128]   # infrastructure - gris
        }

    def generate_drone_image(self, width=640, height=480):
        """Genera una imagen simulada de drone con elementos agrícolas"""
        # Crear imagen base
        image = np.random.randint(100, 200, (height, width, 3), dtype=np.uint8)

        # Agregar elementos simulados
        # Cultivos (áreas verdes)
        cv2.rectangle(image, (50, 50), (200, 150), (34, 139, 34), -1)
        cv2.rectangle(image, (300, 100), (500, 200), (34, 139, 34), -1)

        # Suelo/tierra
        cv2.rectangle(image, (0, 200), (width, height), (139, 69, 19), -1)

        # Agua (río o canal)
        cv2.rectangle(image, (250, 300), (400, 350), (0, 191, 255), -1)

        # Infraestructura (caminos, edificios)
        cv2.rectangle(image, (100, 250), (150, 300), (128, 128, 128), -1)
        cv2.rectangle(image, (450, 250), (500, 300), (128, 128, 128), -1)

        # Agregar ruido para simular imagen real de drone
        noise = np.random.normal(0, 25, image.shape).astype(np.uint8)
        image = cv2.add(image, noise)

        return image

    def simulate_segmentation(self, image):
        """Simula el proceso de segmentación neuronal"""
        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)

        # Simular segmentación basada en colores
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Cultivos (verde)
        lower_green = np.array([35, 50, 50])
        upper_green = np.array([80, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        mask[green_mask > 0] = 1  # crop

        # Suelo (marrón)
        lower_brown = np.array([5, 50, 50])
        upper_brown = np.array([20, 255, 255])
        brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)
        mask[brown_mask > 0] = 2  # soil

        # Agua (azul)
        lower_blue = np.array([90, 50, 50])
        upper_blue = np.array([130, 255, 255])
        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
        mask[blue_mask > 0] = 3  # water

        # Infraestructura (gris) - detectar áreas grises
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) > 1000:  # áreas grandes
                cv2.drawContours(mask, [contour], -1, 5, -1)  # infrastructure

        # Simular biomasa (áreas densas de vegetación)
        kernel = np.ones((5,5), np.uint8)
        dilated_green = cv2.dilate(green_mask, kernel, iterations=2)
        biomass_mask = cv2.subtract(dilated_green, green_mask)
        mask[biomass_mask > 0] = 4  # biomass

        return mask

    def create_colored_mask(self, mask):
        """Convierte máscara de segmentación a imagen coloreada"""
        height, width = mask.shape
        colored_mask = np.zeros((height, width, 3), dtype=np.uint8)

        for class_id, color in self.colors.items():
            colored_mask[mask == class_id] = color

        return colored_mask

    def calculate_statistics(self, mask):
        """Calcula estadísticas de las clases detectadas"""
        total_pixels = mask.size
        unique, counts = np.unique(mask, return_counts=True)

        stats = {}
        for class_id, count in zip(unique, counts):
            class_name = self.classes[class_id] if class_id < len(self.classes) else f'class_{class_id}'
            stats[class_name] = {
                'pixels': int(count),
                'percentage': float(count / total_pixels * 100)
            }

        return stats

    def simulate_video_processing(self, num_frames=10, delay=1.0):
        """Simula el procesamiento de un video de drone"""
        print("🚁 SIMULACIÓN: Reconocimiento de Cultivos con Drone")
        print("=" * 60)
        print("Iniciando procesamiento de video desde drone...")
        print()

        for frame_num in range(1, num_frames + 1):
            print(f"📹 Procesando frame {frame_num}/{num_frames}")

            # Generar imagen simulada
            original_image = self.generate_drone_image()

            # Simular procesamiento neuronal
            print("   🤖 Ejecutando modelo de segmentación...")
            time.sleep(0.5)  # Simular tiempo de procesamiento

            mask = self.simulate_segmentation(original_image)
            colored_mask = self.create_colored_mask(mask)
            stats = self.calculate_statistics(mask)

            # Mostrar resultados
            print("   ✅ Segmentación completada")
            print("   📊 Estadísticas detectadas:")

            for class_name, data in stats.items():
                if data['percentage'] > 1.0:  # Solo mostrar clases significativas
                    print(".1f")

            # Crear imagen combinada para visualización
            combined = cv2.addWeighted(original_image, 0.7, colored_mask, 0.3, 0)

            # Guardar frame procesado
            output_path = f"processed_frame_{frame_num:03d}.png"
            cv2.imwrite(output_path, combined)
            print(f"   💾 Frame guardado: {output_path}")

            # Simular transmisión a app móvil
            print("   📡 Enviando datos a aplicación móvil...")
            print("   📱 Actualizando dashboard en tiempo real...")
            print()

            time.sleep(delay)

        print("🎉 Procesamiento de video completado!")
        print("📁 Frames procesados guardados en el directorio actual")
        print()
        print("🌐 API Endpoints disponibles:")
        print("   POST /process_image - Procesar imagen individual")
        print("   GET /status - Estado del modelo")
        print("   POST /train - Reentrenar modelo")
        print()

    def simulate_api_demo(self):
        """Simula el funcionamiento de la API"""
        print("🌐 SIMULACIÓN: API REST de la Aplicación")
        print("=" * 60)

        # Simular solicitud a /status
        print("GET /status")
        print("Respuesta:")
        print('''{
  "model_loaded": true,
  "device": "cuda",
  "classes": ["background", "crop", "soil", "water", "biomass", "infrastructure"]
}''')
        print()

        # Simular procesamiento de imagen
        print("POST /process_image")
        print("Enviando imagen de drone...")
        print("Procesando...")

        # Generar resultados simulados
        image = self.generate_drone_image()
        mask = self.simulate_segmentation(image)
        stats = self.calculate_statistics(mask)

        print("Respuesta:")
        response = {
            "success": True,
            "statistics": stats,
            "classes": self.classes
        }

        import json
        print(json.dumps(response, indent=2))
        print()

    def run_full_demo(self):
        """Ejecuta la demostración completa"""
        print("🎬 DEMOSTRACIÓN COMPLETA: Sistema de Reconocimiento de Cultivos con IA")
        print("=" * 80)
        print()

        # Parte 1: Simulación de video
        self.simulate_video_processing(num_frames=5, delay=0.5)

        # Parte 2: Simulación de API
        self.simulate_api_demo()

        # Parte 3: Resumen final
        print("🏆 RESUMEN DEL SISTEMA")
        print("=" * 60)
        print("✅ Segmentación semántica en tiempo real")
        print("✅ 6 clases reconocidas: cultivo, suelo, agua, biomasa, infraestructura")
        print("✅ API REST para integración con drones")
        print("✅ Procesamiento de video frame-by-frame")
        print("✅ Dashboard en tiempo real")
        print("✅ Modelo basado en U-Net + ResNet34")
        print("✅ Soporte para estimación de biomasa")
        print()
        print("🚀 El sistema está listo para despliegue en campo!")
        print("💡 Próximos pasos: Integrar con SDK de drones reales")

if __name__ == "__main__":
    demo = DroneCropRecognitionDemo()
    demo.run_full_demo()