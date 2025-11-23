import cv2
import numpy as np
import time
import json
from datetime import datetime
import threading
import queue
from typing import Dict, List, Optional
import os

class MobileAppDemo:
    """
    Simulación de aplicación móvil para control de drones agrícolas
    Incluye dashboard en tiempo real, mapas GPS y reportes
    """

    def __init__(self):
        self.mission_data = []
        self.real_time_updates = []
        self.gps_coordinates = []
        self.analysis_results = []
        self.is_connected = False
        self.current_mission = None

    def connect_to_drone_system(self) -> bool:
        """Conecta con el sistema de drones"""
        print("📱 Conectando con sistema de drones...")
        time.sleep(1)
        self.is_connected = True
        print("✅ Conectado al sistema de drones")
        return True

    def start_mission_monitoring(self, mission_config: Dict):
        """Inicia monitoreo de misión"""
        self.current_mission = mission_config
        self.mission_data = []
        print(f"🎯 Iniciando monitoreo de misión: {mission_config.get('name', 'Misión agrícola')}")
        print(f"📍 Área objetivo: {mission_config.get('area', 'No especificada')}")

    def receive_real_time_update(self, update_data: Dict):
        """Recibe actualización en tiempo real del drone"""
        timestamp = datetime.now().isoformat()

        update = {
            "timestamp": timestamp,
            "type": update_data.get("type", "unknown"),
            "data": update_data.get("data", {}),
            "mission_progress": update_data.get("mission_progress", "0/0")
        }

        self.real_time_updates.append(update)

        # Procesar según tipo de actualización
        if update["type"] == "analysis_update":
            self.process_analysis_update(update)
        elif update["type"] == "position_update":
            self.process_position_update(update)
        elif update["type"] == "mission_status":
            self.process_mission_status(update)

    def process_analysis_update(self, update: Dict):
        """Procesa actualización de análisis agrícola"""
        data = update["data"]
        progress = update["mission_progress"]

        print(f"\n📊 [{update['timestamp'][:19]}] ANÁLISIS RECIBIDO - {progress}")
        print("-" * 50)

        # Mostrar estadísticas
        if "statistics" in data:
            stats = data["statistics"]
            print("📈 Estadísticas de segmentación:")
            for class_name, stat_data in stats.items():
                if stat_data["percentage"] > 1.0:
                    print(".1f")

        # Mostrar métricas agrícolas
        if "agricultural_metrics" in data:
            metrics = data["agricultural_metrics"]
            print("🌾 Métricas agrícolas:")
            print(".2f")
            print(".2f")
            print(".2f")
            print(".2f")
            print(".2f")
        # Mostrar GPS
        if "gps" in data:
            gps = data["gps"]
            print(".6f")
        print()

        # Almacenar para análisis posterior
        self.analysis_results.append({
            "timestamp": update["timestamp"],
            "metrics": data.get("agricultural_metrics", {}),
            "gps": data.get("gps", {}),
            "statistics": data.get("statistics", {})
        })

    def process_position_update(self, update: Dict):
        """Procesa actualización de posición GPS"""
        position = update["data"]
        self.gps_coordinates.append({
            "timestamp": update["timestamp"],
            "lat": position.get("lat", 0),
            "lon": position.get("lon", 0),
            "alt": position.get("alt", 0)
        })

        print(f"📍 [{update['timestamp'][:19]}] Posición actualizada: "
              ".6f")
    def process_mission_status(self, update: Dict):
        """Procesa actualización de estado de misión"""
        status = update["data"]
        print(f"🚁 [{update['timestamp'][:19]}] Estado de misión: {status.get('status', 'Desconocido')}")

    def display_dashboard(self):
        """Muestra dashboard en tiempo real"""
        if not self.analysis_results:
            print("📊 Dashboard vacío - esperando datos...")
            return

        print("\n" + "="*60)
        print("📱 DASHBOARD AGRÍCOLA EN TIEMPO REAL")
        print("="*60)

        # Estadísticas generales
        total_analyses = len(self.analysis_results)
        avg_health = np.mean([r["metrics"].get("crop_health_index", 0) for r in self.analysis_results])
        avg_moisture = np.mean([r["metrics"].get("moisture_index", 0) for r in self.analysis_results])
        avg_biomass = np.mean([r["metrics"].get("biomass_density", 0) for r in self.analysis_results])

        print("📊 ESTADÍSTICAS GENERALES:")
        print(f"   🔍 Puntos analizados: {total_analyses}")
        print(".2f")
        print(".2f")
        print(".2f")
        # Estado de salud general
        if avg_health > 1.5:
            health_status = "🟢 EXCELENTE"
        elif avg_health > 0.8:
            health_status = "🟡 BUENO"
        elif avg_health > 0.5:
            health_status = "🟠 REGULAR"
        else:
            health_status = "🔴 CRÍTICO"

        print(f"   💚 Estado general: {health_status}")

        # Última actualización
        if self.analysis_results:
            last_update = self.analysis_results[-1]["timestamp"]
            print(f"   🕒 Última actualización: {last_update[:19]}")

        # Mapa de calor de salud
        print("\n🌡️ MAPA DE CALOR DE SALUD:")
        health_values = [r["metrics"].get("crop_health_index", 0) for r in self.analysis_results]
        self.display_health_heatmap(health_values)

        # Alertas y recomendaciones
        alerts = self.generate_alerts()
        if alerts:
            print("\n🚨 ALERTAS ACTIVAS:")
            for alert in alerts:
                print(f"   {alert}")

        recommendations = self.generate_recommendations()
        if recommendations:
            print("\n💡 RECOMENDACIONES:")
            for rec in recommendations:
                print(f"   {rec}")

        print("\n" + "="*60)

    def display_health_heatmap(self, health_values: List[float]):
        """Muestra un mapa de calor simple de salud de cultivos"""
        if not health_values:
            return

        # Crear representación visual simple
        max_val = max(health_values)
        min_val = min(health_values)

        print("   Salud por punto de análisis:")
        for i, health in enumerate(health_values):
            # Crear barra visual
            bar_length = int(health * 20)  # Escala a 20 caracteres
            bar = "█" * bar_length + "░" * (20 - bar_length)
            status = "🟢" if health > 1.5 else "🟡" if health > 0.8 else "🟠" if health > 0.5 else "🔴"
            print(".2f")
    def generate_alerts(self) -> List[str]:
        """Genera alertas basadas en los datos"""
        alerts = []

        if not self.analysis_results:
            return alerts

        # Verificar salud crítica
        critical_health = [r for r in self.analysis_results
                          if r["metrics"].get("crop_health_index", 1) < 0.5]
        if critical_health:
            alerts.append(f"🚨 {len(critical_health)} zonas con salud crítica (< 0.5)")

        # Verificar humedad baja
        low_moisture = [r for r in self.analysis_results
                       if r["metrics"].get("moisture_index", 0.5) < 0.3]
        if low_moisture:
            alerts.append(f"💧 {len(low_moisture)} zonas con humedad baja")

        # Verificar biomasa baja
        low_biomass = [r for r in self.analysis_results
                      if r["metrics"].get("biomass_density", 50) < 30]
        if low_biomass:
            alerts.append(f"🌾 {len(low_biomass)} zonas con baja densidad de biomasa")

        return alerts

    def generate_recommendations(self) -> List[str]:
        """Genera recomendaciones basadas en el análisis"""
        recommendations = []

        if not self.analysis_results:
            return recommendations

        avg_health = np.mean([r["metrics"].get("crop_health_index", 1) for r in self.analysis_results])
        avg_moisture = np.mean([r["metrics"].get("moisture_index", 0.5) for r in self.analysis_results])

        if avg_health < 0.8:
            recommendations.append("🌱 Programar fertilización en zonas de baja salud")
            recommendations.append("🔬 Realizar análisis de suelo en áreas críticas")

        if avg_moisture < 0.4:
            recommendations.append("💧 Implementar sistema de riego en zonas secas")
            recommendations.append("📅 Programar monitoreo continuo de humedad")

        if avg_health > 1.5:
            recommendations.append("✅ Condiciones óptimas - mantener prácticas actuales")

        recommendations.append("📊 Generar reporte semanal de evolución")
        recommendations.append("🗺️ Actualizar mapas de rendimiento por zona")

        return recommendations

    def export_mission_report(self, filename: str = None):
        """Exporta reporte completo de la misión"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"mission_report_{timestamp}.json"

        report = {
            "mission_info": self.current_mission or {},
            "summary": {
                "total_analyses": len(self.analysis_results),
                "date_range": {
                    "start": self.analysis_results[0]["timestamp"] if self.analysis_results else None,
                    "end": self.analysis_results[-1]["timestamp"] if self.analysis_results else None
                },
                "average_metrics": {
                    "crop_health_index": np.mean([r["metrics"].get("crop_health_index", 0) for r in self.analysis_results]) if self.analysis_results else 0,
                    "moisture_index": np.mean([r["metrics"].get("moisture_index", 0) for r in self.analysis_results]) if self.analysis_results else 0,
                    "biomass_density": np.mean([r["metrics"].get("biomass_density", 0) for r in self.analysis_results]) if self.analysis_results else 0
                }
            },
            "detailed_results": self.analysis_results,
            "alerts": self.generate_alerts(),
            "recommendations": self.generate_recommendations(),
            "gps_track": self.gps_coordinates
        }

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"📄 Reporte exportado: {filename}")
        return filename

# Función de demostración
def run_mobile_app_demo():
    """Demostración completa de la app móvil"""
    print("📱 DEMOSTRACIÓN: App Móvil para Control de Drones Agrícolas")
    print("=" * 70)

    app = MobileAppDemo()

    # 1. Conectar con sistema
    print("\n1️⃣ Conectando con sistema de drones...")
    if not app.connect_to_drone_system():
        print("❌ Falló conexión")
        return

    # 2. Configurar misión
    mission_config = {
        "name": "Monitoreo Campo Norte - Semana 45",
        "area": "Campo Norte (25 hectáreas)",
        "crop_type": "Maíz",
        "start_time": datetime.now().isoformat(),
        "waypoints": 5,
        "altitude": 50.0
    }

    app.start_mission_monitoring(mission_config)

    # 3. Simular recepción de datos en tiempo real
    print("\n2️⃣ Recibiendo datos en tiempo real...")

    # Datos simulados de análisis
    simulated_data = [
        {
            "type": "analysis_update",
            "data": {
                "statistics": {
                    "crop": {"pixels": 150000, "percentage": 48.8},
                    "soil": {"pixels": 120000, "percentage": 39.0},
                    "biomass": {"pixels": 36000, "percentage": 11.7},
                    "water": {"pixels": 2000, "percentage": 0.6}
                },
                "agricultural_metrics": {
                    "crop_health_index": 1.85,
                    "moisture_index": 0.65,
                    "infrastructure_density": 0.0,
                    "biomass_density": 11.7,
                    "soil_exposure": 39.0
                },
                "gps": {"lat": 4.609710, "lon": -74.081750, "alt": 50.0}
            },
            "mission_progress": "1/5"
        },
        {
            "type": "analysis_update",
            "data": {
                "statistics": {
                    "crop": {"pixels": 145000, "percentage": 47.1},
                    "soil": {"pixels": 125000, "percentage": 40.6},
                    "biomass": {"pixels": 38000, "percentage": 12.3},
                    "water": {"pixels": 1000, "percentage": 0.3}
                },
                "agricultural_metrics": {
                    "crop_health_index": 1.72,
                    "moisture_index": 0.58,
                    "infrastructure_density": 0.0,
                    "biomass_density": 12.3,
                    "soil_exposure": 40.6
                },
                "gps": {"lat": 4.609810, "lon": -74.081850, "alt": 50.0}
            },
            "mission_progress": "2/5"
        },
        {
            "type": "analysis_update",
            "data": {
                "statistics": {
                    "crop": {"pixels": 140000, "percentage": 45.5},
                    "soil": {"pixels": 130000, "percentage": 42.2},
                    "biomass": {"pixels": 32000, "percentage": 10.4},
                    "water": {"pixels": 8000, "percentage": 2.6}
                },
                "agricultural_metrics": {
                    "crop_health_index": 1.45,
                    "moisture_index": 0.72,
                    "infrastructure_density": 0.0,
                    "biomass_density": 10.4,
                    "soil_exposure": 42.2
                },
                "gps": {"lat": 4.609910, "lon": -74.081950, "alt": 50.0}
            },
            "mission_progress": "3/5"
        },
        {
            "type": "analysis_update",
            "data": {
                "statistics": {
                    "crop": {"pixels": 155000, "percentage": 50.3},
                    "soil": {"pixels": 115000, "percentage": 37.4},
                    "biomass": {"pixels": 40000, "percentage": 13.0},
                    "water": {"pixels": 500, "percentage": 0.2}
                },
                "agricultural_metrics": {
                    "crop_health_index": 1.92,
                    "moisture_index": 0.45,
                    "infrastructure_density": 0.0,
                    "biomass_density": 13.0,
                    "soil_exposure": 37.4
                },
                "gps": {"lat": 4.610010, "lon": -74.082050, "alt": 50.0}
            },
            "mission_progress": "4/5"
        },
        {
            "type": "analysis_update",
            "data": {
                "statistics": {
                    "crop": {"pixels": 148000, "percentage": 48.1},
                    "soil": {"pixels": 122000, "percentage": 39.6},
                    "biomass": {"pixels": 35000, "percentage": 11.4},
                    "water": {"pixels": 3000, "percentage": 1.0}
                },
                "agricultural_metrics": {
                    "crop_health_index": 1.68,
                    "moisture_index": 0.52,
                    "infrastructure_density": 0.0,
                    "biomass_density": 11.4,
                    "soil_exposure": 39.6
                },
                "gps": {"lat": 4.610110, "lon": -74.082150, "alt": 50.0}
            },
            "mission_progress": "5/5"
        }
    ]

    # Procesar datos simulados
    for data in simulated_data:
        app.receive_real_time_update(data)
        time.sleep(0.8)  # Simular delay entre actualizaciones

    # 4. Mostrar dashboard final
    print("\n3️⃣ Dashboard final:")
    app.display_dashboard()

    # 5. Exportar reporte
    print("\n4️⃣ Exportando reporte...")
    report_file = app.export_mission_report()

    print("\n🎉 DEMOSTRACIÓN COMPLETADA!")
    print("✅ Datos procesados en tiempo real")
    print("✅ Dashboard interactivo generado")
    print("✅ Alertas y recomendaciones calculadas")
    print(f"✅ Reporte exportado: {report_file}")
    print("\n📱 La app móvil está lista para despliegue en campo!")

if __name__ == "__main__":
    run_mobile_app_demo()