import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Leer el archivo
data = np.loadtxt("/content/sample_data/datos_C_curvaluz_pulsar.csv", delimiter=',', skiprows=1)

# Separar columnas vectorialmente
tiempo= data[:, 0]
flujo = data[:, 1]

# Definir parámetros
numero_periodos = 1000
puntos_por_periodo = 1000

# Se transforma el vector gigante (1,000,000,) en una matriz de (1000 x 1000)
matriz_datos = flujo.reshape((numero_periodos, puntos_por_periodo))

# Se promedian todos los periodos simultáneamente a lo largo de las filas
perfil_plegado = np.mean(matriz_datos, axis=0)

# Eje de fase normalizado (0 a 1)
fase = np.linspace(0, 1, puntos_por_periodo, endpoint=False)

# Ajuste del pulso
def modelo_pulsar(phi, A, mu, sigma, C):
    return A * np.exp(-((phi - mu)**2) / (2 * sigma**2)) + C

# Valores iniciales aproximados para el ajuste
amplitud_inicial = perfil_plegado.max() - perfil_plegado.min()
centro_inicial = fase[np.argmax(perfil_plegado)]
ancho_inicial = 0.03
desplazamiento_inicial = np.median(perfil_plegado)

p0 = [amplitud_inicial, centro_inicial, ancho_inicial, desplazamiento_inicial]


popt, pcov = curve_fit(modelo_pulsar, fase, perfil_plegado, p0=p0)
errors = np.sqrt(np.diag(pcov))

#Utilización de una función definida para parametrizar la curva y comparar con los datos obtenidos con el promedio.

from scipy.optimize import curve_fit

def gaussiana(x, amplitud, centro, ancho, desplazamiento):
  return amplitud * np.exp(-0.5 * ((x - centro)/ancho) **2) + desplazamiento

flujo_base = np.min(perfil_plegado)
amplitud_estimada = np.max(perfil_plegado - flujo_base)
indice_maximo = np.argmax(perfil_plegado)
centro_estimado = fase[indice_maximo]

estimacion_inicial = [amplitud_estimada, centro_estimado, 0.05, flujo_base]

parametros, covarianza = curve_fit(gaussiana, fase, perfil_plegado, p0=estimacion_inicial)

curva_ajustada = gaussiana(fase, *parametros)

errores = np.sqrt(np.diag(covarianza))

nombres = ["Amplitud", "Centro", "Ancho", "Desplazamiento"]
for nombre, valor, error in zip(nombres, parametros, errores):
  print(f"{nombre:10s}: {valor:.5f} +- {error:.5f}")
  

#Gráfico bruto.
fig, grafico_bruto = plt.subplots(figsize=(10, 4))

grafico_bruto.plot(tiempo, flujo, color='lightgray', linewidth=0.3, alpha=0.8, label='Datos en bruto')
grafico_bruto.set_title('Curva de Luz en Bruto', fontsize=12, fontweight='bold')
grafico_bruto.set_xlabel('Tiempo (s)')
grafico_bruto.set_ylabel('Flujo')
grafico_bruto.legend(loc='upper right')
grafico_bruto.grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.show()

#Gráfico final.

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4.5))
plt.plot(fase, flujo[:1000], color='lightgray', label='Datos en bruto')
plt.plot(fase, perfil_plegado, color='m', label='Perfil promediado')
plt.plot(fase, curva_ajustada, color='c', linewidth=2, label='Ajuste de función Gaussiana')

plt.xlabel('Puntos de tiempo en un periodo')
plt.ylabel('Flujo de luz')
plt.title('Datos en bruto vs Ajuste final')
plt.legend()

plt.tight_layout()
plt.show()