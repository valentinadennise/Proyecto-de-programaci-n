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
