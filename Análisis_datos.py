import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.signal import find_peaks
from tkinter import filedialog
from pathlib import Path
import pandas as pd

# ==========================================================================
# 0. CONFIGURACIÓN — BUSCAR LOS ARCHIVOS CORRESPONDIENTES AL BARRIDO Y A LA ADQUISICIÓN
# ==========================================================================

# Csv con los dutycycles
ruta_archivo = Path(filedialog.askopenfilename(
    title="Abrir archivo con los dutycycles usados",
    defaultextension=".csv",
    initialdir=Path.home(),
    filetypes=[("CSV","*.csv*"),("All files", "*.*")]
))

if not ruta_archivo:
    print("No se seleccionó ningún archivo. Saliendo.")
    exit()

dutys_path = ruta_archivo

# CSV de la adquisición (Tiempo, Monitoreo_X_CH1, Scattering_CH2)
ruta_archivo = Path(filedialog.askopenfilename(
    title="Abrir archivo con los datos adquiridos",
    defaultextension=".csv",
    initialdir=Path.home(),
    filetypes=[("CSV","*.csv*"),("All files", "*.*")]
))

if not ruta_archivo:
    print("No se seleccionó ningún archivo. Saliendo.")
    exit()

adquisicion_path = ruta_archivo

# Resolución de la grilla de salida (píxeles de la imagen reconstruida)
NUM_PIXELS_X = 180
NUM_PIXELS_Y = 180

# ==========================================================================
# 1. CARGA DE ARCHIVOS DE CALIBRACIÓN
# ==========================================================================

promedio_cross_x = pd.read_csv(fr'C:\Users\Usuario\Desktop\Facu\Labo 6\Laboratorio6\Calibración\Datos_ajuste\ajuste_lin_x_calv1_0107.csv')
promedio_cross_y = pd.read_csv(fr'C:\Users\Usuario\Desktop\Facu\Labo 6\Laboratorio6\Calibración\Datos_ajuste\ajuste_lin_y_calv1_0107.csv')

promedio_cross_x = [promedio_cross_x['m'].mean(), 0]
promedio_cross_y = [promedio_cross_y['m'].mean(), 0]

datos_ajuste_x = pd.read_csv(fr'C:\Users\Usuario\Desktop\Facu\Labo 6\Laboratorio6\Calibración\Datos_ajuste\ajuste_cubico_x_calv1_0107.csv')
datos_ajuste_y = pd.read_csv(fr'C:\Users\Usuario\Desktop\Facu\Labo 6\Laboratorio6\Calibración\Datos_ajuste\ajuste_cubico_y_calv1_0107.csv')

promedio_x = datos_ajuste_x[['a', 'b', 'c', 'd']].mean()
coefs_x = [coef for coef in promedio_x]
coefs_x[-1] = 0

promedio_y = datos_ajuste_y[['a', 'b', 'c', 'd']].mean()
coefs_y = [coef for coef in promedio_y]
coefs_y[-1] = 0

cross_x = np.poly1d(promedio_cross_x)
cross_y = np.poly1d(promedio_cross_y)

polinomio_x = np.poly1d(coefs_x)
polinomio_y = np.poly1d(coefs_y)


def cinematica_directa(dcx, dcy):
    """Convierte duty cycles (dcx, dcy) a posición física real (X, Y) en micrones."""
    X_fisico = polinomio_x(dcx) + cross_y(polinomio_y(dcy))
    Y_fisico = polinomio_y(dcy) + cross_x(polinomio_x(dcx))
    return X_fisico, Y_fisico


# ==========================================================================
# 2. CARGAR LA SECUENCIA DE DUTY CYCLES PROGRAMADA (posición real objetivo)
# ==========================================================================

df_dutys = pd.read_csv(dutys_path)
df_dutys = df_dutys.loc[:, ~df_dutys.columns.str.contains('^Unnamed')]

dcx_seq = df_dutys['Dcx'].values
dcy_seq = df_dutys['Dcy'].values
n_dutys = len(dcx_seq)

x_real_prog, y_real_prog = cinematica_directa(dcx_seq, dcy_seq)


# ==========================================================================
# 3. CARGAR LOS DATOS ADQUIRIDOS (Scattering)
# ==========================================================================

df_adq = pd.read_csv(adquisicion_path)
scattering_raw = df_adq['Scattering_CH2 (V)'].values
v_x_medido_raw = df_adq['Monitoreo_X_CH1 (V)'].values
t_adq = df_adq['Tiempo (s)'].values
n_adq = len(scattering_raw)

print(f"Puntos en secuencia de duty cycles: {n_dutys} | Puntos adquiridos: {n_adq}")


# =========================================================================
# 4. CÁLCULO DE ANCHOS DE RAMPA (FLYBACKS)
# =========================================================================

# Calculamos el diferencial temporal promedio (dt) en segundos
dt = np.mean(np.diff(t_adq))

# Detectamos los flybacks usando la derivada negativa (flanco de bajada abrupto)
diff_dcx = -np.diff(dcx_seq)
diff_vx = -np.diff(v_x_medido_raw)

# Buscamos los picos de la derivada
picos_teoricos, _ = find_peaks(diff_dcx, prominence=np.max(diff_dcx)*0.7, distance=50)
picos_reales, _ = find_peaks(diff_vx, prominence=np.max(diff_vx)*0.7, distance=50)

# Calculamos la duración (ancho) de cada rampa medida en la adquisición
anchos_rampas_muestras = np.diff(picos_reales)
anchos_rampas_ms = anchos_rampas_muestras # Convertido a milisegundos


# =========================================================================
# 5. FIGURA 1: DIAGNÓSTICO TEMPORAL (Zoom)
# =========================================================================

def normalizar(arr):
    return (arr - np.min(arr)) / (np.max(arr) - np.min(arr))

n_muestras_zoom = 500 

fig1, ax1 = plt.subplots(figsize=(8, 6))
ax1.set_title("Desfase temporal acumulativo (PC vs ESP32)", fontsize=12, fontweight='bold')
ax1.plot(normalizar(v_x_medido_raw[:n_muestras_zoom]), 
         label='Voltaje medido en X (CH1)', color='#1f77b4', linewidth=2)
ax1.plot(normalizar(dcx_seq[:n_muestras_zoom]), 
         label='Duty Cycle programado en X', color='#ff7f0e', linestyle='--', linewidth=1.8)
ax1.set_xlabel("Número de Muestra (Índice Crudo)", fontsize=10)
ax1.set_ylabel("Señal Normalizada (u.a.)", fontsize=10)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='upper right', fontsize=9)

plt.tight_layout()


# =========================================================================
# 6. FIGURA 2: HISTOGRAMA DE ANCHOS DE RAMPA
# =========================================================================

fig2, ax2 = plt.subplots(figsize=(8, 6))
ax2.set_title("Distribución de la duración de las rampas medidas", fontsize=12, fontweight='bold')

pesos = np.ones_like(anchos_rampas_ms)
ax2.hist(anchos_rampas_ms, bins=20, color="#1e971ecc", edgecolor='black', alpha=0.7, weights=pesos)
ax2.set_xlabel("Duración de la Rampa (puntos))", fontsize=10)
ax2.set_ylabel("Total", fontsize=10)
ax2.grid(True, linestyle=':', alpha=0.6)

# Añadir métricas estadísticas al gráfico
mu_rampa = np.mean(anchos_rampas_ms)
sigma_rampa = np.std(anchos_rampas_ms)
ax2.axvline(mu_rampa, color='red', linestyle='dashed', linewidth=1.5, 
            label=f'Media: {mu_rampa:.2f} \nDesv. Est: {sigma_rampa:.2f}')
ax2.legend(loc='upper right')

plt.tight_layout()


# =========================================================================
# 7. FIGURA 3: RECONSTRUCCIÓN INGENUA (Efecto Wiggle)
# =========================================================================

fig3, ax3 = plt.subplots(figsize=(8, 7))
ax3.set_title("Imagen reconstrucida sin corrección temporal (Efecto Wiggle)", fontsize=12, fontweight='bold')

grid_x_teorico, grid_y_teorico = np.mgrid[
    dcx_seq.min():dcx_seq.max():complex(NUM_PIXELS_X),
    dcy_seq.min():dcy_seq.max():complex(NUM_PIXELS_Y)
]

UMBRAL_SATURACION = 1.0  
mascara_validos = scattering_raw < UMBRAL_SATURACION

grid_luz_erroneo = griddata(
    points=(dcx_seq[mascara_validos], dcy_seq[mascara_validos]), 
    values=scattering_raw[mascara_validos],                           
    xi=(grid_x_teorico, grid_y_teorico),
    method='linear'
)

im = ax3.imshow(
    grid_luz_erroneo.T, 
    extent=(dcx_seq.min(), dcx_seq.max(), dcy_seq.min(), dcy_seq.max()), 
    origin='lower', 
    cmap='viridis',
    aspect='equal'
)

ax3.set_xlabel("Duty Cycle X Programado", fontsize=10)
ax3.set_ylabel("Duty Cycle Y Programado", fontsize=10)
fig3.colorbar(im, ax=ax3, label='Intensidad de Scattering Cruda (V)')

plt.tight_layout()

# Mostrar todas las figuras simultáneamente
plt.show()