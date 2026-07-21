import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.optimize import minimize
from tkinter import filedialog
from pathlib import Path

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

# Umbral para descartar puntos saturados/espurios de Scattering_CH2 (V)
UMBRAL_SATURACION = 1.0

# Resolución de la grilla de salida (píxeles de la imagen reconstruida)
NUM_PIXELS_X = 180
NUM_PIXELS_Y = 180


# ==========================================================================
# 1. CARGA DE ARCHIVOS DE CALIBRACIÓN
# ==========================================================================

promedio_cross_x = pd.read_csv(fr'Laboratorio6\Calibración\Datos_ajuste\ajuste_lin_x_calv1_0107.csv')
promedio_cross_y = pd.read_csv(fr'Laboratorio6\Calibración\Datos_ajuste\ajuste_lin_y_calv1_0107.csv')

promedio_cross_x = [promedio_cross_x['m'].mean(), 0]
promedio_cross_y = [promedio_cross_y['m'].mean(), 0]

datos_ajuste_x = pd.read_csv(fr'Laboratorio6\Calibración\Datos_ajuste\ajuste_cubico_x_calv1_0107.csv')
datos_ajuste_y = pd.read_csv(fr'Laboratorio6\Calibración\Datos_ajuste\ajuste_cubico_y_calv1_0107.csv')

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

df_dutys = pd.read_csv(dutys_path)[:-1]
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

# ==========================================================================
# 3.5 SINCRONIZACIÓN — ANCLADA EN LOS FLYBACKS DE CH1, EN TIEMPO FÍSICO
# ==========================================================================
# *** ESTA ES LA CORRECCIÓN DEL "WIGGLE" DE Grafico_v3 ***
#
# Grafico_v3 modelaba la correspondencia entre la muestra k programada y la
# adquisición con una función AFÍN GLOBAL en índice de muestra:
#     idx_adquisicion(k) = offset0 + escala * k
# Ese modelo asume que la deriva entre el reloj del ESP32 y el de adquisición
# es PERFECTAMENTE LINEAL durante todo el barrido. Midiendo los datos reales
# (barridos 0807_1620 y 0807_1631) esa hipótesis falla por dos motivos:
#
#   1. La adquisición de la PC es por software y su intervalo de muestreo
#      tiene jitter: dt = 51 ± 3 ms (~6%). La cantidad de muestras adquiridas
#      por fila NO es constante (222 a 227 muestras para una fila programada
#      de 223), aunque la duración de la fila en TIEMPO FÍSICO sí es muy
#      estable (11.435 ± 0.032 s en 0807_1620, 0.3%). Es decir: el índice de
#      muestra no es proporcional al tiempo, y el eje correcto para
#      sincronizar es la columna 'Tiempo (s)' del CSV.
#
#   2. Aunque la afín global logra corr ~0.96, deja residuos POR FILA de
#      hasta ±25 muestras que saltan entre bloques de filas (la deriva no se
#      acumula linealmente). A 0.05 um por muestra eso desplaza cada fila
#      hasta ~1 um en X respecto de sus vecinas: ese corrimiento horizontal
#      aleatorio fila a fila es exactamente el "wiggle" (bordes verticales
#      dentados) de la imagen reconstruida.
#
# LA CORRECCIÓN: en vez de un solo modelo global, se ancla la sincronización
# EN CADA FILA usando un rasgo medido e inequívoco de CH1: el flyback (la
# caída abrupta de la tensión de monitoreo cuando el barrido salta del final
# de una fila al comienzo de la siguiente). El algoritmo es:
#
#   a. Detectar los flybacks en CH1 (caídas mayores al 50% del rango total
#      entre dos muestras consecutivas) y calcular el instante físico de
#      cada uno con la columna 'Tiempo (s)'.
#   b. Detectar los límites de fila en la secuencia programada (caídas de
#      Dcx) y aparearlos 1 a 1 con los flybacks medidos, usando una afín
#      global (la de v3, que sigue siendo un buen modelo APROXIMADO) solo
#      para saber cerca de qué flyback buscar cada límite.
#   c. Construir el mapeo k (índice programado) -> t (tiempo físico
#      adquirido) por interpolación lineal entre esas anclas. Dentro de una
#      fila el ESP32 avanza a dwell constante, así que la interpolación
#      lineal ENTRE anclas es exacta salvo el jitter de una muestra.
#   d. Interpolar Scattering y CH1 en función del TIEMPO medido (no del
#      índice) en los instantes t(k).
#
# Con esto la deriva ya no se acumula (queda anulada en cada límite de fila)
# y la correlación CH1–Dcx sube de ~0.96 a ~0.997 en ambos barridos de
# prueba. El residuo de sincronización fila a fila baja de ±25 muestras a
# ~±1 muestra, y el wiggle desaparece de la imagen.

def normalizar(v):
    return (v - np.mean(v)) / np.std(v)


# ---- (b-preliminar) Afín global de v3: solo como guía para aparear anclas ----

def _correlacion_afin(params, v_medido, referencia, n_ref, n_medido):
    offset0, escala = params
    k = np.arange(n_ref)
    warped = offset0 + escala * k
    valido = (warped >= 0) & (warped <= n_medido - 1)
    if valido.sum() < max(50, n_ref // 20):
        return 0.0
    interp = np.interp(warped[valido], np.arange(n_medido), v_medido)
    return np.corrcoef(normalizar(interp), normalizar(referencia[valido]))[0, 1]


def buscar_alineacion_afin(v_medido, referencia,
                            offset_grid=range(0, 320, 4),
                            escala_grid=np.linspace(0.985, 1.05, 261)):
    n_ref, n_medido = len(referencia), len(v_medido)
    mejor = (-np.inf, None, None)
    for offset0 in offset_grid:
        for escala in escala_grid:
            c = _correlacion_afin((offset0, escala), v_medido, referencia, n_ref, n_medido)
            if c > mejor[0]:
                mejor = (c, offset0, escala)
    _, offset0_ini, escala_ini = mejor
    res = minimize(
        lambda p: -_correlacion_afin(p, v_medido, referencia, n_ref, n_medido),
        x0=[offset0_ini, escala_ini], method='Nelder-Mead',
        options={'xatol': 1e-4, 'fatol': 1e-6, 'maxiter': 2000}
    )
    return res.x[0], res.x[1], -res.fun


offset0, escala, corr_afin = buscar_alineacion_afin(v_x_medido_raw, dcx_seq)
print(f"Afín global (guía inicial): offset0={offset0:.2f}, escala={escala:.6f}, "
      f"corr={corr_afin:.4f}")

# ---- (a) Flybacks medidos en CH1: índice y tiempo físico ----

# Límites de fila programados: caída grande de Dcx entre dos puntos seguidos
saltos_prog = np.where(np.diff(dcx_seq) < -0.1)[0]      # último índice de cada fila
limites_prog = saltos_prog + 0.5                        # el límite cae entre ambos
n_filas = len(saltos_prog) + 1
n_por_fila = int(np.median(np.diff(np.concatenate([[-1], saltos_prog]))))
print(f"Barrido: {n_filas} filas de ~{n_por_fila} puntos")

rango_ch1 = v_x_medido_raw.max() - v_x_medido_raw.min()
drops = np.where(np.diff(v_x_medido_raw) < -0.5 * rango_ch1)[0]
flyback_t = 0.5 * (t_adq[drops] + t_adq[drops + 1])     # instante físico del flyback
print(f"Flybacks detectados en CH1: {len(drops)} (límites programados: {n_filas - 1})")

# ---- (b) Aparear límites programados con flybacks medidos ----

anclas_k, anclas_t = [], []
usados = np.zeros(len(drops), bool)
for kb in limites_prog:
    idx_esperado = offset0 + escala * kb
    j = np.argmin(np.abs((drops + 0.5) - idx_esperado))
    if abs((drops[j] + 0.5) - idx_esperado) <= n_por_fila / 2 and not usados[j]:
        usados[j] = True
        anclas_k.append(kb)
        anclas_t.append(flyback_t[j])
anclas_k = np.array(anclas_k)
anclas_t = np.array(anclas_t)
print(f"Anclas apareadas: {len(anclas_k)} de {n_filas - 1} límites de fila")

usar_flybacks = (
    len(anclas_k) >= 0.8 * (n_filas - 1)
    and np.all(np.diff(anclas_t) > 0)
)
if not usar_flybacks:
    print("[!] ADVERTENCIA: no se pudieron anclar suficientes flybacks "
          "(CH1 sin diente de sierra claro). Se usa el modelo afín de v3 "
          "como respaldo — puede reaparecer el wiggle.")

# ---- (c) Mapeo k -> tiempo físico t(k), lineal entre anclas ----

k_prog = np.arange(n_dutys, dtype=float)

if usar_flybacks:
    t_de_k = np.interp(k_prog, anclas_k, anclas_t)
    # fuera de la primera/última ancla: extrapolar con la pendiente (dwell) local
    dwell_ini = (anclas_t[1] - anclas_t[0]) / (anclas_k[1] - anclas_k[0])
    dwell_fin = (anclas_t[-1] - anclas_t[-2]) / (anclas_k[-1] - anclas_k[-2])
    antes = k_prog < anclas_k[0]
    despues = k_prog > anclas_k[-1]
    t_de_k[antes] = anclas_t[0] + dwell_ini * (k_prog[antes] - anclas_k[0])
    t_de_k[despues] = anclas_t[-1] + dwell_fin * (k_prog[despues] - anclas_k[-1])
    print(f"Dwell medido por punto: {np.median(np.diff(anclas_t) / np.diff(anclas_k))*1000:.2f} ms")
else:
    # respaldo: afín de v3 convertida a tiempo vía interpolación del eje temporal
    idx_afin = offset0 + escala * k_prog
    ok = (idx_afin >= 0) & (idx_afin <= n_adq - 1)
    t_de_k = np.full(n_dutys, np.nan)
    t_de_k[ok] = np.interp(idx_afin[ok], np.arange(n_adq), t_adq)

# ---- (d) Interpolar las señales adquiridas en función del TIEMPO medido ----

valido_global = (t_de_k >= t_adq[0]) & (t_de_k <= t_adq[-1])
scattering = np.interp(t_de_k[valido_global], t_adq, scattering_raw)
v_x_medido = np.interp(t_de_k[valido_global], t_adq, v_x_medido_raw)
x_real = x_real_prog[valido_global]
y_real = y_real_prog[valido_global]
dcx_ref = dcx_seq[valido_global]

corr_final = np.corrcoef(normalizar(v_x_medido), normalizar(dcx_ref))[0, 1]
print(f"Correlación CH1–Dcx tras la sincronización por flybacks: {corr_final:.4f}")
if corr_final < 0.95:
    print("[!] ADVERTENCIA: correlación baja tras sincronizar. Revisar CH1.")

n_final = len(scattering)
print(f"Puntos usados tras alinear: {n_final}")

# ---- Descartar puntos saturados/espurios, manteniendo la correspondencia con X,Y ----
mascara_valida = scattering <= UMBRAL_SATURACION
n_descartados = (~mascara_valida).sum()
if n_descartados:
    print(f"Puntos descartados por saturación/espurios (> {UMBRAL_SATURACION} V): {n_descartados}")
x_real = x_real[mascara_valida]
y_real = y_real[mascara_valida]
scattering = scattering[mascara_valida]
v_x_medido = v_x_medido[mascara_valida]
dcx_ref = dcx_ref[mascara_valida]


# ==========================================================================
# 3.6 GRÁFICO DE DIAGNÓSTICO: CH1 medido vs Dcx programado, antes/después
# ==========================================================================

n_muestra_diag = min(600, n_final)

fig_diag, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax1.set_title('Antes de alinear (índice crudo)')
ax1.plot(normalizar(v_x_medido_raw[:n_muestra_diag]), label='CH1 medido (norm.)')
ax1.plot(normalizar(dcx_seq[:n_muestra_diag]), label='Dcx programado (norm.)', alpha=0.7)
ax1.legend()
ax1.grid(alpha=0.3)

ax2.set_title('Después de alinear (anclado en flybacks, eje temporal)')
ax2.plot(normalizar(v_x_medido[:n_muestra_diag]), label='CH1 interpolado (norm.)')
ax2.plot(normalizar(dcx_ref[:n_muestra_diag]), label='Dcx programado (norm.)', alpha=0.7)
ax2.legend()
ax2.grid(alpha=0.3)
ax2.set_xlabel('Muestra (índice programado)')

plt.tight_layout()
plt.show()


# ==========================================================================
# 4. INTERPOLAR A UNA GRILLA REGULAR Y GRAFICAR — SIN CAMBIOS
# ==========================================================================

margen_x = 0.1
margen_y= 0.1

grid_x, grid_y = np.mgrid[
    x_real.min()+margen_x:x_real.max()-margen_x:complex(NUM_PIXELS_X),
    y_real.min()+margen_y:y_real.max()-margen_y:complex(NUM_PIXELS_Y)
]

grid_luz = griddata(
    points=(x_real, y_real),
    values=scattering,
    xi=(grid_x, grid_y),
    method='linear'
)

plt.figure(figsize=(10, 6))
plt.imshow(
    grid_luz.T,
    extent=[x_real.min(), x_real.max(), y_real.min(), y_real.max()],
    origin='lower',
    cmap='viridis',
    aspect='equal'
)
plt.colorbar(label='Intensidad de Scattering (V) - CH2')
plt.title('Reconstrucción 2D interpolada')
plt.xlabel('Posición X ($\\mu$m)')
plt.ylabel('Posición Y ($\\mu$m)')
plt.grid(False)
plt.show()

# ==========================================================================
# 4. GRAFICACIÓN CRUDA (SIN INTERPOLACIÓN ESPACIAL)
# ==========================================================================

plt.figure(figsize=(10, 6))

# Usamos scatter para plotear la nube de puntos crudos en sus coordenadas reales
sc = plt.scatter(
    x_real, 
    y_real, 
    c=scattering, 
    cmap='viridis', 
    s=7,           # Tamaño de los puntos (ajustar según la densidad, 2-10 suele funcionar)
    marker='s',    # Usamos cuadrados ('s') para simular píxeles, o 'o' para círculos
    alpha=0.9      # Ligera transparencia por si hay solapamiento
)

plt.colorbar(sc, label='Intensidad de Scattering (V) - CH2')
plt.title('Reconstrucción sin interpolar')
plt.xlabel('Posición X (µm)')
plt.ylabel('Posición Y (µm)')

# Forzar la relación de aspecto 1:1 para evitar que los discos de silicio se estiren
plt.gca().set_aspect('equal', adjustable='box')
plt.grid(False)

plt.tight_layout()
plt.show()