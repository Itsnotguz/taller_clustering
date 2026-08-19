# Taller Práctico – Aprendizaje No Supervisado
# ## Segmentación de usuarios de Steam mediante Clustering
#
# **Dataset:** [Steam Video Games (Kaggle)](https://www.kaggle.com/datasets/tamber/steam-video-games)
#
# Este taller desarrolla un análisis completo de aprendizaje no supervisado sobre el dataset de interacciones usuario–videojuego de Steam, siguiendo las etapas: exploración, preparación, modelado, interpretación de clusters y recomendaciones de negocio.
#

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 5)
pd.set_option('display.max_columns', None)

RANDOM_STATE = 42


# %% [markdown]
# ---
# ## 1. Exploración de los datos
#
# El dataset original **no trae encabezados**. Según la documentación de Kaggle, las columnas son:
#
# | Columna | Descripción |
# |---|---|
# | `user_id` | Identificador numérico del usuario |
# | `game` | Nombre del videojuego |
# | `behavior` | Tipo de interacción: `purchase` (compra) o `play` (horas jugadas) |
# | `value` | Si `behavior=purchase` siempre es `1.0`; si `behavior=play`, son las **horas jugadas** |
# | `zero` | Columna sin uso, siempre `0` (se eliminará) |
#

# %%
df = pd.read_csv('steam-200k.csv', header=None,
                  names=['user_id', 'game', 'behavior', 'value', 'zero'])
df.head(10)


# %% [markdown]
# ### 1.1 Dimensiones del dataset

# %%
print(f"Filas: {df.shape[0]:,}")
print(f"Columnas: {df.shape[1]}")


# %% [markdown]
# ### 1.2 Tipos de variables

# %%
df.dtypes


# %% [markdown]
# `user_id`: numérica (identificador, se tratará como categórica).
# `game`: categórica (texto).
# `behavior`: categórica binaria (`purchase` / `play`).
# `value`: numérica continua.
# `zero`: constante, sin información — candidata a eliminación.
#

# %% [markdown]
# ### 1.3 Valores nulos

# %%
df.isnull().sum()


# %% [markdown]
# El dataset no presenta valores nulos en ninguna columna.

# %% [markdown]
# ### 1.4 Registros duplicados

# %%
print(f"Duplicados exactos: {df.duplicated().sum()}")

# Duplicados lógicos: misma combinación usuario-juego-comportamiento
dup_logico = df.duplicated(subset=['user_id', 'game', 'behavior']).sum()
print(f"Duplicados usuario-juego-comportamiento: {dup_logico}")


# %% [markdown]
# ### 1.5 Estadísticos descriptivos

# %%
df.describe(include='all')


# %%
print("Valores únicos de 'behavior':", df['behavior'].unique())
print("Valores únicos de 'zero':", df['zero'].unique())
print(f"Usuarios únicos: {df['user_id'].nunique():,}")
print(f"Juegos únicos: {df['game'].nunique():,}")
print()
print(df.groupby('behavior')['value'].describe())


# %% [markdown]
# **Observaciones clave:**
# - `purchase` (129,511 registros): siempre `value = 1.0`, es un flag binario de compra.
# - `play` (70,489 registros): `value` son horas jugadas, con una distribución **muy sesgada a la derecha** (media ≈ 49 h, mediana ≈ 4.5 h, máximo > 11,700 h) — típico de datos de comportamiento de uso.
# - Hay 12,393 usuarios únicos y 5,155 juegos distintos.
# - Se detectan **707 filas duplicadas exactas** y **719 duplicados lógicos** (misma combinación usuario-juego-comportamiento con distinto valor) — se tratarán en la etapa de preparación, ya que sumar horas de filas duplicadas inflaría artificialmente el tiempo de juego real de un usuario.
# - No todo juego comprado tiene un registro `play` asociado (si horas jugadas = 0, Steam no siempre genera esa fila).
#

# %% [markdown]
# ### 1.6 Visualizaciones exploratorias

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

df['behavior'].value_counts().plot(kind='bar', ax=axes[0], color=['#3776ab', '#f0a500'])
axes[0].set_title('Cantidad de registros por tipo de interacción')
axes[0].set_xlabel('Comportamiento')
axes[0].set_ylabel('Cantidad de registros')
axes[0].tick_params(axis='x', rotation=0)

horas = df[df['behavior'] == 'play']['value']
sns.histplot(np.log1p(horas), bins=50, ax=axes[1], color='#3776ab')
axes[1].set_title('Distribución de horas jugadas (log(1+horas))')
axes[1].set_xlabel('log(1 + horas jugadas)')

plt.tight_layout()
plt.show()


# %%
# Top 15 juegos más comprados
top_comprados = df[df['behavior'] == 'purchase']['game'].value_counts().head(15)
plt.figure(figsize=(10, 6))
sns.barplot(x=top_comprados.values, y=top_comprados.index, hue=top_comprados.index,
            palette='viridis', legend=False)
plt.title('Top 15 juegos más comprados')
plt.xlabel('Cantidad de compras')
plt.tight_layout()
plt.show()


# %%
# Juegos con más horas totales jugadas
top_jugados = df[df['behavior'] == 'play'].groupby('game')['value'].sum().sort_values(ascending=False).head(15)
plt.figure(figsize=(10, 6))
sns.barplot(x=top_jugados.values, y=top_jugados.index, hue=top_jugados.index,
            palette='magma', legend=False)
plt.title('Top 15 juegos por horas totales jugadas (todos los usuarios)')
plt.xlabel('Horas totales jugadas')
plt.tight_layout()
plt.show()


# %%
# Distribución de juegos comprados por usuario
juegos_por_usuario = df[df['behavior'] == 'purchase'].groupby('user_id')['game'].nunique()
plt.figure(figsize=(8, 5))
sns.histplot(juegos_por_usuario, bins=40, color='#2e7d32')
plt.title('Distribución: cantidad de juegos comprados por usuario')
plt.xlabel('Número de juegos comprados')
plt.ylabel('Cantidad de usuarios')
plt.show()
print(juegos_por_usuario.describe())


# %% [markdown]
# ---
# ## 2. Preparación de los datos
#
# El dataset está en formato **transaccional (largo)**: cada fila es una interacción usuario-juego. Para aplicar clustering necesitamos una tabla donde **cada fila sea un usuario** y las columnas sean variables que lo describan (formato ancho / *feature engineering*).
#
# ### 2.1 Eliminación de variables irrelevantes
# La columna `zero` no aporta información (es constante) → se elimina.
# `game` no se elimina, pero **no se usará como variable dummy por juego** (5,155 juegos generarían una matriz extremadamente dispersa y de alta dimensionalidad, poco interpretable para un taller de segmentación general de usuarios). En su lugar se usa para calcular variables agregadas de diversidad y popularidad de catálogo.
#

# %%
df = df.drop(columns=['zero'])
df.head()


# %% [markdown]
# ### 2.2 Eliminación de duplicados
#
# Antes de agregar por usuario, se eliminan los registros duplicados detectados en la exploración (707 duplicados exactos y registros lógicamente duplicados en `user_id`-`game`-`behavior`). Si no se eliminan, al sumar `value` para calcular horas totales por usuario, las filas repetidas **inflarían artificialmente** las horas jugadas.
#

# %%
print(f"Filas antes de eliminar duplicados: {len(df):,}")
df = df.drop_duplicates(subset=['user_id', 'game', 'behavior'], keep='first')
print(f"Filas después de eliminar duplicados: {len(df):,}")


# %% [markdown]
# ### 2.3 Transformación a nivel usuario (feature engineering)
#
# Se construyen las siguientes variables por usuario, justificadas desde la lógica de negocio:
#
# | Variable | Descripción | Por qué importa |
# |---|---|---|
# | `n_juegos_comprados` | Nº de juegos distintos comprados | Tamaño de la biblioteca / propensión de compra |
# | `n_juegos_jugados` | Nº de juegos distintos con horas > 0 | Cuántos juegos realmente activa (vs. solo comprar) |
# | `horas_totales` | Suma de horas jugadas | Nivel general de actividad/engagement |
# | `horas_promedio` | Horas promedio por juego jugado | Intensidad de juego por título |
# | `horas_max` | Horas en el juego más jugado | Presencia de un juego "ancla"/favorito |
# | `pct_juegos_jugados` | % de juegos comprados que efectivamente se jugaron | Comprador activo vs. "coleccionista" que no juega lo que compra |
# | `horas_top_pct` | % de horas totales concentradas en el juego top | Concentración vs. diversificación del consumo |
#

# %%
compras = df[df['behavior'] == 'purchase']
juego_data = df[df['behavior'] == 'play']

# Variables base
n_comprados = compras.groupby('user_id')['game'].nunique().rename('n_juegos_comprados')
n_jugados = juego_data.groupby('user_id')['game'].nunique().rename('n_juegos_jugados')
horas_totales = juego_data.groupby('user_id')['value'].sum().rename('horas_totales')
horas_promedio = juego_data.groupby('user_id')['value'].mean().rename('horas_promedio')
horas_max = juego_data.groupby('user_id')['value'].max().rename('horas_max')

usuarios = pd.concat([n_comprados, n_jugados, horas_totales, horas_promedio, horas_max], axis=1)

# Usuarios que compraron pero nunca tienen registro de 'play' -> horas en 0
usuarios[['n_juegos_jugados','horas_totales','horas_promedio','horas_max']] =     usuarios[['n_juegos_jugados','horas_totales','horas_promedio','horas_max']].fillna(0)
usuarios['n_juegos_comprados'] = usuarios['n_juegos_comprados'].fillna(0)

# Variables derivadas
usuarios['pct_juegos_jugados'] = (usuarios['n_juegos_jugados'] / usuarios['n_juegos_comprados']).replace([np.inf, -np.inf], 0).fillna(0)
usuarios['horas_top_pct'] = (usuarios['horas_max'] / usuarios['horas_totales']).replace([np.inf, -np.inf], 0).fillna(0)

usuarios = usuarios.reset_index().rename(columns={'index': 'user_id'})
print(usuarios.shape)
usuarios.head(10)


# %% [markdown]
# **Nota sobre valores faltantes:** los `NaN` que aparecen tras el `groupby` no son "datos perdidos" sino usuarios que **compraron juegos pero nunca registraron horas jugadas** (o viceversa, aunque esto es raro). Se imputan con `0`, que es el valor real y coherente con el negocio (0 horas jugadas), no una imputación estadística arbitraria.
#

# %%
usuarios.describe()


# %% [markdown]
# ### 2.4 Detección y tratamiento de outliers

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(x=usuarios['horas_totales'], ax=axes[0], color='#e07a5f')
axes[0].set_title('Boxplot: horas totales jugadas')
sns.boxplot(x=usuarios['n_juegos_comprados'], ax=axes[1], color='#81b29a')
axes[1].set_title('Boxplot: juegos comprados')
plt.tight_layout()
plt.show()


# %% [markdown]
# Existen usuarios extremos (varios miles de horas, cientos de juegos) que son reales — no errores de captura — pero pueden distorsionar el clustering basado en distancias (K-Means es sensible a outliers). Se aplican dos decisiones:
#
# 1. **Transformación logarítmica** (`log1p`) a las variables de conteo/horas para reducir la asimetría, en vez de eliminar usuarios (perderíamos "power users" reales, que son justamente un segmento de interés).
# 2. **Escalamiento robusto** (`RobustScaler`, basado en mediana e IQR) en vez de `StandardScaler`, porque es menos sensible a los outliers remanentes.
#

# %%
features = ['n_juegos_comprados', 'n_juegos_jugados', 'horas_totales',
            'horas_promedio', 'horas_max', 'pct_juegos_jugados', 'horas_top_pct']

X = usuarios[features].copy()

# Log-transform a variables de conteo/horas (asimétricas), no a los porcentajes (ya acotados 0-1)
log_cols = ['n_juegos_comprados', 'n_juegos_jugados', 'horas_totales', 'horas_promedio', 'horas_max']
X_log = X.copy()
X_log[log_cols] = np.log1p(X_log[log_cols])

X_log.describe()


# %% [markdown]
# ### 2.5 Escalamiento de variables

# %%
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X_log)
X_scaled = pd.DataFrame(X_scaled, columns=features, index=usuarios['user_id'])
X_scaled.describe()


# %%
plt.figure(figsize=(8, 6))
sns.heatmap(X_log[features].corr(), annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Correlación entre variables (escala log)')
plt.tight_layout()
plt.show()


# %% [markdown]
# ---
# ## 3. Modelado
#
# ### 3.1 Elección del algoritmo
#
# Se evalúan tres enfoques:
#
# - **K-Means**: rápido, escalable, funciona bien con clusters de forma esférica/convexa. Requiere definir *k* de antemano — se usará el método del codo y el coeficiente de silueta.
# - **DBSCAN**: útil para detectar formas arbitrarias y outliers como ruido, pero es sensible a la elección de `eps`/`min_samples` en datos de alta dimensión y tiende a fallar con densidades heterogéneas como las de este dataset (usuarios "power" muy dispersos).
# - **Clustering Jerárquico (Agglomerative)**: útil para explorar la estructura de anidamiento (dendrograma), pero computacionalmente más costoso y menos práctico para producción/reentrenamiento periódico.
#
# **Se elige K-Means como algoritmo principal** por su interpretabilidad para segmentación de negocio (centroides = "perfil promedio" del segmento, fácil de explicar a marketing), y se usa Jerárquico como validación cruzada de la estructura, y DBSCAN como exploración de outliers/ruido.
#

# %% [markdown]
# ### 3.2 Determinación del número óptimo de clusters (K-Means)

# %%
inertias = []
silhouettes = []
k_range = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, labels))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(list(k_range), inertias, marker='o', color='#3776ab')
axes[0].set_title('Método del codo')
axes[0].set_xlabel('Número de clusters (k)')
axes[0].set_ylabel('Inercia')

axes[1].plot(list(k_range), silhouettes, marker='o', color='#e07a5f')
axes[1].set_title('Coeficiente de silueta')
axes[1].set_xlabel('Número de clusters (k)')
axes[1].set_ylabel('Silhouette score')

plt.tight_layout()
plt.show()

for k, s in zip(k_range, silhouettes):
    print(f"k={k}: silhouette={s:.3f}")


# %% [markdown]
# En esta ejecución, el coeficiente de silueta es más alto en k=3 (0.531) y k=2 (0.499), y luego se estabiliza alrededor de 0.44–0.46 para k≥4. Sin embargo, k=2 y k=3 producen segmentos demasiado agregados para fines de negocio (mezclan, por ejemplo, "compradores inactivos" con "jugadores casuales" en un solo grupo). Se prioriza **k=4**, ya que sigue teniendo un silhouette razonable (0.447, muy cercano al de k=5 y superior a k=10) y el codo del gráfico de inercia ya se ha aplanado significativamente en ese punto — a cambio, obtiene una segmentación mucho más accionable y granular para marketing (distingue niveles de compra, de horas jugadas y de concentración de uso). Este es un ejemplo típico de balancear una métrica puramente estadística con la interpretabilidad de negocio.
#

# %%
K_OPTIMO = 4  # Se prioriza interpretabilidad de negocio sobre el máximo silhouette (ver justificación arriba)

kmeans = KMeans(n_clusters=K_OPTIMO, random_state=RANDOM_STATE, n_init=10)
usuarios['cluster_kmeans'] = kmeans.fit_predict(X_scaled)

print(f"Silhouette score (k={K_OPTIMO}):", silhouette_score(X_scaled, usuarios['cluster_kmeans']))
print(f"Davies-Bouldin score (k={K_OPTIMO}):", davies_bouldin_score(X_scaled, usuarios['cluster_kmeans']))
usuarios['cluster_kmeans'].value_counts().sort_index()


# %% [markdown]
# ### 3.3 Validación con Clustering Jerárquico

# %%
Z = linkage(X_scaled, method='ward')
plt.figure(figsize=(12, 5))
dendrogram(Z, truncate_mode='lastp', p=30, leaf_rotation=90)
plt.title('Dendrograma (Ward linkage, últimas 30 fusiones)')
plt.xlabel('Tamaño del cluster / índice')
plt.ylabel('Distancia')
plt.show()

agglo = AgglomerativeClustering(n_clusters=K_OPTIMO, linkage='ward')
usuarios['cluster_jerarquico'] = agglo.fit_predict(X_scaled)
print("Silhouette (jerárquico):", silhouette_score(X_scaled, usuarios['cluster_jerarquico']))

# Comparación de tamaños entre ambos métodos
pd.crosstab(usuarios['cluster_kmeans'], usuarios['cluster_jerarquico'])


# %% [markdown]
# ### 3.4 Exploración con DBSCAN (detección de outliers/ruido)

# %%
from sklearn.neighbors import NearestNeighbors

neigh = NearestNeighbors(n_neighbors=5)
nbrs = neigh.fit(X_scaled)
distances, _ = nbrs.kneighbors(X_scaled)
distances = np.sort(distances[:, -1])

plt.figure(figsize=(8, 5))
plt.plot(distances)
plt.title('Gráfico k-distance (para estimar eps de DBSCAN)')
plt.xlabel('Puntos ordenados')
plt.ylabel('Distancia al 5º vecino')
plt.show()


# %%
dbscan = DBSCAN(eps=1.5, min_samples=5)
usuarios['cluster_dbscan'] = dbscan.fit_predict(X_scaled)
print(usuarios['cluster_dbscan'].value_counts().sort_index())
print(f"\nPorcentaje marcado como ruido (-1): {(usuarios['cluster_dbscan']==-1).mean()*100:.1f}%")


# %% [markdown]
# DBSCAN, tal como se anticipó, tiende a concentrar la mayoría de usuarios en un cluster denso y marcar como "ruido" (-1) a los usuarios con comportamientos extremos (muy pocas o muchísimas horas). Esto confirma que **K-Means captura mejor la segmentación de negocio buscada** (grupos balanceados e interpretables), mientras que DBSCAN es más útil aquí como *detector de usuarios atípicos* que como método principal de segmentación.
#

# %% [markdown]
# ### 3.5 Visualización de los clusters (PCA)

# %%
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
usuarios['pca1'] = X_pca[:, 0]
usuarios['pca2'] = X_pca[:, 1]

print(f"Varianza explicada por los 2 componentes: {pca.explained_variance_ratio_.sum()*100:.1f}%")

plt.figure(figsize=(9, 7))
sns.scatterplot(data=usuarios, x='pca1', y='pca2', hue='cluster_kmeans',
                 palette='Set2', s=60, alpha=0.8)
plt.title(f'Clusters de usuarios (K-Means, k={K_OPTIMO}) proyectados en PCA')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var.)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var.)')
plt.legend(title='Cluster')
plt.show()


# %% [markdown]
# ---
# ## 4. Interpretación de los clusters
#

# %%
perfil_clusters = usuarios.groupby('cluster_kmeans')[features].mean().round(2)
perfil_clusters['n_usuarios'] = usuarios['cluster_kmeans'].value_counts().sort_index()
perfil_clusters['%_usuarios'] = (perfil_clusters['n_usuarios'] / len(usuarios) * 100).round(1)
perfil_clusters


# %%
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
axes = axes.flatten()
for i, feat in enumerate(features):
    sns.boxplot(data=usuarios, x='cluster_kmeans', y=feat, hue='cluster_kmeans',
                ax=axes[i], palette='Set2', legend=False)
    axes[i].set_title(feat)
for j in range(len(features), len(axes)):
    fig.delaxes(axes[j])
plt.tight_layout()
plt.show()


# %% [markdown]
# ### Perfil de cada segmento
#
# Con `K_OPTIMO = 4`, el perfil promedio (`perfil_clusters`) obtenido es el siguiente (valores reales de esta ejecución):
#
# | Cluster | % usuarios | Juegos comprados | Juegos jugados | Horas totales | Horas promedio/juego | % concentración en el juego top |
# |---|---|---|---|---|---|---|
# | 2 | 47.3% | 1.7 | 1.2 | 6.2 h | 5.7 h | 97% |
# | 0 | 30.1% | 4.8 | 2.6 | 376.3 h | 214.5 h | 86% |
# | 3 | 14.2% | 56.0 | 30.6 | 1,142.8 h | 49.9 h | 44% |
# | 1 | 8.4% | 2.5 | 0.0 | 0 h | 0 h | — |
#
# **Interpretación y nombres asignados:**
#
# - **Cluster 2 → "Jugadores Casuales" (47.3%, el grupo más numeroso).** Compran muy pocos juegos (~2) y le dedican pocas horas (~6 h en total), casi siempre concentradas en un único título (97%). Son jugadores ocasionales de bajo compromiso, probablemente entran a Steam por un juego puntual.
#
# - **Cluster 1 → "Compradores Inactivos" (8.4%).** Compran un par de juegos pero **no registran ninguna hora de juego**. No son necesariamente coleccionistas deliberados: puede tratarse de compras impulsivas, regalos, packs/bundles con juegos que nunca se instalaron, o cuentas con actividad de juego no sincronizada con Steam. Es el segmento de mayor riesgo de "compra fantasma" (dinero gastado, cero engagement).
#
# - **Cluster 0 → "Jugadores Fieles / Fans de un Título" (30.1%).** Compran un número moderado de juegos (~5) pero acumulan muchas horas (376 h en promedio) muy concentradas (86%) en su juego favorito. Son jugadores frecuentes pero de catálogo estrecho — el clásico "jugador de un solo juego" (ej. un usuario que vive dentro de Skyrim o Dota).
#
# - **Cluster 3 → "Power Users / Compradores Frecuentes" (14.2%, el segmento de mayor valor).** Compran muchísimos juegos (56 en promedio), efectivamente juegan una porción amplia de ellos (30 títulos distintos) y acumulan más de 1,100 horas totales, con menor concentración en un solo juego (44%) — es decir, diversifican su consumo. Es el segmento más pequeño en tamaño pero el de mayor actividad y probablemente mayor gasto histórico en la plataforma.
#
# **Respuestas a las preguntas guía:**
# - *¿Jugadores ocasionales o frecuentes?* El Cluster 2 es claramente ocasional; los Clusters 0 y 3 son frecuentes (aunque con patrones distintos: intensivo-concentrado vs. intensivo-diversificado); el Cluster 1 no juega en absoluto.
# - *¿Comportamientos de compra similares?* No — el Cluster 3 compra ~30x más juegos que los Clusters 1 y 2, lo que sugiere que el volumen de compra y el volumen de juego están relacionados, pero no son lo mismo (ver Cluster 0, que compra poco pero juega mucho).
# - *¿Diferencias clave entre clusters?* La variable que más separa los grupos es `horas_totales` (de 0 a >1,000 h) junto con `n_juegos_comprados` (de ~2 a ~56); `horas_top_pct` distingue además a los "fans de un solo juego" (Cluster 0) de los usuarios diversificados (Cluster 3).
#

# %%
nombres_clusters = {
    2: 'Jugadores Casuales',
    1: 'Compradores Inactivos',
    0: 'Jugadores Fieles / Fans de un Título',
    3: 'Power Users / Compradores Frecuentes'
}
usuarios['segmento'] = usuarios['cluster_kmeans'].map(nombres_clusters)
usuarios['segmento'].value_counts()


# %%
plt.figure(figsize=(9, 7))
sns.scatterplot(data=usuarios, x='pca1', y='pca2', hue='segmento',
                 palette='Set2', s=60, alpha=0.8)
plt.title('Segmentos de usuarios de Steam')
plt.legend(title='Segmento', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()


# %% [markdown]
# ---
# ## 5. Recomendaciones de negocio
#
# *(Completar/ajustar con base en los nombres y perfiles reales de los clusters obtenidos en la sección anterior. La siguiente tabla es una guía de razonamiento estratégico por tipo de segmento.)*
#
# | Segmento (% base) | Estrategia de marketing | Tipo de promoción | Prioridad de fidelización |
# |---|---|---|---|
# | **Jugadores Casuales** (47.3%) | Onboarding y descubrimiento: recomendar juegos cortos, de bajo compromiso de tiempo, con buena curva de entrada. Email marketing educativo ("cómo aprovechar tu compra"). | Descuentos de entrada (bundles baratos), pruebas gratuitas, DLCs cortos del juego que ya tienen. | Baja-media: es el grupo más grande pero de menor gasto y actividad individual; foco en activación, no en retención profunda. |
# | **Compradores Inactivos** (8.4%) | Reactivación: recordatorios de "juegos sin estrenar en tu biblioteca", tutoriales de instalación/primeros pasos, encuestas para entender la barrera de entrada. | Ofertas de "reactivación" ligadas a un juego específico ya comprado (no a nuevas compras), invitaciones a eventos de estreno. | Media: es el segmento de mayor riesgo de "dinero gastado sin uso"; conviene priorizar activación sobre nuevas ventas hasta confirmar que sí juegan. |
# | **Jugadores Fieles / Fans de un Título** (30.1%) | Profundizar la relación con el juego ancla: contenido adicional del mismo universo, comunidad, torneos o eventos in-game. Cross-sell cuidadoso hacia títulos del mismo género. | Expansiones/DLCs del juego que ya dominan, merchandising de esa franquicia, descuentos en secuelas o juegos similares. | Alta: alto engagement aunque catálogo estrecho — el riesgo es que solo se sientan "leales a un juego", no a la plataforma; conviene ampliar su horizonte con recomendaciones similares. |
# | **Power Users / Compradores Frecuentes** (14.2%) | Comunidad y programas VIP: acceso anticipado (early access), beta testing, personalización basada en su amplio historial. | Programas de lealtad con puntos acumulables, pre-venta prioritaria, suscripciones premium, packs de novedades. | **Máxima prioridad**: es el segmento más pequeño pero de mayor actividad y gasto histórico; son embajadores naturales de marca y generan el mayor LTV. |
#
# ### Información adicional que mejoraría la segmentación
#
# - **Fecha de compra / marca temporal**: permitiría analizar recencia, frecuencia y tendencia de gasto (RFM), y detectar usuarios en riesgo de abandono (*churn*).
# - **Precio pagado por cada juego**: hoy solo se mide cantidad de juegos, no gasto monetario real (LTV).
# - **Género/categoría de cada juego**: permitiría analizar afinidad temática (ej. shooters vs. estrategia vs. indie) y no solo volumen.
# - **Datos demográficos** (edad, país, plataforma de acceso): enriquecería la segmentación con variables sociodemográficas.
# - **Interacciones sociales** (amigos, reseñas, tiempo en foros/comunidad): capturaría el componente social del engagement, no solo horas de juego individuales.
# - **Método de adquisición** (compra directa, regalo, clave externa, oferta/descuento): indicaría sensibilidad al precio y canal de conversión.
#

# %% [markdown]
# ---
# ## Conclusiones
#
# - Se transformó un dataset transaccional de 200,000 interacciones (con 707 duplicados eliminados) en una tabla de 12,393 usuarios con variables agregadas de comportamiento de compra y juego.
# - **K-Means con k=4** fue el algoritmo elegido, priorizando la interpretabilidad de negocio sobre el máximo silhouette estadístico (que se daba en k=3), ya que produce segmentos claramente accionables.
# - Se identificaron 4 segmentos con comportamientos muy distintos: **Jugadores Casuales** (47.3%, bajo compromiso), **Compradores Inactivos** (8.4%, compran pero no juegan), **Jugadores Fieles a un Título** (30.1%, alto engagement pero catálogo estrecho) y **Power Users** (14.2%, el segmento más pequeño pero de mayor valor: compran y juegan mucho y de forma diversa).
# - La variable más discriminante fue `horas_totales`, seguida de `n_juegos_comprados`; la variable `horas_top_pct` (concentración del uso en un solo juego) permitió diferenciar entre jugadores "de un solo título" y jugadores diversificados dentro del grupo de alto engagement.
# - Las recomendaciones de marketing y fidelización se diferencian según si el segmento aporta más valor por *volumen de compra sin uso* (riesgo de churn, Compradores Inactivos) o por *engagement/retención* (máxima prioridad, Power Users).
#