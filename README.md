# Predicción de hipertensión con regresión logística y KNN

Comparación de dos algoritmos de inteligencia artificial, programados desde cero en Python, para clasificar casos de hipertensión arterial según el estilo de vida.

Usa datos de la encuesta ENDES 2023 del INEI (Perú). El trabajo parte de la tesis de Flores (2025, UNMSM) y reproduce su modelo de estilos de vida con un filtrado de datos propio.

> Proyecto final del curso de Inteligencia Artificial, UNSA (2026). Es un trabajo académico y no sirve para diagnosticar.

## Qué hace

- Filtra la base de ENDES 2023 y prepara 31 890 registros.
- Entrena una regresión logística con descenso de gradiente.
- Calcula los odds ratio, los intervalos de confianza y los valores p.
- Clasifica con KNN (k = 5) y distancia euclidiana.
- Compara los dos modelos con validación cruzada estratificada de 5 partes.

Los modelos solo usan módulos que ya vienen con Python (`csv`, `math`, `random` y `heapq`). `pandas` y `numpy` se usan únicamente para filtrar los datos.

## Datos

Se considera que una persona tiene hipertensión cuando el promedio de sus dos mediciones de presión es de 140/90 mmHg o más, en cualquiera de los dos valores.

| Variable | Significado |
|---|---|
| `hta` | Tiene hipertensión (variable que se predice) |
| `sexo_hombre` | Es hombre |
| `edad` | Edad en años, desde los 15 |
| `fuma` | Fumó en los últimos 12 meses |
| `alcohol` | Consumió alcohol en los últimos 12 meses |
| `fyv_insuficiente` | Come frutas o verduras menos de 5 días a la semana |

De los 34 536 registros originales quedaron 31 890. De ellos, 3 163 tienen hipertensión (9,9 %).

## Resultados

### Validación cruzada

| Métrica | Regresión logística | KNN (k = 5) |
|---|---|---|
| Accuracy | 89,81 % | 89,63 % |
| Sensibilidad | 2,85 % | 3,19 % |
| Especificidad | 99,39 % | 99,15 % |

**La accuracy alta engaña.** Solo el 9,9 % de las personas tiene hipertensión, así que un modelo que siempre responda "no" acertaría el 90,08 % de las veces. Los dos modelos quedan un poco por debajo de eso y detectan muy pocos casos reales, cerca de 3 de cada 100.

Por eso ninguno sirve para detectar hipertensión tal como está. La regresión logística sí ayuda a ver qué factores se relacionan con ella.

### Factores asociados

| Variable | Odds ratio | IC 95 % | Valor p |
|---|---|---|---|
| Ser hombre | 1,940 | 1,785 a 2,108 | < 0,001 |
| Edad (por año) | 1,055 | 1,053 a 1,058 | < 0,001 |
| Consumo de alcohol | 1,199 | 1,097 a 1,311 | < 0,001 |
| Fumar | 1,117 | 1,002 a 1,244 | 0,045 |
| Pocas frutas o verduras | 1,150 | 0,992 a 1,333 | 0,063 |

Los factores más claros son la edad y ser hombre. El consumo de frutas y verduras no llega a ser significativo. Estos valores muestran asociación, no causa.

## Cómo ejecutarlo

Necesitas Python 3.

```bash
git clone https://github.com/SergioCalcinaMuchica/APLICACI-N-DE-ALGORITMOS-DE-INTELIGENCIA-ARTIFICIAL.git
cd APLICACI-N-DE-ALGORITMOS-DE-INTELIGENCIA-ARTIFICIAL
pip install pandas numpy
```

Luego ejecuta los archivos en este orden:

```bash
python filtrado_datos.py
python regresion.py
python knn.py
python validacion.py
```

El primer paso es opcional, porque los datos filtrados ya están incluidos. KNN y la validación cruzada pueden tardar varios minutos.

Los resultados nuevos se guardan en la carpeta principal. Los de este proyecto están en `Resultados/`.

## Archivos

| Archivo | Función |
|---|---|
| `filtrado_datos.py` | Limpia la base original y crea las variables |
| `regresion.py` | Entrena la regresión logística y calcula sus estadísticas |
| `knn.py` | Clasifica con KNN usando 80 % de entrenamiento y 20 % de prueba |
| `validacion.py` | Compara los dos modelos con validación cruzada |
| `CSALUD01_2023.csv` | Módulo de salud original de ENDES 2023 |
| `endes2023_hta_estilos_vida.csv` | Datos ya filtrados |
| `Resultados/` | Resultados y detalle de las iteraciones |

## Limitaciones

- Los casos están desbalanceados y eso reduce mucho la sensibilidad.
- Se usa un umbral fijo de 0,5 para decidir si hay hipertensión.
- Solo se probó KNN con k = 5.
- No se usaron los factores de ponderación de la encuesta, así que los resultados describen la muestra y no a toda la población.
- La hipertensión se define solo por la presión medida. Alguien con tratamiento y presión controlada cuenta como caso negativo.

## Próximos pasos

- [ ] Balancear los datos o dar más peso a los casos positivos
- [ ] Ajustar el umbral de decisión
- [ ] Agregar métricas como F1 y AUC
- [ ] Probar otros valores de k

## Referencias

- Flores (2025). Tesis sobre hipertensión arterial y estilos de vida. Universidad Nacional Mayor de San Marcos.
- INEI. Encuesta Demográfica y de Salud Familiar (ENDES) 2023, módulo de salud CSALUD01.

## Autor

**Sergio Calcina Muchica**, estudiante de Ciencia de la Computación en la UNSA (Arequipa, Perú)

[LinkedIn](https://www.linkedin.com/in/sergio-calcina-muchica-5190793b8/) | [GitHub](https://github.com/SergioCalcinaMuchica)
