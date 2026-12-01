# Informe de tuning del clasificador de churn

## Métrica y protocolo

Se optimizó el recall de `Churn=Yes`: el coste de no detectar una cancelación se considera mayor que el de contactar a un cliente que no iba a cancelar. RandomizedSearchCV y GridSearchCV se ajustaron solo con entrenamiento, usando CV estratificada de 5 folds y refit=True. El test reservado (20 %, random_state=42) se evaluó una vez para la línea base en fase 1 y una vez para este modelo final.

## Resultados en test

| Métrica | Línea base | Ajustado | Cambio (ajustado - base) |
|---|---:|---:|---:|
| accuracy | 0.8055 | 0.7388 | -0.0667 |
| recall_yes | 0.5588 | 0.7834 | +0.2246 |
| precision_yes | 0.6572 | 0.5052 | -0.1520 |
| f1_yes | 0.6040 | 0.6143 | +0.0103 |

## Selección y estabilidad

La búsqueda aleatoria obtuvo recall medio CV 0.8047 (std=0.0209). GridSearchCV obtuvo 0.8047 (std=0.0209). Ambos resultados están empatados en promedio y desviación estándar; se conserva el ganador de GridSearchCV como modelo final tras el refinamiento, sin atribuirle una ventaja medida de rendimiento o estabilidad sobre el candidato aleatorio.

Hiperparámetros finales:

```python
{'classifier__C': 4.0428727350273315, 'classifier__class_weight': 'balanced', 'classifier__l1_ratio': 0.0, 'classifier__solver': 'liblinear'}
```

El recall aumentó 0.2246 en test, con una reducción de precision de 0.1520 y de accuracy de 0.0667; este es el trade-off esperado al priorizar la detección de más cancelaciones.

El test no se utilizó para seleccionar hiperparámetros. Las métricas de test describen la comparación final, no guiaron la selección.
