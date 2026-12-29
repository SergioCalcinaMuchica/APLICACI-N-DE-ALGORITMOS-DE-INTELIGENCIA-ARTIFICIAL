import csv
import math
import random
import heapq

ARCHIVO_DATOS = "endes2023_hta_estilos_vida.csv"
COL_OBJETIVO = "hta"
COLS_PREDICTORAS = ["sexo_hombre", "edad", "fuma", "alcohol", "fyv_insuficiente"]

K = 5                    
FRAC_ENTRENAMIENTO = 0.8  
SEMILLA = 42                

ARCHIVO_ITERACIONES = "iteraciones_knn.txt"
ARCHIVO_RESULTADOS = "resultados_knn.txt"

def cargar_datos():
    X, y = [], []
    with open(ARCHIVO_DATOS, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            X.append([float(row[c]) for c in COLS_PREDICTORAS])
            y.append(int(float(row[COL_OBJETIVO])))
    return X, y

def split_estratificado(y, frac, semilla):
    random.seed(semilla)
    idx0 = [i for i in range(len(y)) if y[i] == 0]
    idx1 = [i for i in range(len(y)) if y[i] == 1]
    random.shuffle(idx0)
    random.shuffle(idx1)
    c0 = int(len(idx0) * frac)
    c1 = int(len(idx1) * frac)
    train = idx0[:c0] + idx1[:c1]
    test = idx0[c0:] + idx1[c1:]
    return train, test

def ajustar_normalizacion(X, train):
    m = len(X[0])
    mn = [min(X[i][j] for i in train) for j in range(m)]
    mx = [max(X[i][j] for i in train) for j in range(m)]
    rng = [(mx[j] - mn[j]) if mx[j] > mn[j] else 1.0 for j in range(m)]
    return mn, rng


def normalizar(fila, mn, rng):
    return tuple((fila[j] - mn[j]) / rng[j] for j in range(len(fila)))

def knn_predecir(q, TR, k):
    q0, q1, q2, q3, q4 = q
    best = [] 
    for t in TR:
        a, b, c, d, e, lbl = t
        da = q0 - a; db = q1 - b; dc = q2 - c; dd = q3 - d; de = q4 - e
        dist2 = da * da + db * db + dc * dc + dd * dd + de * de
        if len(best) < k:
            heapq.heappush(best, (-dist2, lbl, t))
        elif dist2 < -best[0][0]:
            heapq.heapreplace(best, (-dist2, lbl, t))
    vecinos = [(-nd, lbl) for nd, lbl, _ in best]   
    votos_pos = sum(lbl for _, lbl in vecinos)
    pred = 1 if votos_pos * 2 > k else 0            
    return pred, votos_pos, vecinos

def evaluar(preds, reales):
    vp = vn = fp = fn = 0
    for pred, real in zip(preds, reales):
        if pred == 1 and real == 1:
            vp += 1
        elif pred == 0 and real == 0:
            vn += 1
        elif pred == 1 and real == 0:
            fp += 1
        else:
            fn += 1
    total = vp + vn + fp + fn
    acc = (vp + vn) / total
    sens = vp / (vp + fn) if (vp + fn) else 0.0
    espec = vn / (vn + fp) if (vn + fp) else 0.0
    return {"vp": vp, "vn": vn, "fp": fp, "fn": fn,
            "accuracy": acc, "sensibilidad": sens, "especificidad": espec}

def main():
    X, y = cargar_datos()
    print("Datos: %d filas, %d predictoras" % (len(X), len(COLS_PREDICTORAS)))

    train, test = split_estratificado(y, FRAC_ENTRENAMIENTO, SEMILLA)
    mn, rng = ajustar_normalizacion(X, train)

    TR = [(*normalizar(X[i], mn, rng), y[i]) for i in train]

    print("Train: %d | Test: %d | Clasificando con k=%d ..." % (len(train), len(test), K))

    log = open(ARCHIVO_ITERACIONES, "w", encoding="utf-8")
    log.write("DESARROLLO DE LAS ITERACIONES (KNN, k=%d)\n" % K)
    log.write("=" * 70 + "\n")

    preds, reales = [], []
    for it, i in enumerate(test, start=1):
        q = normalizar(X[i], mn, rng)
        pred, votos, vecinos = knn_predecir(q, TR, K)
        preds.append(pred)
        reales.append(y[i])

        log.write("\nIteracion %d  (registro de prueba #%d)\n" % (it, i))
        log.write("  %d vecinos mas cercanos (distancia | etiqueta):\n" % K)
        for dist2, lbl in sorted(vecinos):
            log.write("    dist=%.4f | %s\n" % (math.sqrt(dist2),
                      "HTA" if lbl == 1 else "no"))
        log.write("  voto: %d de %d son HTA  ->  prediccion=%s | real=%s  %s\n"
                  % (votos, K, "HTA" if pred else "no",
                     "HTA" if y[i] else "no",
                     "OK" if pred == y[i] else "X"))
        
    log.close()

    met = evaluar(preds, reales)

    lineas = []
    def out(s=""):
        print(s)
        lineas.append(s)

    out("=" * 60)
    out("RESULTADOS - KNN")
    out("=" * 60)
    out("")
    out("Parametros:")
    out("  k (vecinos) ............ %d" % K)
    out("  Particion .............. %d%% train / %d%% test (estratificada)"
        % (round(FRAC_ENTRENAMIENTO * 100), round((1 - FRAC_ENTRENAMIENTO) * 100)))
    out("  Normalizacion .......... min-max (parametros del train)")
    out("  Distancia .............. euclidiana")
    out("")
    out("Evaluacion sobre el conjunto de PRUEBA (%d registros):" % len(test))
    out("  Matriz de confusion")
    out("                 pred=1   pred=0")
    out("     real=1 (HTA) %6d   %6d" % (met["vp"], met["fn"]))
    out("     real=0       %6d   %6d" % (met["fp"], met["vn"]))
    out("")
    out("  Accuracy ......... %6.2f %%" % (met["accuracy"] * 100))
    out("  Sensibilidad ..... %6.2f %%" % (met["sensibilidad"] * 100))
    out("  Especificidad .... %6.2f %%" % (met["especificidad"] * 100))
    out("")

    with open(ARCHIVO_RESULTADOS, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas))

    print("\nArchivos generados:")
    print("  -", ARCHIVO_ITERACIONES)
    print("  -", ARCHIVO_RESULTADOS)


if __name__ == "__main__":
    main()