import csv
import math
import random
import heapq

ARCHIVO_DATOS = "endes2023_hta_estilos_vida.csv"
COL_OBJETIVO = "hta"
COLS_PREDICTORAS = ["sexo_hombre", "edad", "fuma", "alcohol", "fyv_insuficiente"]

KFOLDS = 5                
SEMILLA = 42               

LR_TASA = 0.5
LR_TOLERANCIA = 1e-9
LR_EPOCAS_MAX = 5000
LR_UMBRAL = 0.5

KNN_K = 5

ARCHIVO_RESULTADOS = "resultados_validacion_cruzada.txt"

def cargar_datos():
    X, y = [], []
    with open(ARCHIVO_DATOS, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            X.append([float(row[c]) for c in COLS_PREDICTORAS])
            y.append(int(float(row[COL_OBJETIVO])))
    return X, y

def kfold_estratificado(y, kfolds, semilla):
    random.seed(semilla)
    idx0 = [i for i in range(len(y)) if y[i] == 0]
    idx1 = [i for i in range(len(y)) if y[i] == 1]
    random.shuffle(idx0)
    random.shuffle(idx1)
    folds = [[] for _ in range(kfolds)]
    for pos, i in enumerate(idx0):
        folds[pos % kfolds].append(i)
    for pos, i in enumerate(idx1):
        folds[pos % kfolds].append(i)
    return folds

def sigmoide(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _prob(fila, pesos, sesgo):
    z = sesgo
    for j in range(len(pesos)):
        z += pesos[j] * fila[j]
    return sigmoide(z)


def _costo(Z, y, pesos, sesgo):
    eps = 1e-12
    tot = 0.0
    for i in range(len(Z)):
        p = _prob(Z[i], pesos, sesgo)
        tot += -(y[i] * math.log(p + eps) + (1 - y[i]) * math.log(1 - p + eps))
    return tot / len(Z)


def entrenar_logistica(Xtr, ytr):
    n = len(Xtr)
    m = len(Xtr[0])
    media = [sum(Xtr[i][j] for i in range(n)) / n for j in range(m)]
    desv = []
    for j in range(m):
        var = sum((Xtr[i][j] - media[j]) ** 2 for i in range(n)) / n
        desv.append(var ** 0.5 if var > 0 else 1.0)
    Z = [[(Xtr[i][j] - media[j]) / desv[j] for j in range(m)] for i in range(n)]

    pesos = [0.0] * m
    sesgo = 0.0
    costo_prev = None
    for _ in range(LR_EPOCAS_MAX):
        gw = [0.0] * m
        gb = 0.0
        for i in range(n):
            error = _prob(Z[i], pesos, sesgo) - ytr[i]
            gb += error
            zi = Z[i]
            for j in range(m):
                gw[j] += error * zi[j]
        sesgo -= LR_TASA * gb / n
        for j in range(m):
            pesos[j] -= LR_TASA * gw[j] / n
        costo = _costo(Z, ytr, pesos, sesgo)
        if costo_prev is not None and abs(costo_prev - costo) < LR_TOLERANCIA:
            break
        costo_prev = costo
    return pesos, sesgo, media, desv


def predecir_logistica(x, modelo):
    pesos, sesgo, media, desv = modelo
    z = [(x[j] - media[j]) / desv[j] for j in range(len(x))]
    return 1 if _prob(z, pesos, sesgo) >= LR_UMBRAL else 0

def entrenar_knn(Xtr, ytr):
    m = len(Xtr[0])
    mn = [min(Xtr[i][j] for i in range(len(Xtr))) for j in range(m)]
    mx = [max(Xtr[i][j] for i in range(len(Xtr))) for j in range(m)]
    rng = [(mx[j] - mn[j]) if mx[j] > mn[j] else 1.0 for j in range(m)]
    TR = [(*[(Xtr[i][j] - mn[j]) / rng[j] for j in range(m)], ytr[i])
          for i in range(len(Xtr))]
    return TR, mn, rng


def predecir_knn(x, modelo, k):
    TR, mn, rng = modelo
    m = len(x)
    q = tuple((x[j] - mn[j]) / rng[j] for j in range(m))
    q0, q1, q2, q3, q4 = q
    best = []  
    for t in TR:
        a, b, c, d, e, lbl = t
        da = q0 - a; db = q1 - b; dc = q2 - c; dd = q3 - d; de = q4 - e
        dist2 = da * da + db * db + dc * dc + dd * dd + de * de
        if len(best) < k:
            heapq.heappush(best, (-dist2, lbl))
        elif dist2 < -best[0][0]:
            heapq.heapreplace(best, (-dist2, lbl))
    votos_pos = sum(lbl for _, lbl in best)
    return 1 if votos_pos * 2 > k else 0

def metricas(preds, reales):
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
    return {
        "vp": vp, "vn": vn, "fp": fp, "fn": fn,
        "accuracy": (vp + vn) / total if total else 0.0,
        "sensibilidad": vp / (vp + fn) if (vp + fn) else 0.0,
        "especificidad": vn / (vn + fp) if (vn + fp) else 0.0,
    }


def promedio(valores):
    return sum(valores) / len(valores)


def desv_est(valores):
    mu = promedio(valores)
    return (sum((v - mu) ** 2 for v in valores) / len(valores)) ** 0.5

def validacion_cruzada(X, y, log):
    folds = kfold_estratificado(y, KFOLDS, SEMILLA)

    hist = {"Regresion logistica": [], "KNN (k=%d)" % KNN_K: []}
    conf = {k: {"vp": 0, "vn": 0, "fp": 0, "fn": 0} for k in hist}

    for f in range(KFOLDS):
        test_idx = folds[f]
        train_idx = [i for g in range(KFOLDS) if g != f for i in folds[g]]
        Xtr = [X[i] for i in train_idx]; ytr = [y[i] for i in train_idx]
        Xte = [X[i] for i in test_idx];  yte = [y[i] for i in test_idx]

        log.write("\n----- Fold %d/%d  (train=%d, test=%d, HTA en test=%d) -----\n"
                  % (f + 1, KFOLDS, len(train_idx), len(test_idx), sum(yte)))

        mlog = entrenar_logistica(Xtr, ytr)
        pred_log = [predecir_logistica(x, mlog) for x in Xte]
        m1 = metricas(pred_log, yte)

        mknn = entrenar_knn(Xtr, ytr)
        pred_knn = [predecir_knn(x, mknn, KNN_K) for x in Xte]
        m2 = metricas(pred_knn, yte)

        for nombre, met in [("Regresion logistica", m1), ("KNN (k=%d)" % KNN_K, m2)]:
            hist[nombre].append(met)
            for c in ("vp", "vn", "fp", "fn"):
                conf[nombre][c] += met[c]
            log.write("  %-22s acc=%.4f  sens=%.4f  espec=%.4f\n"
                      % (nombre, met["accuracy"], met["sensibilidad"], met["especificidad"]))

    return hist, conf

def reporte(hist, conf):
    lineas = []
    def out(s=""):
        print(s)
        lineas.append(s)

    out("=" * 70)
    out("VALIDACION CRUZADA ESTRATIFICADA (%d-fold)" % KFOLDS)
    out("Regresion logistica  vs  KNN (k=%d)" % KNN_K)
    out("=" * 70)

    for nombre in hist:
        out("")
        out("### %s" % nombre)
        out("  Metricas por fold:")
        out("  fold | accuracy | sensib. | especif.")
        out("  -----+----------+---------+---------")
        for f, met in enumerate(hist[nombre], start=1):
            out("   %2d  |  %6.4f  | %6.4f  | %6.4f"
                % (f, met["accuracy"], met["sensibilidad"], met["especificidad"]))
        for clave, etq in [("accuracy", "Accuracy"),
                           ("sensibilidad", "Sensibilidad"),
                           ("especificidad", "Especificidad")]:
            vals = [m[clave] for m in hist[nombre]]
            out("  %-14s promedio = %6.4f  (+/- %.4f)"
                % (etq, promedio(vals), desv_est(vals)))
        c = conf[nombre]
        out("  Matriz de confusion acumulada (cada registro predicho 1 vez):")
        out("                   pred=1   pred=0")
        out("      real=1 (HTA) %6d   %6d" % (c["vp"], c["fn"]))
        out("      real=0       %6d   %6d" % (c["fp"], c["vn"]))

    out("")
    out("=" * 70)
    out("COMPARACION (promedio sobre los %d folds)" % KFOLDS)
    out("=" * 70)
    nombres = list(hist.keys())
    out("  %-16s %14s %14s" % ("Metrica", nombres[0], nombres[1]))
    out("  " + "-" * 46)
    for clave, etq in [("accuracy", "Accuracy"),
                       ("sensibilidad", "Sensibilidad"),
                       ("especificidad", "Especificidad")]:
        v0 = promedio([m[clave] for m in hist[nombres[0]]])
        v1 = promedio([m[clave] for m in hist[nombres[1]]])
        out("  %-16s %13.2f%% %13.2f%%" % (etq, v0 * 100, v1 * 100))
    out("")

    with open(ARCHIVO_RESULTADOS, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lineas))

def main():
    X, y = cargar_datos()
    print("Datos: %d filas | HTA=%d (%.1f%%)" % (len(X), sum(y), 100 * sum(y) / len(y)))
    print("Ejecutando validacion cruzada %d-fold (KNN puede tardar varios minutos)..."
          % KFOLDS)
    with open("_log_folds_vc.txt", "w", encoding="utf-8") as log:
        hist, conf = validacion_cruzada(X, y, log)
    reporte(hist, conf)
    print("\nArchivo generado:\n  -", ARCHIVO_RESULTADOS)


if __name__ == "__main__":
    main()