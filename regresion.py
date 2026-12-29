import csv
import math

ARCHIVO_DATOS = "endes2023_hta_estilos_vida.csv"
COL_OBJETIVO = "hta"
COLS_PREDICTORAS = ["sexo_hombre", "edad", "fuma", "alcohol", "fyv_insuficiente"]

TASA_APRENDIZAJE = 0.5     
TOLERANCIA = 1e-9          
EPOCAS_MAX = 5000          
UMBRAL = 0.5               
NIVEL_SIG = 0.05           
Z_IC = 1.96               
INTERVALO_LOG = 1          

ARCHIVO_ITERACIONES = "iteraciones_regresion.txt"
ARCHIVO_RESULTADOS = "resultados_regresion.txt"

def sigmoide(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def prediccion(fila, pesos, sesgo):
    z = sesgo
    for j in range(len(pesos)):
        z += pesos[j] * fila[j]
    return sigmoide(z)


def costo_logloss(X, y, pesos, sesgo):
    eps = 1e-12
    total = 0.0
    for i in range(len(X)):
        p = prediccion(X[i], pesos, sesgo)
        total += -(y[i] * math.log(p + eps) + (1 - y[i]) * math.log(1 - p + eps))
    return total / len(X)

def cargar_datos():
    X, y = [], []
    with open(ARCHIVO_DATOS, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            X.append([float(row[c]) for c in COLS_PREDICTORAS])
            y.append(float(row[COL_OBJETIVO]))
    return X, y


def estandarizar(X):
    n = len(X)
    m = len(X[0])
    media = [sum(X[i][j] for i in range(n)) / n for j in range(m)]
    desv = []
    for j in range(m):
        var = sum((X[i][j] - media[j]) ** 2 for i in range(n)) / n
        desv.append(var ** 0.5)
    Z = [[(X[i][j] - media[j]) / desv[j] for j in range(m)] for i in range(n)]
    return Z, media, desv

def entrenar(Z, y, log):
    n = len(Z)
    m = len(Z[0])
    pesos = [0.0] * m
    sesgo = 0.0

    log.write("DESARROLLO DE LAS ITERACIONES (descenso de gradiente)\n")
    log.write("=" * 78 + "\n")
    cab = "iter. |   costo   |  sesgo  | " + " | ".join(
        f"{c[:8]:>8}" for c in COLS_PREDICTORAS)
    log.write(cab + "\n")
    log.write("-" * len(cab) + "\n")

    costo_prev = None
    epocas_usadas = 0
    for ep in range(1, EPOCAS_MAX + 1):
        grad_w = [0.0] * m
        grad_b = 0.0
        for i in range(n):
            error = prediccion(Z[i], pesos, sesgo) - y[i]
            grad_b += error
            zi = Z[i]
            for j in range(m):
                grad_w[j] += error * zi[j]
        sesgo -= TASA_APRENDIZAJE * grad_b / n
        for j in range(m):
            pesos[j] -= TASA_APRENDIZAJE * grad_w[j] / n

        costo = costo_logloss(Z, y, pesos, sesgo)

        if ep == 1 or ep % INTERVALO_LOG == 0:
            linea = "%5d | %9.6f | %+7.4f | " % (ep, costo, sesgo)
            linea += " | ".join("%+8.4f" % w for w in pesos)
            log.write(linea + "\n")

        epocas_usadas = ep
        if costo_prev is not None and abs(costo_prev - costo) < TOLERANCIA:
            log.write("-" * len(cab) + "\n")
            break
        costo_prev = costo
    else:
        log.write("-" * len(cab) + "\n")
        log.write("Se alcanzo el tope de %d epocas sin cumplir la tolerancia.\n"
                  % EPOCAS_MAX)

    return pesos, sesgo, epocas_usadas


def desestandarizar(pesos, sesgo, media, desv):
    m = len(pesos)
    beta = [pesos[j] / desv[j] for j in range(m)]
    beta0 = sesgo - sum(pesos[j] * media[j] / desv[j] for j in range(m))
    return beta, beta0

def invertir_matriz(M):
    k = len(M)
    A = [row[:] + [1.0 if i == j else 0.0 for j in range(k)]
         for i, row in enumerate(M)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        pivote = A[col][col]
        A[col] = [v / pivote for v in A[col]]
        for r in range(k):
            if r != col:
                factor = A[r][col]
                A[r] = [A[r][t] - factor * A[col][t] for t in range(2 * k)]
    return [row[k:] for row in A]


def inferencia(X, beta, beta0):
    n = len(X)
    m = len(beta)
    k = m + 1 

    A = [[0.0] * k for _ in range(k)]
    for i in range(n):
        p = prediccion(X[i], beta, beta0)
        w = p * (1.0 - p)
        d = [1.0] + X[i]
        for a in range(k):
            daw = d[a] * w
            for b in range(k):
                A[a][b] += daw * d[b]

    cov = invertir_matriz(A)
    coefs = [beta0] + list(beta)
    filas = []
    for j in range(k):
        se = math.sqrt(cov[j][j])
        z = coefs[j] / se
        pval = math.erfc(abs(z) / math.sqrt(2.0))  
        filas.append({
            "coef": coefs[j],
            "se": se,
            "z": z,
            "p": pval,
            "or": math.exp(coefs[j]),
            "ic_lo": math.exp(coefs[j] - Z_IC * se),
            "ic_hi": math.exp(coefs[j] + Z_IC * se),
        })
    return filas

def evaluar(X, y, beta, beta0):
    vp = vn = fp = fn = 0
    for i in range(len(X)):
        p = prediccion(X[i], beta, beta0)
        pred = 1 if p >= UMBRAL else 0
        real = int(y[i])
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
    Z, media, desv = estandarizar(X)

    with open(ARCHIVO_ITERACIONES, "w", encoding="utf-8") as log:
        pesos, sesgo, epocas = entrenar(Z, y, log)

    beta, beta0 = desestandarizar(pesos, sesgo, media, desv)
    stats = inferencia(X, beta, beta0)
    met = evaluar(X, y, beta, beta0)

    lineas = []
    def out(s=""):
        print(s)
        lineas.append(s)

    out("=" * 78)
    out("RESULTADOS - Regresion logistica")
    out("=" * 78)
    out("")
    out("Convergio en %d epocas (parada temprana, tolerancia %.0e)." % (epocas, TOLERANCIA))
    out("")
    out("Tabla de regresion:")
    nombres = ["(intercepto)"] + COLS_PREDICTORAS
    out("%-18s %12s %10s %6s %18s"
        % ("Variable", "Coeficiente", "p", "OR", "IC 95%"))
    out("-" * 68)
    
    for nom, s in zip(nombres, stats):
        ic = "[%.3f, %.3f]" % (s["ic_lo"], s["ic_hi"])
        out("%-18s %+12.4f %10.4f %8.3f %18s"
            % (nom, s["coef"], s["p"], s["or"], ic))
            
    out("-" * 68)
    out("")
    out("Evaluacion (umbral = %.2f):" % UMBRAL)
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