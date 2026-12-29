import numpy as np
import pandas as pd

CONFIG = {
    "ruta_csv": "CSALUD01_2023.csv",
    "encoding": "latin-1",

    "def_hta": "medida",
    "umbral_sistolica": 140, 
    "umbral_diastolica": 90,  

    "edad_min": 15,
    "edad_max": 97,

    "def_fuma": "fumo_12m",
    "def_alcohol": "consumo_12m",

    "umbral_dias_fyv": 5,

    "recodificar_saltos": True,

    "codigos_missing": [8, 9, 98, 99, 998, 999],

    "salida_csv": "endes2023_hta_estilos_vida.csv",
}

MISS = set(CONFIG["codigos_missing"])


def to_num(serie):
    return pd.to_numeric(serie.astype(str).str.strip().replace("", np.nan),
                         errors="coerce")


def limpiar_codigos(serie, extra=None):
    s = serie.copy()
    codes = MISS if extra is None else (MISS | set(extra))
    s[s.isin(codes)] = np.nan
    return s


def main():
    c = CONFIG
    print("=" * 70)
    print("FILTRADO ENDES 2023 - CSALUD01  (tesis Flores 2025)")
    print("=" * 70)

    df = pd.read_csv(c["ruta_csv"], encoding=c["encoding"], low_memory=False)
    df.columns = [col.replace("\ufeff", "").replace("ï»¿", "") for col in df.columns]
    n0 = len(df)
    print(f"\n[0] Registros en el CSV original ...................... {n0:>7,}")

    if c["def_hta"] == "medida":
        s1, d1 = to_num(df["QS903S"]), to_num(df["QS903D"])
        s2, d2 = to_num(df["QS905S"]), to_num(df["QS905D"])
        for x in (s1, d1, s2, d2):
            x[x >= 900] = np.nan         
        sys_avg = (s1 + s2) / 2
        dia_avg = (d1 + d2) / 2
        bp_ok = sys_avg.notna() & dia_avg.notna()
        hta = ((sys_avg >= c["umbral_sistolica"]) |
               (dia_avg >= c["umbral_diastolica"])).astype("float")
        hta[~bp_ok] = np.nan
        df["presion_sistolica"] = sys_avg
        df["presion_diastolica"] = dia_avg
        dep_ok = bp_ok
    else:  
        q102 = limpiar_codigos(to_num(df["QS102"]))
        hta = q102.map({1: 1.0, 2: 0.0})
        dep_ok = hta.notna()

    df["hta"] = hta

    edad = to_num(df["QS23"])
    df["edad"] = edad
    sexo_raw = to_num(df["QSSEXO"])
    df["sexo_hombre"] = sexo_raw.map({1: 1.0, 2: 0.0})

    q = limpiar_codigos(to_num(df["QS200"]))
    df["fuma"] = q.map({1: 1.0, 2: 0.0})

    q206 = limpiar_codigos(to_num(df["QS206"]))    
    q208 = limpiar_codigos(to_num(df["QS208"]))     
    if c["def_alcohol"] == "alguna_vez":
        df["alcohol"] = q206.map({1: 1.0, 2: 0.0})
    else: 
        alc = pd.Series(np.nan, index=df.index)
        alc[q208 == 1] = 1.0
        alc[q208 == 2] = 0.0
        if c["recodificar_saltos"]:
            alc[q206 == 2] = 0.0    
        df["alcohol"] = alc

    def dias_semana(u_col, c_col):
        u = to_num(df[u_col])
        cnt = to_num(df[c_col])
        out = pd.Series(np.nan, index=df.index)
        out[u == 3] = 0.0            
        out[u == 1] = cnt[u == 1]   
        return out

    fr = dias_semana("QS213U", "QS213C")  
    vg = dias_semana("QS219U", "QS219C")    
    df["fruta_dias"] = fr
    df["verdura_dias"] = vg
    umb = c["umbral_dias_fyv"]
    insuf = ((fr < umb) | (vg < umb)).astype("float")
    insuf[fr.isna() | vg.isna()] = np.nan
    df["fyv_insuficiente"] = insuf

    print("\n--- Atricion del filtrado ---")
    mask = pd.Series(True, index=df.index)

    mask &= dep_ok
    etq = "presion medida valida" if c["def_hta"] == "medida" else "diagnostico HTA valido"
    print(f"[1] Con {etq} .............. {mask.sum():>7,}")

    mask &= edad.between(c["edad_min"], c["edad_max"])
    print(f"[2] + edad {c['edad_min']}-{c['edad_max']} valida ................... {mask.sum():>7,}")

    mask &= df["sexo_hombre"].notna()
    print(f"[3] + sexo valido ......................... {mask.sum():>7,}")

    mask &= df["fuma"].notna()
    print(f"[4] + habito de fumar valido .............. {mask.sum():>7,}")

    mask &= df["alcohol"].notna()
    print(f"[5] + consumo de alcohol valido ........... {mask.sum():>7,}")

    mask &= df["fyv_insuficiente"].notna()
    print(f"[6] + frutas/verduras valido (FINAL) ...... {mask.sum():>7,}")

    cols_id = ["HHID", "QSNUMERO"]
    cols_id = [x for x in cols_id if x in df.columns]
    cols_out = cols_id + [
        "hta", "sexo_hombre", "edad", "fuma", "alcohol", "fyv_insuficiente",
        "presion_sistolica", "presion_diastolica", "fruta_dias", "verdura_dias",
    ]
    cols_out = [x for x in cols_out if x in df.columns]
    final = df.loc[mask, cols_out].reset_index(drop=True)

    for col in ["hta", "sexo_hombre", "fuma", "alcohol", "fyv_insuficiente"]:
        if col in final:
            final[col] = final[col].astype(int)
    final["edad"] = final["edad"].astype(int)

    final.to_csv(c["salida_csv"], index=False)

    print(f"\nArchivo generado:\n  - {c['salida_csv']}")


if __name__ == "__main__":
    main()