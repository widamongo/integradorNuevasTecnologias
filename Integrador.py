import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter

sns.set(style="whitegrid")


def find_file(filename="asistencia_5000.csv"):
    # busca en la carpeta actual y en 'analitica_ventas'
    paths = [Path.cwd(), Path.cwd() / "analitica_ventas"]
    for p in paths:
        candidate = p / filename
        if candidate.exists():
            return candidate
    return None


def normalize_columns(df):
    cols = (df.columns
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace(" ", "_")
            .str.replace(r"[^\w_]", "", regex=True))
    df.columns = cols
    return df


def try_parse_dates(df):
    date_cols = [c for c in df.columns if "fecha" in c or "date" in c or c in ("day","timestamp")]
    for c in date_cols:
        try:
            df[c] = pd.to_datetime(df[c], errors="coerce")
        except Exception:
            pass
    return df


def prepare_time_features(df):
    # busca primera columna datetime y añade columnas temporales si existe
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64"]).columns.tolist()
    if datetime_cols:
        c = datetime_cols[0]
        df["__date_col"] = c
        df["year"] = df[c].dt.year
        df["month"] = df[c].dt.month
        df["day"] = df[c].dt.day
        df["weekday"] = df[c].dt.day_name()
    return df


def find_col(df, candidates):
    # retorna la primera columna presente en df de la lista candidates
    for c in candidates:
        if c in df.columns:
            return c
    return None


def normalize_attendance_column(df):
    # detecta columna de asistencia/estado y la normaliza a True (presente) / False (ausente)
    candidates = [c for c in df.columns if c in ("asistencia", "estado", "attendance", "presente", "present")]
    if not candidates:
        # buscar valores típicos en todas las columnas
        for c in df.columns:
            vals = df[c].dropna().astype(str).str.lower()
            sample = vals.head(200).tolist()
            joined = " ".join(sample)
            if any(x in joined for x in ["presente", "pres", "p", "ausente", "abs", "a", "tarde", "justif"]):
                candidates = [c]
                break
    if candidates:
        col = candidates[0]
        mapping_present = {"presente": True, "pres": True, "p": True, "1": True, "si": True, "sí": True, "y": True, "yes": True, "true": True}
        mapping_absent = {"ausente": False, "abs": False, "a": False, "0": False, "no": False, "n": False, "false": False}
        def map_val(x):
            if pd.isna(x):
                return np.nan
            s = str(x).strip().lower()
            # direct mapping
            if s in mapping_present:
                return True
            if s in mapping_absent:
                return False
            # heurística: si contiene "ausen" -> False, "pres" -> True
            if "ausen" in s or "absen" in s or "ausent" in s or "no asist" in s:
                return False
            if "pres" in s or "asist" in s:
                return True
            # si contiene 'tarde' no es ausencia, es presencia con retraso
            if "tarde" in s or "late" in s:
                return True
            return np.nan
        df["present"] = df[col].apply(map_val)
        df["_raw_att_col"] = col
    else:
        # no detectado -> crear columna present como NaN
        df["present"] = np.nan
        df["_raw_att_col"] = None
    return df


def parse_hour_column(df):
    # intenta localizar columna hora y normalizar a integer hour 0-23 en 'hour'
    hour_col = find_col(df, ["hora", "time", "tiempo", "heure", "hour"])
    df["hour"] = np.nan
    if hour_col:
        # intentar extraer número
        def to_hour(v):
            if pd.isna(v):
                return np.nan
            s = str(v).strip()
            # formatos comunes: HH:MM, H:MM, HHMM, HH
            m = re.search(r"(\d{1,2}):?(\d{2})?", s)
            if m:
                try:
                    h = int(m.group(1))
                    if 0 <= h <= 23:
                        return h
                except:
                    pass
            # si es solo número
            digits = re.findall(r"\d{1,2}", s)
            if digits:
                try:
                    h = int(digits[0])
                    if 0 <= h <= 23:
                        return h
                except:
                    pass
            return np.nan
        df["hour"] = df[hour_col].apply(to_hour)
        df["_raw_hour_col"] = hour_col
    else:
        df["_raw_hour_col"] = None
    return df


def save_fig(fig, outdir, name):
    path = outdir / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def q1_month_most_absences(df, outdir):
    # 1) ¿Qué mes tiene más inasistencias?
    if "month" not in df.columns:
        return {"error": "no_date_column", "message": "No se detectó columna de fecha/parsing de mes."}
    abs_df = df[df["present"] == False]
    by_month = abs_df.groupby("month").size().reindex(range(1,13), fill_value=0)
    by_month.to_csv(outdir / "q1_absences_by_month.csv", header=["count"])
    fig, ax = plt.subplots(figsize=(8,4))
    sns.barplot(x=by_month.index, y=by_month.values, palette="Reds_r", ax=ax)
    ax.set_xlabel("Mes")
    ax.set_ylabel("Cantidad de ausencias")
    ax.set_title("Ausencias por mes (Q1)")
    save_fig(fig, outdir, "q1_absences_by_month")
    top_month = int(by_month.idxmax())
    return {"top_month": top_month, "counts": by_month.to_dict()}


def q2_weekday_most_absences(df, outdir):
    # 2) ¿Qué día de la semana hay más ausencias?
    if "weekday" not in df.columns:
        return {"error": "no_weekday", "message": "No se detectó columna weekday."}
    abs_df = df[df["present"] == False]
    by_wd = abs_df.groupby("weekday").size().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], fill_value=0
    ).fillna(0)
    by_wd.to_csv(outdir / "q2_absences_by_weekday.csv", header=["count"])
    fig, ax = plt.subplots(figsize=(8,4))
    sns.barplot(x=by_wd.index, y=by_wd.values, palette="Oranges", ax=ax)
    ax.set_xlabel("Día de la semana")
    ax.set_ylabel("Cantidad de ausencias")
    ax.set_title("Ausencias por día de la semana (Q2)")
    plt.xticks(rotation=45)
    save_fig(fig, outdir, "q2_absences_by_weekday")
    top_wd = by_wd.idxmax()
    return {"top_weekday": top_wd, "counts": by_wd.to_dict()}


def q3_subject_most_absences(df, outdir):
    # 3) ¿Qué asignatura o materia registra más ausencias?
    subj_col = find_col(df, ["asignatura", "materia", "subject", "curso"])
    if not subj_col:
        return {"error": "no_subject", "message": "No se detectó columna de asignatura/materia."}
    abs_df = df[df["present"] == False]
    by_subj = abs_df[subj_col].value_counts(dropna=True)
    by_subj.to_csv(outdir / "q3_absences_by_subject.csv", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8,6))
    sns.barplot(x=by_subj.values[:20], y=by_subj.index[:20], palette="magma", ax=ax)
    ax.set_xlabel("Cantidad de ausencias")
    ax.set_ylabel("Asignatura")
    ax.set_title("Top asignaturas con más ausencias (Q3)")
    save_fig(fig, outdir, "q3_absences_by_subject_top20")
    top_subject = by_subj.idxmax() if not by_subj.empty else None
    return {"top_subject": str(top_subject), "counts_sample": by_subj.head(20).to_dict()}


def pick_student_id_col(df):
    return find_col(df, ["id_empleado", "empleado", "student_id", "id", "nombre", "estudiante", "estudiante_nombre", "student"])


def q4_top10_students_absences(df, outdir):
    # 4) Top 10 estudiantes con más ausencias
    id_col = pick_student_id_col(df)
    if not id_col:
        return {"error": "no_student_col", "message": "No se detectó columna de estudiante/id."}
    abs_by_st = df.groupby(id_col)["present"].apply(lambda s: (s==False).sum()).sort_values(ascending=False)
    abs_by_st.head(100).to_csv(outdir / "q4_absences_by_student.csv", header=["absences"])
    top10 = abs_by_st.head(10)
    fig, ax = plt.subplots(figsize=(8,4))
    sns.barplot(x=top10.values, y=top10.index.astype(str), palette="Reds_r", ax=ax)
    ax.set_xlabel("Cantidad de ausencias")
    ax.set_ylabel("Estudiante")
    ax.set_title("Top 10 estudiantes con más ausencias (Q4)")
    save_fig(fig, outdir, "q4_top10_students_absences")
    return {"top10": top10.to_dict()}


def q5_justified_vs_unjustified(df, outdir):
    # 5) ¿Qué porcentaje de inasistencias está justificado vs sin justificar?
    # Buscar columna estado u observacion
    estado_col = find_col(df, ["estado", "motivo", "tipo", "status"])
    obs_col = find_col(df, ["observacion", "observaciones", "nota", "notes"])
    abs_df = df[df["present"] == False]
    if estado_col:
        svals = abs_df[estado_col].astype(str).str.lower().fillna("")
        justified = svals.str.contains("justif|justificado|permiso|autoriz")
    elif obs_col:
        svals = abs_df[obs_col].astype(str).str.lower().fillna("")
        justified = svals.str.contains("justif|justificado|permiso|autoriz|certificado|doctor")
    else:
        return {"error": "no_fields", "message": "No se detectaron columnas para justificar (estado/observacion)."}
    count_just = int(justified.sum())
    count_total = int(len(abs_df))
    percent_just = (count_just / count_total * 100) if count_total > 0 else 0
    pd.Series({"justified": count_just, "total_absences": count_total, "percent_justified": percent_just}).to_csv(outdir / "q5_justified_vs_unjustified.csv")
    return {"justified": count_just, "total_absences": count_total, "percent_justified": percent_just}


def q6_trend_absences_over_time(df, outdir):
    # 6) ¿Hay un incremento o disminución en la tasa de ausencias a lo largo del tiempo?
    if "__date_col" not in df.columns:
        return {"error": "no_date", "message": "No se detectó columna de fecha para series temporales."}
    date_col = df["__date_col"].iloc[0]
    tmp = df.copy()
    tmp["date_only"] = tmp[date_col].dt.to_period("M").dt.to_timestamp()
    grouped = tmp.groupby("date_only").agg(total=("present", "size"), absences=("present", lambda s: (s==False).sum()))
    grouped["absence_rate"] = grouped["absences"] / grouped["total"]
    grouped.to_csv(outdir / "q6_absence_rate_by_month.csv")
    fig, ax = plt.subplots(figsize=(10,4))
    sns.lineplot(x=grouped.index, y="absence_rate", data=grouped, marker="o", ax=ax)
    ax.set_title("Tasa de ausencias por mes (Q6)")
    ax.set_ylabel("Tasa de ausencias")
    ax.set_xlabel("Mes")
    plt.xticks(rotation=45)
    save_fig(fig, outdir, "q6_absence_rate_trend")
    # tendencia simple: calcular pendiente por polyfit si hay suficientes puntos
    if len(grouped) >= 3:
        x = np.arange(len(grouped))
        y = grouped["absence_rate"].fillna(0).values
        coef = np.polyfit(x, y, 1)
        slope = float(coef[0])
    else:
        slope = None
    return {"slope": slope, "data_points": len(grouped)}


def q7_hours_most_tardiness(df, outdir):
    # 7) ¿Qué horas del día concentran más tardanzas (llegadas tarde)?
    # Detectar columna estado y buscar 'tarde' o 'late'
    estado_col = find_col(df, ["estado", "status", "tipo"])
    if "_raw_hour_col" not in df.columns:
        df_local = parse_hour_column(df)
    else:
        df_local = df
    if estado_col is None:
        return {"error": "no_estado", "message": "No se detectó columna estado para tardanzas."}
    svals = df_local[estado_col].astype(str).str.lower().fillna("")
    is_late = svals.str.contains("tarde|late|lleg")
    if "hour" not in df_local.columns:
        df_local = parse_hour_column(df_local)
    by_hour = df_local[is_late].groupby("hour").size().reindex(range(0,24), fill_value=0)
    by_hour.to_csv(outdir / "q7_tardiness_by_hour.csv", header=["count"])
    fig, ax = plt.subplots(figsize=(10,4))
    sns.barplot(x=by_hour.index, y=by_hour.values, palette="coolwarm", ax=ax)
    ax.set_xlabel("Hora")
    ax.set_ylabel("Llegadas tarde")
    ax.set_title("Tardanzas por hora del día (Q7)")
    save_fig(fig, outdir, "q7_tardiness_by_hour")
    top_hours = by_hour.sort_values(ascending=False).head(5).to_dict()
    return {"top_hours": top_hours}


def q8_grade_highest_absenteeism(df, outdir):
    # 8) ¿Qué grado o curso tiene la mayor tasa de absentismo?
    grade_col = find_col(df, ["grado", "curso", "grade", "class"])
    if not grade_col:
        return {"error": "no_grade", "message": "No se detectó columna grado/curso."}
    grouped = df.groupby(grade_col).agg(total=("present", "size"), absences=("present", lambda s: (s==False).sum()))
    grouped["absence_rate"] = grouped["absences"] / grouped["total"]
    grouped.sort_values("absence_rate", ascending=False).to_csv(outdir / "q8_absence_rate_by_grade.csv")
    fig, ax = plt.subplots(figsize=(8,6))
    grouped_sorted = grouped.sort_values("absence_rate", ascending=False).head(20)
    sns.barplot(x=grouped_sorted["absence_rate"].values, y=grouped_sorted.index.astype(str), palette="Reds_r", ax=ax)
    ax.set_xlabel("Tasa de ausencias")
    ax.set_ylabel("Grado/Curso")
    ax.set_title("Tasa de absentismo por grado (Q8)")
    save_fig(fig, outdir, "q8_absence_rate_by_grade")
    top_grade = grouped["absence_rate"].idxmax() if not grouped.empty else None
    return {"top_grade": str(top_grade), "rates_sample": grouped.head(20).to_dict()}


def q9_students_increasing_absences(df, outdir):
    # 9) ¿Existen estudiantes con aumento sostenido de ausencias (posible riesgo)?
    id_col = pick_student_id_col(df)
    if not id_col or "__date_col" not in df.columns:
        return {"error": "no_data", "message": "No se detectaron columnas necesarias (estudiante/fecha)."}
    date_col = df["__date_col"].iloc[0]
    tmp = df[[id_col, date_col, "present"]].copy()
    tmp["month"] = tmp[date_col].dt.to_period("M").dt.to_timestamp()
    grouped = tmp.groupby([id_col, "month"]).agg(absences=("present", lambda s: (s==False).sum()))
    # por cada estudiante intentar calcular pendiente de regresión lineal sobre meses con datos suficientes
    results = []
    for stud, grp in grouped.groupby(level=0):
        series = grp.droplevel(0)
        if series.shape[0] >= 3:
            x = np.arange(len(series))
            y = series["absences"].values
            coef = np.polyfit(x, y, 1)
            slope = float(coef[0])
            results.append((stud, slope, int(series["absences"].sum())))
    df_res = pd.DataFrame(results, columns=[id_col, "slope", "total_absences"]).sort_values(["slope", "total_absences"], ascending=[False, False])
    df_res.head(200).to_csv(outdir / "q9_students_increasing_absences.csv", index=False)
    top_rising = df_res.head(20).to_dict(orient="records")
    return {"top_rising": top_rising}


def q10_users_most_absence_annotations(df, outdir):
    # 10) ¿Qué usuario/registro realiza más anotaciones de ausencia?
    user_col = find_col(df, ["usuario_id", "user", "registrado_por", "user_id", "created_by"])
    if not user_col:
        return {"error": "no_user_col", "message": "No se detectó columna de usuario/registrador."}
    abs_df = df[df["present"] == False]
    by_user = abs_df[user_col].value_counts()
    by_user.to_csv(outdir / "q10_absence_records_by_user.csv")
    fig, ax = plt.subplots(figsize=(8,4))
    sns.barplot(x=by_user.values[:20], y=by_user.index[:20].astype(str), ax=ax, palette="viridis")
    ax.set_xlabel("Cantidad de registros de ausencia")
    ax.set_ylabel("Usuario")
    ax.set_title("Usuarios que registran más ausencias (Q10)")
    save_fig(fig, outdir, "q10_absence_records_by_user_top20")
    return {"top_users_sample": by_user.head(20).to_dict()}


def q11_dates_with_high_absences(df, outdir):
    # 11) ¿Hay fechas con número de ausencias inusualmente alto?
    if "__date_col" not in df.columns:
        return {"error": "no_date", "message": "No se detectó columna de fecha."}
    date_col = df["__date_col"].iloc[0]
    tmp = df[[date_col, "present"]].copy()
    tmp["date_only"] = tmp[date_col].dt.date
    by_date = tmp.groupby("date_only").agg(total=("present", "size"), absences=("present", lambda s: (s==False).sum()))
    mean = by_date["absences"].mean()
    std = by_date["absences"].std()
    threshold = mean + 2 * (std if not np.isnan(std) else 0)
    spikes = by_date[by_date["absences"] > threshold].sort_values("absences", ascending=False)
    by_date.to_csv(outdir / "q11_absences_by_date.csv")
    spikes.head(200).to_csv(outdir / "q11_spike_dates.csv")
    return {"threshold": float(threshold) if not np.isnan(threshold) else None, "spike_count": len(spikes)}


def q12_observations_stats(df, outdir):
    # 12) ¿Qué proporción de registros tiene observaciones y qué observaciones predominan?
    obs_col = find_col(df, ["observacion", "observaciones", "nota", "notes"])
    if not obs_col:
        return {"error": "no_obs", "message": "No se detectó columna de observacion."}
    total = len(df)
    non_null = df[obs_col].dropna().astype(str)
    count_non_null = non_null.shape[0]
    percent = count_non_null / total * 100 if total > 0 else 0
    # tokenizar y contar palabras clave simples (lower, split non-alpha)
    words = Counter()
    for txt in non_null.head(5000):  # limitar para rendimiento
        tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", txt.lower())
        words.update([t for t in tokens if len(t) > 2])
    most_common = words.most_common(50)
    pd.Series({"total_records": total, "with_observation": count_non_null, "percent_with_observation": percent}).to_csv(outdir / "q12_observations_summary.csv")
    # guardar palabras comunes
    pd.DataFrame(most_common, columns=["word", "count"]).to_csv(outdir / "q12_observations_common_words.csv", index=False, encoding="utf-8")
    return {"total": total, "with_observation": count_non_null, "percent": percent, "top_words_sample": most_common[:20]}


def q13_duplicates(df, outdir):
    # 13) ¿Existen duplicados (mismo estudiante, misma fecha y misma asignatura) y cuántos?
    id_col = pick_student_id_col(df)
    date_col = df["__date_col"].iloc[0] if "__date_col" in df.columns else None
    subj_col = find_col(df, ["asignatura", "materia", "subject", "curso"])
    if not id_col or date_col is None or not subj_col:
        # intentar con columnas disponibles
        keys = [c for c in [id_col, subj_col, date_col] if c is not None]
        if len(keys) < 2:
            return {"error": "insufficient_columns", "message": "No hay suficientes columnas para detectar duplicados (estudiante/fecha/asignatura)."}
    dup_subset = [c for c in [id_col, subj_col, date_col] if c is not None]
    dup_bool = df.duplicated(subset=dup_subset, keep=False)
    dup_count = int(dup_bool.sum())
    sample = df[dup_bool].head(200)
    sample.to_csv(outdir / "q13_duplicates_sample.csv", index=False, encoding="utf-8")
    return {"duplicate_count": dup_count, "sample_saved": str(outdir / "q13_duplicates_sample.csv")}


def q14_corr_tardiness_absences(df, outdir):
    # 14) ¿Cuál es la correlación entre tardanzas y ausencias por estudiante?
    id_col = pick_student_id_col(df)
    estado_col = find_col(df, ["estado", "status", "tipo"])
    if not id_col or not estado_col:
        return {"error": "no_columns", "message": "Faltan columnas de estudiante o estado para calcular correlación."}
    svals = df[estado_col].astype(str).str.lower().fillna("")
    is_late = svals.str.contains("tarde|late|lleg")
    grouped = df.groupby(id_col).agg(total=("present", "size"),
                                     absences=("present", lambda s: (s==False).sum()),
                                     tardies=(lambda d: is_late[d.index].sum() if hasattr(is_late, "index") else 0))
    # corregir si tardies no creado correctamente:
    if "tardies" not in grouped.columns:
        grouped["tardies"] = df.groupby(id_col).apply(lambda s: s[estado_col].astype(str).str.lower().str.contains("tarde|late|lleg").sum())
    grouped = grouped[(grouped["total"] >= 3)]
    if grouped.shape[0] < 2:
        return {"error": "not_enough_data", "message": "No hay suficientes estudiantes con datos para calcular correlación."}
    grouped["absence_rate"] = grouped["absences"] / grouped["total"]
    grouped["tardy_rate"] = grouped["tardies"] / grouped["total"]
    corr = grouped["absence_rate"].corr(grouped["tardy_rate"])
    grouped[["absence_rate", "tardy_rate"]].head(200).to_csv(outdir / "q14_rates_by_student.csv")
    return {"pearson_correlation": float(corr) if not np.isnan(corr) else None, "n_students": grouped.shape[0]}


def q15_matrix_grade_subject(df, outdir):
    # 15) ¿Cómo varía la asistencia por asignatura según el grado (matriz grado vs asignatura)?
    grade_col = find_col(df, ["grado", "curso", "grade", "class"])
    subj_col = find_col(df, ["asignatura", "materia", "subject", "curso"])
    if not grade_col or not subj_col:
        return {"error": "no_cols", "message": "No se detectó columna grado y/o asignatura."}
    pivot = pd.pivot_table(df, index=grade_col, columns=subj_col, values="present", aggfunc=lambda s: np.mean((s==True).astype(float)), fill_value=np.nan)
    pivot.to_csv(outdir / "q15_grade_subject_presence_matrix.csv")
    fig, ax = plt.subplots(figsize=(12, max(4, len(pivot) * 0.5)))
    sns.heatmap(pivot.astype(float), annot=False, cmap="YlGnBu", ax=ax)
    ax.set_title("Matriz presencia (grado vs asignatura) (Q15)")
    save_fig(fig, outdir, "q15_grade_subject_heatmap")
    return {"matrix_shape": pivot.shape}


# Map question numbers to functions and descriptions
QUESTION_FUNCS = {
    1: (q1_month_most_absences, "¿Qué mes tiene más inasistencias?"),
    2: (q2_weekday_most_absences, "¿Qué día de la semana hay más ausencias?"),
    3: (q3_subject_most_absences, "¿Qué asignatura o materia registra más ausencias?"),
    4: (q4_top10_students_absences, "¿Cuáles son los 10 estudiantes con más ausencias?"),
    5: (q5_justified_vs_unjustified, "¿Qué porcentaje de inasistencias está justificado vs sin justificar?"),
    6: (q6_trend_absences_over_time, "¿Hay un incremento o disminución en la tasa de ausencias a lo largo del tiempo?"),
    7: (q7_hours_most_tardiness, "¿Qué horas del día concentran más tardanzas?"),
    8: (q8_grade_highest_absenteeism, "¿Qué grado o curso tiene la mayor tasa de absentismo?"),
    9: (q9_students_increasing_absences, "¿Existen estudiantes con aumento sostenido de ausencias?"),
    10: (q10_users_most_absence_annotations, "¿Qué usuario realiza más anotaciones de ausencia?"),
    11: (q11_dates_with_high_absences, "¿Hay picos de ausencias en fechas concretas?"),
    12: (q12_observations_stats, "¿Qué proporción de registros tiene observaciones y cuáles predominan?"),
    13: (q13_duplicates, "¿Existen duplicados por estudiante/fecha/asignatura?"),
    14: (q14_corr_tardiness_absences, "¿Cuál es la correlación entre tardanzas y ausencias?"),
    15: (q15_matrix_grade_subject, "¿Cómo varía la asistencia por asignatura según el grado?")
}


def run_questions(df, outdir, questions):
    results = {}
    for q in questions:
        func, desc = QUESTION_FUNCS.get(q, (None, None))
        if func is None:
            results[q] = {"error": "unknown_question", "message": f"Pregunta {q} no definida."}
            continue
        try:
            results[q] = func(df, outdir)
        except Exception as e:
            results[q] = {"error": "exception", "message": str(e)}
    # guardar resumen de resultados
    pd.Series({f"q{q}": results[q] for q in questions}).to_json(outdir / "questions_summary.json", force_ascii=False, orient="index")
    return results


def main(path_arg=None, question_arg=None):
    filename = "asistencia_5000.csv"
    if path_arg:
        file_path = Path(path_arg)
    else:
        file_path = find_file(filename)

    if not file_path or not file_path.exists():
        print(f"Archivo no encontrado: intenta colocar `asistencia_5000.csv` en la carpeta del proyecto o pasa la ruta como argumento.")
        return

    outdir = Path("output")
    outdir.mkdir(exist_ok=True)

    # carga
    try:
        df = pd.read_csv(file_path, low_memory=False)
    except Exception as e:
        print(f"Error leyendo CSV: {e}")
        return

    # limpieza y normalización
    df = normalize_columns(df)
    df = try_parse_dates(df)
    df = df.drop_duplicates()
    df = normalize_attendance_column(df)
    df = prepare_time_features(df)
    df = parse_hour_column(df)

    # resumen básico
    summary = {
        "file": str(file_path),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "detected_date_column": str(df["__date_col"].iloc[0]) if "__date_col" in df.columns and not df["__date_col"].isnull().all() else None,
        "detected_att_col": df.get("_raw_att_col", None),
        "detected_hour_col": df.get("_raw_hour_col", None),
    }
    with open(outdir / "summary.txt", "w", encoding="utf-8") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    # guardar muestra y descripción
    try:
        descr = df.describe(include="all").transpose()
        descr.to_csv(outdir / "describe_all.csv", encoding="utf-8")
    except Exception:
        pass
    df.head(200).to_csv(outdir / "head_sample.csv", index=False, encoding="utf-8")

    # decidir preguntas a correr
    if question_arg is None:
        question_arg = "all"
    if isinstance(question_arg, str):
        if question_arg.lower() == "all":
            questions = list(range(1, 16))
        else:
            try:
                qnum = int(question_arg)
                questions = [qnum] if 1 <= qnum <= 15 else []
            except:
                questions = []
    elif isinstance(question_arg, int):
        questions = [question_arg] if 1 <= question_arg <= 15 else []
    else:
        questions = []

    if not questions:
        print("No se indicó una pregunta válida (1-15) ni 'all'. Nada para ejecutar.")
        return

    # Ejecutar preguntas seleccionadas
    results = run_questions(df, outdir, questions)

    print(f"Análisis completado para preguntas: {questions}. Resultados guardados en `{outdir}` (CSV y PNG).")
    # mostrar resumen breve en consola
    for q in questions:
        res = results.get(q, {})
        print(f"Q{q}: {QUESTION_FUNCS[q][1]} -> {res.get('message', '') if isinstance(res, dict) and res.get('error') else 'OK'}")

    return results


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    arg2 = sys.argv[2] if len(sys.argv) > 2 else None
    main(arg, arg2)