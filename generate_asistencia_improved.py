#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generador mejorado de CSV para la tabla "asistencias".
Uso:
    python generate_asistencia_improved.py --rows 10000 --out asistencia_10000_seed42.csv --seed 42
"""
import csv
import random
import argparse
from datetime import datetime, timedelta

ASIGNATURAS = [
    "Matemáticas","Ciencias","Historia","Lengua","Inglés",
    "Educación Física","Arte","Música","Tecnología","Geografía"
]

ESTADOS = ["Presente","Ausente","Tarde","Justificado"]
ESTADOS_PROBS = [0.75, 0.12, 0.10, 0.03]

PRIMEROS = [
    "Sofía","Valentina","Isabella","Mateo","Santiago","Sebastián",
    "Juan","Alejandro","Daniel","Lucas","Nicolás","Camila","Mariana",
    "Laura","Paula","Andrés","Tomás","Diego","Javier","Sara","Elena",
    "Andrea","José","Luis","Carlos","Martín","Renata","Emilia","Bruno","Olivia",
    "Mía","Luca","Martina","Ian","Noa"
]

APELLIDOS = [
    "García","Rodríguez","Martínez","López","González","Pérez","Sánchez","Ramírez",
    "Torres","Flores","Rivera","Gómez","Díaz","Fernández","Castro","Morales",
    "Rojas","Cruz","Ortiz","Reyes","Vargas","Aguirre","Herrera","Mendoza",
    "Castillo","Silva","Navarro","Paredes","Molina","Duarte","Benítez","Iglesias"
]

GRADOS = ["6A","6B","7A","7B","8A","8B","9A","9B","10A","10B","11A","11B"]

HORAS_BASE = ["07:00:00","07:45:00","08:30:00","09:15:00","10:00:00","10:45:00","11:30:00","12:15:00"]
HORAS_WEIGHTS = [0.18,0.15,0.15,0.12,0.12,0.10,0.08,0.10]

OBSERVACIONES_BASE = [
    "", "Necesita mejorar", "Entrega completa", "Recuperación pendiente",
    "Buen comportamiento", "Falta justificar", "Llegó tarde", "Justificó por email",
    "Participación alta", "Retraso transporte"
]

SUBJECT_TEACHERS = {
    s: [(i % 50) + 1 for i in range(idx*3, idx*3 + 3)]
    for idx, s in enumerate(ASIGNATURAS)
}

def random_weekday_between(start_date, end_date):
    days = (end_date - start_date).days
    for _ in range(100):
        rnd = start_date + timedelta(days=random.randint(0, max(0, days)))
        if rnd.weekday() < 5:
            return rnd
    return start_date

def jitter_time(base_time_str, max_minutes=10):
    base = datetime.strptime(base_time_str, "%H:%M:%S")
    jitter = random.randint(-max_minutes, max_minutes)
    new = (base + timedelta(minutes=jitter)).time()
    return new.strftime("%H:%M:%S")

def maybe_typo_name(name):
    if random.random() < 0.03:
        parts = name.split()
        if len(parts) >= 2:
            return f"{parts[-1]} {' '.join(parts[:-1])}"
    if random.random() < 0.02:
        swaps = str.maketrans("áéíóúÁÉÍÓÚüÜ", "aeiouAEIOUuU")
        return name.translate(swaps)
    return name

def pick_estado_for_student(base_probs, reliability):
    p_pres = base_probs[0] * (0.6 + 0.8 * reliability)
    p_aus = base_probs[1] * (1.5 - 0.8 * reliability)
    p_tarde = base_probs[2] * (1.2 - 0.6 * reliability)
    p_just = base_probs[3]
    total = p_pres + p_aus + p_tarde + p_just
    probs = [p_pres/total, p_aus/total, p_tarde/total, p_just/total]
    return random.choices(ESTADOS, probs)[0]

def choose_grade_for_subject(subject):
    mapping = {
        "Matemáticas": GRADOS,
        "Ciencias": ["6A","7A","8A","9A","10A","11A"],
        "Historia": ["7A","8A","9A","10A","11A"],
        "Lengua": GRADOS,
        "Inglés": ["6A","6B","7A","7B","8A","8B","9A","9B"],
        "Educación Física": ["6A","6B","7A","7B","8A","8B","9A","9B"],
        "Arte": ["6A","7A","8A","9A"],
        "Música": ["6A","7A","8A","9A"],
        "Tecnología": ["8A","9A","10A","11A"],
        "Geografía": ["9A","9B","10A","10B","11A","11B"]
    }
    return random.choice(mapping.get(subject, GRADOS))

def build_student_pool(n_students=600):
    pool = []
    seen = set()
    i = 0
    while len(pool) < n_students and i < n_students * 5:
        first = random.choice(PRIMEROS)
        last = random.choice(APELLIDOS)
        if random.random() < 0.25:
            last2 = random.choice(APELLIDOS)
            nombre = f"{first} {last} {last2}"
        else:
            nombre = f"{first} {last}"
        if nombre in seen:
            i += 1
            continue
        seen.add(nombre)
        reliability = min(1.0, max(0.2, random.gauss(0.78, 0.18)))
        grado_pref = random.choice(GRADOS)
        pool.append({
            "student_id": len(pool) + 1,
            "nombre": nombre,
            "reliability": reliability,
            "grado_pref": grado_pref
        })
        i += 1
    return pool

def generate_csv(rows, out_file, seed=None, start="2018-01-01", end="2025-12-31", n_students=600):
    if seed is not None:
        random.seed(seed)

    start_date = datetime.strptime(start, "%Y-%m-%d").date()
    end_date = datetime.strptime(end, "%Y-%m-%d").date()

    students = build_student_pool(n_students)
    student_weights = [1.0 + 0.5 * s["reliability"] for s in students]

    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id","asignatura","estado","estudiante_nombre","fecha","grado","hora","observacion","usuario_id"])

        for i in range(1, rows + 1):
            alumno = random.choices(students, weights=student_weights, k=1)[0]
            fecha_dt = random_weekday_between(start_date, end_date)
            asignatura = random.choices(ASIGNATURAS, k=1)[0]
            if random.random() < 0.7:
                grado = alumno["grado_pref"]
            else:
                grado = choose_grade_for_subject(asignatura)
            base_hour = random.choices(HORAS_BASE, weights=HORAS_WEIGHTS, k=1)[0]
            hora = jitter_time(base_hour, max_minutes=7)
            estado = pick_estado_for_student(ESTADOS_PROBS, alumno["reliability"])

            if estado == "Presente":
                obs_choices = ["","Buen comportamiento","Entrega completa","Participación alta"]
                obs_weights = [0.6, 0.15, 0.2, 0.05]
            elif estado == "Ausente":
                obs_choices = ["","Falta justificar","Necesita mejorar","Justificó por email","Retraso transporte"]
                obs_weights = [0.25, 0.25, 0.2, 0.15, 0.15]
            elif estado == "Tarde":
                obs_choices = ["Llegó tarde","","Retraso transporte","Falta justificar"]
                obs_weights = [0.45, 0.35, 0.12, 0.08]
            else:
                obs_choices = ["Justificó por email","", "Recuperación pendiente"]
                obs_weights = [0.6, 0.25, 0.15]
            observacion = random.choices(obs_choices, obs_weights, k=1)[0]
            if observacion and random.random() < 0.07:
                observacion = observacion + ", ver tutor"

            if asignatura in SUBJECT_TEACHERS and random.random() < 0.9:
                usuario_id = random.choice(SUBJECT_TEACHERS[asignatura])
            else:
                usuario_id = random.randint(1, 50)

            estudiante_nombre = maybe_typo_name(alumno["nombre"])

            writer.writerow([
                i,
                asignatura,
                estado,
                estudiante_nombre,
                fecha_dt.strftime("%Y-%m-%d"),
                grado,
                hora,
                observacion,
                usuario_id
            ])

    print(f"Archivo generado: {out_file} ({rows} filas). Seed={seed} Estudiantes:{len(students)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generador mejorado CSV 'asistencias' para análisis y gráficas realistas")
    parser.add_argument("--rows", type=int, default=5000, help="Número de filas a generar (sin contar encabezado)")
    parser.add_argument("--out", type=str, default="asistencia_5000.csv", help="Nombre de archivo de salida")
    parser.add_argument("--seed", type=int, default=None, help="Semilla aleatoria (opcional) para reproducibilidad")
    parser.add_argument("--start", type=str, default="2018-01-01", help="Fecha inicio (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2025-12-31", help="Fecha fin (YYYY-MM-DD)")
    parser.add_argument("--students", type=int, default=600, help="Número de alumnos únicos en la población")
    args = parser.parse_args()

    generate_csv(rows=args.rows, out_file=args.out, seed=args.seed,
                 start=args.start, end=args.end, n_students=args.students)