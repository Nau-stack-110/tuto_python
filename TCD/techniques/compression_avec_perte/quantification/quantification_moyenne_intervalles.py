#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quantification d'une matrice par moyenne des intervalles.

Principe
--------
À partir d'une matrice M et d'un nombre n de sous-intervalles :

    I     = [min(M), max(M)]
    Delta = (max(M) - min(M)) / n
    I_k   = [min(M) + (k-1)Delta, min(M) + kDelta)   (dernier intervalle fermé)
    V_k   = moyenne des valeurs de M qui appartiennent à I_k

Le quantifieur remplace chaque valeur par le code k de son intervalle ; le
déquantifieur remplace le code k par V_k.  Les intervalles vides reçoivent le
milieu de l'intervalle comme valeur de reconstruction.

Exemples
--------
    python3 quantification_moyenne_intervalles.py
    python3 quantification_moyenne_intervalles.py -n 4
    python3 quantification_moyenne_intervalles.py --matrice "1,2,3;4,5,6;7,8,9"
    python3 quantification_moyenne_intervalles.py --fichier matrice.csv -n 5
    python3 quantification_moyenne_intervalles.py --csv resultat -n 3
"""

from __future__ import annotations

import argparse
import ast
import csv
import math
import re
import sys
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_MATRIX = [
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0],
]


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------


class Ansi:
    enabled = False


def paint(text: str, *codes: str) -> str:
    if not Ansi.enabled:
        return text
    return f"\033[{';'.join(codes)}m{text}\033[0m"


def tag(kind: str, message: str) -> str:
    colors = {"*": "36", "+": "32", "!": "33", "x": "31"}
    return f"{paint(f'[{kind}]', '1', colors.get(kind, '37'))} {message}"


def render_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    aligns: Sequence[str] | None = None,
) -> None:
    """Affiche un tableau encadré, dans le style des supports de cours."""
    aligns = list(aligns or ["left"] * len(headers))
    widths = [
        max([len(str(headers[i]))] + [len(str(row[i])) for row in rows])
        for i in range(len(headers))
    ]

    def line(left: str, middle: str, right: str) -> str:
        return paint(
            left + middle.join("─" * (width + 2) for width in widths) + right,
            "2",
            "32",
        )

    def pad(value: object, index: int) -> str:
        text = str(value)
        if aligns[index] == "right":
            return text.rjust(widths[index])
        if aligns[index] == "center":
            return text.center(widths[index])
        return text.ljust(widths[index])

    bar = paint("│", "2", "32")
    print(f"\n{tag('+', title)}")
    print(line("┌", "┬", "┐"))
    print(
        bar
        + bar.join(
            " " + paint(str(header).center(widths[i]), "1", "32") + " "
            for i, header in enumerate(headers)
        )
        + bar
    )
    print(line("├", "┼", "┤"))
    for row in rows:
        print(
            bar
            + bar.join(f" {pad(value, i)} " for i, value in enumerate(row))
            + bar
        )
    print(line("└", "┴", "┘"))


def fmt_number(value: float, decimals: int = 6) -> str:
    """Format court, sans zéros inutiles, avec notation scientifique au besoin."""
    if value == 0:
        return "0"
    if not math.isfinite(value):
        return str(value)
    if decimals > 0 and (abs(value) < 10 ** (-decimals) or abs(value) >= 10**9):
        return f"{value:.{decimals}g}"
    text = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def fmt_interval(start: float, end: float, closed: bool, decimals: int) -> str:
    right = "]" if closed else ")"
    return f"[{fmt_number(start, decimals)}, {fmt_number(end, decimals)}{right}"


def render_matrix(
    title: str,
    matrix: Sequence[Sequence[float]],
    decimals: int = 6,
    integer: bool = False,
) -> None:
    print(f"\n{tag('+', title)}")
    if not matrix:
        print("  (matrice vide)")
        return

    if integer:
        cells = [[str(int(value)) for value in row] for row in matrix]
    else:
        cells = [
            [fmt_number(float(value), decimals) for value in row]
            for row in matrix
        ]

    widths = [
        max(len(row[column]) for row in cells) for column in range(len(cells[0]))
    ]
    for row in cells:
        body = "  ".join(
            cell.rjust(widths[column]) for column, cell in enumerate(row)
        )
        print(f"  [ {body} ]")


# ---------------------------------------------------------------------------
# Lecture de la matrice
# ---------------------------------------------------------------------------


def _parse_number(token: str, source: str) -> float:
    token = token.strip()
    if not token:
        raise ValueError(f"{source} : valeur vide.")
    try:
        value = float(token)
    except ValueError as exc:
        raise ValueError(f"{source} : « {token} » n'est pas un nombre.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{source} : la valeur {token!r} n'est pas finie.")
    return value


def _rows_to_matrix(rows: Sequence[Sequence[object]], source: str) -> list[list[float]]:
    if not rows:
        raise ValueError(f"{source} : aucune ligne de données.")

    matrix: list[list[float]] = []
    width: int | None = None
    for line_number, row in enumerate(rows, 1):
        if not isinstance(row, (list, tuple)):
            raise ValueError(
                f"{source}, ligne {line_number} : une ligne doit être une liste."
            )
        if not row:
            raise ValueError(f"{source}, ligne {line_number} : ligne vide.")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(
                f"{source}, ligne {line_number} : {len(row)} valeurs au lieu de "
                f"{width}. La matrice doit être rectangulaire."
            )
        matrix.append(
            [
                _parse_number(str(value), f"{source}, ligne {line_number}")
                for value in row
            ]
        )

    if not matrix:
        raise ValueError(f"{source} : la matrice est vide.")
    return matrix


def _from_literal(text: str, source: str) -> list[list[float]] | None:
    """Essaie de lire une matrice Python : [[1, 2], [3, 4]]."""
    candidate = text.strip()
    if not (candidate.startswith("[") or candidate.startswith("(")):
        return None
    try:
        value = ast.literal_eval(candidate)
    except (SyntaxError, ValueError):
        return None
    if not isinstance(value, (list, tuple)):
        return None
    if value and isinstance(value[0], (list, tuple)):
        rows = list(value)
    else:
        rows = [list(value)]
    return _rows_to_matrix(rows, source)


def _split_inline_row(row: str) -> list[str]:
    return [part for part in re.split(r"[,\s]+", row.strip()) if part]


def parse_inline_matrix(text: str) -> list[list[float]]:
    """Lit une matrice écrite directement dans la commande.

    Les lignes sont séparées par des points-virgules ou des retours à la ligne ;
    les colonnes par des virgules ou des espaces.
    """
    text = text.strip()
    if not text:
        raise ValueError("La matrice passée en argument est vide.")

    literal = _from_literal(text, "matrice")
    if literal is not None:
        return literal

    # Tolère [1, 2; 3, 4] en plus de [[1, 2], [3, 4]].
    if (text.startswith("[") and text.endswith("]")) or (
        text.startswith("(") and text.endswith(")")
    ):
        text = text[1:-1].strip()

    if ";" in text:
        raw_rows = text.split(";")
    else:
        raw_rows = text.splitlines()

    rows: list[list[str]] = []
    for raw_row in raw_rows:
        raw_row = raw_row.strip()
        if not raw_row:
            continue
        parts = _split_inline_row(raw_row)
        if parts:
            rows.append(parts)
    return _rows_to_matrix(rows, "matrice")


def parse_file_matrix(text: str, source: str) -> list[list[float]]:
    """Lit un fichier CSV, TSV, séparé par des espaces ou des points-virgules."""
    text = text.replace("\u2212", "-")
    raw_lines = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            raw_lines.append(line)

    if not raw_lines:
        raise ValueError(f"{source} : le fichier est vide.")

    literal = _from_literal("\n".join(raw_lines), source)
    if literal is not None:
        return literal

    # Détection simple du séparateur, à partir de la première ligne.
    first = raw_lines[0]
    if ";" in first:
        delimiter: str | None = ";"
    elif "\t" in first:
        delimiter = "\t"
    elif "," in first:
        delimiter = ","
    else:
        delimiter = None

    rows: list[list[str]] = []
    if delimiter is None:
        for line in raw_lines:
            rows.append(line.split())
    else:
        for line in raw_lines:
            parsed = next(csv.reader([line], delimiter=delimiter))
            # Avec un séparateur « ; » ou une tabulation, une virgule peut être
            # une virgule décimale française.
            if delimiter in (";", "\t"):
                parsed = [part.replace(",", ".") for part in parsed]
            rows.append([part.strip() for part in parsed])

    return _rows_to_matrix(rows, source)


def load_matrix(args: argparse.Namespace) -> tuple[list[list[float]], str]:
    matrix_argument = (
        args.matrice_option if args.matrice_option is not None else args.matrice
    )

    if args.fichier:
        if matrix_argument is not None:
            raise ValueError(
                "Utilisez soit --fichier, soit --matrice/la matrice en argument."
            )
        if args.fichier == "-":
            text = sys.stdin.read()
            source = "stdin"
        else:
            path = Path(args.fichier)
            if not path.is_file():
                raise ValueError(f"Fichier introuvable : {path}")
            text = path.read_text(encoding="utf-8-sig")
            source = str(path)
        return parse_file_matrix(text, source), source

    if matrix_argument is not None:
        candidate = Path(matrix_argument)
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8-sig")
            return parse_file_matrix(text, str(candidate)), str(candidate)
        return parse_inline_matrix(matrix_argument), "argument"

    if not sys.stdin.isatty():
        text = sys.stdin.read()
        if text.strip():
            return parse_file_matrix(text, "stdin"), "stdin"

    return [row[:] for row in DEFAULT_MATRIX], "exemple"


# ---------------------------------------------------------------------------
# Algorithme
# ---------------------------------------------------------------------------


@dataclass
class QuantizationResult:
    matrix: list[list[float]]
    n: int
    low: float
    high: float
    delta: float
    bounds: list[float]
    codes: list[list[int]]  # codes internes 0..n-1
    levels: list[float]
    counts: list[int]
    estimated: list[list[float]]

    @property
    def rows(self) -> int:
        return len(self.matrix)

    @property
    def columns(self) -> int:
        return len(self.matrix[0])

    @property
    def size(self) -> int:
        return self.rows * self.columns

    @property
    def empty_intervals(self) -> list[int]:
        return [index for index, count in enumerate(self.counts) if count == 0]


def validate_matrix(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    if not matrix:
        raise ValueError("La matrice est vide.")
    width = len(matrix[0])
    if width == 0:
        raise ValueError("La matrice ne contient aucune colonne.")

    result: list[list[float]] = []
    for row_index, row in enumerate(matrix, 1):
        if len(row) != width:
            raise ValueError(
                f"Ligne {row_index} : {len(row)} valeurs au lieu de {width}. "
                "La matrice doit être rectangulaire."
            )
        converted: list[float] = []
        for column_index, value in enumerate(row, 1):
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Valeur non numérique en ({row_index}, {column_index})."
                ) from exc
            if not math.isfinite(number):
                raise ValueError(
                    f"Valeur non finie en ({row_index}, {column_index})."
                )
            converted.append(number)
        result.append(converted)
    return result


def quantize_matrix(matrix: Sequence[Sequence[float]], n: int) -> QuantizationResult:
    """Quantifie M en n sous-intervalles et renvoie codes, V_k et M estimée."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n doit être un entier supérieur ou égal à 1.")

    values = validate_matrix(matrix)
    low = min(min(row) for row in values)
    high = max(max(row) for row in values)

    if high == low:
        # Matrice constante : Delta = 0, un seul niveau utile.
        delta = 0.0
        bounds = [low] * (n + 1)
        codes = [[0] * len(values[0]) for _ in values]
        counts = [0] * n
        counts[0] = len(values) * len(values[0])
        levels = [low] * n
        estimated = [[low] * len(values[0]) for _ in values]
        return QuantizationResult(
            matrix=values,
            n=n,
            low=low,
            high=high,
            delta=delta,
            bounds=bounds,
            codes=codes,
            levels=levels,
            counts=counts,
            estimated=estimated,
        )

    delta = (high - low) / n
    bounds = [low + index * delta for index in range(n + 1)]
    bounds[-1] = high  # évite une dérive flottante sur la dernière borne

    codes: list[list[int]] = []
    counts = [0] * n
    sums = [0.0] * n

    for row in values:
        coded_row: list[int] = []
        for value in row:
            # Intervalles [b_k, b_(k+1)[ ; le dernier est fermé en high.
            code = bisect_right(bounds, value) - 1
            if code < 0:
                code = 0
            elif code >= n:
                code = n - 1
            coded_row.append(code)
            counts[code] += 1
            sums[code] += value
        codes.append(coded_row)

    levels: list[float] = []
    for index in range(n):
        if counts[index]:
            levels.append(sums[index] / counts[index])
        else:
            # Aucune valeur dans l'intervalle : on prend son milieu.
            levels.append((bounds[index] + bounds[index + 1]) / 2.0)

    estimated = [[levels[code] for code in row] for row in codes]
    return QuantizationResult(
        matrix=values,
        n=n,
        low=low,
        high=high,
        delta=delta,
        bounds=bounds,
        codes=codes,
        levels=levels,
        counts=counts,
        estimated=estimated,
    )


# ---------------------------------------------------------------------------
# Sorties
# ---------------------------------------------------------------------------


def show_parameters(result: QuantizationResult, decimals: int) -> None:
    print()
    print(paint("=" * 74, "2", "36"))
    print(paint(" QUANTIFICATION PAR MOYENNE DES INTERVALLES", "1", "36"))
    print(paint("=" * 74, "2", "36"))
    print(tag("*", f"Matrice M : {result.rows} × {result.columns} "
                   f"= {result.size} valeurs"))
    print(tag("*", f"n = {result.n} sous-intervalles"))
    print(tag("*", f"I = [min(M), max(M)] = "
                   f"[{fmt_number(result.low, decimals)}, "
                   f"{fmt_number(result.high, decimals)}] "
                   f"(largeur = {fmt_number(result.high - result.low, decimals)})"))

    if result.delta == 0:
        print(tag("!", "Delta = 0 : la matrice est constante."))
    else:
        min_text = (
            f"({fmt_number(result.low, decimals)})"
            if result.low < 0
            else fmt_number(result.low, decimals)
        )
        print(tag("*", "Delta = (max - min) / n = "
                       f"({fmt_number(result.high, decimals)} - {min_text}) / "
                       f"{result.n} = {fmt_number(result.delta, decimals)}"))


def show_intervals(result: QuantizationResult, decimals: int, base: int) -> None:
    rows = []
    for index in range(result.n):
        closed = index == result.n - 1 or result.bounds[index] == result.bounds[index + 1]
        interval = fmt_interval(
            result.bounds[index], result.bounds[index + 1], closed, decimals
        )
        rows.append(
            [
                str(index + base),
                interval,
                fmt_number(result.levels[index], decimals),
                str(result.counts[index]),
            ]
        )

    render_table(
        "TABLEAU · SOUS-INTERVALLES ET QUANTIFICATION",
        ["k", "I_k", "V_k", "N_k"],
        rows,
        ["right", "left", "right", "right"],
    )
    print(tag("*", "V_k = moyenne des valeurs de M appartenant à I_k."))
    if result.empty_intervals:
        empty = ", ".join(str(index + base) for index in result.empty_intervals)
        print(tag("!", f"Intervalle(s) vide(s) : {empty}. "
                       "V_k est alors le milieu de I_k."))
    if result.delta == 0:
        print(tag("!", f"Matrice constante : tous les codes valent {base}."))


def show_matrices(result: QuantizationResult, decimals: int, base: int) -> None:
    render_matrix("MATRICE ORIGINALE M", result.matrix, decimals)

    last = base + result.n - 1
    display_codes = [[code + base for code in row] for row in result.codes]
    render_matrix(
        f"MATRICE QUANTIFIÉE M_q (codes k, k = {base}..{last})",
        display_codes,
        integer=True,
    )

    render_matrix(
        "MATRICE ESTIMÉE M_est (décompression : V_k)",
        result.estimated,
        decimals,
    )


def save_csv(prefix: str, result: QuantizationResult, base: int) -> list[Path]:
    path_prefix = Path(prefix)
    if path_prefix.parent and str(path_prefix.parent) not in ("", "."):
        path_prefix.parent.mkdir(parents=True, exist_ok=True)

    paths = [
        Path(f"{path_prefix}_codes.csv"),
        Path(f"{path_prefix}_estimee.csv"),
        Path(f"{path_prefix}_intervalles.csv"),
    ]

    with paths[0].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        for row in result.codes:
            writer.writerow([code + base for code in row])

    with paths[1].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        for row in result.estimated:
            writer.writerow([format(value, ".17g") for value in row])

    with paths[2].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["k", "I_k_debut", "I_k_fin", "fermeture", "V_k", "N_k"])
        for index in range(result.n):
            closed = (
                index == result.n - 1
                or result.bounds[index] == result.bounds[index + 1]
            )
            writer.writerow(
                [
                    index + base,
                    format(result.bounds[index], ".17g"),
                    format(result.bounds[index + 1], ".17g"),
                    "]" if closed else ")",
                    format(result.levels[index], ".17g"),
                    result.counts[index],
                ]
            )

    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Quantification d'une matrice par moyenne des intervalles : "
            "affiche I, Delta, les sous-intervalles (k, I_k, V_k), la matrice "
            "des codes et la matrice estimée après décompression."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Formats de matrice acceptés :
  - argument direct : "1,2,3;4,5,6" ou "[[1,2],[3,4]]"
  - fichier CSV  : 1,2,3 / 4,5,6
  - fichier texte : 1 2 3 / 4 5 6
  - fichier avec points-virgules : 1;2;3 / 4;5;6
  - stdin (pipe)

Exemples :
  python3 quantification_moyenne_intervalles.py
  python3 quantification_moyenne_intervalles.py -n 4
  python3 quantification_moyenne_intervalles.py --matrice "1,2,3;4,5,6;7,8,9"
  python3 quantification_moyenne_intervalles.py --fichier matrice.csv -n 5
  python3 quantification_moyenne_intervalles.py --csv resultat -n 3
""",
    )
    parser.add_argument(
        "matrice",
        nargs="?",
        default=None,
        help="Matrice littérale (ou chemin d'un fichier CSV/texte)",
    )
    parser.add_argument(
        "-m",
        "--matrice",
        dest="matrice_option",
        metavar="M",
        help="Matrice littérale, par exemple \"1,2,3;4,5,6\"",
    )
    parser.add_argument(
        "-f",
        "--fichier",
        metavar="PATH",
        help="Lire la matrice depuis un fichier (ou - pour stdin)",
    )
    parser.add_argument(
        "-n",
        "--n",
        type=int,
        default=3,
        metavar="N",
        help="Nombre de sous-intervalles (défaut : 3)",
    )
    parser.add_argument(
        "-d",
        "--decimales",
        type=int,
        default=6,
        metavar="D",
        help="Chiffres après la virgule à l'affichage (défaut : 6)",
    )
    parser.add_argument(
        "--base",
        type=int,
        choices=(0, 1),
        default=1,
        help="Premier indice des codes k (0 ou 1 ; défaut : 1)",
    )
    parser.add_argument(
        "--csv",
        metavar="PREFIXE",
        help="Exporter les codes, la matrice estimée et les intervalles en CSV",
    )
    parser.add_argument(
        "--no-color",
        "--sans-couleur",
        action="store_true",
        dest="no_color",
        help="Désactiver les couleurs ANSI",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    Ansi.enabled = sys.stdout.isatty() and not args.no_color

    if args.n < 1:
        print(tag("x", "n doit être un entier supérieur ou égal à 1."),
              file=sys.stderr)
        return 2
    if args.decimales < 0 or args.decimales > 15:
        print(tag("x", "Le nombre de décimales doit être entre 0 et 15."),
              file=sys.stderr)
        return 2

    try:
        matrix, source = load_matrix(args)
        result = quantize_matrix(matrix, args.n)
    except (OSError, UnicodeError, ValueError, csv.Error) as exc:
        print(tag("x", str(exc)), file=sys.stderr)
        return 2

    if source == "exemple":
        print(tag("!", "Aucune matrice fournie : utilisation de l'exemple par défaut."))
    elif source == "stdin":
        print(tag("*", "Matrice lue sur stdin."))
    elif source not in ("argument",):
        print(tag("*", f"Matrice lue depuis {source}."))

    show_parameters(result, args.decimales)
    show_intervals(result, args.decimales, args.base)
    show_matrices(result, args.decimales, args.base)

    if args.csv:
        try:
            paths = save_csv(args.csv, result, args.base)
        except (OSError, csv.Error) as exc:
            print(tag("x", f"Écriture CSV impossible : {exc}"), file=sys.stderr)
            return 2
        print()
        print(tag("+", "Fichiers CSV écrits :"))
        for path in paths:
            print(f"    {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
