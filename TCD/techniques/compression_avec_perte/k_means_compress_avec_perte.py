#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import numpy as np


def lire_matrice(chemin):
    """Lit une matrice depuis un fichier texte ou depuis le terminal."""
    if chemin == "-":
        print("Saisissez la matrice ligne par ligne.")
        print("Séparez les nombres par des espaces, des virgules ou des points-virgules.")
        print("Terminez avec une ligne vide.")

        lignes = []
        while True:
            try:
                ligne = input()
            except EOFError:
                break

            if not ligne.strip():
                break
            lignes.append(ligne)
    else:
        try:
            lignes = Path(chemin).read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ValueError(f"Impossible de lire le fichier : {exc}") from exc

    matrice = []

    for numero, ligne in enumerate(lignes, start=1):
        ligne = ligne.strip()
        if not ligne:
            continue

        elements = ligne.replace(",", " ").replace(";", " ").split()

        try:
            matrice.append([float(element) for element in elements])
        except ValueError as exc:
            raise ValueError(
                f"Valeur non numérique à la ligne {numero} : {ligne}"
            ) from exc

    if not matrice:
        raise ValueError("La matrice est vide.")

    longueurs = {len(ligne) for ligne in matrice}
    if len(longueurs) != 1:
        raise ValueError(
            "Toutes les lignes de la matrice doivent avoir le même nombre de valeurs."
        )

    M = np.array(matrice, dtype=float)

    if not np.isfinite(M).all():
        raise ValueError("La matrice ne doit contenir que des valeurs finies.")

    return M


def quantifier(M, n):
    """Découpe l'intervalle en n parties et quantifie par leurs milieux."""
    minimum = float(M.min())
    maximum = float(M.max())
    delta = (maximum - minimum) / n

    if delta == 0:
        bornes = np.full(n + 1, minimum, dtype=float)
        indices = np.zeros(M.shape, dtype=int)
        valeurs = np.full(n, minimum, dtype=float)
        effectifs = np.zeros(n, dtype=int)
        effectifs[0] = M.size
        M_estimee = valeurs[indices]
        return bornes, indices, valeurs, effectifs, delta, M_estimee

    bornes = np.linspace(minimum, maximum, n + 1)

    # Attribue chaque valeur à un intervalle de 0 à n-1.
    # Le maximum est placé dans le dernier intervalle.
    indices = np.floor((M - minimum) / delta).astype(int)
    indices = np.clip(indices, 0, n - 1)

    # V_k est le milieu de l'intervalle :
    # V_k = (borne_inférieure + borne_supérieure) / 2
    valeurs = (bornes[:-1] + bornes[1:]) / 2

    effectifs = np.bincount(indices.ravel(), minlength=n)

    # Décompression : remplace chaque indice par le V_k correspondant.
    M_estimee = valeurs[indices]

    return bornes, indices, valeurs, effectifs, delta, M_estimee


def afficher_tableau(bornes, valeurs, effectifs, delta):
    print(f"I = [{bornes[0]:.6g}, {bornes[-1]:.6g}]")
    print(f"Delta = {delta:.6g}\n")

    print(f"{'k':>3}  {'I_k':<28}  {'V_k':>12}  {'effectif':>8}")
    print("-" * 60)

    n = len(valeurs)

    for k in range(n):
        fermeture = "]" if k == n - 1 else ")"
        intervalle = f"[{bornes[k]:.6g}, {bornes[k + 1]:.6g}{fermeture}"
        print(
            f"{k:>3}  {intervalle:<28}  "
            f"{valeurs[k]:>12.6g}  {effectifs[k]:>8}"
        )


def sauvegarder_csv(chemin, matrice, fmt="%.10g"):
    """Sauvegarde une matrice au format texte, avec valeurs séparées par des virgules."""
    chemin = Path(chemin)

    # Crée le dossier parent s'il est indiqué et n'existe pas.
    chemin.parent.mkdir(parents=True, exist_ok=True)

    np.savetxt(chemin, matrice, delimiter=",", fmt=fmt)


def main():
    parser = argparse.ArgumentParser(
        description="Quantification d'une matrice par intervalles."
    )

    parser.add_argument(
        "fichier",
        help="Fichier .txt contenant la matrice, ou '-' pour une saisie manuelle",
    )
    parser.add_argument(
        "-n",
        type=int,
        default=3,
        help="Nombre de sous-intervalles (défaut : 3)",
    )
    parser.add_argument(
        "--prefixe",
        default="sortie",
        help="Préfixe des fichiers de sortie (défaut : sortie)",
    )

    args = parser.parse_args()

    if args.n < 1:
        parser.error("n doit être un entier supérieur ou égal à 1.")

    try:
        M = lire_matrice(args.fichier)

        bornes, indices, valeurs, effectifs, delta, M_estimee = quantifier(
            M, args.n
        )

        print("\nMatrice d'entrée M :")
        print(M)

        print("\nIntervalles et niveaux de quantification :")
        afficher_tableau(bornes, valeurs, effectifs, delta)

        print("\nMatrice quantifiée (indices k, de 0 à n-1) :")
        print(indices)

        print("\nMatrice estimée après décompression :")
        print(M_estimee)

        fichier_indices = f"{args.prefixe}_indices.txt"
        fichier_estimee = f"{args.prefixe}_estimee.txt"
        fichier_valeurs = f"{args.prefixe}_valeurs.txt"

        sauvegarder_csv(fichier_indices, indices, fmt="%d")
        sauvegarder_csv(fichier_estimee, M_estimee)
        sauvegarder_csv(fichier_valeurs, valeurs.reshape(1, -1))

        print("\nFichiers créés :")
        print(f"  {fichier_indices}")
        print(f"  {fichier_estimee}")
        print(f"  {fichier_valeurs}")

    except (ValueError, OSError, TypeError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
