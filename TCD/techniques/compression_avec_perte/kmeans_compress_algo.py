import math

def distance(p, q):
    """Distance euclidienne entre deux points."""
    return math.dist(p, q)

def kmeans(points, centroides, max_iter=100):
    """Algorithme K-means avec centroïdes initiaux donnés."""
    k = len(centroides)
    precedent = [None] * len(points)

    for iteration in range(1, max_iter + 1):
        print(f"\n=== Itération {iteration} ===")
        print(f"{'Donnée':<12}" + "".join(f"{'d(C' + str(j+1) + ')':<14}" for j in range(k))
              + f"{'Précédent':<12}{'Actuel':<8}")

        # 1. Affectation : chaque point va vers le centroïde le plus proche
        actuel = []
        for i, p in enumerate(points):
            dists = [distance(p, c) for c in centroides]
            cluster = dists.index(min(dists)) + 1  # numérotation à partir de 1
            actuel.append(cluster)

            ligne = f"{str(p):<12}" + "".join(f"{d:<14.4f}" for d in dists)
            ligne += f"{str(precedent[i]):<12}{cluster:<8}"
            print(ligne)

        # 2. Mise à jour : chaque centroïde devient la moyenne de ses points
        nouveaux = []
        for j in range(k):
            membres = [p for p, c in zip(points, actuel) if c == j + 1]
            if membres:
                moy = tuple(sum(coord) / len(membres) for coord in zip(*membres))
            else:
                moy = centroides[j]  # cluster vide : on garde l'ancien centroïde
            nouveaux.append(moy)

        print("\nNouveaux centroïdes :")
        for j, c in enumerate(nouveaux):
            print(f"  C{j+1} = ({c[0]:.4f}, {c[1]:.4f})")

        # 3. Convergence : plus aucun changement d'affectation
        if actuel == precedent:
            print("\nConvergence atteinte.")
            return actuel, nouveaux

        precedent = actuel
        centroides = nouveaux

    print("\nNombre maximal d'itérations atteint.")
    return actuel, centroides


if __name__ == "__main__":
    points = [
        (2, 10), (2, 5), (8, 4), (5, 8),
        (7, 5), (6, 4), (1, 2), (4, 9),
    ]
    centroides_initiaux = [(2, 10), (5, 8), (1, 2)]

    clusters, centroides_finaux = kmeans(points, centroides_initiaux)

    print("\nRésultat final :")
    for p, c in zip(points, clusters):
        print(f"  {p} -> cluster {c}")
