# Quantification par moyenne des intervalles

CLI Python 3 qui quantifie une matrice `M` en `n` sous-intervalles de même
largeur, puis affiche :

- l'intervalle global `I` et le pas `Delta` ;
- le tableau des sous-intervalles et des valeurs de quantification
  `(k, I_k, V_k, N_k)` ;
- la matrice quantifiée `M_q` (codes `k`, `1..n` par défaut) ;
- la matrice estimée `M_est` après décompression.

## Formules

Pour une matrice non constante :

```text
I     = [min(M), max(M)]
Delta = (max(M) - min(M)) / n
I_k   = [min(M) + (k-1)Delta, min(M) + kDelta)    (dernier intervalle fermé)
V_k   = moyenne des valeurs de M appartenant à I_k
```

Si un intervalle est vide, `V_k` prend le milieu de `I_k`. Si la matrice est
constante, `Delta = 0`, tous les codes valent le premier indice (`1` par défaut)
et le niveau utile vaut `min(M)`.

La quantification remplace chaque valeur par son code d'intervalle ; la
décompression remplace chaque code par la valeur `V_k` correspondante. Par
défaut, les codes et le tableau sont numérotés `k = 1..n` ; `--base 0` utilise
la numérotation Python `k = 0..n-1`.

## Utilisation

```bash
# Exemple par défaut, n = 3
python3 quantification_moyenne_intervalles.py

# Choisir n
python3 quantification_moyenne_intervalles.py -n 4

# Matrice passée directement
python3 quantification_moyenne_intervalles.py -n 3 \
  --matrice "1,2,3;4,5,6;7,8,9"

# Fichier CSV ou texte
python3 quantification_moyenne_intervalles.py -f matrice.csv -n 5

# Lire sur stdin
printf '1 2 3\n4 5 6\n' | python3 quantification_moyenne_intervalles.py -n 2

# Exporter les codes, la matrice estimée et les intervalles
python3 quantification_moyenne_intervalles.py -n 3 --csv resultat
```

Formats de matrice acceptés :

- argument direct : `"1,2,3;4,5,6"` ou `"[[1,2],[3,4]]"` ;
- fichier CSV : `1,2,3` par ligne ;
- fichier texte : valeurs séparées par des espaces ou des tabulations ;
- fichier avec points-virgules : `1;2;3` par ligne ;
- stdin.

Les lignes sont séparées par `;` ou par des retours à la ligne pour une matrice
passée directement. Les nombres utilisent le point décimal (`1.5`) ; dans un
fichier avec `;` ou tabulations, la virgule décimale (`1,5`) est aussi acceptée.
Pour une matrice commençant par un nombre négatif, utilisez la forme
`--matrice="-5,-1;0,3"` (ou le séparateur `--`), sinon le shell/argparse peut
interpréter le premier `-` comme une option.

## Options

| Option | Rôle |
|---|---|
| `-n N`, `--n N` | Nombre de sous-intervalles (défaut : `3`) |
| `-m M`, `--matrice M` | Matrice littérale |
| `-f PATH`, `--fichier PATH` | Fichier d'entrée (`-` pour stdin) |
| `-d D`, `--decimales D` | Chiffres après la virgule à l'affichage (défaut : `6`) |
| `--base {0,1}` | Premier indice des codes `k` (défaut : `1`) |
| `--csv PREFIXE` | Écrit `PREFIXE_codes.csv`, `PREFIXE_estimee.csv` et `PREFIXE_intervalles.csv` |
| `--no-color` | Désactive les couleurs ANSI |

## Exemple de sortie

```text
I = [min(M), max(M)] = [1, 9] (largeur = 8)
Delta = (max - min) / n = (9 - 1) / 3 = 2.666667

┌───┬──────────────────────┬─────┬─────┐
│ k │         I_k          │ V_k │ N_k │
├───┼──────────────────────┼─────┼─────┤
│ 1 │ [1, 3.666667)        │   2 │   3 │
│ 2 │ [3.666667, 6.333333) │   5 │   3 │
│ 3 │ [6.333333, 9]        │   8 │   3 │
└───┴──────────────────────┴─────┴─────┘
```
