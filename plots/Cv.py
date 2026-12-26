from pathlib import Path
from itertools import product
import numpy as np
import matplotlib.pyplot as plt

# Folder z wynikami
FOLDER = Path(
    r"C:\Users\aleks\Desktop\PWR\Numeryczne metody badania układów kwantowych\Pro_6_Lanczos\data"
)

FOLDER_WYKRESY = FOLDER.parent / "plots"
FOLDER_WYKRESY.mkdir(exist_ok=True)

# PARAMETRY
L_VALUES = [12]
DELTA_VALUES = [0.0]
J = 1.0
MAG = "all"
PBC = False

# Parametry Lanczosa
M_VALUES = [10, 20, 40, 60]
R_VALUES = [20]

# Wybór metod
POKAZ_ED = True
POKAZ_LANCZOS = True

# Ustawienia wykresu
FIGSIZE = (10, 6)
GRUBOSC_LINII = 1.5
PUNKTY = False
ROZMIAR_PUNKTOW = 3

# Zakresy osi
X_LIM = None
Y_LIM = None
# X_LIM = (0, 3)
# Y_LIM = (0, 0.5)

fig, ax = plt.subplots(figsize=FIGSIZE)

i = 0
ED_NARYSOWANE = set()

# Pętla po L, Delta, m i R
for L, Delta, m, R in product(L_VALUES, DELTA_VALUES, M_VALUES, R_VALUES):

    filename = f"Cv_L{L}_Delta{Delta}_J{J}_mag{MAG}_PBC{str(PBC).lower()}_m{m}_R{R}.data"
    filepath = FOLDER / filename

    if not filepath.exists():
        print("Brak pliku:", filename)
        continue

    # Wczytywanie danych
    dane = np.loadtxt(filepath, ndmin=2)

    T = dane[:, 0]
    Cv_Lanczos = dane[:, 1]
    Cv_ED = dane[:, 2]

    kolor = f"C{i % 10}"
    opis = rf"$L={L}$, $\Delta={Delta}$"

    # ED
    if POKAZ_ED and (L, Delta) not in ED_NARYSOWANE:
        kolor_ED = "black" if len(L_VALUES) * len(DELTA_VALUES) == 1 else kolor

        ax.plot(T, Cv_ED, color=kolor_ED, linestyle="-",
                linewidth=GRUBOSC_LINII,
                marker="o" if PUNKTY else None,
                markersize=ROZMIAR_PUNKTOW,
                label=opis + ", ED")

        ED_NARYSOWANE.add((L, Delta))

    # Lanczos
    if POKAZ_LANCZOS:
        ax.plot(T, Cv_Lanczos, color=kolor, linestyle="--",
                linewidth=GRUBOSC_LINII,
                marker="x" if PUNKTY else None,
                markersize=ROZMIAR_PUNKTOW,
                label=opis + rf", $m={m}$, $R={R}$, Lanczos")

    i += 1

if not ax.lines:
    raise SystemExit("Brak danych do wyświetlenia.")

# Opis wykresu
ax.set_xlabel(r"$T$", fontsize=13)
ax.set_ylabel(r"$C_V/L$", fontsize=13)
ax.set_title(rf"$J={J}$, mag={MAG}, PBC={PBC}")

if X_LIM is not None:
    ax.set_xlim(X_LIM)

if Y_LIM is not None:
    ax.set_ylim(Y_LIM)

ax.legend()
ax.grid(alpha=0.15)

plt.tight_layout()

# Zapis wykresu
L_NAZWA = "-".join(map(str, L_VALUES))
DELTA_NAZWA = "-".join(map(str, DELTA_VALUES))
M_NAZWA = "-".join(map(str, M_VALUES))
R_NAZWA = "-".join(map(str, R_VALUES))
METODA = "ED_Lanczos" if POKAZ_ED and POKAZ_LANCZOS else "ED" if POKAZ_ED else "Lanczos"

plt.savefig(FOLDER_WYKRESY / f"Cv_{METODA}_L{L_NAZWA}_Delta{DELTA_NAZWA}_J{J}_mag{MAG}_PBC{str(PBC).lower()}_m{M_NAZWA}_R{R_NAZWA}.png", dpi=300)

plt.show()