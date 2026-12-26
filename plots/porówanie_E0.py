from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Folder z wynikami
FOLDER = Path(
    r"C:\Users\aleks\Desktop\PWR\Numeryczne metody badania układów kwantowych\Pro_6_Lanczos\data"
)

FOLDER_WYKRESY = FOLDER.parent / "plots"
FOLDER_WYKRESY.mkdir(exist_ok=True)

# PARAMETRY
L_VALUES = [6, 7, 8, 9, 10, 11, 12]
DELTA_VALUES = [0.0]
J = 1.0
MAG = "all"
PBC = False

# Ustawienia wykresu
FIGSIZE = (10, 6)
PUNKTY = True
ROZMIAR_PUNKTOW = 3
GRUBOSC_LINII = 1.2

# Zakresy osi
X_LIM = None
Y_LIM = None
# X_LIM = (2, 60)
# Y_LIM = (1e-14, 10)

fig, ax = plt.subplots(figsize=FIGSIZE)

# Pętla po L i Delta
for L in L_VALUES:
    for Delta in DELTA_VALUES:

        filename = f"E0_porownanie_L{L}_Delta{Delta}_J{J}_mag{MAG}_PBC{str(PBC).lower()}.data"
        filepath = FOLDER / filename

        if not filepath.exists():
            print("Brak pliku:", filename)
            continue

        # Wczytywanie danych
        dane = np.loadtxt(filepath, ndmin=2)

        m = dane[:, 0]
        roznica = dane[:, 4]

        # Pominięcie zer w skali logarytmicznej
        roznica = np.where(roznica > 0, roznica, np.nan)

        # Rysowanie krzywej
        ax.plot(m, roznica, marker="o" if PUNKTY else None,
                markersize=ROZMIAR_PUNKTOW, linewidth=GRUBOSC_LINII,
                label=rf"$L={L}$, $\Delta={Delta}$")

# Skala logarytmiczna
ax.set_yscale("log")

# Opis wykresu
ax.set_xlabel(r"$m$ - liczba kroków w Lanczosie", fontsize=13)
ax.set_ylabel(r"$|E_0^{\mathrm{Lanczos}}-E_0^{\mathrm{ED}}|$", fontsize=13)
ax.set_title(rf"Zbieżność metody Lanczosa ; $J={J}$, mag={MAG}, PBC={PBC}")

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

plt.savefig(FOLDER_WYKRESY / f"E0_zbieznosc_L{L_NAZWA}_Delta{DELTA_NAZWA}_J{J}_mag{MAG}_PBC{str(PBC).lower()}.png", dpi=300)

plt.show()