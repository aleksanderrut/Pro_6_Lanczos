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
L = 6
J = 1.0
Delta = 1.0
MAG = "all"
PBC = False

# Ustawienia wykresu
FIGSIZE = (12, 6)
ROZMIAR_PUNKTOW = 15
KOLOR_LANCZOS = "royalblue"
KOLOR_ED = "black"
LICZBA_LINII_ED = 5

# Zakres osi Y
Y_LIM = None
# Y_LIM = (-5, 5)

# Nazwy plików
PARAMETRY = f"L{L}_Delta{Delta}_J{J}_mag{MAG}_PBC{str(PBC).lower()}"

PLIK_ED = FOLDER / f"Energie_ED_{PARAMETRY}.data"
PLIK_LANCZOS = FOLDER / f"Energie_Lanczos_{PARAMETRY}.data"
PLIK_POROWNANIE = FOLDER / f"E0_porownanie_{PARAMETRY}.data"

# Wczytywanie danych
energie_ED = np.atleast_1d(np.loadtxt(PLIK_ED))
energie_Lanczos = np.loadtxt(PLIK_LANCZOS, ndmin=2)
porownanie = np.loadtxt(PLIK_POROWNANIE, ndmin=2)
m_values = porownanie[:, 0].astype(int).tolist()

if energie_Lanczos.shape[1] != len(m_values):
    raise ValueError("Niezgodna liczba kolumn widma i wartości m.")

# Tworzenie wykresu
fig, ax = plt.subplots(figsize=FIGSIZE)

# Usunięcie zdegenerowanych wartości własnych
energie_unikalne = np.unique(np.round(energie_ED, 10))

# Linie dla 3 najmniejszych różnych energii ED
x_ED = max(m_values) + 3
ax.hlines(energie_unikalne[:25], min(m_values) - 0.5, x_ED,
          color="lightskyblue", linewidth=0.8, alpha=0.7, zorder=0)

# Widma Lanczosa dla kolejnych m
for i, m in enumerate(m_values):
    energie = energie_Lanczos[:, i]
    energie = energie[~np.isnan(energie)]

    ax.scatter(np.full(len(energie), m), energie, marker="x",
               s=ROZMIAR_PUNKTOW, color=KOLOR_LANCZOS, linewidths=0.8)

# Widmo dokładnej diagonalizacji
x_ED = max(m_values) + 3

ax.axvline((max(m_values) + x_ED) / 2, color="gray",
           linestyle="--", linewidth=1.0, alpha=0.6)

ax.scatter(np.full(len(energie_ED), x_ED), energie_ED, marker="x",
           s=ROZMIAR_PUNKTOW, color=KOLOR_ED, linewidths=0.8)

# Podziałka osi X
m_ticks = list(range(2, max(m_values) + 1, 2))
ax.set_xticks(m_ticks + [x_ED])
ax.set_xticklabels([str(m) for m in m_ticks] + ["ED"])
ax.set_xticks(m_ticks + [x_ED])
ax.set_xticklabels([str(m) for m in m_ticks] + ["ED"])

# Opis wykresu
ax.set_xlabel(rf"$m$ - liczba kroków w Lanczosie", fontsize=13)
ax.set_ylabel(rf"$E$ - Energie własne", fontsize=13)
ax.set_title(rf"ED vs Lanczos ; $L={L}$, $J={J}$, $\Delta={Delta}$, mag={MAG}, PBC={PBC}")

if Y_LIM is not None:
    ax.set_ylim(Y_LIM)

ax.grid(axis="y", alpha=0.15)

plt.tight_layout()
plt.savefig(FOLDER_WYKRESY / f"ED_vs_Lanczos_{PARAMETRY}.png", dpi=300)
plt.show()