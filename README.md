# Particles between two events enlarge the spacetime between them: programs

These programs test the results of the paper. Each one stands alone, prints what it finds, and stops with an `AssertionError` if a statement fails.

```
pip install -r requirements.txt
python3 1_first_order.py
```

| Program | What it tests | Time |
|---|---|---|
| `1_first_order.py` | Lemma 1 and Theorem 1: the steps of the proof symbolically for every dimension; Theorem 1 against a direct calculation of the volume on random metrics. Theorem 2: the signs of the two weights in 3 to 11 dimensions. Eqs. (12) and (13). | 5 s |
| `2_plane_waves_and_examples.py` | Theorem 3 on random wave profiles in 3 to 6 dimensions, Eqs. (17) and (18), waves that oscillate many times. The examples of Sec. V: three dimensions, the string against its exact geometry, a mass deep inside the interval. Flat space with one direction closed. | 5 s |
| `3_vacuum_second_order.py` | Eq. (19) and its form in any dimension: exact plane waves, Kasner universes, a random Weyl tensor. | 5 s |
| `make_figures.py` | Draws the five figures (needs LaTeX), from the formulas of the paper; checks the closed forms on the way. | 15 s |

Limits: the first-order results assume a weak field and are not tested beyond it. The programs compare a gravitational wave with light of the same curvature `R_uu`; that this curvature belongs to the energy density of the wave is taken from Isaacson (1968) and is not computed here.

The programs were written with the assistance of an AI system (Claude, Anthropic), as stated in the paper.
