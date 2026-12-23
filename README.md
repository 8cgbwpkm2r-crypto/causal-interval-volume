# When does matter enlarge the spacetime between two events? Programs

These programs test the results of the paper. Each one stands alone, prints what it finds, and stops with an `AssertionError` if a statement fails.

```
pip install -r requirements.txt
python3 1_first_order.py
```

| Program | What it tests | Time |
|---|---|---|
| `1_first_order.py` | Lemma 1 and Theorem 1: the steps of the proof symbolically for every dimension, Eq. (6) from the metric in 3 to 6 dimensions; Theorem 1 against Eq. (3) on random metrics in four dimensions. Theorem 2: the signs of the two weights in 3 to 11 dimensions. Eqs. (12) and (13), a scalar field, static matter. | 6 s |
| `2_plane_waves_and_examples.py` | Theorem 4 on random wave profiles in 3 to 6 dimensions, Eqs. (20) and (21), waves that oscillate many times. The examples of Sec. V: three dimensions, the string against its exact geometry, a mass deep inside the interval. Flat space with one direction closed. | 5 s |
| `3_vacuum_second_order.py` | Eq. (14) and its form in any dimension: exact plane waves, Kasner universes, a random Weyl tensor. | 5 s |
| `4_expanding_universes_and_short_waves.py` | Theorem 6: the pressure and the function ψ, the inequalities of the proof, r N ≥ x in random flat, closed and open universes, a test for closed and open universes in more than four dimensions, the numbers of Sec. VIII. The area of the edge for a mass outside (Sec. III). Theorem 5: waves with rotating polarization. | 6 s |
| `5_strong_fields.py` | Theorem 7 on random static bodies, and the body with a singular surface that shows why the interval has to be compact. Theorem 8: the algebra of Appendix D, and the sum over the shells against light rays in inhomogeneous dust. The two flat balls with less volume, where the causal geodesics from p do not meet in the interval, and dust whose shells do not cross with r N < x for one event. The question on matter with pressure: Corollary 5, Eq. (30), for weak fields; 240 pairs of random sources for strong fields (numbers only, no proof). | 110 s |
| `6_weak_waves_of_any_shape.py` | Theorem 3, for every multipole by computer algebra: the solution (C3) in the field equations, the effective sources from the quadratic actions, the three steps (C4) to (C6) with the terms on the light cones. Numerically: Eq. (C6) against the integral before the three steps, small intervals, and an exact plane wave. The quadratic actions themselves are not derived here. | 10 s |
| `7_clock_off_centre.py` | Clocks that fall along a radius of a star, inside or outside but not at its centre (numbers only, no proof). | 40 s |
| `make_figures.py` | Draws the eight figures (needs LaTeX), from the formulas of the paper; checks the closed forms on the way. Figures 1 and 6(b), (c) use the pictures `render_*.png`. | 20 s |
| `render_spacetime.py` | Calculates these pictures from the formulas of the paper with Blender (`pip install bpy`). Only needed to make them again. | 5 min each |

Some letters differ from the paper: `M` in program 2 is the matrix W and in program 6 the function b of Appendix C, `w` in program 4 is the ratio of pressure to density, and the letters of programs 4 to 6 are explained at their beginning.

Limits: the first-order results assume a weak field and are not tested beyond it. The programs compare a gravitational wave with light of the same curvature `R_uu`; that this curvature belongs to the energy density of the wave is taken from Isaacson (1968) and is not computed here. Part D of program 5 and program 7 are searches for exceptions, not proofs.

The programs were written with the assistance of an AI system (Claude, Anthropic), as stated in the paper.
