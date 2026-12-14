# Guaranteed bounds on the simulated resistance of thin-layer device structures

Scripts behind every figure, table and number of

> H. Talleb, A. Elomari, M. Ben Chouikha, *Guaranteed bounds on the simulated resistance of thin-layer device structures: contact resistance on thin films and isolation sheets*, submitted to the Journal of
> Computational Electronics (2026).

On one mesh, a potential solution (P1) gives a lower bound of a two-terminal resistance and a
current solution (P1 stream function in 2D, Raviart-Thomas RT0 face currents in 3D) gives an
upper bound. The exact resistance of the model lies between the two numbers, whatever the shape
of the cells.

## Citation
Archived on Zenodo: concept DOI https://doi.org/10.5281/zenodo.24117327 (all versions); version 1.0.0: https://doi.org/10.5281/zenodo.24117328. Version 1.1.0 (https://doi.org/10.5281/zenodo.25182198) adds the reference study requested in review (P2 bounds, Sect. 3.3).

## Requirements
Python 3.10+, NumPy, SciPy, Matplotlib (`pip install -r requirements.txt`).

## Reproduce
| Command | Produces | Time |
|---|---|---|
| `python3 step_example.py` | `jce_step.json`: step conductor checked by hand (Table 1, Fig. 2) | a few seconds |
| `python3 jce_contact.py` | `jce_contact.json`: contact resistance on a thin film (Tables 4 to 6, Figs. 5 and 7) | about 1 min |
| `python3 jce_numbers.py` | `jce_numbers.json`: potential drop across the sheet of the three-layer stack (Sect. 4.2) | < 1 min |
| `python3 jce_brackets.py` | `jce_brackets.json`: bounds of the stack in 3D (Table 7, Fig. 10) | about 25 min (`--quick` skips the largest mesh) |
| `python3 jce_reference.py` | `jce_reference.json` and `figures/Fig10.{pdf,eps}`: guaranteed P2 reference intervals and actual error of each P1 bound (Sect. 3.3, Fig. 6 of the article); three-point extrapolation of the 3D bounds (Sect. 5) | about 20 s |
| `python3 make_figures.py` | `figures/Fig1-9.{pdf,eps}` and `jce_aspect.json` (Table 2) | a few minutes |

Run `jce_reference.py` after the first four commands. The file names Fig1 to Fig10 are those of the scripts; in the article, Fig10 is Fig. 6 and Fig6 to Fig9 are Figs. 7 to 10.

The JSON files of the published run are included.

## Files
- `bounds2d.py`: the two bounds in 2D (structured grid, P1 potential, P1 stream function). About 80 lines.
- `bounds2d_p2.py`: the same two bounds with quadratic (P2) elements, used as a guaranteed reference.
- `jce_reference.py`: reference intervals, separate convergence of the two bounds (Sect. 3.3).
- `step_example.py`: step conductor, bounds 1.5 and 2 by hand, computed intervals.
- `tlm_contact.py`, `jce_contact.py`: contact on a thin film with a 1 nm interfacial layer; comparison with the
  one-dimensional transfer-length formula; refinement sequences G and E.
- `dgm/`: minimal 3D engine (tetrahedral mesh, P1 assembly, RT0 mixed assembly).
- `conductance3d.py`: P1 and RT0 bounds of a two-terminal conductance in 3D.
- `bilayer_certified.py`: film on a body, layer-parallel flow (Table 2, Fig. 4).
- `certified_bracket.py`, `jce_brackets.py`: three-layer stack in 3D, square contact on grid lines.
- `structure_certified.py`: axisymmetric three-layer stack (Fig. 8).
- `band_diagram.py`: 1D Poisson-Boltzmann equilibrium band diagram (Fig. 7).
- `pointsource_certified.py`: point source on a film over a substrate against its image series (additional check, not in the article).
- `verify_refs_jce.py`: Crossref check of references.

The scripts were written with the help of a generative AI coding assistant; they are
deterministic and were checked by the authors.

## License
MIT, see `LICENSE`.
