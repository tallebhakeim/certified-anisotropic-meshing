"""Quadratic (P2) version of the two bounds of bounds2d.py, used to build reference intervals.

A continuous piecewise-quadratic potential that satisfies the contact values is still an admissible trial
potential, and the curl of a continuous piecewise-quadratic stream function is still an admissible trial
current. The P2 pair therefore gives a second guaranteed interval, on the same triangles, independent of the
P1 computation and usually much narrower. Here it serves as the reference against which the P1 bounds are
compared (Section 2.6 of the article).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def p2_dofs(nodes, tris):
    """Add one node at the midpoint of every edge. Returns P2 node coordinates, the (m, 6) connectivity
    (3 vertices then the midpoints of edges 12, 23, 31) and the boolean mask of boundary edges."""
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    uniq, inv, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    m = len(tris)
    mid = len(nodes) + inv.reshape(3, m).T
    conn = np.column_stack([tris, mid])
    coords = np.vstack([nodes, 0.5 * (nodes[uniq[:, 0]] + nodes[uniq[:, 1]])])
    return coords, conn, uniq, count == 1


def p2_stiffness(nodes, tris, coef):
    """Global P2 stiffness matrix for int coef grad u . grad v, coef constant per triangle."""
    coords, conn, uniq, bnd = p2_dofs(nodes, tris)
    x, z = nodes[:, 0], nodes[:, 1]
    i, j, k = tris.T
    b = np.column_stack([z[j] - z[k], z[k] - z[i], z[i] - z[j]])
    c = np.column_stack([x[k] - x[j], x[i] - x[k], x[j] - x[i]])
    area2 = (x[j] - x[i]) * (z[k] - z[i]) - (x[k] - x[i]) * (z[j] - z[i])
    area = 0.5 * area2
    G = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / area2[:, None, None] ** 2  # grad Li . grad Lj
    # basis: N_a = L_a(2L_a - 1) (vertices), N_4 = 4 L1 L2, N_5 = 4 L2 L3, N_6 = 4 L3 L1
    # grad N = sum_b C[n, b](L) grad L_b ; integrate with the 3 edge-midpoint rule (exact for degree 2)
    qp = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])
    Ke = np.zeros((len(tris), 6, 6))
    for L in qp:
        C = np.zeros((6, 3))
        for a in range(3):
            C[a, a] = 4 * L[a] - 1
        for n, (p, q) in enumerate([(0, 1), (1, 2), (2, 0)]):
            C[3 + n, p] = 4 * L[q]
            C[3 + n, q] = 4 * L[p]
        Ke += np.einsum("ab,mbc,dc->mad", C, G, C) / 3.0
    Ke *= (coef * area)[:, None, None]
    rows = np.repeat(conn, 6, axis=1).ravel()
    cols = np.tile(conn, (1, 6)).ravel()
    n = len(coords)
    return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n)), coords, uniq, bnd


def p2_energy(nodes, tris, coef, fixed):
    """Minimum of int coef |grad u|^2 over continuous P2 functions with u = fixed[vertex] on the given
    vertices; a boundary-edge midpoint is fixed when both ends carry the same fixed value."""
    K, coords, uniq, bnd = p2_stiffness(nodes, tris, coef)
    n = len(coords)
    u = np.zeros(n)
    isfix = np.zeros(n, dtype=bool)
    for v, val in fixed.items():
        u[v] = val
        isfix[v] = True
    nv = len(nodes)
    for e, (a, b) in enumerate(uniq):
        if bnd[e] and a in fixed and b in fixed and fixed[a] == fixed[b]:
            u[nv + e] = fixed[a]
            isfix[nv + e] = True
    fn = np.where(isfix)[0]
    free = np.where(~isfix)[0]
    rhs = -(K[free][:, fn] @ u[fn])
    u[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)
    return float(np.dot(u, K.dot(u)))


def enclosure_p2(nodes, tris, sigma, nodes_A, nodes_B, nodes_N1, nodes_N2):
    fixV = {int(n): 1.0 for n in nodes_A}
    fixV.update({int(n): 0.0 for n in nodes_B})
    G_up = p2_energy(nodes, tris, sigma, fixV)
    fixP = {int(n): 0.0 for n in nodes_N1}
    fixP.update({int(n): 1.0 for n in nodes_N2})
    R_up = p2_energy(nodes, tris, 1.0 / sigma, fixP)
    return 1.0 / G_up, R_up
