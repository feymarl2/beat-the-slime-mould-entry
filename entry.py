"""Build a short, cycle-protected peak network and grow population corridors."""
import json
import math
import sys

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def optimize_peak_network(graph, nodes, n, dist):
    """Share crossings and shorten junctions without sacrificing peak resilience."""
    original_edges = sorted(tuple(sorted(e)) for e in graph.edges())
    splits = {e: [(0., e[0]), (1., e[1])] for e in original_edges}
    crossings = {}

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    for k, (a, b) in enumerate(original_edges):
        p = np.asarray(nodes[a])
        r = np.asarray(nodes[b]) - p
        for c, d in original_edges[k + 1:]:
            if len({a, b, c, d}) < 4:
                continue
            q = np.asarray(nodes[c])
            s = np.asarray(nodes[d]) - q
            den = cross(r, s)
            if abs(den) < 1e-10:
                continue
            t, u = cross(q - p, s) / den, cross(q - p, r) / den
            if not (1e-8 < t < 1 - 1e-8 and 1e-8 < u < 1 - 1e-8):
                continue
            point = p + t * r
            key = tuple(np.round(point, 8))
            if key not in crossings:
                # Avoid tiny split edges that add_edge would discard later.
                if (any(abs(t - v) * np.linalg.norm(r) < 1e-7 for v, _ in splits[a, b]) or
                        any(abs(u - v) * np.linalg.norm(s) < 1e-7 for v, _ in splits[c, d])):
                    continue
                crossings[key] = len(nodes)
                nodes.append(point.tolist())
            joint = crossings[key]
            splits[a, b].append((t, joint))
            splits[c, d].append((u, joint))

    graph.remove_edges_from(original_edges)
    graph.add_nodes_from(range(len(nodes)))
    for edge in original_edges:
        parts = sorted(set(splits[edge]))
        for (_, a), (_, b) in zip(parts, parts[1:]):
            if a != b:
                graph.add_edge(a, b, weight=math.dist(nodes[a], nodes[b]))

    if n < 2 or nx.has_bridges(graph):
        return

    upper = np.triu_indices(n, 1)
    direct = dist[upper]

    def routes(g):
        matrix = nx.to_scipy_sparse_array(g, nodelist=range(len(g)), weight='weight',
                                          format='csr', dtype=float)
        # scipy versions differ in whether they accept NetworkX's 64-bit indices.
        matrix = csr_matrix((matrix.data, matrix.indices.astype(np.int32),
                             matrix.indptr.astype(np.int32)), shape=matrix.shape)
        return shortest_path(matrix, directed=False, indices=np.arange(n))[:, :n][upper]

    baseline = routes(graph)
    base_mean = np.mean(baseline / direct)
    mean_limit = max(base_mean, 1.35)
    pair_limit = baseline * 1.12 + .05
    geometry = {}

    for _ in range(60):
        candidates = []
        for x in sorted(graph):
            neighbors = sorted(graph[x])
            if len(neighbors) < 3:
                continue
            for i, a in enumerate(neighbors):
                for b in neighbors[i + 1:]:
                    key = (x, a, b)
                    if key not in geometry:
                        points = np.asarray([nodes[x], nodes[a], nodes[b]])
                        point = points.mean(axis=0)
                        for _ in range(80):
                            distances = np.linalg.norm(points - point, axis=1)
                            if np.min(distances) < 1e-9:
                                break
                            weights = 1 / distances
                            new = np.sum(points * weights[:, None], axis=0) / weights.sum()
                            if np.linalg.norm(new - point) < 1e-7:
                                point = new
                                break
                            point = new
                        distances = np.linalg.norm(points - point, axis=1)
                        saving = (math.dist(nodes[x], nodes[a]) +
                                  math.dist(nodes[x], nodes[b]) - distances.sum())
                        geometry[key] = (saving, point, distances)
                    saving, point, distances = geometry[key]
                    if saving > .03 and np.min(distances) > 1e-5:
                        candidates.append((-saving, x, a, b, point, distances))
        candidates.sort(key=lambda c: c[:4])
        accepted = False
        for _, x, a, b, point, distances in candidates[:60]:
            trial = graph.copy()
            trial.remove_edge(x, a)
            trial.remove_edge(x, b)
            joint = len(nodes)
            for v, length in zip((x, a, b), distances):
                trial.add_edge(joint, v, weight=float(length))
            if nx.has_bridges(trial):
                continue
            new_routes = routes(trial)
            if np.mean(new_routes / direct) > mean_limit or np.any(new_routes > pair_limit):
                continue
            nodes.append(point.tolist())
            graph.clear()
            graph.add_nodes_from(trial.nodes())
            graph.add_edges_from(trial.edges(data=True))
            accepted = True
            break
        if not accepted:
            break


def build(city):
    people = np.asarray(city['people'], dtype=float)
    peaks = np.asarray(city['peaks'], dtype=float)
    xy = people[:, :2]
    population = people[:, 2]
    n = len(peaks)
    nodes = peaks.tolist()
    edges = []

    def add_edge(a, b):
        if a != b and np.linalg.norm(np.asarray(nodes[a]) - nodes[b]) > 1e-8:
            edges.append([a, b, [(0., a), (1., b)]])
            return len(edges) - 1
        return None

    dist = cdist(peaks, peaks)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    pairs = sorted((dist[i, j], i, j) for i in range(n) for j in range(i + 1, n))
    # A geometric spanner keeps peak-to-peak trips short without building every chord.
    for d, i, j in pairs:
        try:
            route = nx.shortest_path_length(graph, i, j, weight='weight')
        except nx.NetworkXNoPath:
            route = float('inf')
        if route > 3.2 * d:
            graph.add_edge(i, j, weight=d)

    # Add the most efficient chords until no single edge can isolate a peak.
    while True:
        bridges = {tuple(sorted(e)) for e in nx.bridges(graph)}
        if not bridges:
            break
        best = None
        for d, i, j in pairs:
            if graph.has_edge(i, j):
                continue
            path = nx.shortest_path(graph, i, j, weight='weight')
            saved = sum(dist[a, b] for a, b in zip(path, path[1:])
                        if tuple(sorted((a, b))) in bridges)
            if saved > 0:
                val = d / saved
                if best is None or val < best[0]:
                    best = (val, d, i, j)
        if best is None:
            break
        _, d, i, j = best
        graph.add_edge(i, j, weight=d)

    # Spend additional track on chords with the greatest improvement in mean
    # peak-to-peak detour per kilometre, rather than equalising worst cases.
    routes = np.asarray(nx.floyd_warshall_numpy(graph, nodelist=list(range(n)), weight='weight'))
    upper = np.triu_indices(n, 1)
    direct = dist[upper]
    while len(direct) and np.mean(routes[upper] / direct) > 1.35:
        best = None
        for d, i, j in pairs:
            if graph.has_edge(i, j):
                continue
            via = np.minimum(routes[:, i, None] + d + routes[j, None, :],
                             routes[:, j, None] + d + routes[i, None, :])
            improvement = np.maximum(0, routes[upper] - via[upper])
            benefit = np.sum(improvement / direct) / d
            if best is None or benefit > best[0]:
                best = (benefit, d, i, j, via)
        if best is None or best[0] <= 0:
            break
        _, d, i, j, via = best
        graph.add_edge(i, j, weight=d)
        routes = np.minimum(routes, via)
    optimize_peak_network(graph, nodes, n, dist)
    for a, b in sorted(graph.edges()):
        add_edge(a, b)

    # Dense population centres seed short and long straight corridor candidates.
    anchors = []
    for idx in np.argsort(-population, kind='stable'):
        p = xy[idx]
        if not anchors or np.min(np.sum((np.asarray(anchors) - p) ** 2, axis=1)) > 2.25:
            anchors.append(p)
            if len(anchors) == 600:
                break
    anchors = np.asarray(anchors)
    angles = np.arange(12) * np.pi / 12
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    starts, ends = [], []
    for p in anchors:
        for length in (2., 3., 4., 6., 8., 10., 12., 16.):
            for v in directions:
                a = np.clip(p - v * length / 2, -30, 30)
                b = np.clip(p + v * length / 2, -30, 30)
                starts.append(a)
                ends.append(b)
    starts, ends = np.asarray(starts), np.asarray(ends)
    lengths = np.linalg.norm(ends - starts, axis=1)
    tree = cKDTree(xy)

    def segment_people(a, b):
        v = b - a
        l2 = np.dot(v, v)
        if l2 < 1e-16:
            return []
        sample = a + np.linspace(0, 1, max(2, int(math.ceil(math.sqrt(l2))) + 1))[:, None] * v
        nearby = tree.query_ball_point(sample, 1.12)
        ids = np.asarray(sorted(set(q for group in nearby for q in group)), dtype=int)
        if not len(ids):
            return ids
        t = np.clip(((xy[ids] - a) @ v) / l2, 0, 1)
        delta = xy[ids] - (a + t[:, None] * v)
        return ids[np.sum(delta * delta, axis=1) < .999 ** 2]

    rows, cols = [], []
    for k, (a, b) in enumerate(zip(starts, ends)):
        ids = segment_people(a, b)
        rows.extend([k] * len(ids))
        cols.extend(ids)
    matrix = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(starts), len(xy)))
    inverse = matrix.T.tocsr()
    covered = np.zeros(len(xy), dtype=bool)
    for a, b, _ in edges:
        covered[segment_people(np.asarray(nodes[a]), np.asarray(nodes[b]))] = True
    gains = np.asarray(matrix @ (population * ~covered)).ravel()

    # Keep nearest sampled attachment points for every candidate, updating after
    # each corridor. Every attachment splits the older segment in the output.
    fractions = np.linspace(0., 1., 9)
    query = (starts[:, None, :] + (ends - starts)[:, None, :] * fractions[None, :, None]).reshape(-1, 2)
    nearest = np.full(len(query), np.inf)
    nearest_edge = np.zeros(len(query), dtype=int)
    nearest_t = np.zeros(len(query))

    def update_nearest(new_edges):
        sample, refs, ts = [], [], []
        for e in new_edges:
            if e is None:
                continue
            a, b, _ = edges[e]
            p, q = np.asarray(nodes[a]), np.asarray(nodes[b])
            f = np.linspace(0, 1, max(2, int(math.ceil(np.linalg.norm(q - p) * 2)) + 1))
            sample.extend(p + f[:, None] * (q - p))
            refs.extend([e] * len(f))
            ts.extend(f)
        if not sample:
            return
        d, ix = cKDTree(np.asarray(sample)).query(query, workers=1)
        better = d < nearest
        nearest[better] = d[better]
        nearest_edge[better] = np.asarray(refs)[ix[better]]
        nearest_t[better] = np.asarray(ts)[ix[better]]

    update_nearest(range(len(edges)))
    selected = np.zeros(len(starts), dtype=bool)
    order = np.argsort(population)
    median_density = population[order[np.searchsorted(np.cumsum(population[order]), population.sum() / 2)]]
    target = np.interp(math.log(max(median_density, 1.)),
                       np.log([1883., 2719., 3351., 5438.]),
                       [.54, .665, .695, .75])
    while population[covered].sum() < target * population.sum():
        ds = nearest.reshape(-1, len(fractions))
        best_point = np.argmin(ds, axis=1)
        connection = ds[np.arange(len(ds)), best_point]
        value = gains / (lengths + connection)
        value[selected] = -1
        k = int(np.argmax(value))
        if value[k] <= 0:
            break
        selected[k] = True
        qidx = k * len(fractions) + best_point[k]
        old = int(nearest_edge[qidx])
        t = float(nearest_t[qidx])
        a, b, breaks = edges[old]
        oldxy = (1 - t) * np.asarray(nodes[a]) + t * np.asarray(nodes[b])
        attach = len(nodes)
        nodes.append(oldxy.tolist())
        breaks.append((t, attach))
        start = len(nodes)
        nodes.extend([starts[k].tolist(), ends[k].tolist()])
        line = add_edge(start, start + 1)
        t2 = float(fractions[best_point[k]])
        newxy = (1 - t2) * starts[k] + t2 * ends[k]
        joint = len(nodes)
        nodes.append(newxy.tolist())
        edges[line][2].append((t2, joint))
        connector = add_edge(attach, joint)
        # If both points coincide, use one graph node, not merely equal coordinates.
        if connector is None:
            edges[line][2][-1] = (t2, attach)
        changed = np.unique(np.concatenate((segment_people(starts[k], ends[k]),
                                            segment_people(oldxy, newxy)))).astype(int)
        changed = changed[~covered[changed]]
        if len(changed):
            gains -= np.asarray(inverse[changed].T @ population[changed]).ravel()
            covered[changed] = True
        update_nearest([line, connector])

    links = []
    for a, b, breaks in edges:
        ordered = sorted(breaks)
        for (_, u), (_, v) in zip(ordered, ordered[1:]):
            if u != v:
                links.append([u, v])
    # Prune only non-peak leaves, preserving all peak routes and cycles.
    def scored_people(a, b, ids=None):
        length = np.linalg.norm(b - a)
        samples = a + (b - a) * np.linspace(0, 1, max(2, int(length / .05) + 1))[:, None]
        if ids is None:
            nearby = tree.query_ball_point(samples[::20], 1.51)
            ids = np.asarray(sorted(set(q for group in nearby for q in group)), dtype=int)
            # Include the last sample, which need not lie on a multiple of 20.
            ids = np.union1d(ids, tree.query_ball_point(samples[-1], 1.01)).astype(int)
        if not len(ids):
            return ids
        v = b - a
        l2 = np.dot(v, v)
        if l2:
            t = np.clip(((xy[ids] - a) @ v) / l2, 0, 1)
            sample_indices = np.rint(t * (len(samples) - 1)).astype(int)
        else:
            sample_indices = np.zeros(len(ids), dtype=int)
        delta = xy[ids] - samples[sample_indices]
        return ids[np.sum(delta * delta, axis=1) <= 1. + 1e-12]

    pruned = nx.Graph()
    pruned.add_edges_from(links)
    counts = np.zeros(len(xy), dtype=int)
    for a, b in pruned.edges:
        ids = scored_people(np.asarray(nodes[a]), np.asarray(nodes[b]))
        pruned[a][b]['people'] = ids
        counts[ids] += 1
    covered_total = population[counts > 0].sum()
    required = target * population.sum()
    while covered_total >= required:
        best = None
        for leaf in sorted(pruned):
            if leaf < n or pruned.degree(leaf) != 1:
                continue
            other = next(iter(pruned[leaf]))
            a, b = np.asarray(nodes[leaf]), np.asarray(nodes[other])
            length = np.linalg.norm(b - a)
            if length < 1e-8:
                continue
            ids = pruned[leaf][other]['people']
            unique = ids[counts[ids] == 1]
            steps = np.r_[np.arange(.5, length, .5), length]
            for saving in steps:
                if saving == length:
                    lost = unique
                else:
                    new_a = a + (b - a) * (saving / length)
                    kept = scored_people(new_a, b, unique)
                    lost = np.setdiff1d(unique, kept, assume_unique=True)
                loss = population[lost].sum()
                if covered_total - loss < required:
                    continue
                key = (loss / saving, -saving, leaf, other)
                if best is None or key < best[0]:
                    best = (key, float(saving), length, leaf, other, loss)
        if best is None:
            break
        _, saving, length, leaf, other, loss = best
        old_ids = pruned[leaf][other]['people']
        counts[old_ids] -= 1
        covered_total -= loss
        if saving == length:
            pruned.remove_edge(leaf, other)
        else:
            a, b = np.asarray(nodes[leaf]), np.asarray(nodes[other])
            nodes[leaf] = (a + (b - a) * (saving / length)).tolist()
            ids = scored_people(np.asarray(nodes[leaf]), b)
            counts[ids] += 1
            pruned[leaf][other]['people'] = ids
    links = [list(edge) for edge in pruned.edges]
    return {'nodes': nodes, 'links': links, 'peaks': list(range(n))}


if __name__ == '__main__':
    with open(sys.argv[1]) as f:
        city = json.load(f)
    result = build(city)
    with open(sys.argv[2], 'w') as f:
        json.dump(result, f)