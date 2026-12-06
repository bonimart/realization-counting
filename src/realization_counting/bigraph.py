from collections import Counter, defaultdict

import networkx as nx
import pynauty

type BiedgeId = int
type EdgeId = int
type NodeId = int
type Edge = tuple[NodeId, NodeId]
type Graph = list[Edge]
type Biedge = tuple[Edge, Edge]
type Bigraph = list[Biedge]


def from_networkx(graph: nx.Graph) -> Graph:
    return list(graph.edges)


def from_subgraphs(left: nx.Graph, right: nx.Graph) -> Bigraph:
    """Assumes the mapping between edges is determined by the order of the graph.edges iterator for simplicity."""
    if left.number_of_edges() != right.number_of_edges():
        raise ValueError(
            "Cannot create a bigraph from graphs with different numbers of edges."
        )
    biedges = []
    for e1, e2 in zip(left.edges, right.edges, strict=True):
        biedges.append((e1, e2))
    return biedges


def subgraphs(bigraph: Bigraph) -> tuple[Graph, Graph]:
    """Left and right subgraphs of a bigraph."""
    return ([biedge[0] for biedge in bigraph], [biedge[1] for biedge in bigraph])


def neighbours(graph: Graph) -> dict[NodeId, Counter[NodeId]]:
    """Returns neighbours of each node, weighted by the number of parallel edges. Skips loops."""
    neighbours_ = defaultdict(Counter)
    for u, v in graph:
        if u == v:
            continue
        neighbours_[u][v] += 1
        neighbours_[v][u] += 1
    return neighbours_


def triangles_by_edge(graph: Graph) -> Counter[EdgeId]:
    """Given a graph, returns how many triangles contain all edges of the graph."""
    neighbours_ = neighbours(graph)

    def _triangle_count(edge: Edge) -> int:
        """
        Returns the number of triangles that contain a given edge.

        For parallel edges, every possible triangle counts.

        0 if the edge is a loop.
        """
        u, v = edge
        if u == v:
            return 0
        return sum(
            neighbours_[u][w] * neighbours_[v][w]
            for w in neighbours_[u].keys() & neighbours_[v].keys()
        )

    counter = Counter()
    for i, edge in enumerate(graph):
        counter[i] += _triangle_count(edge)
    return counter


def triangles_by_biedge(bigraph: Bigraph) -> Counter[BiedgeId]:
    """
    Counts the number of triangles that contain every biedge.

    A biedge is contained in a triangle if either of its edges are contained in a triangle.
    """
    left, right = subgraphs(bigraph)
    out = triangles_by_edge(left)
    out.update(triangles_by_edge(right))
    return out


def certificate_key(bigraph: Bigraph) -> tuple[int, int, int, bytes]:
    """
    Normalizes a bigraph and calculates its certificate key.

    To mimic the identity mapping between biedges, new nodes per each biedge are created,
    thus converting the bigraph to a vertex-colored graph.
    """
    m = len(bigraph)
    left: dict[int, int] = {}
    right: dict[int, int] = {}
    for (a, b), (c, d) in bigraph:
        for x in (a, b):
            left.setdefault(x, len(left))
        for x in (c, d):
            right.setdefault(x, len(right))
    nl, nr = len(left), len(right)
    # ids: middle 0..m-1, left m..m+nl-1, right m+nl..
    adj = {
        i: list({m + left[a], m + left[b], m + nl + right[c], m + nl + right[d]})
        for i, ((a, b), (c, d)) in enumerate(bigraph)
    }
    g = pynauty.Graph(
        m + nl + nr,
        adjacency_dict=adj,
        vertex_coloring=[
            set(range(m)),
            set(range(m, m + nl)),
            set(range(m + nl, m + nl + nr)),
        ],
    )
    return (m, nl, nr, pynauty.certificate(g))
