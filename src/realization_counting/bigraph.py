from collections import Counter, defaultdict

type BiedgeId = int
type EdgeId = int
type NodeId = int
type Edge = tuple[NodeId, NodeId]
type Graph = list[Edge]
type Biedge = tuple[Edge, Edge]
type Bigraph = list[Biedge]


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
