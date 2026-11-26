"""
BMSSPGeoBordersScene — BMSSPGeoScene plus a border drawn around each proven
bound, as a separate video with exactly the same timing (so the two can be
played side by side).

When a call returns (B', U), the border encloses the nodes known to be below
B': U, plus every node already complete with cost below B'. It separates
them from all other nodes, so it is exact, not a circle fitted by eye: it runs
along the Voronoi edges between the nodes inside and the nodes outside,
smoothed a little. A node below B' that isn't complete yet stays outside,
and shows up as a notch or a hole.

  - level-2 borders stay, in gold, labelled with B' (up and left of the source)
  - the latest level-1 border is shown in light blue, and moves out with
    each level-1 return
  - the level-3 border (B' = ∞, the whole graph) is drawn only if it differs
    from the last level-2 one

    manim -pql bmssp_geo_borders_scene.py BMSSPGeoBordersScene
    $env:BMSSP_STILL_FRAME=495; manim -s -qm bmssp_geo_borders_scene.py BMSSPGeoBordersStill
"""

from __future__ import annotations
import os
from manim import *
from scipy.spatial import Voronoi, cKDTree
from schema import AlgorithmReplay, AnimFrame, NODE_STATE_CLOSED, NODE_STATE_ACTIVE
from bmssp_geo_scene import BMSSPGeoScene, LEVEL_COLORS

BORDER_WIDTH = {1: 2.0, 2: 3.2, 3: 3.2}
BORDER_OPACITY = {1: 0.9, 2: 1.0, 3: 1.0}
BORDER_LABEL_FONT_SIZE = 14
LABEL_ANGLE = np.radians(135)   # where on a border its label goes (from the source)
SMOOTHING_ROUNDS = 2      # Chaikin corner cutting
# node, halo and text layers sit above the borders, which sit above the edges
Z_BORDER, Z_NODE, Z_TOP = 1, 2, 3


class BorderMaker:
    '''
    Borders between a set of nodes ("inside") and the rest, along the Voronoi
    edges between the two. A rectangle of ghost points just outside the graph
    counts as outside, so a border that reaches the edge of the graph runs just
    beyond the outermost nodes and still closes.
    Works in replay coordinates; returns closed loops of (x, y) points.
    '''

    def __init__(self, ids: list[str], points: np.ndarray):
        self.ids = ids
        self.index = {node: i for i, node in enumerate(ids)}
        spacing = float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))
        lo, hi = points.min(axis=0), points.max(axis=0)
        ghosts = np.vstack([self._rectangle(lo - 0.7 * spacing, hi + 0.7 * spacing, spacing / 2),
                            self._rectangle(lo - 3 * spacing, hi + 3 * spacing, spacing * 2)])
        self.voronoi = Voronoi(np.vstack([points, ghosts]))

    @staticmethod
    def _rectangle(lo, hi, step) -> np.ndarray:
        xs = np.linspace(lo[0], hi[0], max(2, int((hi[0] - lo[0]) / step) + 1))
        ys = np.linspace(lo[1], hi[1], max(2, int((hi[1] - lo[1]) / step) + 1))
        return np.array([(x, lo[1]) for x in xs] + [(x, hi[1]) for x in xs]
                        + [(lo[0], y) for y in ys[1:-1]] + [(hi[0], y) for y in ys[1:-1]])

    def loops(self, inside: set[str]) -> list[np.ndarray]:
        is_in = np.zeros(len(self.voronoi.points), dtype=bool)
        for node in inside:
            is_in[self.index[node]] = True
        # Voronoi edges with an inside node on one side and an outside one on the other
        neighbours: dict[int, list[int]] = {}
        for (p, q), (a, b) in zip(self.voronoi.ridge_points, self.voronoi.ridge_vertices):
            if is_in[p] != is_in[q] and a >= 0 and b >= 0:
                neighbours.setdefault(a, []).append(b)
                neighbours.setdefault(b, []).append(a)
        # chain the edges into closed loops
        loops, used = [], set()
        for start in neighbours:
            for first in neighbours[start]:
                if frozenset((start, first)) in used:
                    continue
                loop, prev, cur = [start], start, first
                used.add(frozenset((start, first)))
                while cur != start:
                    loop.append(cur)
                    nxt = next((v for v in neighbours[cur]
                                if v != prev and frozenset((cur, v)) not in used), None)
                    if nxt is None:
                        break
                    used.add(frozenset((cur, nxt)))
                    prev, cur = cur, nxt
                if len(loop) >= 3:
                    loops.append(self._smooth(self.voronoi.vertices[loop]))
        return loops

    @staticmethod
    def _smooth(loop: np.ndarray) -> np.ndarray:
        for _ in range(SMOOTHING_ROUNDS):
            # each edge p -> q becomes the points 1/4 and 3/4 along it
            nxt = np.roll(loop, -1, axis=0)
            cut = np.empty((2 * len(loop), 2))
            cut[0::2] = 0.75 * loop + 0.25 * nxt
            cut[1::2] = 0.25 * loop + 0.75 * nxt
            loop = cut
        return loop


def frame_costs(frame: AnimFrame) -> dict[str, float]:
    # costs from the "d=12" labels (nodes without a cost are left out)
    costs = {}
    for ns in frame.graph_state.nodes:
        if ns.label_extra.startswith("d="):
            costs[ns.id] = float(ns.label_extra[2:])
    return costs


class BMSSPGeoBordersScene(BMSSPGeoScene):

    def _setup(self, replay: AlgorithmReplay):
        super()._setup(replay)
        nodes = replay.graph.nodes
        self.border_maker = BorderMaker([n.id for n in nodes], np.array([[n.x, n.y] for n in nodes]))
        self.complete: set[str] = set()
        self.level1_border = VGroup()
        self.last_big_inside: set[str] | None = None
        for dot in self.dots.values():
            dot.set_z_index(Z_NODE)
        for mob in (self.halo, self.stack_text, self.step_label, self.banner, self.proven_text):
            mob.set_z_index(Z_TOP)

    def _legend_entries(self) -> list[VGroup]:
        line = lambda level: Line(LEFT * 0.17, RIGHT * 0.17, stroke_color=LEVEL_COLORS[level],
                                  stroke_width=BORDER_WIDTH[level])
        return super()._legend_entries() + [
            self._legend_entry(line(1), "latest level-1 bound"),
            self._legend_entry(line(2), "level-2 bounds"),
        ]

    # ------------------------------------------------------------------

    def _border_changes(self, frame: AnimFrame):
        '''
        Track which nodes are complete, and on a level >= 1 return work out the
        new border. Returns (level, border mobject) or None.
        '''
        for ns in frame.graph_state.nodes:
            if ns.state == NODE_STATE_CLOSED:
                self.complete.add(ns.id)
        p = frame.proven
        if p is None or p.level < 1:
            return None
        self.complete |= set(p.nodes)
        costs = frame_costs(frame)
        # ties: a complete node with cost equal to B' may still be below B' (the
        # hop count and node id break ties), but only U's nodes are known to be
        inside = set(p.nodes) | {v for v in self.complete
                                 if p.bound_cost is None or costs.get(v, float("inf")) < p.bound_cost}
        if p.level >= 2:
            if inside == self.last_big_inside:
                return None
            self.last_big_inside = inside
        return p.level, self._border_mob(p.level, inside, p.bound)

    def _border_mob(self, level: int, inside: set[str], label: str) -> VGroup:
        color = LEVEL_COLORS.get(level, WHITE)
        loops = self.border_maker.loops(inside)
        curves = VGroup()
        for loop in loops:
            curve = VMobject(stroke_color=color, stroke_width=BORDER_WIDTH.get(level, 3),
                             stroke_opacity=BORDER_OPACITY.get(level, 1))
            curve.set_points_smoothly([self.to_world(x, y) for x, y in loop] + [self.to_world(*loop[0])])
            curves.add(curve)
        group = VGroup(curves).set_z_index(Z_BORDER)
        if level >= 2 and loops:
            # label B' on the largest loop where it crosses a fixed diagonal from
            # the source, so the labels of nested borders stack apart
            biggest = max(loops, key=len)
            ray = np.array([np.cos(LABEL_ANGLE), np.sin(LABEL_ANGLE)])
            offsets = biggest - np.array(self.origin)
            along = offsets @ ray
            across = np.abs(offsets @ np.array([-ray[1], ray[0]]))
            spot = biggest[np.argmin(np.where(along > 0, across, np.inf))]
            text = Text(label, font_size=BORDER_LABEL_FONT_SIZE, color=color)
            text.add_background_rectangle(opacity=0.85, buff=0.05)
            group.add(text.move_to(self.to_world(*spot)).set_z_index(Z_TOP))
        return group

    def _extra_anims(self, frame: AnimFrame) -> list[Animation]:
        change = self._border_changes(frame)
        if change is None:
            return []
        level, border = change
        if level == 1:
            old, self.level1_border = self.level1_border, border
            if len(old):
                return [ReplacementTransform(old, border)]
        return [Create(border)]


class BMSSPGeoBordersStill(BMSSPGeoBordersScene):
    """One frame (BMSSP_STILL_FRAME, from 0) with the borders up to that point."""

    def construct(self):
        self._setup(AlgorithmReplay.load(self.replay_file))
        index = int(os.environ.get("BMSSP_STILL_FRAME", "0"))
        index = max(0, min(index, len(self.replay.frames) - 1))
        for frame in self.replay.frames[:index]:
            p = frame.proven
            if p and p.level >= 2:
                self.proven_list.append((p.level, p.bound))
            for ns in frame.graph_state.nodes:
                color = self._node_color(ns.id, ns.state)
                self.dot_color[ns.id] = color
                self.dots[ns.id].set_color(color)
            change = self._border_changes(frame)
            if change:
                level, border = change
                if level == 1:
                    self.remove(self.level1_border)
                    self.level1_border = border
                self.add(border)
        self._show_frame(index, self.replay.frames[index], run_time=0)
