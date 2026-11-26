"""
BMSSPGeoScene — full-screen view of BMSSP on a big geometric graph: no block
structure D, just the graph, with the source in the centre. Edge weights are
edge lengths, so a node's cost is roughly its distance from the source and a
bound B is roughly a circle around it.

Each time a call BMSSP(l, B, S) returns (B', U) it has proved a bound: every
node depending on S with a key below B' is complete. Those frames ring the
nodes of U in the level's colour and add B' to the list of proven bounds
(level 1 and up; base cases are too small to see).

Complete nodes alternate between two shades by the level-2 call that finished
them (SHADE_LEVEL), so the distance slices the recursion works through show
up as bands.

    python make_bmssp_replay.py --geometric      # -> bmssp_replay_geometric.json
    manim -pql bmssp_geo_scene.py BMSSPGeoScene   # fast preview
    manim -pqh bmssp_geo_scene.py BMSSPGeoScene   # high quality

    # a still of one frame (index from 0)
    $env:BMSSP_STILL_FRAME=300; manim -s -qm bmssp_geo_scene.py BMSSPGeoStill

BMSSP_REPLAY=path.json picks another replay; it needs a "geometry" entry
(see schema.py) for the source to be centred.
"""

from __future__ import annotations
import os
from manim import *
from schema import (
    AlgorithmReplay, AnimFrame,
    NODE_STATE_UNEXPLORED, NODE_STATE_OPEN, NODE_STATE_CLOSED, NODE_STATE_ACTIVE,
)
from graph_viz import NODE_COLORS, EDGE_HIGHLIGHT

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REPLAY_FILE = os.environ.get(
    "BMSSP_REPLAY",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "bmssp_replay_geometric.json"))

GRAPH_CENTER = np.array([0.0, 0.15, 0.0])   # where the source goes
GRAPH_MAX_WIDTH = 13.4
GRAPH_MAX_HEIGHT = 5.55

DOT_RADIUS = 0.085
SOURCE_RING_RADIUS = 0.16
HALO_RADIUS = 0.16
EDGE_COLOR = ManimColor("#4f4a5a")
EDGE_WIDTH = 1.4
EDGE_HIGHLIGHT_WIDTH = 3.0
# complete nodes: shade alternates with the level-SHADE_LEVEL call that finished them
SHADE_LEVEL = 2
CLOSED_SHADES = [NODE_COLORS[NODE_STATE_CLOSED], ManimColor("#7fdcc8")]
# ring colour for a bound proved at each level
LEVEL_COLORS = {1: ManimColor("#8ecae6"), 2: ManimColor("#ffd166"), 3: WHITE}

# (animation, hold) seconds per kind of frame
TIMING_BIG_PROOF = (0.6, 2.0)    # a level >= 2 call returned
TIMING_PROOF = (0.4, 0.8)        # a level-1 call returned
TIMING_BASE_CASE = (0.12, 0.0)   # a base case returned
TIMING_STEP = (0.25, 0.1)        # everything else

TEXT_COLOR = GREY_B
STACK_FONT_SIZE = 15
DESC_FONT_SIZE = 17
PROVEN_FONT_SIZE = 15


class BMSSPGeoScene(Scene):
    replay_file: str = REPLAY_FILE

    def construct(self):
        self._setup(AlgorithmReplay.load(self.replay_file))
        self.wait(0.5)
        for i, frame in enumerate(self.replay.frames):
            run_time, hold = self._timing(frame)
            self._show_frame(i, frame, run_time)
            if hold:
                self.wait(hold)
        self.wait(2)

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _setup(self, replay: AlgorithmReplay):
        self.replay = replay
        nodes = replay.graph.nodes
        geometry = replay.geometry or {}
        source = geometry.get("source")
        origin = next(((n.x, n.y) for n in nodes if n.id == source), (0.0, 0.0))

        # one scale for both axes (positions are to scale), source at GRAPH_CENTER
        half_w = max(abs(n.x - origin[0]) for n in nodes) or 1
        half_h = max(abs(n.y - origin[1]) for n in nodes) or 1
        self.scale = min(GRAPH_MAX_WIDTH / 2 / half_w, GRAPH_MAX_HEIGHT / 2 / half_h)
        self.origin = origin
        self.pos = {n.id: self.to_world(n.x, n.y) for n in nodes}

        self.edges = {}
        for e in replay.graph.edges:
            line = Line(self.pos[e.source], self.pos[e.target],
                        stroke_color=EDGE_COLOR, stroke_width=EDGE_WIDTH)
            self.edges[(e.source, e.target)] = line
        self.dots = {n.id: Dot(self.pos[n.id], radius=DOT_RADIUS,
                               color=NODE_COLORS[NODE_STATE_UNEXPLORED]) for n in nodes}
        self.add(*self.edges.values(), *self.dots.values())
        if source in self.pos:
            self.add(Circle(radius=SOURCE_RING_RADIUS, stroke_color=WHITE, stroke_width=2)
                     .move_to(self.pos[source]))

        self.slice_of = self._slices(replay.frames)
        self.dot_color = {n.id: NODE_COLORS[NODE_STATE_UNEXPLORED] for n in nodes}
        self.lit_edges = set()
        self.proven_list = []          # (level, bound) of level >= 2 proofs so far

        self.add(self._legend())
        self.stack_text = VGroup()
        self.step_label = VGroup()
        self.banner = VGroup()
        self.proven_text = VGroup()
        self.halo = VGroup()
        self.add(self.halo, self.stack_text, self.step_label, self.banner, self.proven_text)

    def to_world(self, x: float, y: float) -> np.ndarray:
        # a replay position (x, y) -> scene coordinates
        return GRAPH_CENTER + np.array([(x - self.origin[0]) * self.scale,
                                        (y - self.origin[1]) * self.scale, 0.0])

    @staticmethod
    def _slices(frames: list[AnimFrame]) -> dict[str, int]:
        # node -> which level-SHADE_LEVEL call first returned it in U (counted
        # in order): the distance slice that finished it
        slice_of, calls = {}, 0
        for frame in frames:
            p = frame.proven
            if p and p.level >= SHADE_LEVEL:
                for node in p.nodes:
                    slice_of.setdefault(node, calls)
                if p.level == SHADE_LEVEL:
                    calls += 1
        return slice_of

    @staticmethod
    def _legend_entry(mob, name) -> VGroup:
        return VGroup(mob, Text(name, font_size=13, color=TEXT_COLOR)).arrange(RIGHT, buff=0.08)

    def _legend(self) -> VGroup:
        legend = VGroup(*self._legend_entries()).arrange(RIGHT, buff=0.28)
        if legend.width > 13.6:
            legend.scale_to_fit_width(13.6)
        return legend.move_to([0, -3.3, 0])

    def _legend_entries(self) -> list[VGroup]:
        entry = self._legend_entry
        dot = lambda c: Dot(radius=0.08, color=c)
        ring = lambda c: Circle(radius=0.09, stroke_color=c, stroke_width=2.5)
        entries = [
            entry(dot(NODE_COLORS[NODE_STATE_UNEXPLORED]), "unexplored"),
            entry(dot(NODE_COLORS[NODE_STATE_OPEN]), "has a cost"),
            entry(dot(NODE_COLORS[NODE_STATE_ACTIVE]), "current set"),
            entry(VGroup(dot(CLOSED_SHADES[0]), dot(CLOSED_SHADES[1])).arrange(RIGHT, buff=0.03),
                  f"complete (shade per level-{SHADE_LEVEL} call)"),
            entry(Line(LEFT * 0.15, RIGHT * 0.15, stroke_color=EDGE_HIGHLIGHT, stroke_width=3), "relaxed"),
        ] + [entry(ring(c), f"U of a level-{l} return") for l, c in LEVEL_COLORS.items()]
        return entries

    # ------------------------------------------------------------------
    # Frames
    # ------------------------------------------------------------------

    @staticmethod
    def _timing(frame: AnimFrame) -> tuple[float, float]:
        p = frame.proven
        if p is None:
            return TIMING_STEP
        if p.level >= 2:
            return TIMING_BIG_PROOF
        return TIMING_PROOF if p.level == 1 else TIMING_BASE_CASE

    def _node_color(self, node_id: str, state: str):
        if state == NODE_STATE_CLOSED:
            return CLOSED_SHADES[self.slice_of.get(node_id, 0) % 2]
        return NODE_COLORS[state]

    def _show_frame(self, index: int, frame: AnimFrame, run_time: float):
        anims = []
        for ns in frame.graph_state.nodes:
            color = self._node_color(ns.id, ns.state)
            if color != self.dot_color[ns.id]:
                self.dot_color[ns.id] = color
                anims.append(self.dots[ns.id].animate.set_color(color))

        lit = {(es.source, es.target) for es in frame.graph_state.edges if es.highlight}
        for key in lit ^ self.lit_edges:
            on = key in lit
            anims.append(self.edges[key].animate.set_stroke(
                EDGE_HIGHLIGHT if on else EDGE_COLOR, width=EDGE_HIGHLIGHT_WIDTH if on else EDGE_WIDTH))
        self.lit_edges = lit

        p = frame.proven
        proof = p if p is not None and p.level >= 1 else None
        new_halo = VGroup()
        if proof:
            color = LEVEL_COLORS.get(proof.level, WHITE)
            new_halo = VGroup(*[Circle(radius=HALO_RADIUS, stroke_color=color, stroke_width=2.5)
                                .move_to(self.pos[n]) for n in proof.nodes]).set_z_index(3)
            if proof.level >= 2:
                self.proven_list.append((proof.level, proof.bound))
        if len(self.halo) or len(new_halo):
            if len(self.halo):
                anims.append(FadeOut(self.halo))
            if len(new_halo):
                anims.append(FadeIn(new_halo))
            self.halo = new_halo

        anims += self._extra_anims(frame)
        anims.append(Transform(self.stack_text, self._stack_line(frame.call_stack)))
        anims.append(Transform(self.step_label, self._step_line(index, frame.description)))
        anims.append(Transform(self.banner, self._banner(proof)))
        anims.append(Transform(self.proven_text, self._proven_line()))
        self.play(*anims, run_time=run_time if run_time > 0 else 1 / config.frame_rate)

    def _extra_anims(self, frame: AnimFrame) -> list[Animation]:
        # for subclasses that draw more on top of the graph
        return []

    def _stack_line(self, call_stack: list[str]) -> VGroup:
        text = "  ›  ".join(call_stack) if call_stack else "(no call running)"
        line = Text(text, font_size=STACK_FONT_SIZE, color=TEXT_COLOR)
        if line.width > 13.6:
            line.scale_to_fit_width(13.6)
        return VGroup(line).move_to([0, 3.72, 0])

    def _step_line(self, index: int, description: str) -> VGroup:
        counter = Text(f"Step {index + 1}/{len(self.replay.frames)}", font_size=DESC_FONT_SIZE - 2, color=TEXT_COLOR)
        desc = Text(description, font_size=DESC_FONT_SIZE, color=WHITE)
        group = VGroup(counter, desc).arrange(RIGHT, buff=0.35)
        if group.width > 13.6:
            group.scale_to_fit_width(13.6)
        return group.move_to([0, -3.7, 0])

    def _banner(self, proof) -> VGroup:
        if proof is None:
            return VGroup()
        color = LEVEL_COLORS.get(proof.level, WHITE)
        text = (f"level {proof.level} proved B' = {proof.bound}:  "
                f"{len(proof.nodes)} nodes complete  (given B = {proof.given_bound})")
        line = Text(text, font_size=DESC_FONT_SIZE, color=color)
        return VGroup(line).move_to([0, 3.35, 0])

    def _proven_line(self) -> VGroup:
        if not self.proven_list:
            return VGroup()
        text = "proved (level ≥ 2):  " + ",  ".join(f"l{l}: {b}" for l, b in self.proven_list)
        line = Text(text, font_size=PROVEN_FONT_SIZE, color=TEXT_COLOR)
        if line.width > 13.6:
            line.scale_to_fit_width(13.6)
        return VGroup(line).move_to([0, -2.93, 0])


class BMSSPGeoStill(BMSSPGeoScene):
    """
    One frame (BMSSP_STILL_FRAME, from 0) as a still, to check the layout.
    Earlier frames are applied without animation so colours and the proven
    list are as they would be at that point.
    """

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
        self._show_frame(index, self.replay.frames[index], run_time=0)
