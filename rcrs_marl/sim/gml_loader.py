"""Parse real RoboCup Rescue GML maps (``map.gml`` + ``scenario.xml``).

The original project's maps live in
``rcrs-server-master/maps/gml/<name>/map/``.  A GML file stores:

* ``gml:Node`` elements: ``gml:id`` + ``gml:coordinates`` (world x, y)
* ``gml:Edge`` elements: ``gml:id`` + two ``gml:directedNode`` xlink hrefs
* ``rcr:building`` / ``rcr:road`` elements: a ``gml:Face`` of
  ``gml:directedEdge`` xlink hrefs into the edge list

Building footprints are reconstructed as node -> edge -> face polygons.
``scenario.xml`` names the refuge / initial-fire / fire-brigade buildings.

The visual comparison against the original project's
``Images/GIFs/FullyTrained.gif`` shows those GIFs were recorded on the
**test** map (37 buildings; distinctive vertical strip of small buildings
on the right, L-shaped block on the left, bowtie block at bottom-center),
*not* berlin (1426 buildings, dense city grid) even though
``launch_file.py`` launches berlin.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class GmlMap:
    """A parsed RCRS map with world-coordinate geometry."""

    name: str
    building_ids: list[str]
    building_polys: list[np.ndarray]  # world coords, one (P, 2) array each
    centroids: np.ndarray  # (N, 2) world coords
    road_polys: list[np.ndarray]  # world coords, for background drawing
    road_lines: np.ndarray  # (L, 2, 2) node-pair segments of the road graph
    bbox: tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax)
    refuge_ids: list[str] = field(default_factory=list)
    fire_ids: list[str] = field(default_factory=list)
    brigade_ids: list[str] = field(default_factory=list)
    id_to_idx: dict[str, int] = field(default_factory=dict)

    @property
    def n_buildings(self) -> int:
        return len(self.building_ids)

    def normalized(self) -> "GmlMap":
        """Copy with all geometry scaled into the [0, 1] square (map bbox)."""
        xmin, ymin, xmax, ymax = self.bbox
        sx, sy = xmax - xmin, ymax - ymin

        def norm(p: np.ndarray) -> np.ndarray:
            q = p.astype(np.float64).copy()
            q[:, 0] = (q[:, 0] - xmin) / sx
            q[:, 1] = (q[:, 1] - ymin) / sy
            return q

        out = GmlMap(
            name=self.name,
            building_ids=list(self.building_ids),
            building_polys=[norm(p) for p in self.building_polys],
            centroids=norm(self.centroids),
            road_polys=[norm(p) for p in self.road_polys],
            road_lines=(
                np.stack([norm(seg) for seg in self.road_lines])
                if len(self.road_lines)
                else self.road_lines
            ),
            bbox=(0.0, 0.0, 1.0, 1.0),
            refuge_ids=list(self.refuge_ids),
            fire_ids=list(self.fire_ids),
            brigade_ids=list(self.brigade_ids),
            id_to_idx=dict(self.id_to_idx),
        )
        return out


_NODE_RE = re.compile(
    r'<gml:Node\s+gml:id="(?P<id>\d+)">\s*'
    r"<gml:pointProperty>\s*<gml:Point>\s*"
    r"<gml:coordinates>(?P<x>[-\d.eE+]+),(?P<y>[-\d.eE+]+)</gml:coordinates>",
    re.S,
)
_EDGE_RE = re.compile(
    r'<gml:Edge\s+gml:id="(?P<id>\d+)">\s*'
    r'<gml:directedNode[^>]*xlink:href="#(?P<a>\d+)"[^>]*/>\s*'
    r'<gml:directedNode[^>]*xlink:href="#(?P<b>\d+)"',
    re.S,
)
_FACE_RE = re.compile(
    r"<(?P<kind>rcr:building|rcr:road)\s+gml:id=\"(?P<id>\d+)\">"
    r"\s*<gml:Face[^>]*>(?P<body>.*?)</gml:Face>",
    re.S,
)
_HREF_RE = re.compile(r'xlink:href="#(\d+)"')


def _parse_scenario(scenario_path: Path) -> tuple[list[str], list[str], list[str]]:
    """Return (refuge_ids, fire_ids, brigade_ids) from scenario.xml.

    Handles both the ``scenario:`` namespace (berlin) and the ``rcr:``
    namespace (test), and skips XML comments.
    """
    txt = scenario_path.read_text(encoding="utf-8")
    txt = re.sub(r"<!--.*?-->", "", txt, flags=re.S)  # strip XML comments first
    txt = re.sub(r"<!--.*?-->", "", txt, flags=re.S)
    refuges = re.findall(r"<(?:scenario|rcr):refuge\s+(?:scenario|rcr):location=\"(\d+)\"", txt)
    fires = re.findall(r"<(?:scenario|rcr):fire\s+(?:scenario|rcr):location=\"(\d+)\"", txt)
    brigades = re.findall(
        r"<(?:scenario|rcr):firebrigade\s+(?:scenario|rcr):location=\"(\d+)\"", txt
    )
    return refuges, fires, brigades


def load_gml_map(map_dir: str | Path) -> GmlMap:
    """Parse ``map.gml`` + ``scenario.xml`` under ``map_dir``."""
    map_dir = Path(map_dir)
    txt = (map_dir / "map.gml").read_text(encoding="utf-8")

    nodes = {m["id"]: (float(m["x"]), float(m["y"])) for m in _NODE_RE.finditer(txt)}
    edges = {m["id"]: (m["a"], m["b"]) for m in _EDGE_RE.finditer(txt)}

    building_ids, building_polys = [], []
    road_polys: list[np.ndarray] = []
    road_edge_ids: set[str] = set()
    for m in _FACE_RE.finditer(txt):
        kind, bid, body = m["kind"], m["id"], m["body"]
        eids = _HREF_RE.findall(body)
        pts: list[tuple[float, float]] = []
        for eid in eids:
            if eid not in edges:
                continue
            a = edges[eid][0]
            if a in nodes:
                pts.append(nodes[a])
            if kind == "rcr:road":
                road_edge_ids.add(eid)
        if len(pts) < 3:
            continue
        poly = np.array(pts, dtype=np.float64)
        if kind == "rcr:building":
            building_ids.append(bid)
            building_polys.append(poly)
        else:
            road_polys.append(poly)

    road_lines = []
    for eid in road_edge_ids:
        a, b = edges[eid]
        if a in nodes and b in nodes:
            road_lines.append(np.array([nodes[a], nodes[b]], dtype=np.float64))
    road_lines = (
        np.stack(road_lines) if road_lines else np.zeros((0, 2, 2), dtype=np.float64)
    )

    centroids = np.array([p.mean(axis=0) for p in building_polys], dtype=np.float64)
    all_pts = np.vstack(building_polys + road_polys) if building_polys else np.zeros((1, 2))
    bbox = (
        float(all_pts[:, 0].min()),
        float(all_pts[:, 1].min()),
        float(all_pts[:, 0].max()),
        float(all_pts[:, 1].max()),
    )

    scen_path = map_dir / "scenario.xml"
    refuges, fires, brigades = _parse_scenario(scen_path) if scen_path.exists() else ([], [], [])

    # Keep only scenario ids that are actual buildings.
    have = set(building_ids)
    refuges = [r for r in refuges if r in have]
    fires = [f for f in fires if f in have]
    brigades = [b for b in brigades if b in have]

    return GmlMap(
        name=map_dir.parent.name,
        building_ids=building_ids,
        building_polys=building_polys,
        centroids=centroids,
        road_polys=road_polys,
        road_lines=road_lines,
        bbox=bbox,
        refuge_ids=refuges,
        fire_ids=fires,
        brigade_ids=brigades,
        id_to_idx={bid: i for i, bid in enumerate(building_ids)},
    )


ORIGINAL_REPO = Path.home() / (
    "workspace/github/animeshgoyal9/RoboCup_Rescue_Simulator_Gym_Integration"
    "/rcrs-server-master/maps/gml"
)


def load_original_map(name: str = "test") -> GmlMap:
    """Load one of the original project's maps (default: ``test``)."""
    return load_gml_map(ORIGINAL_REPO / name / "map")
