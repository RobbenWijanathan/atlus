"""Verify the source-to-network crosswalk and build the two through routes."""

import xml.etree.ElementTree as ET

import sumolib

from atlus.data import write_json


def inside(point, bounds):
    x, y = point
    w, s, e, n = bounds
    return w <= x <= e and s <= y <= n


def corridor_routes(net, site):
    routes = []
    for start, end in site["corridor"]:
        path, _ = net.getShortestPath(net.getEdge(start), net.getEdge(end), vClass="passenger")
        if not path or any(edge.getName() != "Kingsland Road" for edge in path):
            raise ValueError("Missing direct Kingsland Road route")
        visited = [edge.getToNode().getID() for edge in path]
        if any(visited.count(j) != 1 for j in site["junctions"]):
            raise ValueError("Through route bypasses or repeats a target junction")
        routes.append([edge.getID() for edge in path])
    return routes


def map_network(site, source, folder, edges, routes):
    net = sumolib.net.readNet(str(folder / "base.net.xml"))
    controls = ET.parse(source)
    ways = {
        w.get("id"): {t.get("k"): t.get("v") for t in w.findall("tag")}
        for w in controls.findall("way")
    }
    features = []
    for j, name in site["junctions"].items():
        node = controls.find(f"node[@id='{j}']")
        expected = float(node.get("lon")), float(node.get("lat"))
        xy = net.getNode(j).getCoord()
        actual = net.convertXY2LonLat(*xy)
        if (
            not inside(actual, site["core"])
            or max(abs(a - b) for a, b in zip(actual, expected)) > 0.00001
        ):
            raise ValueError(f"Projection or site mismatch at {j}")
        features.append(
            dict(
                type="Feature",
                geometry=dict(type="Point", coordinates=actual),
                properties=dict(junction=j, name=name, control=net.getNode(j).getType()),
            )
        )
    through = corridor_routes(net, site)
    selected = {e for path in [*routes.values(), *through] for e in path}
    origins = {}
    for key in sorted(selected):
        lane = edges[key].find("lane")
        way = lane.find("param[@key='origId']").get("value")
        origins[key] = way
        tags = ways[way]
        geometry = [
            net.convertXY2LonLat(x, y) for x, y in net.getEdge(key).getShape(includeJunctions=True)
        ]
        features.append(
            dict(
                type="Feature",
                geometry=dict(type="LineString", coordinates=geometry),
                properties=dict(
                    edge=key,
                    osm_way=way,
                    name=tags.get("name"),
                    mapped_lanes=tags.get("lanes"),
                    mapped_speed=tags.get("maxspeed"),
                    simulated_speed_mps=float(lane.get("speed")),
                    simulated_lanes=len(edges[key].findall("lane")),
                ),
            )
        )
    for m in site["movements"]:
        if m["restriction"]:
            rel = controls.find("relation[@id='%s']" % m["restriction"])
            members = {a.get("role"): a.get("ref") for a in rel.findall("member")}
            if (
                members
                != {"via": m["junction"], "from": origins[m["from"]], "to": origins[m["to"]]}
                or rel.find("tag[@k='restriction']").get("v") != "no_right_turn"
            ):
                raise ValueError(f"Wrong OSM restriction for {m}")
    write_json(folder / "corridor.geojson", dict(type="FeatureCollection", features=features))
    return through
