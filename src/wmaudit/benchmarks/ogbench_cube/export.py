"""Make world.xml from OGBench's Cube world: `python export.py`. Needs ogbench 1.2.2, and for that Python 3.12 or older.

OGBench puts the arm, the gripper, the table and the cube together from several files. This takes the result and drops
all that is only there to be seen. Of the gripper's meshes it keeps the corners of their convex hulls, because MuJoCo
lets nothing else of a mesh collide.
"""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from ogbench.manipspace import mjcf_utils
from ogbench.manipspace.envs.cube_env import CubeEnv

FOR_SHOW = ("visual", "statistic", "light", "camera", "texture", "material")
SITES = ("ur5e/attachment_site", "ur5e/robotiq/pinch")
NUMBERS = re.compile(r"-?[\d.]+(e-?\d+)?( -?[\d.]+(e-?\d+)?)*")


def text(numbers) -> str:
    """Each number as short as it can be without changing."""
    return " ".join(repr(x).removesuffix(".0") for x in np.atleast_1d(np.float64(numbers)).tolist())


def hull(model: mujoco.MjModel, name: str) -> np.ndarray:
    """(N, 3) corners of a mesh's convex hull, to a hundredth of a micrometre."""
    mesh = model.mesh(name).id
    graph = model.mesh_graph[model.mesh_graphadr[mesh] :]
    corners = model.mesh_vert[model.mesh_vertadr[mesh] + graph[2 + graph[0] : 2 + 2 * graph[0]]]
    turn = np.empty(9)  # MuJoCo has moved and turned the mesh. Undo that.
    mujoco.mju_quat2Mat(turn, model.mesh_quat[mesh])
    return (corners @ turn.reshape(3, 3).T + model.mesh_pos[mesh]).round(8) + 0.0


if __name__ == "__main__":
    env = CubeEnv("single")
    env.reset()
    model, root = env.model, ET.fromstring(mjcf_utils.to_string(env.mjcf_model))
    for parent in list(root.iter()):
        for item in list(parent):
            mark = item.tag == "site" and item.get("name", SITES[0]) not in SITES
            if item.tag in (*FOR_SHOW, "mesh") or "visual" in item.get("class", "") or item.get("mocap") or mark:
                parent.remove(item)
    for item in root.iter():
        for name in ("rgba", "group", "material"):
            item.attrib.pop(name, None)
        for name, value in item.items():
            if NUMBERS.fullmatch(value):
                item.set(name, text([float(x) for x in value.split()]))
    for name in sorted({geom.get("mesh") for geom in root.iter("geom") if geom.get("mesh")}):
        ET.SubElement(root.find("asset"), "mesh", name=name, vertex=text(hull(model, name).ravel()))
    for item in root.iter("body"):
        body = model.body(item.get("name"))
        if item.find("inertial") is None and body.mass[0] > 0:  # It came from the shapes, and some of those are gone.
            values = {"pos": body.ipos, "quat": body.iquat, "mass": body.mass, "diaginertia": body.inertia}
            item.insert(0, ET.Element("inertial", {name: text(value) for name, value in values.items()}))
    for item in root.find("actuator"):  # OGBench changes these after building the model.
        actuator = model.actuator(item.get("name"))
        item.set("gainprm", text(actuator.gainprm[:3]))
        item.set("biasprm", text(actuator.biasprm[:3]))
    root.find("option").set("timestep", text(model.opt.timestep))
    root.set("model", "cube")
    ET.indent(root)
    Path(__file__).with_name("world.xml").write_text(ET.tostring(root, encoding="unicode") + "\n")
