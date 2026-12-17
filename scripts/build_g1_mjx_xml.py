"""Build MJX-optimized Unitree G1 29-DoF MJCF and scene.xml from g1_29dof_raw.xml."""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dynaflow_plus.sim.g1_constants import (
    G1_JOINT_NAMES,
    get_joint_specs,
)

# Floor-contact primitive spheres (body_name -> list of (pos, radius))
EXTRA_CONTACT_SPHERES: dict[str, list[tuple[str, str]]] = {
    "pelvis": [("0 0 -0.05", "0.08")],
    "torso_link": [("0 0 0.15", "0.11"), ("0 0 0.30", "0.09")],
    "head_link": [("0.005 0 0.45", "0.09")],
    "left_knee_link": [("0 0 0", "0.045")],
    "right_knee_link": [("0 0 0", "0.045")],
    "left_elbow_link": [("0 0 0", "0.035")],
    "right_elbow_link": [("0 0 0", "0.035")],
    "left_rubber_hand": [("0.04 0 0", "0.035")],
    "right_rubber_hand": [("0.04 0 0", "0.035")],
}

# Keypoint sites (body_name -> (site_name, pos))
KEYPOINT_SITES: dict[str, tuple[str, str]] = {
    "pelvis": ("kp_pelvis", "0 0 0"),
    "head_link": ("kp_head", "0.005 0 0.45"),
    "left_rubber_hand": ("kp_left_hand", "0.04 0 0"),
    "right_rubber_hand": ("kp_right_hand", "0.04 0 0"),
    "left_ankle_roll_link": ("kp_left_foot", "0.035 0 -0.03"),
    "right_ankle_roll_link": ("kp_right_foot", "0.035 0 -0.03"),
}


def build_xml() -> None:
    g1_dir = ROOT / "assets" / "g1"
    raw_path = g1_dir / "g1_29dof_raw.xml"
    out_robot_path = g1_dir / "g1_29dof_mjx.xml"
    out_scene_path = g1_dir / "scene.xml"

    tree = ET.parse(raw_path)
    root = tree.getroot()

    # Physics & solver options (200 Hz, implicitfast, MJX-friendly Newton)
    option = ET.Element(
        "option",
        {
            "timestep": "0.005",
            "iterations": "1",
            "ls_iterations": "5",
            "integrator": "Euler",
            "solver": "Newton",
        },
    )
    flag = ET.SubElement(option, "flag", {"eulerdamp": "disable"})
    root.insert(1, option)

    # Default contact & joint properties
    default_el = ET.Element("default")
    ET.SubElement(
        default_el,
        "geom",
        {
            "condim": "3",
            "friction": "1.0 0.005 0.0001",
            "solref": "0.015 1.0",
            "solimp": "0.9 0.95 0.001",
        },
    )
    root.insert(2, default_el)

    specs = get_joint_specs()
    joint_map = {name: idx for idx, name in enumerate(G1_JOINT_NAMES)}

    # Walk all bodies: clean collision geoms, enrich joints, add sites & primitive contacts
    found_joints: list[str] = []
    for body in root.iter("body"):
        bname = body.attrib.get("name", "")
        # 1. Clean geoms
        to_remove = []
        for child in list(body):
            if child.tag == "geom":
                gtype = child.attrib.get("type", "sphere")
                is_visual = (
                    child.attrib.get("contype") == "0"
                    and child.attrib.get("conaffinity") == "0"
                )
                if is_visual:
                    continue
                # Keep foot corner spheres on ankle_roll_link
                if bname in ("left_ankle_roll_link", "right_ankle_roll_link") and gtype == "sphere":
                    child.attrib["contype"] = "1"
                    child.attrib["conaffinity"] = "2"
                    child.attrib["group"] = "3"
                    child.attrib["rgba"] = "0.9 0.2 0.2 0.5"
                    continue
                # Remove heavy mesh/cylinder duplicate collision geoms
                to_remove.append(child)
            elif child.tag == "joint":
                jname = child.attrib.get("name", "")
                if jname in joint_map:
                    idx = joint_map[jname]
                    found_joints.append(jname)
                    child.attrib["armature"] = f"{specs['armature'][idx]:.7f}"
                    child.attrib["damping"] = f"{specs['kd'][idx]:.4f}"
                    child.attrib["limited"] = "true"
                    eff = specs["effort_limit"][idx]
                    child.attrib["actuatorfrcrange"] = f"{-eff:.2f} {eff:.2f}"

        for child in to_remove:
            body.remove(child)

        # 2. Add primitive contact spheres for non-foot links
        if bname in EXTRA_CONTACT_SPHERES:
            for k, (pos, rad) in enumerate(EXTRA_CONTACT_SPHERES[bname]):
                ET.SubElement(
                    body,
                    "geom",
                    {
                        "name": f"col_{bname}_{k}",
                        "type": "sphere",
                        "pos": pos,
                        "size": rad,
                        "contype": "1",
                        "conaffinity": "2",
                        "group": "3",
                        "rgba": "0.2 0.7 0.9 0.25",
                    },
                )

        # 3. Add keypoint site if applicable
        if bname in KEYPOINT_SITES:
            sname, spos = KEYPOINT_SITES[bname]
            ET.SubElement(
                body,
                "site",
                {
                    "name": sname,
                    "pos": spos,
                    "size": "0.02",
                    "rgba": "1 0.8 0 1",
                },
            )

    assert tuple(found_joints) == G1_JOINT_NAMES, (
        f"Joint order mismatch! Got {found_joints}"
    )

    # Add implicit PD position actuators in exact G1_JOINT_NAMES order
    actuator_el = ET.SubElement(root, "actuator")
    for idx, jname in enumerate(G1_JOINT_NAMES):
        kp = specs["kp"][idx]
        eff = specs["effort_limit"][idx]
        # Find joint range from XML for ctrlrange
        j_el = next(j for j in root.iter("joint") if j.attrib.get("name") == jname)
        jrange = j_el.attrib["range"]
        ET.SubElement(
            actuator_el,
            "position",
            {
                "name": jname.replace("_joint", ""),
                "joint": jname,
                "kp": f"{kp:.4f}",
                "forcerange": f"{-eff:.2f} {eff:.2f}",
                "ctrlrange": jrange,
            },
        )

    ET.indent(tree, space="  ")
    tree.write(out_robot_path, encoding="utf-8", xml_declaration=False)
    print(f"Wrote MJX robot XML: {out_robot_path} ({len(found_joints)} joints)")

    # Write scene.xml with ground plane + lights
    scene_xml = """<mujoco model="g1_29dof_scene">
  <include file="g1_29dof_mjx.xml"/>

  <statistic center="0 0 0.75" extent="2.0"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="140" elevation="-20" offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>

  <worldbody>
    <light pos="0 0 3.0" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" contype="2" conaffinity="1" condim="3" friction="1.0 0.005 0.0001"/>
  </worldbody>
</mujoco>
"""
    out_scene_path.write_text(scene_xml)
    print(f"Wrote MJX scene XML: {out_scene_path}")


if __name__ == "__main__":
    build_xml()
