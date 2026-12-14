"""One object of a scene: an asset's `model.json` built into a body tree."""

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from physhow import constants
from physhow.transforms import quat_conj, quat_mul, quat_to_mat

JOINT_TYPE = {"revolute": mujoco.mjtJoint.mjJNT_HINGE, "prismatic": mujoco.mjtJoint.mjJNT_SLIDE}
PRIMITIVES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
              "sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}


def exceeds(model, measured, tolerance):
    """Whether a measured distance, m, stands past `tolerance` by more than `ccd_tolerance`."""
    return measured - tolerance > model.opt.ccd_tolerance


@dataclass(frozen=True)
class JointRef:
    """One moving joint of an object: its model id and qpos address."""

    name: str
    id: int
    address: int


class Object:
    """The asset in `asset_dir` placed as `name`; bodies `<name>/<link>`, joints `<name>/<joint>`."""

    def __init__(self, name, asset_dir, fixed=False):
        self.name = name
        self.asset_dir = Path(asset_dir).resolve()
        self.fixed = fixed
        self.info = json.loads((self.asset_dir / "model.json").read_text())
        self.link_info = self.info["links"]
        self.joint_info = {n: i for n, i in self.info["joints"].items() if i["type"] != "fixed"}
        children = {joint["child"] for joint in self.info["joints"].values()}
        self.root_link, = (link for link in self.link_info if link not in children)
        self.links = {link: f"{name}/{link}" for link in self.link_info}
        # `{site: (link, pos, quat, half)}`, in the link's frame.
        self.sites = {site: (link, box["pos"], box["quat"], box["half"])
                      for link, info in self.link_info.items() for site, box in info.get("sites", {}).items()}
        self.joints = {}

    def driven_joints(self, joint):
        """The joints mimic-coupled with `joint`, itself included."""
        driven = {joint}
        while True:
            connected = {name for name, info in self.joint_info.items()
                         if info.get("mimic") and (name in driven or info["mimic"]["joint"] in driven)}
            if connected <= driven:
                return driven
            driven |= connected | {self.joint_info[name]["mimic"]["joint"] for name in connected}

    def driven_values(self, joint, value):
        """The value of every joint coupled with `joint` when it is at `value`."""
        values = {joint: float(value)}
        pending = self.driven_joints(joint) - {joint}
        while pending:
            ready = set()
            for name, info in self.joint_info.items():
                mimic = info.get("mimic")
                if not mimic:
                    continue
                parent = mimic["joint"]
                if name in pending and parent in values:
                    values[name] = mimic["offset"] + mimic["multiplier"] * values[parent]
                    ready.add(name)
                elif parent in pending and name in values:
                    values[parent] = (values[name] - mimic["offset"]) / mimic["multiplier"]
                    ready.add(parent)
            assert ready, f"{self.name}: mimic cycle below {joint}"
            pending -= ready
        return values

    def set_joint_values(self, qpos, joint, value):
        """Write `joint` at `value`, and its coupled joints, into `qpos`."""
        values = self.driven_values(joint, value)
        for name, predicted in values.items():
            qpos[self.joints[name].address] = predicted
        return values

    def _link_frame(self, link):
        info = self.link_info[link]
        return np.asarray(info["pos"], float), np.asarray(info["quat"], float)

    def build(self, spec, pos, quat):
        """Add this object's body tree to `spec` at the world pose `(pos, quat)`."""
        bodies = {self.root_link: spec.worldbody.add_body(name=self.links[self.root_link], pos=pos, quat=quat)}
        if not self.fixed:
            bodies[self.root_link].add_freejoint(name=f"{self.name}/root")
        self._add_geoms(spec, bodies[self.root_link], self.root_link)

        parents = {j["child"]: (j["parent"], n) for n, j in self.info["joints"].items()}
        pending = [link for link in self.link_info if link != self.root_link]
        while pending:
            for link in [link for link in pending if parents[link][0] in bodies]:
                parent, joint = parents[link]
                bodies[link] = self._add_body(bodies[parent], parent, link)
                if joint in self.joint_info:
                    self._add_joint(bodies[link], link, joint)
                self._add_geoms(spec, bodies[link], link)
                pending.remove(link)

        # A follower is tied to its leader by `follower = offset + multiplier * leader`.
        for joint, info in self.joint_info.items():
            mimic = info.get("mimic")
            if mimic:
                spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name=f"{self.name}/{joint}/mimic",
                                  name1=f"{self.name}/{joint}", name2=f"{self.name}/{mimic['joint']}",
                                  data=[mimic["offset"], mimic["multiplier"]] + [0.0] * (mujoco.mjNEQDATA - 2))
        for one, two in self.info.get("excludes", []):
            spec.add_exclude(bodyname1=self.links[one], bodyname2=self.links[two])

    def _add_body(self, parent_body, parent, link):
        parent_pos, parent_quat = self._link_frame(parent)
        pos, quat = self._link_frame(link)
        return parent_body.add_body(name=self.links[link], pos=quat_to_mat(parent_quat).T @ (pos - parent_pos),
                                    quat=quat_mul(quat_conj(parent_quat), quat))

    def _add_joint(self, body, link, joint):
        info = self.joint_info[joint]
        pos, quat = self._link_frame(link)
        rot = quat_to_mat(quat)
        axis = np.asarray(info["axis"], float)
        limited = info.get("range") is not None
        body.add_joint(
            name=f"{self.name}/{joint}", type=JOINT_TYPE[info["type"]],
            pos=rot.T @ (np.asarray(info["pos"], float) - pos), axis=rot.T @ (axis / np.linalg.norm(axis)),
            limited=limited, damping=info.get("damping", 0.0), frictionloss=info.get("frictionloss", 0.0),
            stiffness=info.get("stiffness", 0.0), springref=info.get("springref", 0.0),
            **({"range": info["range"]} if limited else {}))

    def _add_geoms(self, spec, body, link):
        """Visuals (`mesh`, `rgba` or `texture`; `object` names it in `model.blend`, unused here) weigh
        nothing; collision pieces weigh their volume at the link's density, or the link declares an `inertial`."""
        info = self.link_info[link]
        if "inertial" in info:
            # A link with no collision pieces: mass, centre of mass and inertia (xx yy zz xy xz yz) declared.
            inertial = info["inertial"]
            body.explicitinertial = True
            body.mass, body.ipos = inertial["mass"], inertial["com"]
            body.fullinertia = inertial["inertia"]
        for index, entry in enumerate(info["visual"]):
            geom = body.add_geom(name=f"{self.name}/{link}/visual/{index}", type=mujoco.mjtGeom.mjGEOM_MESH,
                                 meshname=self._add_mesh(spec, link, entry["mesh"], shell=True),
                                 mass=0.0, contype=0, conaffinity=0, group=constants.VISUAL_GROUP)
            if entry.get("texture") is None:
                geom.rgba = entry["rgba"]
            else:
                geom.material = self._add_material(spec, entry)
        for index, piece in enumerate(info["collision"]):
            name = f"{self.name}/{link}/collision/{index}"
            if "mesh" in piece:
                geom = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH,
                                     meshname=self._add_mesh(spec, link, piece["mesh"]))
            else:
                size = np.asarray(piece["size"], float)
                geom = body.add_geom(name=name, type=PRIMITIVES[piece["type"]],
                                     size=np.concatenate([size, np.zeros(3 - len(size))]),
                                     pos=piece["pos"], quat=piece["quat"])
            geom.density = info["density"]
            geom.group = constants.COLLISION_GROUP
            geom.friction = [piece.get("friction", constants.GEOM_FRICTION[0]), *constants.GEOM_FRICTION[1:]]

    def _add_mesh(self, spec, link, path, shell=False):
        """One mesh asset; visual meshes are shells, so open ones stay valid."""
        name = f"{self.name}/{link}/{path.rsplit('/', 1)[-1]}"
        mesh = spec.add_mesh(name=name, file=str(self.asset_dir / path))
        if shell:
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        return name

    def _add_material(self, spec, entry):
        """A visual's textured material, shared by every object of the same asset."""
        texture = f"{self.asset_dir}/{entry['texture']}"
        name = f"{self.asset_dir}/{entry['mesh']}"
        if spec.texture(texture) is None:
            spec.add_texture(name=texture, type=mujoco.mjtTexture.mjTEXTURE_2D, file=texture)
        if spec.material(name) is None:
            material = spec.add_material(name=name, texuniform=False, rgba=entry.get("rgba") or [1, 1, 1, 1])
            material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
        return name

    def bind(self, model):
        """Look up the joints in the compiled `model`."""
        self.joints = {}
        for joint in self.joint_info:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}/{joint}")
            self.joints[joint] = JointRef(joint, jid, int(model.jnt_qposadr[jid]))
