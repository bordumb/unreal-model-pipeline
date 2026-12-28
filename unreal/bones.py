"""Writes the character's skeleton, and once for everybody which bone moves which point.  Started by src/likeness/shape/pose.py

shape/bones.json: {"Head": [{name, parent, at}], "Body": [...]}. models/heads/weights_<head|body>.bin: for every point 12 pairs of bone number and share, as floats; the same for all MetaHumans.
"""
import array, json

import unreal

import job, metahuman

Bones, MANY = unreal.GeometryScript_BoneWeights, 12


def main():
    who, page = metahuman.character(), {}
    for part in ("Head", "Body"):
        mesh = metahuman.exported(who, part)
        got = Bones.get_all_bones_info(mesh)
        info = got[-1] if isinstance(got, tuple) else got
        page[part] = [{"name": str(one.name), "parent": one.parent_index, "at": [getattr(one.world_transform.translation, k) for k in "xyz"]} for one in info]
        file = job.ROOT / f"models/heads/weights_{part.lower()}.bin"
        if not file.exists():
            out = array.array("f")
            for i in range(mesh.get_vertex_count()):
                got = Bones.get_vertex_bone_weights(mesh, i)
                row = sorted(((w.weight, w.bone_index) for w in next(g for g in got if hasattr(g, "__len__") and not isinstance(g, str))), reverse=True)[:MANY]
                for weight, bone in row + [(0.0, 0)] * (MANY - len(row)):
                    out.extend((bone, weight))
            file.write_bytes(out.tobytes())
        job.say(part, len(page[part]), "bones")
    job.home("shape/bones.json").write_text(json.dumps(page))
    job.done()


if __name__ == "__main__":
    main()
