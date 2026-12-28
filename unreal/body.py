"""Gives the character the measurements and the stock skin of its recipe.json, and the face of one of Epic's presets. Started by src/likeness/shape/wear.py.

shape/body.bin are the points of the body. shape/preset.bin says where that preset's head stands on this body: a smaller person's head sits lower than on the body models/heads were read from.
"""
import unreal

import job, metahuman


def main():
    ask, m, who = metahuman.recipe()["body"], metahuman.maker(), metahuman.character(new=True)
    every = list(m.get_body_constraints(character=who))
    called = lambda one: str(one.name).lower().replace(" ", "_")
    for one in every:
        one.is_active = called(one) in ask
        if one.is_active:
            one.target_measurement = float(ask[called(one)])
    unknown = set(ask) - {called(one) for one in every}
    if unknown:
        raise RuntimeError(f"recipe.json asks for measurements MetaHuman does not know: {sorted(unknown)}")
    m.set_body_constraints(character=who, body_constraints=every)
    m.commit_body_state(character=who)
    preset = metahuman.opened(unreal.load_asset(metahuman.PRESETS + job.word("PRESET")))
    m.set_face_model_coefficients(character=who, coefficients=list(m.get_face_model_coefficients(character=preset)))
    m.remove_object_to_edit(character=preset)
    m.commit_face_state(character=who)
    job.home("shape/preset.bin").write_bytes(metahuman.points(metahuman.exported(who)).tobytes())
    job.home("shape/body.bin").write_bytes(metahuman.points(metahuman.exported(who, "Body")).tobytes())
    skin = metahuman.recipe().get("skin", {})                       # after the face: a skin chosen first moves the next face that is set by a millimetre
    look, one = unreal.MetaHumanCharacterSkinSettings(), unreal.MetaHumanCharacterSkinProperties()
    one.u, one.v, one.face_texture_index, one.roughness = float(skin.get("u", 0.1)), float(skin.get("v", 0.2)), int(skin.get("number", 0)), float(skin.get("roughness", 1.0))
    look.skin = one
    m.commit_skin_settings(character=who, skin_settings=look)
    unreal.EditorAssetLibrary.save_loaded_asset(who, only_if_is_dirty=False)
    job.done()


if __name__ == "__main__":
    main()
