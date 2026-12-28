"""Draws a material's graph by script. A join that Unreal refuses stops the run: a loose wire would only show as a wrong picture."""
import unreal

import job

EDIT = unreal.MaterialEditingLibrary


class Graph:
    def __init__(self, name, **settings):
        self.material = job.asset(name, unreal.Material, unreal.MaterialFactoryNew())
        for key, value in settings.items():
            self.material.set_editor_property(key, value)
        self.count = 0

    def node(self, kind, **settings):
        """node("ScalarParameter", parameter_name="Strength", default_value=1.0)"""
        made = EDIT.create_material_expression(self.material, getattr(unreal, f"MaterialExpression{kind}"), -1600 + 260 * (self.count // 12), 130 * (self.count % 12))
        self.count += 1
        for key, value in settings.items():
            made.set_editor_property(key, value)
        return made

    def number(self, name, usual):
        return self.node("ScalarParameter", parameter_name=name, default_value=usual)

    def join(self, start, output, end, entry):
        """entry as it is written on the node, with or without its spaces."""
        names = [str(n) for n in EDIT.get_material_expression_input_names(end)]
        for name in [entry, *[n for n in names if n.replace(" ", "").lower() == entry.replace(" ", "").lower()]]:
            if EDIT.connect_material_expressions(start, output, end, name):
                return
        raise RuntimeError(f"no wire from {start.get_name()}.{output} to {end.get_name()}.{entry}; it has {names}")

    def ends(self, start, output, where):
        if not EDIT.connect_material_property(start, output, getattr(unreal.MaterialProperty, where)):
            raise RuntimeError(f"no wire from {start.get_name()}.{output} to {where}")

    def custom(self, code, gives, takes, more=(), title="ours"):
        """A node with our own shader code. gives: "float3". takes: {"Dry": (node, "RGB")}. more: [("Film", "float")] are its further outputs."""
        kinds = {"float": "CMOT_FLOAT1", "float2": "CMOT_FLOAT2", "float3": "CMOT_FLOAT3", "float4": "CMOT_FLOAT4"}
        inputs, outputs = [], []
        for name in takes:
            one = unreal.CustomInput()
            one.set_editor_property("input_name", name)
            inputs.append(one)
        for name, kind in more:
            one = unreal.CustomOutput()
            one.set_editor_property("output_name", name)
            one.set_editor_property("output_type", getattr(unreal.CustomMaterialOutputType, kinds[kind]))
            outputs.append(one)
        made = self.node("Custom", code=code, output_type=getattr(unreal.CustomMaterialOutputType, kinds[gives]), description=title, inputs=inputs, additional_outputs=outputs)
        for name, (start, output) in takes.items():
            self.join(start, output, made, name)
        return made

    def finish(self):
        """Compiles it, and says what Unreal's shader compiler thinks of it."""
        EDIT.layout_material_expressions(self.material)
        wrong = [str(line) for line in EDIT.recompile_material(self.material)]
        unreal.EditorAssetLibrary.save_loaded_asset(self.material)
        if wrong:
            raise RuntimeError(f"{self.material.get_name()} does not compile: {' | '.join(wrong)[:1500]}")
        return self.material


def child(name, parent, numbers=(), textures=(), colours=()):
    """The same material with other numbers and pictures."""
    made = job.asset(name, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    EDIT.set_material_instance_parent(made, parent)
    for key, value in dict(numbers).items():
        EDIT.set_material_instance_scalar_parameter_value(made, key, value)
    for key, value in dict(textures).items():
        EDIT.set_material_instance_texture_parameter_value(made, key, value)
    for key, value in dict(colours).items():
        EDIT.set_material_instance_vector_parameter_value(made, key, value)
    EDIT.update_material_instance(made)
    unreal.EditorAssetLibrary.save_loaded_asset(made)
    return made
