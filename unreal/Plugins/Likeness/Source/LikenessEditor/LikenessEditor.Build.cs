using UnrealBuildTool;

public class LikenessEditor : ModuleRules
{
    public LikenessEditor(ReadOnlyTargetRules target) : base(target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine", "GeometryFramework" });
        PrivateDependencyModuleNames.AddRange(new[] {
            "UnrealEd", "GeometryCore", "Json", "ImageCore", "MetaHumanCharacterEditor",
            "MetaHumanIdentity", "MetaHumanCoreTechLib"
        });
    }
}
