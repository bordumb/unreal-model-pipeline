#pragma once
#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "LikenessNativeLibrary.generated.h"

class UDynamicMesh;

UCLASS()
class LIKENESSEDITOR_API ULikenessNativeLibrary : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    /** JSON curve name -> pixel coordinates. An empty string indicates an I/O failure. */
    UFUNCTION(BlueprintCallable, Category="Likeness")
    static FString TrackImage(const FString& File);

    /** Edit only a transient copy of the exported mesh. Retain UVs and skin material. */
    UFUNCTION(BlueprintCallable, Category="Likeness")
    static bool PrepareHead(UDynamicMesh* Target, const TArray<float>& Positions, int32 SkinVertices);

    /** Fail on a noncompact mesh, to avoid silently renumbering correspondence IDs. */
    UFUNCTION(BlueprintCallable, Category="Likeness")
    static TArray<float> ReadPositions(UDynamicMesh* Target);
};
