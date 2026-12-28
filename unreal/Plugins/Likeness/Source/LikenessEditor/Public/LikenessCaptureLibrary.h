#pragma once
#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "LikenessCaptureLibrary.generated.h"

class USceneCaptureComponent2D;
class UTextureRenderTarget2D;

/** Game-thread only, for an owned, unattended offscreen studio project. */
UCLASS()
class LIKENESSEDITOR_API ULikenessCaptureLibrary : public UBlueprintFunctionLibrary {
    GENERATED_BODY()
  public:
    /** 0 reject, 1 rebuild everything, 2 retain posed actor, 3 retain scenery as well. */
    UFUNCTION(BlueprintCallable, Category = "Likeness")
    static int32 BeginView(const FString& Ticket, const FString& Session, const FString& Character,
                           const FString& Revision, const FString& View, const FString& Payload, int32 Width,
                           int32 Height, int32 Wait, bool CanRepose, bool bForceCold);

    UFUNCTION(BlueprintCallable, Category = "Likeness")
    static AActor* RetainedPerson(const FString& Ticket);

    UFUNCTION(BlueprintCallable, Category = "Likeness")
    static UTextureRenderTarget2D* RetainedSheet(const FString& Ticket);

    /** Scenery contains only actors spawned by the caller for this scene, excluding camera and person. */
    UFUNCTION(BlueprintCallable, Category = "Likeness")
    static bool BindView(const FString& Ticket, AActor* Person, USceneCaptureComponent2D* Camera,
                         const TArray<AActor*>& Scenery);

    /** -1 failed, 0 keep ticking, 1 final PNG is available. */
    UFUNCTION(BlueprintCallable, Category = "Likeness")
    static int32 TickView(const FString& Ticket, int32 Index);

    UFUNCTION(BlueprintCallable, Category = "Likeness")
    static void ForgetView(const FString& Ticket);
};
