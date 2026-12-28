#include "LikenessCaptureLibrary.h"
#include "LikenessCaptureKeys.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/SkeletalMeshComponent.h"
#include "Editor.h"
#include "Engine/Texture2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "HAL/FileManager.h"
#include "ImageCore.h"
#include "ImageUtils.h"
#include "Kismet/KismetRenderingLibrary.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/App.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/Parse.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

namespace LikenessCapture {
namespace {
using Request = Key<FString>;
using Object = TSharedPtr<FJsonObject>;
struct Texture {
    FileDigest<FString> File;
    TWeakObjectPtr<UTexture2D> Image;
};
struct Studio {
    Plan<FString> Schedule;
    KeyCache Keys;
    Object Page;
    Mode Reuse = Mode::Reject;
    TWeakObjectPtr<UWorld> World;
    TWeakObjectPtr<AActor> Person;
    TWeakObjectPtr<USceneCaptureComponent2D> Camera;
    TArray<TWeakObjectPtr<AActor>> Scenery;
    TMap<FString, Texture> Pictures;
    double Start = 0, Bound = 0, FirstFrame = 0;
    bool Live(UWorld* W) const {
        if (!W || W != World.Get() || !Person.IsValid() || Person->GetWorld() != W || !Camera.IsValid() ||
            Camera->GetWorld() != W || !Camera->IsRegistered() || !Camera->IsVisible() ||
            !IsValid(Camera->GetOwner()) || !IsValid(Camera->TextureTarget.Get()))
            return false;
        for (const auto& A : Scenery)
            if (!A.IsValid() || A->GetWorld() != W || A->IsActorBeingDestroyed())
                return false;
        return true;
    }
    void Drop() {
        Person.Reset();
        Camera.Reset();
        World.Reset();
        Scenery.Reset();
        Pictures.Reset();
        Page.Reset();
    }
};
Studio State;

bool NameOK(const FString& S) {
    if (S.IsEmpty() || S.Len() > 128)
        return false;
    for (TCHAR C : S)
        if (!FChar::IsAlnum(C) && C != TEXT('_') && C != TEXT('-'))
            return false;
    return true;
}
FString Project() {
    FString File = FPaths::ConvertRelativePathToFull(FPaths::GetProjectFilePath());
    FPaths::NormalizeFilename(File);
    return File;
}
UWorld* OwnedWorld() {
    if (!IsInGameThread() || !GEditor || GEditor->PlayWorld || !FApp::CanEverRender() ||
        !FApp::IsUnattended() || !FParse::Param(FCommandLine::Get(), TEXT("RenderOffscreen")) ||
        !Project().EndsWith(TEXT("/out/likeness/Likeness.uproject")))
        return nullptr;
    UWorld* W = GEditor->GetEditorWorldContext().World();
    return IsValid(W) && W->WorldType == EWorldType::Editor ? W : nullptr;
}
void Time(const TCHAR* Op, double Since) {
    UE_LOG(LogTemp, Display, TEXT("LIKENESS_OP %s %.9f ticket=%s"), Op, FPlatformTime::Seconds() - Since,
           *State.Schedule.Id());
}

bool Values(UMaterialInstanceDynamic* Material, const Object& Settings) {
    for (const auto& Item : Settings->Values) {
        FName Name(*Item.Key);
        if (Item.Value->Type == EJson::Array) {
            const auto& RGB = Item.Value->AsArray();
            if (RGB.Num() != 3)
                return false;
            float V[3];
            for (int32 I = 0; I < 3; ++I)
                if (!RGB[I]->TryGetNumber(V[I]) || !FMath::IsFinite(V[I]))
                    return false;
            Material->SetVectorParameterValue(Name, FLinearColor(V[0], V[1], V[2], 1));
        } else {
            float Scalar;
            if (!Item.Value->TryGetNumber(Scalar) || !FMath::IsFinite(Scalar))
                return false;
            Material->SetScalarParameterValue(Name, Scalar);
        }
    }
    return true;
}

// Changed in place and atomically replaced textures must both refresh.
bool Refresh(AActor* Person, const Object& Doc) {
    const Object *Skin, *Eyes;
    if (!Doc || !Doc->TryGetObjectField(TEXT("skin"), Skin))
        return false;
    const Object Empty = MakeShared<FJsonObject>();
    if (!Doc->TryGetObjectField(TEXT("eyes"), Eyes)) {
        if (Doc->HasField(TEXT("eyes")))
            return false;
        Eyes = &Empty;
    }
    TMap<FString, Texture> Next;
    int32 Reused = 0;
    TInlineComponentArray<USkeletalMeshComponent*> Parts(Person);
    if (Parts.IsEmpty())
        return false;
    for (USkeletalMeshComponent* Part : Parts) {
        const auto Slots = Part->GetMaterialSlotNames();
        for (int32 I = 0; I < FMath::Min(Slots.Num(), Part->GetNumMaterials()); ++I) {
            auto* Mat = Cast<UMaterialInstanceDynamic>(Part->GetMaterial(I));
            if (!Mat)
                continue;
            FString Slot = Slots[I].ToString();
            if ((Slot.StartsWith(TEXT("eyeLeft")) || Slot.StartsWith(TEXT("eyeRight"))) && !Values(Mat, *Eyes))
                return false;
            FString Group = Slot.Left(4);
            const Object* Overrides;
            if ((*Skin)->TryGetObjectField(Group, Overrides)) {
                for (const auto& Entry : (*Overrides)->Values) {
                    FString File;
                    if (!Entry.Value->TryGetString(File) || File.IsEmpty())
                        return false;
                    if (!Next.Contains(File)) {
                        const auto* Previous = State.Pictures.Find(File);
                        Texture Current = Previous ? *Previous : Texture{};
                        TArray<uint8> Data;
                        if (!Current.File.Resolve(
                                TCHAR_TO_UTF8(*File), !Current.Image.IsValid(), [&]() -> FString {
                                    if (!FFileHelper::LoadFileToArray(Data, *File) || Data.IsEmpty())
                                        return {};
                                    return LexToString(FBlake3::HashBuffer(Data.GetData(), Data.Num()));
                                }))
                            return false;
                        if (Previous &&
                            ReuseTexture(Previous->Image.IsValid(), Previous->File.Digest, Current.File.Digest))
                            ++Reused;
                        else {
                            if (Data.IsEmpty())
                                return false;
                            Current.Image = FImageUtils::ImportBufferAsTexture2D(Data);
                            if (!Current.Image.IsValid())
                                return false;
                        }
                        Next.Add(File, MoveTemp(Current));
                    }
                    Mat->SetTextureParameterValue(FName(*Entry.Key), Next.FindChecked(File).Image.Get());
                }
            }
            if (Group == TEXT("head") || Group == TEXT("body")) {
                Mat->SetScalarParameterValue(TEXT("Show Top Underwear"), 0.f);
                Mat->SetScalarParameterValue(TEXT("Use Texture Override"),
                                             (*Skin)->Values.IsEmpty() ? 0.f : 1.f);
            }
        }
    }
    State.Pictures = MoveTemp(Next);
    UE_LOG(LogTemp, Display, TEXT("LIKENESS_CAPTURE textures=%d reused=%d ticket=%s"), State.Pictures.Num(),
           Reused, *State.Schedule.Id());
    return true;
}

bool Export(const Request& R, UTextureRenderTarget2D* Target) {
    // Synchronous render target readback orders the last CaptureScene before
    // CPU access. This is wall time including the fence, not a GPU timestamp.
    FImage Image;
    double T = FPlatformTime::Seconds();
    bool Read = FImageUtils::GetRenderTargetImage(Target, Image);
    Time(TEXT("studio.readback"), T);
    if (!Read || Image.SizeX != R.Width || Image.SizeY != R.Height || Image.NumSlices != 1 ||
        Image.Format != ERawImageFormat::BGRA8)
        return false;
    T = FPlatformTime::Seconds();
    TArray64<uint8> PNG;
    if (!FImageUtils::CompressImage(PNG, TEXT("png"), Image) || PNG.IsEmpty())
        return false;
    FString Dir = FPaths::ConvertRelativePathToFull(FPaths::GetPath(R.Project), TEXT("../../characters"));
    FString File = FPaths::Combine(Dir, R.Person, TEXT("look"), TEXT("render_") + R.View + TEXT(".png"));
    FString Temp = File + TEXT(".") + FGuid::NewGuid().ToString() + TEXT(".part");
    const bool OK = FFileHelper::SaveArrayToFile(PNG, *Temp) && IFileManager::Get().Move(*File, *Temp, true);
    if (!OK)
        IFileManager::Get().Delete(*Temp);
    Time(TEXT("studio.export"), T);
    return OK;
}
} // namespace
} // namespace LikenessCapture

int32 ULikenessCaptureLibrary::BeginView(const FString& Ticket, const FString& Session,
                                         const FString& Character, const FString& Revision, const FString& View,
                                         const FString& Payload, int32 Width, int32 Height, int32 Wait,
                                         bool CanRepose, bool bForceCold) {
    using namespace LikenessCapture;
    const double Started = FPlatformTime::Seconds();
    auto W = OwnedWorld();
    if (!W || !NameOK(Ticket) || !NameOK(Session) || !NameOK(Character) || !NameOK(View) ||
        Revision.IsEmpty() || Payload.IsEmpty() || !State.Schedule.Available(Ticket))
        return 0;
    Request Next{Project(), Session, Character, Revision, {}, View, {}, Width, Height, Wait, CanRepose};
    if (bForceCold) {
        State.Schedule.Fail();
        State.Drop();
        State.Keys.Files.Reset();
    }
    TSharedPtr<FJsonObject> Doc;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Payload), Doc) || !Doc ||
        !State.Keys.Build(Next, *Doc)) {
        State.Schedule.Fail();
        State.Drop();
        State.Keys.Files.Reset();
        return 0;
    }
    auto Result = State.Schedule.Begin(Next, State.Live(W), Ticket, bForceCold);
    if (Result == Mode::Reject)
        return 0;
    State.Start = Started;
    if (Result == Mode::Rig) {
        // These are exclusively the environment actors recorded by BindView.
        // Never sweep a map for actors, or destroy the retained person.
        for (const auto& A : State.Scenery)
            if (!A.IsValid() || !A->Destroy()) {
                Result = Mode::Cold;
                break;
            }
        State.Scenery.Reset();
    }
    if (Result == Mode::Cold)
        State.Drop();
    State.Page = Doc;
    State.Reuse = Result;
    return int32(Result);
}

AActor* ULikenessCaptureLibrary::RetainedPerson(const FString& Ticket) {
    using namespace LikenessCapture;
    if (!IsInGameThread() || !State.Schedule.Owns(Ticket) || !State.Schedule.Pending() ||
        !State.Live(OwnedWorld()))
        return nullptr;
    return State.Person.Get();
}

UTextureRenderTarget2D* ULikenessCaptureLibrary::RetainedSheet(const FString& Ticket) {
    using namespace LikenessCapture;
    if (!RetainedPerson(Ticket))
        return nullptr;
    auto* Target = State.Camera->TextureTarget.Get();
    const auto& R = State.Schedule.Request();
    return Target->SizeX == R.Width && Target->SizeY == R.Height && Target->RenderTargetFormat == RTF_RGBA8_SRGB
               ? Target
               : nullptr;
}

bool ULikenessCaptureLibrary::BindView(const FString& Ticket, AActor* Person, USceneCaptureComponent2D* Camera,
                                       const TArray<AActor*>& Scenery) {
    using namespace LikenessCapture;
    if (!IsInGameThread() || !State.Schedule.Owns(Ticket) || !State.Schedule.Pending())
        return false;
    UWorld* W = OwnedWorld();
    const auto& R = State.Schedule.Request();
    auto Fail = [&]() {
        ForgetView(Ticket);
        return false;
    };
    if (!W || !IsValid(Person) || Person->GetWorld() != W || !IsValid(Camera) || !Camera->IsRegistered() ||
        Camera->GetWorld() != W || !IsValid(Camera->GetOwner()) || Camera->GetOwner() == Person ||
        Camera->bCaptureEveryFrame || Camera->bCaptureOnMovement || !Camera->bAlwaysPersistRenderingState ||
        Camera->CaptureSource != SCS_FinalColorLDR)
        return Fail();
    auto* Target = Camera->TextureTarget.Get();
    if (!IsValid(Target) || Target->SizeX != R.Width || Target->SizeY != R.Height ||
        Target->RenderTargetFormat != RTF_RGBA8_SRGB)
        return Fail();
    if (State.Reuse != Mode::Cold) {
        if (!State.Live(W) || State.Person.Get() != Person || Camera->GetOwner() == State.Camera->GetOwner() ||
            !State.Camera->GetOwner()->Destroy())
            return Fail();
    }
    if (State.Reuse == Mode::Scene) {
        if (!Scenery.IsEmpty())
            return Fail();
    } else {
        if (Scenery.IsEmpty())
            return Fail();
        for (auto* A : Scenery) {
            if (!IsValid(A) || A->GetWorld() != W || A == Person || A == Camera->GetOwner())
                return Fail();
            State.Scenery.AddUnique(A);
        }
    }
    State.World = W;
    State.Person = Person;
    State.Camera = Camera;
    auto Start = FPlatformTime::Seconds();
    if (!Refresh(Person, State.Page))
        return Fail();
    Time(TEXT("studio.materials"), Start);
    // Never reuse the capture component. Its temporal view state belongs to
    // the previous view, even when only an eye parameter changed.
    UKismetRenderingLibrary::ClearRenderTarget2D(W, Target, FLinearColor::Black);
    Camera->bCameraCutThisFrame = true;
    State.Bound = FPlatformTime::Seconds();
    Time(TEXT("studio.setup"), State.Start);
    return State.Schedule.Bind();
}

int32 ULikenessCaptureLibrary::TickView(const FString& Ticket, int32 Index) {
    using namespace LikenessCapture;
    if (!IsInGameThread() || !State.Schedule.Owns(Ticket))
        return -1;
    auto Fail = [&]() {
        ForgetView(Ticket);
        return -1;
    };
    if (!State.Live(OwnedWorld()) || !State.Camera->TextureTarget->GetResource())
        return Fail();
    Action Next = State.Schedule.Tick(Index);
    if (Next == Action::Fail)
        return Fail();
    if (Next == Action::Idle)
        return 0;
    if (State.Schedule.Frames == 1) {
        Time(TEXT("studio.warmup"), State.Bound);
        State.FirstFrame = FPlatformTime::Seconds();
    }
    auto Start = FPlatformTime::Seconds();
    State.Camera->CaptureScene();
    UE_LOG(LogTemp, Display, TEXT("LIKENESS_OP studio.submit %.9f ticket=%s tick=%d view=%s"),
           FPlatformTime::Seconds() - Start, *Ticket, Index, *State.Schedule.Request().View);
    if (Next == Action::Capture)
        return 0;
    Time(TEXT("studio.capture"), State.FirstFrame);
    const auto& R = State.Schedule.Request();
    if (!State.Schedule.Finish(LikenessCapture::Export(R, State.Camera->TextureTarget.Get())))
        return Fail();
    UE_LOG(LogTemp, Display, TEXT("LIKENESS_CAPTURE view=%s mode=%d frames=%d width=%d height=%d ticket=%s"),
           *R.View, int32(State.Reuse), State.Schedule.Frames, R.Width, R.Height, *Ticket);
    Time(TEXT("studio.view"), State.Start);
    return 1;
}

void ULikenessCaptureLibrary::ForgetView(const FString& Ticket) {
    using namespace LikenessCapture;
    if (IsInGameThread() && State.Schedule.Cancel(Ticket))
        State.Drop();
}
