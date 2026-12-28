#include "LikenessNativeLibrary.h"
#include "Editor.h"
#include "MetaHumanConformTargetParams.h"
#include "MetaHumanCharacterEditorSubsystem.h"
#include "PromotedFrameUtils.h"
#include "DynamicMesh/DynamicMesh3.h"
#include "DynamicMesh/DynamicMeshAttributeSet.h"
#include "UDynamicMesh.h"
#include "Serialization/JsonWriter.h"
#include "Modules/ModuleManager.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, LikenessEditor)
using namespace UE::Geometry;

namespace {
struct FOperationTimer {
    const TCHAR* Op;
    double Start=FPlatformTime::Seconds();
    ~FOperationTimer(){
        UE_LOG(LogTemp,Display,TEXT("LIKENESS_OP %s %.9f"),Op,FPlatformTime::Seconds()-Start);
    }
};
}

FString ULikenessNativeLibrary::TrackImage(const FString& File)
{
    FOperationTimer Timer{TEXT("tracker")};
    if(!IsInGameThread() || !GEditor) return {};
    auto* Subsystem=GEditor->GetEditorSubsystem<UMetaHumanCharacterEditorSubsystem>();
    FIntPoint Size;
    TArray<FColor> Pixels;
    if(!Subsystem || !UPromotedFrameUtils::GetPromotedFrameAsPixelArrayFromDisk(File,Size,Pixels)
        || Size.X<=0 || Size.Y<=0 || int64(Size.X)*Size.Y!=Pixels.Num()) return {};
    TMap<FString,FTrackingPoints> Lines;
    if(!Subsystem->TrackFaceLandmarksFromImage(Pixels,Size.X,Size.Y,Lines)) return TEXT("{}");
    TArray<FString> Keys;
    Lines.GetKeys(Keys);
    Keys.Sort();
    FString Result;
    auto Writer=TJsonWriterFactory<TCHAR,TCondensedJsonPrintPolicy<TCHAR>>::Create(&Result);
    Writer->WriteObjectStart();
    for(const FString& Name:Keys) {
        Writer->WriteArrayStart(Name);
        for(const auto& Point:Lines.FindChecked(Name).TrackingPoints) {
            if(!FMath::IsFinite(Point.X) || !FMath::IsFinite(Point.Y)) return {};
            Writer->WriteArrayStart();
            Writer->WriteValue(Point.X);
            Writer->WriteValue(Point.Y);
            Writer->WriteArrayEnd();
        }
        Writer->WriteArrayEnd();
    }
    Writer->WriteObjectEnd();
    if(!Writer->Close()) return {};
    return Result;
}

bool ULikenessNativeLibrary::PrepareHead(UDynamicMesh* Target,const TArray<float>& Positions,int32 SkinVertices)
{
    FOperationTimer Timer{TEXT("head_target")};
    if(!IsInGameThread() || !Target || SkinVertices<=0 || int64(SkinVertices)*3>Positions.Num()) return false;
    for(float Value:Positions) if(!FMath::IsFinite(Value)) return false;
    FDynamicMesh3 Copy;
    Target->ProcessMesh([&](const FDynamicMesh3& Mesh){ Copy=Mesh; });
    if(!Copy.HasAttributes() || !Copy.Attributes()->HasMaterialID() ||
       Copy.VertexCount()<SkinVertices || Copy.MaxVertexID()!=Copy.VertexCount()) return false;
    const auto* Materials=Copy.Attributes()->GetMaterialID();
    TArray<int32> Remove;
    for(int32 Triangle:Copy.TriangleIndicesItr()) {
        if(Materials->GetValue(Triangle)!=0) Remove.Add(Triangle);
    }
    for(int32 Triangle:Remove) {
        if(Copy.RemoveTriangle(Triangle,true,false)!=EMeshResult::Ok) return false;
    }
    if(Copy.VertexCount()!=SkinVertices) return false;
    for(int32 I=0;I<SkinVertices;I++){
        if(!Copy.IsVertex(I)) return false;
        Copy.SetVertex(I,FVector3d(Positions[I*3],Positions[I*3+1],Positions[I*3+2]));
    }
    Copy.CompactInPlace();
    Target->SetMesh(MoveTemp(Copy));
    return true;
}

TArray<float> ULikenessNativeLibrary::ReadPositions(UDynamicMesh* Target)
{
    FOperationTimer Timer{TEXT("read_positions")};
    TArray<float> Out;
    if(!Target || !IsInGameThread()) return Out;
    Target->ProcessMesh([&](const FDynamicMesh3& Mesh){
        if(Mesh.MaxVertexID()!=Mesh.VertexCount()) return;
        Out.Reserve(Mesh.VertexCount()*3);
        for(int32 I=0;I<Mesh.VertexCount();I++){
            const FVector3d P=Mesh.GetVertex(I);
            Out.Add(float(P.X)); Out.Add(float(P.Y)); Out.Add(float(P.Z));
        }
    });
    return Out;
}
