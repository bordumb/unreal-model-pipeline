#pragma once
#include "CoreMinimal.h"
#include "LikenessCaptureFiles.h"
#include "LikenessCapturePlan.h"
#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "HAL/FileManager.h"
#include "Hash/Blake3.h"
#include "Serialization/Archive.h"
#include "Misc/Paths.h"

namespace LikenessCapture {
// Canonical, length-delimited keys. A material schema retains the parameter
// names and value types but not the map paths, RGB values or scalar levels.
struct DigestBuilder {
    FBlake3 Hash;
    template <class T> void Number(const T& V) { Hash.Update(&V, sizeof(V)); }
    void Text(const FString& V) {
        Number(V.Len());
        Hash.Update(*V, uint64(V.Len()) * sizeof(TCHAR));
    }
    void Field(const FJsonObject& Doc, const FString& Name, bool Schema = false) {
        Text(Name);
        Value(Doc.Values.FindRef(Name), Schema);
    }
    void Value(const TSharedPtr<FJsonValue>& V, bool Schema) {
        if (!V) {
            Number(int32(-1));
            return;
        }
        Number(int32(V->Type));
        switch (V->Type) {
        case EJson::Object: {
            const auto& Doc = *V->AsObject();
            TArray<FString> Names;
            Doc.Values.GetKeys(Names);
            Names.Sort();
            Number(Names.Num());
            for (const auto& Name : Names)
                Field(Doc, Name, Schema);
            break;
        }
        case EJson::Array:
            Number(V->AsArray().Num());
            for (const auto& Member : V->AsArray())
                Value(Member, Schema);
            break;
        case EJson::Number:
            if (!Schema)
                Number(V->AsNumber());
            break;
        case EJson::Boolean:
            if (!Schema)
                Number(V->AsBool());
            break;
        case EJson::String:
            if (!Schema)
                Text(V->AsString());
            break;
        default:
            break;
        }
    }
    FString Final() const { return LexToString(Hash.Finalize()); }
};

struct KeyCache {
    TMap<FString, FileDigest<FString>> Files;
    FString Owner, Project, Character, Revision;
    bool File(const FString& Name, DigestBuilder& Out) {
        auto& Entry = Files.FindOrAdd(Name);
        if (!Entry.Resolve(TCHAR_TO_UTF8(*Name), false, [&]() -> FString {
                auto Ar = TUniquePtr<FArchive>(IFileManager::Get().CreateFileReader(*Name));
                if (!Ar || Ar->TotalSize() <= 0)
                    return {};
                TArray<uint8> Bytes;
                const int64 Total = Ar->TotalSize();
                Bytes.SetNumUninitialized(int32(FMath::Min<int64>(Total, 1024 * 1024)));
                FBlake3 Hash;
                for (int64 Done = 0; Done < Total;) {
                    const int64 N = FMath::Min<int64>(Bytes.Num(), Total - Done);
                    Ar->Serialize(Bytes.GetData(), N);
                    if (Ar->IsError())
                        return {};
                    Hash.Update(Bytes.GetData(), N);
                    Done += N;
                }
                if (!Ar->Close())
                    return {};
                return LexToString(Hash.Finalize());
            }))
            return false;
        Out.Text(Name);
        Out.Text(Entry.Digest);
        return true;
    }
    bool Build(Key<FString>& R, const FJsonObject& Page) {
        if (Owner != R.Session || Project != R.Project || Character != R.Person || Revision != R.Revision ||
            Files.Num() > 8192) {
            Files.Reset();
            Owner = R.Session;
            Project = R.Project;
            Character = R.Person;
            Revision = R.Revision;
        }
        auto& Manager = IFileManager::Get();
        const FString Base =
            FPaths::Combine(FPaths::ConvertRelativePathToFull(FPaths::ProjectContentDir()), R.Person);
        if (!Manager.FileExists(*FPaths::Combine(Base, TEXT("Person.uasset"))))
            return false;
        TArray<FString> Paths;
        auto Append = [&](const FString& Dir, const TCHAR* Pattern) {
            TArray<FString> Found;
            Manager.FindFiles(Found, *FPaths::Combine(Dir, Pattern), true, false);
            for (const FString& Name : Found)
                Paths.Add(FPaths::Combine(Dir, Name));
        };
        Append(Base, TEXT("Person.*"));
        Append(FPaths::Combine(Base, TEXT("Mesh")), TEXT("Person_*.*"));
        Manager.FindFilesRecursive(Paths, *FPaths::Combine(Base, TEXT("Hair")), TEXT("*"), true, false, false);
        Paths.Sort();
        DigestBuilder Rig;
        Rig.Text(R.Revision);
        bool PersonFound = false;
        for (const FString& Path : Paths) {
            if (!File(Path, Rig))
                return false;
            PersonFound |= Path == FPaths::Combine(Base, TEXT("Person.uasset"));
        }
        if (!PersonFound)
            return false;
        R.Revision = Rig.Final();
        DigestBuilder Layout;
        Layout.Field(Page, TEXT("skin"), true);
        Layout.Field(Page, TEXT("eyes"), true);
        R.Layout = Layout.Final();
        const TSharedPtr<FJsonObject>*Views, *View, *Wall;
        FString Path;
        if (!Page.TryGetObjectField(TEXT("views"), Views) || !(*Views)->TryGetObjectField(R.View, View) ||
            !(*View)->TryGetObjectField(TEXT("wall"), Wall) ||
            !(*Wall)->TryGetStringField(TEXT("picture"), Path))
            return false;
        DigestBuilder Scene;
        Scene.Field(**Views, R.View);
        // Both the legacy and opt-in paths select the mesh by view and
        // apply the job-level hairlook to that mesh.
        Scene.Field(Page, TEXT("hair"));
        Scene.Field(Page, TEXT("hairlook"));
        if (!File(Path, Scene))
            return false;
        const auto Mask = (*View)->Values.FindRef(TEXT("mask"));
        if (Mask && Mask->Type == EJson::String && !Mask->AsString().IsEmpty() &&
            !File(Mask->AsString(), Scene))
            return false;
        R.Scene = Scene.Final();
        return true;
    }
};
} // namespace LikenessCapture
