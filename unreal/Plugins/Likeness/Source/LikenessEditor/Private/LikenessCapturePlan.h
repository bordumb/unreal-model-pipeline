#pragma once

// Shared by the editor and the standalone scheduling test. All operations
// happen on the game thread. Completion means the frame was actually published.
namespace LikenessCapture {
// Matching names alone is never evidence of matching bytes.
template <class String> bool ReuseTexture(bool Live, const String& PriorDigest, const String& NewDigest) {
    return Live && PriorDigest != String{} && PriorDigest == NewDigest;
}
enum class Mode { Reject, Cold, Rig, Scene };
enum class Action { Fail, Idle, Capture, CaptureAndRead };
template <class String> struct Key {
    String Project, Session, Person, Revision, Layout, View, Scene;
    int Width, Height, Wait;
    bool CanRepose;
    bool SameRig(const Key& B) const {
        return Project == B.Project && Session == B.Session && Person == B.Person && Revision == B.Revision &&
               Layout == B.Layout;
    }
    bool SameScene(const Key& B) const {
        return View == B.View && Scene == B.Scene && Width == B.Width && Height == B.Height;
    }
};

template <class String> class Plan {
    enum class Phase { Empty, Setup, Ready, Reading, Complete };
    Phase Status = Phase::Empty;
    Key<String> Current{};
    int Expected = 0;
    String Ticket{};

  public:
    int Frames = 0;
    bool Valid() const { return Status == Phase::Complete; }
    bool Pending() const { return Status == Phase::Setup; }
    const Key<String>& Request() const { return Current; }
    void Fail() { Status = Phase::Empty; }
    const String& Id() const { return Ticket; }
    bool Owns(const String& Value) const { return Ticket != String{} && Ticket == Value; }
    bool Cancel(const String& Value) {
        if (!Owns(Value))
            return false;
        Fail();
        return true;
    }
    bool Available(const String& Value) const {
        return Value != String{} && !Owns(Value) && (Status == Phase::Empty || Valid());
    }
    Mode Begin(const Key<String>& Next, bool Live, const String& Value, bool ForceCold = false) {
        if (!Available(Value))
            return Mode::Reject;
        if (Next.Width < 1 || Next.Height < 1 || Next.Width > 16384 || Next.Height > 16384 || Next.Wait < 4 ||
            Next.Wait > 1000000)
            return Mode::Reject;
        Mode Result = Mode::Cold;
        if (!ForceCold && Live && Valid() && Next.SameRig(Current)) {
            if (Next.SameScene(Current) && Next.CanRepose == Current.CanRepose)
                Result = Mode::Scene;
            else if ((Next.View == Current.View && Next.CanRepose == Current.CanRepose) ||
                     (Next.CanRepose && Current.CanRepose))
                Result = Mode::Rig;
        }
        Ticket = Value;
        Current = Next;
        Expected = 1;
        Frames = 0;
        Status = Phase::Setup;
        return Result;
    }
    bool Bind() {
        if (!Pending()) {
            Fail();
            return false;
        }
        Status = Phase::Ready;
        return true;
    }
    Action Tick(int Index) {
        if (Status != Phase::Ready || Index != Expected) {
            Fail();
            return Action::Fail;
        }
        ++Expected;
        if (Index <= 3)
            return Action::Idle;
        ++Frames;
        if (Index < Current.Wait)
            return Action::Capture;
        Status = Phase::Reading;
        return Action::CaptureAndRead;
    }
    bool Finish(bool Published) {
        if (Status != Phase::Reading || !Published || Frames != Current.Wait - 3) {
            Fail();
            return false;
        }
        Status = Phase::Complete;
        return true;
    }
};
} // namespace LikenessCapture
