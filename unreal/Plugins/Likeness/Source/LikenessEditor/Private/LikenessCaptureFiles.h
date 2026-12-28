#pragma once
#if defined(__APPLE__)
#include <sys/mount.h>
#include <sys/stat.h>
#include <cstring>
#include <cstdint>
#endif

// The file identity fast path is deliberately limited to local APFS. Other
// filesystems still use the content key, with a fresh read on every lookup.
namespace LikenessCapture {
struct FileIdentity {
#if defined(__APPLE__)
    dev_t Device{};
    ino_t Inode{};
    off_t Size{};
    uint32_t Generation{};
    timespec Birth{}, Modified{}, Changed{};
    static bool Same(const timespec& A, const timespec& B) {
        return A.tv_sec == B.tv_sec && A.tv_nsec == B.tv_nsec;
    }
#endif
    bool Cacheable = false;
    bool Inspect(const char* Path) {
#if defined(__APPLE__)
        struct stat Info {};
        if (!Path || ::lstat(Path, &Info) != 0 || !S_ISREG(Info.st_mode) || Info.st_size <= 0)
            return false;
        Device = Info.st_dev;
        Inode = Info.st_ino;
        Size = Info.st_size;
        Generation = Info.st_gen;
        Birth = Info.st_birthtimespec;
        Modified = Info.st_mtimespec;
        Changed = Info.st_ctimespec;
        struct statfs Volume {};
        Cacheable = ::statfs(Path, &Volume) == 0 && (Volume.f_flags & MNT_LOCAL) &&
                    std::strcmp(Volume.f_fstypename, "apfs") == 0;
#else
        (void)Path;
#endif
        return true;
    }
    bool Equals(const FileIdentity& B) const {
#if defined(__APPLE__)
        return Device == B.Device && Inode == B.Inode && Size == B.Size && Generation == B.Generation &&
               Same(Birth, B.Birth) && Same(Modified, B.Modified) && Same(Changed, B.Changed);
#else
        (void)B;
        return true;
#endif
    }
};

template <class String> struct FileDigest {
    FileIdentity Identity;
    String Digest{};
    // The caller supplies the actual byte reader and digest implementation.
    // An atomic replacement or in-place edit during a read rejects that view.
    template <class Read> bool Resolve(const char* Path, bool Force, Read ReadDigest) {
        FileIdentity Before, After;
        if (!Before.Inspect(Path))
            return false;
        if (!Force && Identity.Cacheable && Before.Cacheable && Before.Equals(Identity) && Digest != String{})
            return true;
        String Value = ReadDigest();
        if (Value == String{} || !After.Inspect(Path) || !Before.Equals(After))
            return false;
        Identity = After;
        Digest = Value;
        return true;
    }
};
} // namespace LikenessCapture
