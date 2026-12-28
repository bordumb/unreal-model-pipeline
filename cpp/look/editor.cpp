// Run the upstream Python helper as the only owner of the editor and its queue.
#include "editor.hpp"
#include "core/trace.hpp"
#include <spawn.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
extern char **environ;

namespace feedback {
namespace {
struct Streams {
    posix_spawn_file_actions_t actions;
    Streams() { require(!posix_spawn_file_actions_init(&actions), "cannot prepare helper streams"); }
    ~Streams() { posix_spawn_file_actions_destroy(&actions); }
};
pid_t launch(const StageContext &ctx, const Path &folder, bool fresh) {
    string helper = "src/likeness/ue.py";
    require(fs::is_regular_file(helper) && !fs::is_symlink(helper), "missing editor helper");
    const char *selected = std::getenv("LIKENESS_PYTHON");
    string exe = selected ? selected : ".venv_mica/bin/python", arg = "-B", name = "studio", who = ctx.id;
    string cold = "FRESH=1";
    char *args[] = {exe.data(),  arg.data(), helper.data(),
                    name.data(), who.data(), fresh ? cold.data() : nullptr,
                    nullptr};
    // Keep the original helper events, but don't mix a second PID into the
    // sealed worker stream. Import only validated intervals after waitpid.
    auto trace = folder / "trace";
    require(fs::create_directory(trace), "cannot prepare capture counters");
    string location = "LIKENESS_TRACE=" + trace.string();
    std::vector<char *> env;
    for (auto p = environ; *p; ++p)
        if (!std::string_view(*p).starts_with("LIKENESS_TRACE="))
            env.push_back(*p);
    env.push_back(location.data());
    env.push_back(nullptr);
    Streams io;
    auto log = folder / "helper.log";
    require(!posix_spawn_file_actions_addopen(&io.actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0) &&
                !posix_spawn_file_actions_addopen(&io.actions, STDOUT_FILENO, log.c_str(),
                                                  O_WRONLY | O_CREAT | O_EXCL, 0600) &&
                !posix_spawn_file_actions_adddup2(&io.actions, STDOUT_FILENO, STDERR_FILENO),
            "cannot open capture log");
    pid_t pid = 0;
    require(!posix_spawnp(&pid, exe.c_str(), &io.actions, nullptr, args, env.data()), "cannot run ue.py");
    return pid;
}

string receipt(const StageContext &ctx, const Path &dir, int64_t start, int64_t end, int job, pid_t pid) {
    auto file = dir / "trace" / ("ops-" + std::to_string(pid) + ".jsonl");
    require(!fs::is_symlink(file) && fs::is_regular_file(file) && fs::file_size(file) <= 32768,
            "missing or oversized editor timing receipt");
    std::ifstream input(file);
    string line, ticket;
    auto run = std::getenv("LIKENESS_RUN_ID"), step = std::getenv("LIKENESS_STEP");
    int sequence = 0;
    int64_t last = start;
    while (std::getline(input, line)) {
        trace::Fields e(line);
        string op(e.get("operation"));
        auto a = e.integer("start_ns"), b = e.integer("end_ns");
        ++sequence;
        require(!input.eof() && run && step && e.integer("version") == 1 && e.integer("pid") == pid &&
                    e.get("backend") == std::getenv("LIKENESS_BACKEND") && e.get("run_id") == run &&
                    e.get("stage") == step && e.get("parent_id") == step && e.integer("seq") == sequence &&
                    a >= last && b >= a && b <= end && ticket.empty() &&
                    (e.get("status") == "ok" || e.get("status") == "failed"),
                "invalid studio helper event");
        if (sequence == 1)
            require(op == "editor.queue" && e.get("command") == "studio", "missing studio queue");
        else if (op == "editor.start")
            require(sequence == 2, "unexpected studio startup");
        else {
            ticket = string(e.get("ticket"));
            require(op == "editor.wait" && e.get("command") == "studio" && ticket.starts_with("studio_") &&
                        ticket.size() == 26 && trace::digits(ticket.substr(7)),
                    "invalid studio ticket");
        }
        ctx.record_helper({op, ticket, a, b, pid, job, e.get("status") == "ok" ? 0 : 1});
        require(e.get("status") == "ok", "studio helper reported a failure");
        last = b;
    }
    require(input.eof() && !input.bad() && !ticket.empty(), "incomplete studio receipt");
    return ticket;
}
} // namespace

string run_helper(const StageContext &ctx, const Path &folder, int job, int wait_ms, bool fresh,
                  bool &waiting) {
    int code = 2;
    int64_t begin = trace::ns();
    pid_t pid = 0;
    string ticket;
    auto finish = [&] { ctx.record_helper({"capture.helper", ticket, begin, trace::ns(), pid, job, code}); };
    try {
        pid = launch(ctx, folder, fresh);
        waiting = true;
        int status = 0;
        for (;;) {
            auto result = waitpid(pid, &status, WNOHANG);
            if (result == pid)
                break;
            require(result == 0 || errno == EINTR, "cannot observe studio helper");
            if (trace::ns() - begin >= int64_t(wait_ms) * 1000000) {
                // The editor may still be working. Leave the helper and its
                // lock alone. The persistent marker blocks any new live job.
                code = 124;
                throw std::runtime_error("studio timeout, capture quarantined");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        int actual = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
        if (actual)
            code = actual;
        ticket = receipt(ctx, folder, begin, trace::ns(), job, pid);
        require(!actual, "studio helper failed");
        code = 0;
    } catch (...) {
        finish();
        throw;
    }
    finish();
    return ticket;
}
} // namespace feedback
