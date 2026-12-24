#include "application.hpp"

#include <fmt/core.h>
#include <nlohmann/json.hpp>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <optional>
#include <string_view>

#if 0
#include "scene/optimizers/test.hpp"
int main(int argc, char const * const * argv)
{
    test_main();
}
#else
static void print_usage()
{
    fmt::print(
        "Usage: TimberDoodle [scene.gltf] [options]\n"
        "  --resolution <width> <height>        Window / render resolution (default 1024 1024).\n"
        "  --camera <x> <y> <z> <yaw> <pitch>   Teleport the camera before the scene is loaded.\n"
        "                                       Repeatable: a perf test measures every view in order.\n"
        "  --perf-test                          Load the scene, wait until all assets are streamed in, render\n"
        "                                       --frames frames, write smoothed GPU timings + a screenshot, exit.\n"
        "  --frames <n>                         Frames to render after loading (perf test, default 1000).\n"
        "  --out <dir>                          Output directory (perf test, default perf_tests).\n"
        "  --test-plan <file.json>              Run a test plan (scene, resolution and tests from the file, see\n"
        "                                       src/application_test_plan.cpp), results in <out>/<name>_results.json.\n"
        "  --name <label>                       Output file prefix (perf test, default perf).\n"
        "  --debug-draw <mode>                  Start with this DEBUG_DRAW_MODE_* index (shader_shared/shared.inl).\n"
        "  --upward-gloss <0..1>                Start with this 'Upward Gloss' material override value.\n"
        "  --flashlight                        Start with the camera flashlight on (toggle in app with F).\n");
}

int main(int argc, char const * const * argv)
{
    if (std::getenv("TIDO_UNBUFFERED_LOG") != nullptr)
    {
        // Redirected stdout is fully buffered: an abort loses the last messages (validation / assert text). Set for crash hunting.
        std::setvbuf(stdout, nullptr, _IONBF, 0);
        std::setvbuf(stderr, nullptr, _IONBF, 0);
    }
    std::set_terminate(
        []()
        {
            // An uncaught exception ends in abort() (exit code 3) without any text: print what it was.
            try
            {
                if (auto exception = std::current_exception())
                {
                    std::rethrow_exception(exception);
                }
            }
            catch (std::exception const & e)
            {
                fmt::print(stderr, "[terminate] uncaught exception: {}\n", e.what());
            }
            catch (...)
            {
                fmt::print(stderr, "[terminate] uncaught non standard exception\n");
            }
            std::fflush(stderr);
            std::abort();
        });
    std::optional<std::filesystem::path> scene_path = {};
    std::vector<PerfTestView> cameras = {};
    i32vec2 resolution = {1024, 1024};
    i32 debug_draw_mode = 0;
    bool flashlight = false;
    std::optional<f32> upward_gloss = {};
    bool perf_test = false;
    std::optional<std::filesystem::path> test_plan_path = {};
    PerfTestInfo perf_test_info = {};

    for (i32 i = 1; i < argc; ++i)
    {
        std::string_view const arg = argv[i];
        auto const has_values = [&](i32 count) { return i + count < argc; };
        if (arg == "--resolution" && has_values(2))
        {
            resolution.x = static_cast<i32>(std::strtol(argv[++i], nullptr, 10));
            resolution.y = static_cast<i32>(std::strtol(argv[++i], nullptr, 10));
        }
        else if (arg == "--camera" && has_values(5))
        {
            std::array<f32, 5> values = {};
            for (f32 & v : values) { v = std::strtof(argv[++i], nullptr); }
            cameras.push_back({.position = {values[0], values[1], values[2]}, .yaw = values[3], .pitch = values[4]});
        }
        else if (arg == "--perf-test") { perf_test = true; }
        else if (arg == "--test-plan" && has_values(1)) { test_plan_path = argv[++i]; }
        else if (arg == "--flashlight") { flashlight = true; }
        else if (arg == "--upward-gloss" && has_values(1)) { upward_gloss = std::strtof(argv[++i], nullptr); }
        else if (arg == "--debug-draw" && has_values(1)) { debug_draw_mode = static_cast<i32>(std::strtol(argv[++i], nullptr, 10)); }
        else if (arg == "--frames" && has_values(1)) { perf_test_info.wait_frames = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10)); }
        else if (arg == "--out" && has_values(1)) { perf_test_info.output_dir = argv[++i]; }
        else if (arg == "--name" && has_values(1)) { perf_test_info.name = argv[++i]; }
        else if (!arg.starts_with("--") && !scene_path.has_value()) { scene_path = std::filesystem::path(arg); }
        else
        {
            fmt::print("Unknown or incomplete argument \"{}\"\n", arg);
            print_usage();
            return 1;
        }
    }
    if (perf_test && !scene_path.has_value())
    {
        fmt::print("--perf-test requires a scene path\n");
        print_usage();
        return 1;
    }

    // A test plan brings its own resolution (the window is created with it).
    if (test_plan_path.has_value())
    {
        std::ifstream plan_file(test_plan_path.value());
        nlohmann::json const plan = nlohmann::json::parse(plan_file, nullptr, false);
        if (!plan_file || plan.is_discarded() || !plan.is_object())
        {
            fmt::print("--test-plan: cannot read \"{}\" as json\n", test_plan_path.value().string());
            return 1;
        }
        if (plan.contains("resolution") && plan["resolution"].is_array() && plan["resolution"].size() == 2)
        {
            resolution = {plan["resolution"][0].get<i32>(), plan["resolution"][1].get<i32>()};
        }
    }

    if (resolution.x <= 0 || resolution.y <= 0)
    {
        fmt::print("--resolution must be positive\n");
        return 1;
    }

    Application app = Application(resolution);
    app.set_debug_draw_mode(debug_draw_mode);
    if (flashlight) { app.set_flashlight_enabled(true); }
    if (upward_gloss.has_value()) { app.set_upward_gloss(upward_gloss.value()); }
    if (!cameras.empty())
    {
        app.set_camera(cameras[0].position, cameras[0].yaw, cameras[0].pitch);
    }
    if (test_plan_path.has_value())
    {
        if (!app.start_test_plan(test_plan_path.value()))
        {
            return 1;
        }
    }
    else if (perf_test)
    {
        perf_test_info.scene_path = scene_path.value();
        perf_test_info.views = cameras;
        app.start_perf_test(perf_test_info);
    }
    else if (scene_path.has_value())
    {
        app.load_scene(scene_path.value());
    }

    return app.run();
}
#endif
