#include "application.hpp"

#include <fmt/format.h>
#include <fstream>

// Test plan (--test-plan <file.json>): the scene is loaded ONCE, then every test runs in order without restarting the
// app. Results are appended to <out>/<name>_results.json after every test (a crash keeps the finished ones).
//
// {
//   "scene": "assets/bistro_lights_compressed/bistro_lights_c.gltf",   required
//   "resolution": [1280, 720],                                           optional (window size, default 1024 1024)
//   "out": "perf_tests/plan",                                            optional (default perf_tests)
//   "name": "combo",                                                     optional (default the plan file name)
//   "defaults": { ...test fields... },                                   optional, merged under every test (objects merge)
//   "tests": [
//     {
//       "name": "g1c1",                                     default test<index>
//       "test": "perf",                                     optional, the only test type
//       "frames": 200,                                      frames rendered before the timings are taken
//       "settle_frames": 16,                                frames rendered after the setup, before the test starts
//       "camera": "px py pz fx fy fz" | [x, y, z, yaw, pitch],   View Camera "Copy to clipboard" format or yaw / pitch
//       "sun": "angle_x angle_y" | [angle_x, angle_y],      sun panel angles (degrees)
//       "debug_draw": 0,                                    DEBUG_DRAW_MODE_* (int)
//       "sun_flip": ["angle_x angle_y", "angle_x angle_y"], the sun alternates between both directions every frame
//       "sun_jumps": [[frame, "angle_x angle_y"], ...],     the sun teleports at that frame of the test
//       "sun_jump_late": "angle_x angle_y",                 the sun teleports on the screenshotted frame
//       "screenshot": false                                 <out>/<name>_<test>_screenshot.png after the test
//     }
//   ]
// }
// Per test result: the perf test blocks (camera, groups = GPU timings) + "name", "spec" (the merged entry),
// "wall_seconds", "error" when the test failed.

// Camera: "px py pz fx fy fz" or [x, y, z, yaw, pitch]. Sun: "angle_x angle_y" or [angle_x, angle_y].
static auto test_plan_pose(nlohmann::json const & json, bool camera, ProgrammedMovePose & pose) -> bool
{
    if (json.is_string())
    {
        return programmed_move_pose_from_text(json.get<std::string>().c_str(), camera, pose);
    }
    if (camera && json.is_array() && json.size() == 5)
    {
        pose = ProgrammedMovePose{
            .position = {json[0].get<f32>(), json[1].get<f32>(), json[2].get<f32>()},
            .yaw = json[3].get<f32>(),
            .pitch = json[4].get<f32>(),
        };
        return true;
    }
    if (!camera && json.is_array() && json.size() == 2)
    {
        pose = ProgrammedMovePose{.yaw = json[0].get<f32>(), .pitch = json[1].get<f32>()};
        return true;
    }
    return false;
}

auto Application::start_test_plan(std::filesystem::path const & path) -> bool
{
    std::ifstream file(path);
    nlohmann::json const plan = nlohmann::json::parse(file, nullptr, false);
    if (!file || plan.is_discarded() || !plan.is_object() || !plan.contains("scene") || !plan.contains("tests") || !plan["tests"].is_array())
    {
        fmt::print("[TestPlan] ERROR: \"{}\" is not a test plan (needs \"scene\" and a \"tests\" array)\n", path.string());
        return false;
    }
    _test_plan_path = path;
    _test_plan_scene = plan["scene"].get<std::string>();
    _test_plan_output_dir = plan.value("out", std::string("perf_tests"));
    _test_plan_name = plan.value("name", path.stem().string());
    nlohmann::json const defaults = plan.value("defaults", nlohmann::json::object());
    _test_plan_entries.clear();
    for (u32 i = 0; i < plan["tests"].size(); ++i)
    {
        nlohmann::json spec = defaults;
        spec.update(plan["tests"][i], true);
        TestPlanEntry entry = {};
        entry.name = spec.value("name", fmt::format("test{}", i));
        entry.spec = spec;
        auto const fail = [&](std::string const & message) -> bool
        {
            fmt::print("[TestPlan] ERROR in test {} \"{}\": {}\n", i, entry.name, message);
            return false;
        };
        if (spec.value("test", std::string("perf")) != "perf")
        {
            return fail("\"test\" must be perf (the RT Lab tests were removed)");
        }
        entry.frames = spec.value("frames", entry.frames);
        entry.settle_frames = spec.value("settle_frames", entry.settle_frames);
        if (spec.contains("camera"))
        {
            entry.has_camera = test_plan_pose(spec["camera"], true, entry.camera);
            if (!entry.has_camera)
            {
                return fail("\"camera\" must be \"px py pz fx fy fz\" or [x, y, z, yaw, pitch]");
            }
        }
        if (spec.contains("sun"))
        {
            entry.has_sun = test_plan_pose(spec["sun"], false, entry.sun);
            if (!entry.has_sun)
            {
                return fail("\"sun\" must be \"angle_x angle_y\" or [angle_x, angle_y]");
            }
        }
        entry.debug_draw = spec.value("debug_draw", 0);
        entry.screenshot = spec.value("screenshot", false);
        _test_plan_entries.push_back(std::move(entry));
    }
    if (_test_plan_entries.empty())
    {
        fmt::print("[TestPlan] ERROR: \"{}\" has no tests\n", path.string());
        return false;
    }
    _test_plan_results = {
        {"plan", path.string()},
        {"name", _test_plan_name},
        {"scene", _test_plan_scene.string()},
        {"tests", nlohmann::json::array()},
    };
    if (_test_plan_entries[0].has_camera)
    {
        set_camera(_test_plan_entries[0].camera.position, _test_plan_entries[0].camera.yaw, _test_plan_entries[0].camera.pitch);
    }
    fmt::print("[TestPlan] \"{}\": {} tests, loading scene {}\n", _test_plan_name, _test_plan_entries.size(), _test_plan_scene.string());
    if (!load_scene(_test_plan_scene))
    {
        fmt::print("[TestPlan] ERROR: failed to load scene {}\n", _test_plan_scene.string());
        return false;
    }
    _test_plan_phase = TestPlanPhase::LOADING;
    _test_plan_frame_counter = 0;
    _test_plan_index = 0;
    return true;
}

void Application::test_plan_setup(TestPlanEntry const & entry)
{
    auto & render_context = *_renderer->render_context;
    fmt::print("[TestPlan] test {}/{} \"{}\"\n", _test_plan_index + 1, _test_plan_entries.size(), entry.name);
    if (entry.has_camera)
    {
        set_camera(entry.camera.position, entry.camera.yaw, entry.camera.pitch);
        app_state.camera_controller.forward = programmed_move_camera_forward(app_state.camera_controller.yaw, app_state.camera_controller.pitch);
    }
    if (entry.has_sun)
    {
        render_context.render_data.sky_settings.sun_direction = std::bit_cast<daxa_f32vec3>(programmed_move_sun_direction(entry.sun));
    }
    set_debug_draw_mode(entry.debug_draw);
    _test_plan_frame_counter = 0;
    _test_plan_phase = TestPlanPhase::SETTLE;
}

void Application::test_plan_finish_test(std::string const & error)
{
    TestPlanEntry const & entry = _test_plan_entries[_test_plan_index];
    nlohmann::json result = perf_test_result_json();
    result["name"] = entry.name;
    result["spec"] = entry.spec;
    f64 const wall_seconds = std::chrono::duration<f64>(std::chrono::steady_clock::now() - _test_plan_test_start_time).count();
    result["wall_seconds"] = wall_seconds;
    if (!error.empty())
    {
        result["error"] = error;
        fmt::print("[TestPlan] test \"{}\" FAILED: {}\n", entry.name, error);
    }
    _test_plan_results["tests"].push_back(std::move(result));
    std::filesystem::create_directories(_test_plan_output_dir);
    std::filesystem::path const results_path = _test_plan_output_dir / (_test_plan_name + "_results.json");
    std::ofstream(results_path) << _test_plan_results.dump(2);
    fmt::print("[TestPlan] test \"{}\" done ({:.1f} s), results: {}\n", entry.name, wall_seconds, results_path.string());
    if (entry.screenshot)
    {
        app_state.screenshot_path_override = _test_plan_output_dir / fmt::format("{}_{}_screenshot.png", _test_plan_name, entry.name);
        app_state.request_screenshot = true;
        _test_plan_phase = TestPlanPhase::SCREENSHOT;
        return;
    }
    test_plan_next();
}

void Application::test_plan_next()
{
    _test_plan_index += 1;
    if (_test_plan_index >= _test_plan_entries.size())
    {
        fmt::print("[TestPlan] \"{}\" done: {} tests\n", _test_plan_name, _test_plan_entries.size());
        _test_plan_phase = TestPlanPhase::NONE;
        app_state.keep_running = false;
        return;
    }
    test_plan_setup(_test_plan_entries[_test_plan_index]);
}

void Application::update_test_plan()
{
    switch (_test_plan_phase)
    {
        case TestPlanPhase::NONE: break;
        case TestPlanPhase::LOADING:
        {
            if (_importer->any_parse_failed())
            {
                fmt::print("[TestPlan] ERROR: failed to parse an imported source, scene {}\n", _test_plan_scene.string());
                _exit_code = 1;
                _test_plan_phase = TestPlanPhase::NONE;
                app_state.keep_running = false;
                break;
            }
            // Same settle condition as the perf test: thread pool, importer and scene runtime all idle.
            bool const settled = scene_settled();
            _test_plan_frame_counter = settled ? _test_plan_frame_counter + 1 : 0;
            if (_test_plan_frame_counter >= static_cast<i32>(PERF_TEST_SETTLE_FRAMES))
            {
                fmt::print("[TestPlan] scene loaded (frame {})\n", app_state.frame_index);
                _test_plan_index = 0;
                test_plan_setup(_test_plan_entries[0]);
            }
            break;
        }
        case TestPlanPhase::SETTLE:
        {
            TestPlanEntry const & entry = _test_plan_entries[_test_plan_index];
            _test_plan_frame_counter += 1;
            if (_test_plan_frame_counter < std::max(entry.settle_frames, 1))
            {
                break;
            }
            _test_plan_frame_counter = 0;
            _test_plan_test_start_time = std::chrono::steady_clock::now();
            _test_plan_phase = TestPlanPhase::RUNNING;
            break;
        }
        case TestPlanPhase::RUNNING:
        {
            TestPlanEntry const & entry = _test_plan_entries[_test_plan_index];
            _test_plan_frame_counter += 1;
            // "sun_flip": ["angle_x angle_y", "angle_x angle_y"]: the sun alternates between both directions EVERY frame (every frame is a jump frame).
            if (entry.spec.contains("sun_flip") && entry.spec["sun_flip"].is_array() && entry.spec["sun_flip"].size() == 2)
            {
                ProgrammedMovePose flip_pose = {};
                if (test_plan_pose(entry.spec["sun_flip"][_test_plan_frame_counter & 1], false, flip_pose))
                {
                    _renderer->render_context->render_data.sky_settings.sun_direction = std::bit_cast<daxa_f32vec3>(programmed_move_sun_direction(flip_pose));
                }
            }
            // "sun_jumps": [[frame, "angle_x angle_y"], ...]: the sun teleports at that frame of the test (instant lighting change).
            if (entry.spec.contains("sun_jumps") && entry.spec["sun_jumps"].is_array())
            {
                for (nlohmann::json const & jump : entry.spec["sun_jumps"])
                {
                    ProgrammedMovePose pose = {};
                    if (jump.is_array() && jump.size() == 2 && jump[0].get<i32>() == _test_plan_frame_counter && test_plan_pose(jump[1], false, pose))
                    {
                        _renderer->render_context->render_data.sky_settings.sun_direction = std::bit_cast<daxa_f32vec3>(programmed_move_sun_direction(pose));
                    }
                }
            }
            if (_test_plan_frame_counter >= entry.frames)
            {
                test_plan_finish_test({});
            }
            break;
        }
        case TestPlanPhase::SCREENSHOT:
        {
            // "sun_jump_late": "angle_x angle_y": the sun teleports one frame after the screenshot request = the screenshotted frame is the jump frame.
            TestPlanEntry const & shot_entry = _test_plan_entries[_test_plan_index];
            _test_plan_frame_counter += 1;
            ProgrammedMovePose late_pose = {};
            if (shot_entry.spec.contains("sun_jump_late") && _test_plan_frame_counter == shot_entry.frames + 1 &&
                test_plan_pose(shot_entry.spec["sun_jump_late"], false, late_pose))
            {
                _renderer->render_context->render_data.sky_settings.sun_direction = std::bit_cast<daxa_f32vec3>(programmed_move_sun_direction(late_pose));
            }
            if (_perf_test_screenshot_task && _perf_test_screenshot_task->not_finished == 0)
            {
                _perf_test_screenshot_task = {};
                test_plan_next();
            }
            break;
        }
    }
}
