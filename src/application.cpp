#include "application.hpp"
#include "json_utils/camera_animation.hpp"
#include "json_utils/sky_settings.hpp"
#include <fmt/core.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include <intrin.h>
#include <png.h>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>

static void save_screenshot_png(std::filesystem::path const & path, u8 const * bgra_data, u32 width, u32 height)
{
    std::filesystem::create_directories(path.parent_path());

    FILE * fp = nullptr;
    fopen_s(&fp, path.string().c_str(), "wb");
    if (!fp) { fmt::print("[Screenshot] Failed to open file: {}\n", path.string()); return; }

    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) { fclose(fp); return; }
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_write_struct(&png, nullptr); fclose(fp); return; }
    if (setjmp(png_jmpbuf(png))) { png_destroy_write_struct(&png, &info); fclose(fp); return; }

    png_init_io(png, fp);
    png_set_IHDR(png, info, width, height, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    // swapchain is B8G8R8A8 — write as RGB swapping B and R, dropping A
    std::vector<u8> row(width * 3u);
    for (u32 y = 0; y < height; ++y)
    {
        u8 const * src = bgra_data + y * width * 4u;
        for (u32 x = 0; x < width; ++x)
        {
            row[x * 3 + 0] = src[x * 4 + 2]; // R ← B
            row[x * 3 + 1] = src[x * 4 + 1]; // G
            row[x * 3 + 2] = src[x * 4 + 0]; // B ← R
        }
        png_write_row(png, row.data());
    }

    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    fclose(fp);
    fmt::print("[Screenshot] Saved to: {}\n", path.string());
}

struct ScreenshotWriteTask : Task
{
    std::filesystem::path path = {};
    std::vector<u8> pixels = {};
    u32 width = {};
    u32 height = {};
    void callback(u32, u32) override { save_screenshot_png(path, pixels.data(), width, height); }
};

// Blue noise holds raw sample values, never colour, so it loads linear.
auto load_stbn(daxa::Device & device, std::filesystem::path const & layer_zero_path) -> daxa::ImageId
{
    std::optional<daxa::ImageId> image = load_nonmanifest_texture(device, {
        .filepath = layer_zero_path,
        .layers = 64,
        .load_as_srgb = false,
    });
    if (!image.has_value())
    {
        DEBUG_MSG(fmt::format("[Renderer] ERROR failed to load Spatio Temporal Blue Noise (STBN) from path {}", layer_zero_path.string()));
        return {};
    }
    return image.value();
}

std::filesystem::path const DEFAULT_CLOUD_VOLUME_PATH = "assets\\Clouds\\default_cloud_volume.vdb";

// The three volumes a cloud is made of: the modelling fields the raymarch samples as one BC6 volume, the
// normalized SDF the custom BC1 encoder packs, and the four channel erosion noise. A .vdb naming its grids
// differently fails the cook. Authored here until the project document can carry them - the importer takes
// recipes and knows nothing about clouds.
static auto cloud_volume_recipes() -> std::vector<SlotRecipe>
{
    return {
        VdbSlotRecipe{
            .name = "cloud data",
            .grid_names = {"density", "detail_type", "density_scale"},
            .channel_mapping = {0, 1, 2},
            .target_format = daxa::Format::BC6H_UFLOAT_BLOCK,
        },
        VdbSlotRecipe{
            .name = "cloud sdf",
            .grid_names = {"sdf_normalized"},
            .channel_mapping = {0},
            .target_format = daxa::Format::BC1_RGBA_UNORM_BLOCK,
        },
        VdbSlotRecipe{
            .name = "cloud erosion noise",
            .grid_names = {"detail_noise_0", "detail_noise_1", "detail_noise_2", "detail_noise_3"},
            .channel_mapping = {0, 1, 2, 3},
            .target_format = daxa::Format::R16G16B16A16_SFLOAT,
        },
    };
}

// Where the one cloud sits, as the unit cube its transform maps: a slab above the scene, in a Z-up world.
// Provisional - placement is composition, so it belongs to the project document once that exists.
static constexpr f32vec3 CLOUD_VOLUME_ORIGIN = {-5120.0f, -5120.0f, 384.0f};
static constexpr f32vec3 CLOUD_VOLUME_SIZE = {10240.0f, 10240.0f, 1280.0f};

// The composition the importer deliberately does not do: a .vdb parse emits three images and knows nothing
// about clouds, so what binds them into one material and places it is authored here. Runs once, as soon as
// the import has published - the entries exist from that point, and residency follows on its own.
static void compose_cloud_volume(Scene & scene, ManifestRange const & images)
{
    DBG_ASSERT_TRUE_M(images.count == 3, "The cloud volume import must produce exactly the three volumes a cloud is made of");

    MaterialWrite const material_write = {
        .payload = CloudMaterialWrite{.albedo = 1.0f, .density_scale = 0.1f},
        .name = "default cloud volume",
    };
    u32 const material_index = create_materials(scene, std::array{material_write});

    // Slot order follows the recipes the import was made with.
    set_material_texture(scene, material_index, MaterialTextureSlot::CLOUD_DATA,
        MaterialManifestEntry::ImageInfo{.image_manifest_index = images.base + 0});
    set_material_texture(scene, material_index, MaterialTextureSlot::CLOUD_SDF,
        MaterialManifestEntry::ImageInfo{.image_manifest_index = images.base + 1});
    set_material_texture(scene, material_index, MaterialTextureSlot::CLOUD_DETAIL_NOISE,
        MaterialManifestEntry::ImageInfo{.image_manifest_index = images.base + 2});

    EntitySubtreeWrite subtree = {};
    subtree.entities.push_back(EntitySubtreeWrite::Entity{
        .transform = glm::mat4x3(
            glm::vec3(CLOUD_VOLUME_SIZE.x, 0.0f, 0.0f),
            glm::vec3(0.0f, CLOUD_VOLUME_SIZE.y, 0.0f),
            glm::vec3(0.0f, 0.0f, CLOUD_VOLUME_SIZE.z),
            std::bit_cast<glm::vec3>(CLOUD_VOLUME_ORIGIN)),
        .type = EntityType::CLOUD_VOLUME,
        .name = "default cloud volume",
        .material_manifest_index = material_index,
    });
    subtree.root_entity_index = 0;
    create_entity_subtree(scene, std::move(subtree));

    DEBUG_MSG(fmt::format("[Application] composed cloud volume: material {} over images {}..{}",
        material_index, images.base, images.base + images.count - 1));
}

Application::Application(i32vec2 window_size)
{
    _threadpool = std::make_unique<ThreadPool>(6);
    _window = std::make_unique<Window>(window_size.x, window_size.y, "Timberdoodle");
    _gpu_context = std::make_unique<GPUContext>(*_window);
    // The Scene has to exist first: the Importer publishes the editor's stand-in images into it before its
    // constructor returns.
    _scene_runtime = std::make_unique<SceneRuntime>(_gpu_context->device, _gpu_context.get(), _threadpool);
    _importer = std::make_unique<Importer>(_threadpool.get(), _scene_runtime->scene());
    _ui_engine = std::make_unique<UIEngine>(*_window, _gpu_context.get());

    _renderer = std::make_unique<Renderer>(_window.get(), _gpu_context.get(), _scene_runtime->scene_ptr(), &_ui_engine->imgui_renderer, _ui_engine.get());

    std::filesystem::path const DEFAULT_SKY_SETTINGS_PATH = "settings\\sky\\default.json";
    // std::filesystem::path const DEFAULT_CAMERA_ANIMATION_PATH = "settings\\camera\\cam_path_sun_temple.json";
    // std::filesystem::path const DEFAULT_CAMERA_ANIMATION_PATH = "settings\\camera\\cam_path_san_miguel.json";
    std::filesystem::path const DEFAULT_CAMERA_ANIMATION_PATH = "settings\\camera\\cam_path_bistro.json";
    // std::filesystem::path const DEFAULT_CAMERA_ANIMATION_PATH = "settings\\camera\\keypoints.json";
    // std::filesystem::path const DEFAULT_CAMERA_ANIMATION_PATH = "settings\\camera\\exported_path.json";

    std::filesystem::path const STBN_BASE_PATH = "deps\\timberdoodle_assets\\STBN\\";
    _renderer->stbn2d = load_stbn(_gpu_context->device, STBN_BASE_PATH / "stbn_vec2_2Dx1D_128x128x64_0.png");
    _renderer->render_context->render_data.stbn2d = std::bit_cast<daxa_ImageViewId>(_renderer->stbn2d.default_view());
    _renderer->stbnCosDir = load_stbn(_gpu_context->device, STBN_BASE_PATH / "stbn_unitvec3_cosine_2Dx1D_128x128x64_0.png");
    _renderer->render_context->render_data.stbnCosDir = std::bit_cast<daxa_ImageViewId>(_renderer->stbnCosDir.default_view());

    _renderer->render_context->render_data.sky_settings = load_sky_settings(DEFAULT_SKY_SETTINGS_PATH);
    app_state.cinematic_camera.update_keyframes(std::move(load_camera_animation(DEFAULT_CAMERA_ANIMATION_PATH)));

    app_state.cloud_source_index = _importer->request_import(DEFAULT_CLOUD_VOLUME_PATH, cloud_volume_recipes());

    // compile_pipelines internally fans out per-pipeline work across the thread pool.
    _renderer->compile_pipelines(*_threadpool);

    app_state.last_time_point = app_state.startup_time_point = std::chrono::steady_clock::now();
    _renderer->render_context->render_times.enable_render_times = true;
}

using FpMicroSeconds = std::chrono::duration<float, std::chrono::microseconds::period>;

auto Application::load_scene(std::filesystem::path const & path) -> bool
{
    return _importer->request_import(path).has_value();
}

void Application::set_camera(f32vec3 position, f32 yaw, f32 pitch)
{
    // CameraController::process_input rebuilds the forward vector from yaw/pitch every frame.
    app_state.camera_controller.position = position;
    app_state.camera_controller.yaw = yaw;
    app_state.camera_controller.pitch = std::clamp(pitch, -85.0f, 85.0f);
    app_state.observer_camera_controller = app_state.camera_controller;
}

void Application::set_debug_draw_mode(i32 mode)
{
    _ui_engine->debug_visualization_index = mode;
}

void Application::set_upward_gloss(f32 gloss)
{
    _renderer->render_context->render_data.rtgi_settings.specular_upward_gloss = gloss;
}

void Application::set_flashlight_enabled(bool enabled)
{
    _renderer->render_context->flashlight.enabled = enabled;
}

void Application::start_perf_test(PerfTestInfo const & info)
{
    _perf_test = info;
    fmt::print("[PerfTest] \"{}\": loading scene {}\n", _perf_test.name, _perf_test.scene_path.string());
    if (!load_scene(_perf_test.scene_path))
    {
        fmt::print("[PerfTest] ERROR: failed to load scene {}\n", _perf_test.scene_path.string());
        _exit_code = 1;
        app_state.keep_running = false;
        return;
    }
    if (!_perf_test.views.empty())
    {
        auto const & view = _perf_test.views[0];
        set_camera(view.position, view.yaw, view.pitch);
    }
    _perf_test_phase = PerfTestPhase::LOADING;
    _perf_test_frame_counter = 0;
    _perf_test_view_index = 0;
}

auto Application::scene_settled() -> bool
{
    return _threadpool->pending_chunk_count() == 0 && _importer->is_idle() && _scene_runtime->is_idle();
}

void Application::update_perf_test()
{
    switch (_perf_test_phase)
    {
        case PerfTestPhase::NONE: break;
        case PerfTestPhase::LOADING:
        {
            if (_importer->any_parse_failed())
            {
                fmt::print("[PerfTest] ERROR: failed to parse an imported source, scene {}\n", _perf_test.scene_path.string());
                _exit_code = 1;
                _perf_test_phase = PerfTestPhase::NONE;
                app_state.keep_running = false;
                break;
            }
            bool const settled = scene_settled();
            _perf_test_frame_counter = settled ? _perf_test_frame_counter + 1 : 0;
            if (_perf_test_frame_counter >= PERF_TEST_SETTLE_FRAMES)
            {
                fmt::print("[PerfTest] Scene loaded (frame {}), rendering {} frames\n", app_state.frame_index, _perf_test.wait_frames);
                _perf_test_phase = PerfTestPhase::WARMUP;
                _perf_test_frame_counter = 0;
            }
            break;
        }
        case PerfTestPhase::WARMUP:
        {
            _perf_test_frame_counter += 1;
            if (_perf_test_frame_counter >= _perf_test.wait_frames)
            {
                std::string const prefix = _perf_test.views.size() > 1
                    ? fmt::format("{}_view{}", _perf_test.name, _perf_test_view_index)
                    : _perf_test.name;
                std::filesystem::create_directories(_perf_test.output_dir);
                write_perf_test_timings(_perf_test.output_dir / (prefix + "_timings.json"));
                app_state.screenshot_path_override = _perf_test.output_dir / (prefix + "_screenshot.png");
                app_state.request_screenshot = true;
                _perf_test_phase = PerfTestPhase::WRITING_SCREENSHOT;
            }
            break;
        }
        case PerfTestPhase::WRITING_SCREENSHOT:
        {
            if (_perf_test_screenshot_task && _perf_test_screenshot_task->not_finished == 0)
            {
                _perf_test_screenshot_task = {};
                _perf_test_view_index += 1;
                if (_perf_test_view_index < _perf_test.views.size())
                {
                    auto const & view = _perf_test.views[_perf_test_view_index];
                    set_camera(view.position, view.yaw, view.pitch);
                    fmt::print("[PerfTest] View {}: rendering {} frames\n", _perf_test_view_index, _perf_test.wait_frames);
                    _perf_test_phase = PerfTestPhase::WARMUP;
                    _perf_test_frame_counter = 0;
                }
                else
                {
                    fmt::print("[PerfTest] Done\n");
                    app_state.keep_running = false;
                }
            }
            break;
        }
    }
}

void Application::write_perf_test_timings(std::filesystem::path const & path)
{
    nlohmann::json json = perf_test_result_json();
    json["name"] = _perf_test.name;
    json["scene"] = _perf_test.scene_path.string();
    json["wait_frames"] = _perf_test.wait_frames;
    auto file = std::ofstream(path);
    file << json.dump(4);
    fmt::print("[PerfTest] Timings written to: {}\n", path.string());
}

auto Application::perf_test_result_json() -> nlohmann::json
{
    // Render times are stored in nanoseconds; written out in microseconds.
    auto & times = _renderer->render_context->render_times;
    auto const & cam = app_state.camera_controller;
    nlohmann::json json = {};
    json["camera"] = {
        {"position", {cam.position.x, cam.position.y, cam.position.z}},
        {"yaw", cam.yaw},
        {"pitch", cam.pitch},
    };
    json["resolution"] = {_window->size.x, _window->size.y};
    json["frame_index"] = app_state.frame_index;
    json["unit"] = "us";
    // Last frame's shader debug tape value (globals.readback.debug_value), e.g. a debug-draw probe.
    auto const debug_value = _renderer->render_context->general_readback.debug_value;
    json["debug_value"] = {debug_value.x, debug_value.y, debug_value.z, debug_value.w};
    json["groups"] = nlohmann::json::array();
    for (u32 group_i = 0; group_i < RenderTimes::GROUP_COUNT; ++group_i)
    {
        nlohmann::json group = {};
        group["name"] = std::string(RenderTimes::group_name(group_i));
        group["smooth"] = times.smooth_group_times[group_i] * 0.001;
        group["smooth_std_dev"] = std::sqrt(times.smooth_group_variances[group_i]) * 0.001;
        group["timers"] = nlohmann::json::array();
        u32 const first_flat_index = RenderTimes::group_first_flat_index(group_i);
        for (u32 timer_i = 0; timer_i < RenderTimes::GROUP_SIZES[group_i]; ++timer_i)
        {
            u32 const flat_index = first_flat_index + timer_i;
            if (times.smooth_times[flat_index] == 0.0 && times.current_times[flat_index] == 0.0)
            {
                continue; // Pass did not run.
            }
            group["timers"].push_back({
                {"name", std::string(RenderTimes::in_group_timing_name(group_i, timer_i))},
                {"smooth", times.smooth_times[flat_index] * 0.001},
                {"smooth_std_dev", std::sqrt(times.smooth_variances[flat_index]) * 0.001},
                {"last", times.current_times[flat_index] * 0.001},
            });
        }
        json["groups"].push_back(std::move(group));
    }
    return json;
}

auto Application::run() -> i32
{
    while (app_state.keep_running)
    {
        // Shader hot reload check/recompile overlaps windowing, app update and renderer prepare; joined before
        // the first task graph executes (prepare_frame or below).
        _renderer->begin_shader_hotload();
        auto new_time_point = std::chrono::steady_clock::now();
        app_state.delta_time = std::chrono::duration_cast<FpMicroSeconds>(new_time_point - app_state.last_time_point).count() / 1'000'000.0f;
        app_state.last_time_point = new_time_point;
        app_state.total_elapsed_us = s_cast<u64>(std::chrono::duration_cast<FpMicroSeconds>(new_time_point - app_state.startup_time_point).count());

        {
            auto start_time_taken_cpu_windowing = std::chrono::steady_clock::now();
            _window->update(app_state.delta_time);
            app_state.keep_running &= !static_cast<bool>(glfwWindowShouldClose(_window->glfw_handle));
            i32vec2 new_window_size;
            glfwGetWindowSize(this->_window->glfw_handle, &new_window_size.x, &new_window_size.y);
            if (this->_window->size.x != new_window_size.x || _window->size.y != new_window_size.y)
            {
                this->_window->size = new_window_size;
                _renderer->window_resized();
            }
            auto end_time_taken_cpu_windowing = std::chrono::steady_clock::now();
            app_state.time_taken_cpu_windowing = std::chrono::duration_cast<FpMicroSeconds>(end_time_taken_cpu_windowing - start_time_taken_cpu_windowing).count() / 1'000'000.0f;
        }
        if (_window->size.x != 0 && _window->size.y != 0)
        {
            {
                auto start_time_taken_cpu_application = std::chrono::steady_clock::now();
                update();
                auto end_time_taken_cpu_application = std::chrono::steady_clock::now();
                app_state.time_taken_cpu_application = std::chrono::duration_cast<FpMicroSeconds>(end_time_taken_cpu_application - start_time_taken_cpu_application).count() / 1'000'000.0f;
            }
            {
                auto start_time_taken_cpu_wait_for_gpu = std::chrono::steady_clock::now();
                _gpu_context->swapchain.wait_for_next_frame();
                auto end_time_taken_cpu_wait_for_gpu = std::chrono::steady_clock::now();
                app_state.time_taken_cpu_wait_for_gpu = std::chrono::duration_cast<FpMicroSeconds>(end_time_taken_cpu_wait_for_gpu - start_time_taken_cpu_wait_for_gpu).count() / 1'000'000.0f;
            }
            bool execute_frame = {};
            {
                auto start_time_taken_cpu_renderer_prepare = std::chrono::steady_clock::now();
                auto const camera_info = app_state.use_preset_camera ? 
                app_state.cinematic_camera.make_camera_info(_renderer->render_context->render_data.settings) :
                app_state.camera_controller.make_camera_info(_renderer->render_context->render_data.settings);
                execute_frame = _renderer->prepare_frame(
                    app_state.frame_index,
                    camera_info,
                    app_state.observer_camera_controller.make_camera_info(_renderer->render_context->render_data.settings),
                    app_state.delta_time,
                    app_state.total_elapsed_us);
                auto end_time_taken_cpu_renderer_prepare = std::chrono::steady_clock::now();
                app_state.time_taken_cpu_renderer_prepare = std::chrono::duration_cast<FpMicroSeconds>(end_time_taken_cpu_renderer_prepare - start_time_taken_cpu_renderer_prepare).count() / 1'000'000.0f;
            }
            bool const screenshot_write_in_progress =
                _renderer->screenshot_write_task &&
                _renderer->screenshot_write_task->not_finished > 0;
            app_state.screenshot_writing = screenshot_write_in_progress;
            _renderer->screenshot_pending = app_state.request_screenshot && !screenshot_write_in_progress;
            app_state.request_screenshot = false;

            if (execute_frame)
            {
                _renderer->finish_shader_hotload();
                auto start_time_taken_cpu_renderer_record = std::chrono::steady_clock::now();
                _renderer->main_task_graph.execute({
                    .debug_ui = &_ui_engine->main_task_graph_debug_ui,
                 });
                auto end_time_taken_cpu_renderer_record = std::chrono::steady_clock::now();
                app_state.time_taken_cpu_renderer_record = std::chrono::duration_cast<FpMicroSeconds>(end_time_taken_cpu_renderer_record - start_time_taken_cpu_renderer_record).count() / 1'000'000.0f;
            }

            if (_renderer->screenshot_pending)
            {
                _gpu_context->device.wait_idle();
                auto const * data = _gpu_context->device.buffer_host_address_as<u8>(_renderer->screenshot_readback_buf).value();
                std::time_t const t = std::time(nullptr);
                std::tm tm_buf = {};
                localtime_s(&tm_buf, &t);
                char time_str[32];
                std::strftime(time_str, sizeof(time_str), "%Y%m%d_%H%M%S", &tm_buf);
                auto task = std::make_shared<ScreenshotWriteTask>();
                task->chunk_count = 1;
                task->not_finished = 1;
                auto const & cam = app_state.camera_controller;
                task->path = std::filesystem::path("screenshots") / fmt::format(
                    "screenshot_{}_pos{:.1f},{:.1f},{:.1f}_rot{:.2f},{:.2f}.png",
                    time_str,
                    cam.position.x, cam.position.y, cam.position.z,
                    cam.yaw, cam.pitch);
                if (!app_state.screenshot_path_override.empty())
                {
                    task->path = app_state.screenshot_path_override;
                    app_state.screenshot_path_override.clear();
                    _perf_test_screenshot_task = task;
                }
                task->pixels = std::vector<u8>(data, data + _renderer->screenshot_width * _renderer->screenshot_height * 4u);
                task->width = _renderer->screenshot_width;
                task->height = _renderer->screenshot_height;
                _renderer->screenshot_write_task = task;
                _threadpool->async_dispatch(task, TaskPriority::LOW);
                _renderer->screenshot_pending = false;
            }
            update_perf_test();
            update_test_plan();
        }
        _gpu_context->device.collect_garbage();
        ++app_state.frame_index;
    }
    return _exit_code;
}

void Application::update_programmed_moves()
{
    auto & render_context = *_renderer->render_context;
    auto & camera = app_state.camera_controller;
    auto & sky = render_context.render_data.sky_settings;
    auto const camera_pose = [&]() -> ProgrammedMovePose
    {
        return ProgrammedMovePose{.position = camera.position, .yaw = camera.yaw, .pitch = camera.pitch};
    };
    auto const set_camera_pose = [&](ProgrammedMovePose const & pose)
    {
        camera.position = pose.position;
        camera.yaw = pose.yaw;
        camera.pitch = std::clamp(pose.pitch, -85.0f, 85.0f);
        camera.forward = programmed_move_camera_forward(camera.yaw, camera.pitch);
    };
    auto const sun_pose = [&]() -> ProgrammedMovePose
    {
        return programmed_move_sun_pose(std::bit_cast<f32vec3>(sky.sun_direction));
    };
    auto const set_sun_pose = [&](ProgrammedMovePose const & pose)
    {
        sky.sun_direction = std::bit_cast<daxa_f32vec3>(programmed_move_sun_direction(pose));
    };

    // Free runs (property viewer buttons), real frame time.
    if (app_state.camera_move.active || app_state.camera_move.return_pending)
    {
        ProgrammedMovePose pose = camera_pose();
        ProgrammedMoveEvent const event = programmed_move_update(app_state.camera_move, pose, app_state.delta_time);
        set_camera_pose(pose);
        if (event == ProgrammedMoveEvent::FINISHED && app_state.camera_move_screenshot)
        {
            app_state.request_screenshot = true; // the last moving frame
        }
    }
    if (app_state.sun_move.active || app_state.sun_move.return_pending)
    {
        ProgrammedMovePose pose = sun_pose();
        programmed_move_update(app_state.sun_move, pose, app_state.delta_time);
        set_sun_pose(pose);
    }
}

void Application::update()
{
    if (!app_state.desired_scene_path.empty())
    {
        load_scene(app_state.desired_scene_path);
        app_state.desired_scene_path.clear();
    }

    _importer->tick(_scene_runtime->scene());

    if (app_state.cloud_source_index.has_value())
    {
        ImportStage const stage = _importer->import_stage(app_state.cloud_source_index.value());
        if (stage == ImportStage::PUBLISHED || stage == ImportStage::COOKED)
        {
            compose_cloud_volume(_scene_runtime->scene(), _importer->source_images(app_state.cloud_source_index.value()));
            app_state.cloud_source_index.reset();
        }
        else if (stage == ImportStage::PARSE_FAILED)
        {
            DEBUG_MSG(fmt::format("[Application] cloud volume import failed to parse - no cloud will be placed"));
            app_state.cloud_source_index.reset();
        }
    }

    // ===== Process Render Entities, Generate Mesh Instances =====

    Scene & scene = _scene_runtime->scene();
    auto const scene_instances = scene.process_entities(_renderer->render_context->render_data);
    scene.current_frame_mesh_instances = scene_instances.mesh_instances;
    scene.current_frame_cloud_volume_instances = scene_instances.cloud_volume_instances;

    // ===== Update GPU Scene Buffers =====

    scene.write_gpu_mesh_instances_buffer(scene.current_frame_mesh_instances);
    scene.write_gpu_cloud_volume_instances_buffer(scene.current_frame_cloud_volume_instances);

    usize cmd_list_count = 0ull;
    std::array<daxa::ExecutableCommandList, 16> cmd_lists = {};

    cmd_lists.at(cmd_list_count++) = _scene_runtime->update(_threadpool.get());
    cmd_lists.at(cmd_list_count++) = _scene_runtime->create_mesh_acceleration_structures();
    _gpu_context->device.submit_commands({
        .command_lists = std::span{cmd_lists.data(), cmd_list_count},
    });

    // ===== Update GPU Scene Buffers =====

    // ===== Input Handling =====

    app_state.reset_observer = false;
    if (_window->size.x == 0 || _window->size.y == 0)
    {
        return;
    }
    _ui_engine->main_update(*_renderer->render_context, _scene_runtime->scene(), app_state);
    if (_renderer->main_task_graph.get() && _ui_engine->tg_debug_ui)
    {
        _ui_engine->tg_debug_ui = _ui_engine->main_task_graph_debug_ui.update(_renderer->main_task_graph);
    }
    update_programmed_moves();
    if (app_state.use_preset_camera)
    {
        app_state.cinematic_camera.process_input(*_window, app_state.delta_time);
    }
    if (app_state.control_observer) {
        app_state.observer_camera_controller.process_input(*_window, app_state.delta_time);
    }
    else
    {
        app_state.camera_controller.process_input(*_window, app_state.delta_time);
    }

    if (!ImGui::GetIO().WantCaptureKeyboard)
    {
        if (_window->key_just_pressed(GLFW_KEY_H))
        {
            _renderer->render_context->render_data.settings.draw_from_observer = !_renderer->render_context->render_data.settings.draw_from_observer;
        }
        app_state.cinematic_camera.override_keyframe = 
            _window->key_just_pressed(GLFW_KEY_I) ?
            !app_state.cinematic_camera.override_keyframe :
            app_state.cinematic_camera.override_keyframe;
        if (_window->key_just_pressed(GLFW_KEY_J)) { app_state.control_observer = !app_state.control_observer; }
        if (_window->key_just_pressed(GLFW_KEY_K)) { app_state.reset_observer = true; }
        if (_window->key_just_pressed(GLFW_KEY_F1)) { app_state.request_screenshot = true; }
        if (_window->key_just_pressed(GLFW_KEY_F)) { _renderer->render_context->flashlight.enabled = !_renderer->render_context->flashlight.enabled; }
    }

    if (app_state.reset_observer)
    {
        app_state.control_observer = false;
        _renderer->render_context->render_data.settings.draw_from_observer = static_cast<u32>(false);
        app_state.observer_camera_controller = app_state.camera_controller;
    }

    // ===== Input Handling =====
}


Application::~Application()
{
    // Joins the in-flight parse/cook/cache-write tasks. The Importer is still alive and still holds them, so
    // they have somewhere to write; nothing polls them again, so what they produce is simply dropped.
    _threadpool.reset();
    // Thread pool is gone here: update won't spawn new texture streams, just flushes GPU updates.
    auto manifest_update_commands = _scene_runtime->update(nullptr);
    auto cmd_lists = std::array{std::move(manifest_update_commands)};
    _gpu_context->device.submit_commands({.command_lists = cmd_lists});
    _gpu_context->device.wait_idle();
}