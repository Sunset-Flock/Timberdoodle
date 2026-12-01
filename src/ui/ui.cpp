#include "ui.hpp"
#include <filesystem>
#include <imgui.h>
#include <implot.h>
#include <algorithm>
#include <vector>
#include <array>
#include <limits>
#include "widgets/helpers.hpp"
#include "../daxa_helper.hpp"
#include "../shader_shared/gpu_work_expansion.inl"
#include "../shader_lib/volumetric.hlsl"

namespace
{
    // History of the RTGI debug ray picker: the per frame results of the picked pixel over the last frames (cpu side).
    struct RtgiRayPickHistory
    {
        static constexpr u32 WINDOW = 32;
        struct Sample
        {
            daxa_f32vec3 mean = {};
            f32 luma = 0.0f;
            f32 variance = 0.0f;
            u32 ray_count = 0;
        };
        std::array<Sample, WINDOW> samples = {};
        u32 count = 0;
        u32 next = 0;
        // Frames to wait after a new pick until the readback shows the new pixel.
        u32 skip_frames = 0;

        void push(Sample const & sample)
        {
            samples[next] = sample;
            next = (next + 1) % WINDOW;
            count = std::min(count + 1, WINDOW);
        }
    };
    RtgiRayPickHistory rtgi_ray_pick_history = {};

    // Index == DEBUG_DRAW_MODE_* value (shader_shared/shared.inl).
    constexpr std::array<char const *, DEBUG_DRAW_MODE_COUNT> DEBUG_DRAW_MODE_NAMES = {
        "NONE",
        "OVERDRAW",
        "TRIANGLE_CONNECTIVITY",
        "TRIANGLE_ID",
        "MESHLET_ID",
        "MESH_ID",
        "MESH_GROUP_ID",
        "ENTITY_ID",
        "MESH_LOD",
        "DEPTH",
        "ALBEDO",
        "ROUGHNESS",
        "METALNESS",
        "UV",
        "FACE_NORMAL",
        "SMOOTH_NORMAL",
        "MAPPED_NORMAL",
        "FACE_TANGENT",
        "SMOOTH_TANGENT",
        "DIRECT_DIFFUSE",
        "DIRECT_SPECULAR",
        "INDIRECT_DIFFUSE",
        "INDIRECT_DIFFUSE_AO",
        "AO",
        "INDIRECT_SPECULAR",
        "ALL_DIFFUSE",
        "ALL_SPECULAR",
        "ALL_LIGHTING",
        "SHADE_OPAQUE_CLOCKS",
        "LIGHT_MASK_VOLUME",
        "VSM_OVERDRAW",
        "VSM_CLIP_LEVEL",
        "VSM_SPOT_LEVEL",
        "VSM_POINT_LEVEL",
        "PGI_EVAL_CLOCKS",
        "PGI_CASCADE_SMOOTH",
        "PGI_CASCADE_ABSOLUTE",
        "PGI_LOW_QUALITY_SAMPLING",
        "PGI_IRRADIANCE",
        "PGI_RADIANCE",
        "PGI_REFLECTIONS",
        "RTGI_DEBUG_PRIMARY_TRACE",
        "RTGI_TRACE_CLOCKS",
        "RTGI_RAYS_SHOT",
        "RTGI_RAYS_PER_TILE",
        "RTGI_GUIDE_DIRECTION",
        "RTGI_GUIDE_LOW_RES_DIRECTION",
        "RTGI_DIFFUSE_AO_GUIDE",
        "RTGI_DIFFUSE_PERCEPTUAL_MEAN",
        "RTGI_DIFFUSE_AO_GUIDE_TEMPORAL",
        "RTGI_DIFFUSE_PERCEPTUAL_MEAN_TEMPORAL",
        "RTGI_DIFFUSE_SAMPLE_COUNT",
        "RTGI_DIFFUSE_TEMPORAL_REACTIVITY",
        "RTGI_HASH_GRID_CELLS",
        "RTGI_HASH_GRID_RADIANCE",
        "RTGI_HASH_GRID_SAMPLE_COUNT",
        "RTGI_HASH_GRID_RADIANCE_JITTERED",
    };

    static_assert(DEBUG_DRAW_MODE_NAMES.back() != nullptr, "DEBUG_DRAW_MODE_NAMES is missing entries for DEBUG_DRAW_MODE_COUNT");

    // Per-feature debug view selector: "NONE" + the feature's modes (its own first, then related ones). Anything
    // but NONE overrides the main debug visualization.
    void debug_mode_sub_selector(char const * label, i32 * selected, std::initializer_list<i32> modes, i32 & override_mode)
    {
        std::vector<char const *> labels = {"NONE"};
        for (i32 const mode : modes) { labels.push_back(DEBUG_DRAW_MODE_NAMES[mode]); }
        tido::ui::filter_combo(label, selected, labels.data(), s_cast<i32>(labels.size()));
        if (*selected > 0 && *selected <= s_cast<i32>(modes.size()))
        {
            override_mode = *(modes.begin() + (*selected - 1));
        }
    }
} // namespace

void setup_colors()
{
    ImVec4 * colors = ImGui::GetStyle().Colors;
    ImGuiStyle & style = ImGui::GetStyle();
    // clang-format off
    colors[ImGuiCol_Text]                   = ImVec4(1.00f, 1.00f, 1.00f, 1.00f);
    colors[ImGuiCol_TextDisabled]           = ImVec4(0.50f, 0.50f, 0.50f, 1.00f);
    colors[ImGuiCol_WindowBg]               = bg_0;
    colors[ImGuiCol_ChildBg]                = bg_0;
    colors[ImGuiCol_PopupBg]                = bg_1;
    colors[ImGuiCol_Border]                 = {alt_2.x, alt_2.y, alt_2.z, 0.5};
    colors[ImGuiCol_BorderShadow]           = bg_1;
    colors[ImGuiCol_FrameBg]                = bg_2;
    colors[ImGuiCol_FrameBgHovered]         = hovered_1;
    colors[ImGuiCol_FrameBgActive]          = hovered_1;
    colors[ImGuiCol_TitleBg]                = bg_0;
    colors[ImGuiCol_TitleBgActive]          = bg_0;
    colors[ImGuiCol_TitleBgCollapsed]       = bg_0;
    colors[ImGuiCol_MenuBarBg]              = bg_0;
    colors[ImGuiCol_ScrollbarBg]            = bg_0;
    colors[ImGuiCol_ScrollbarGrab]          = bg_2;
    colors[ImGuiCol_ScrollbarGrabHovered]   = hovered_1;
    colors[ImGuiCol_ScrollbarGrabActive]    = select_blue_1;
    colors[ImGuiCol_CheckMark]              = select_blue_1;
    colors[ImGuiCol_SliderGrab]             = alt_1;
    colors[ImGuiCol_SliderGrabActive]       = select_blue_1;
    colors[ImGuiCol_Button]                 = bg_2;
    colors[ImGuiCol_ButtonHovered]          = hovered_1;
    colors[ImGuiCol_ButtonActive]           = select_blue_1;
    colors[ImGuiCol_Header]                 = bg_2;
    colors[ImGuiCol_HeaderHovered]          = hovered_1;
    colors[ImGuiCol_HeaderActive]           = select_blue_1;
    colors[ImGuiCol_Separator]              = alt_1;
    colors[ImGuiCol_SeparatorHovered]       = hovered_1;
    colors[ImGuiCol_SeparatorActive]        = select_blue_1;
    colors[ImGuiCol_ResizeGrip]             = ImVec4(0.28f, 0.28f, 0.28f, 0.29f);
    colors[ImGuiCol_ResizeGripHovered]      = ImVec4(0.44f, 0.44f, 0.44f, 0.29f);
    colors[ImGuiCol_ResizeGripActive]       = ImVec4(0.40f, 0.44f, 0.47f, 1.00f);
    colors[ImGuiCol_Tab]                    = bg_1;
    colors[ImGuiCol_TabHovered]             = hovered_1;
    colors[ImGuiCol_TabSelected]            = alt_1;
    colors[ImGuiCol_TabDimmed]              = bg_1;
    colors[ImGuiCol_TabDimmedSelected]      = bg_1;
    colors[ImGuiCol_PlotLines]              = select_blue_1;
    colors[ImGuiCol_PlotLinesHovered]       = select_blue_1;
    colors[ImGuiCol_PlotHistogram]          = select_blue_1;
    colors[ImGuiCol_PlotHistogramHovered]   = select_blue_1;
    colors[ImGuiCol_TableHeaderBg]          = bg_2;
    colors[ImGuiCol_TableBorderStrong]      = {alt_1.x, alt_1.y, alt_1.z, 0.5};
    colors[ImGuiCol_TableBorderLight]       = {alt_2.x, alt_2.y, alt_2.z, 0.5};
    colors[ImGuiCol_TableRowBg]             = bg_0;
    colors[ImGuiCol_TableRowBgAlt]          = bg_1;
    colors[ImGuiCol_TextSelectedBg]         = bg_5;
    colors[ImGuiCol_DragDropTarget]         = ImVec4(0.33f, 0.67f, 0.86f, 1.00f);
    colors[ImGuiCol_NavCursor]              = ImVec4(1.00f, 0.00f, 0.00f, 1.00f);
    colors[ImGuiCol_NavWindowingHighlight]  = ImVec4(1.00f, 0.00f, 0.00f, 0.70f);
    colors[ImGuiCol_NavWindowingDimBg]      = ImVec4(1.00f, 0.00f, 0.00f, 0.20f);
    colors[ImGuiCol_ModalWindowDimBg]       = ImVec4(1.00f, 0.00f, 0.00f, 0.35f);

    style.WindowPadding                     = ImVec2(8.00f, 8.00f);
    style.FramePadding                      = ImVec2(5.00f, 2.00f);
    style.CellPadding                       = ImVec2(6.00f, 6.00f);
    style.ItemSpacing                       = ImVec2(6.00f, 6.00f);
    style.ItemInnerSpacing                  = ImVec2(6.00f, 6.00f);
    style.TouchExtraPadding                 = ImVec2(0.00f, 0.00f);
    style.IndentSpacing                     = 25;
    style.ScrollbarSize                     = 15;
    style.GrabMinSize                       = 10;
    style.WindowBorderSize                  = 1;
    style.ChildBorderSize                   = 0;
    style.PopupBorderSize                   = 1;
    style.FrameBorderSize                   = 0;
    style.TabBorderSize                     = 0;
    style.WindowRounding                    = 5;
    style.ChildRounding                     = 4;
    style.FrameRounding                     = 3;
    style.PopupRounding                     = 4;
    style.ScrollbarRounding                 = 2;
    style.GrabRounding                      = 3;
    style.LogSliderDeadzone                 = 4;
    style.TabRounding                       = 4;
    style.WindowMenuButtonPosition = ImGuiDir_None;
    // clang-format on
};

UIEngine::UIEngine(Window & window, AssetProcessor & asset_processor, GPUContext * gpu_context)
    : scene_graph(&imgui_renderer, &icons, gpu_context->lin_clamp_sampler),
      property_viewer(&imgui_renderer, &icons, gpu_context->lin_clamp_sampler),
      path_editor(&imgui_renderer),
      gpu_context{gpu_context},
      window{&window}
{
    auto * imgui_context = ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGui_ImplGlfw_InitForVulkan(window.glfw_handle, true);
    ImGuiIO & io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;

    icons.reserve(s_cast<u32>(ICONS::SIZE));
    for (u32 icon_idx = 0; icon_idx < s_cast<u32>(ICONS::SIZE); icon_idx++)
    {
        AssetProcessor::NonmanifestLoadRet ret = asset_processor.load_nonmanifest_texture({ICON_TO_PATH.at(icon_idx)});
        if (auto const * err = std::get_if<AssetProcessor::AssetLoadResultCode>(&ret))
        {
            DEBUG_MSG(fmt::format("[UIEngine::UIEngine] ERROR failed to load icon from path {}", ICON_TO_PATH.at(icon_idx)));
            icons.push_back({});
            continue;
        }
        icons.push_back(std::get<daxa::ImageId>(ret));
    }
    constexpr static std::string_view text_font_path = "deps\\timberdoodle_assets\\ui\\fonts\\sarasa-term-k-regular.ttf";
    if (std::filesystem::exists(text_font_path))
    {
        io.Fonts->AddFontFromFileTTF(text_font_path.data(), text_font_size, nullptr, io.Fonts->GetGlyphRangesDefault());
    }
    /// NOTE: Needs to after all the init functions
    imgui_renderer = daxa::ImGuiRenderer({gpu_context->device, gpu_context->swapchain.get_format(), imgui_context, false});
    setup_colors();
    
    main_task_graph_debug_ui = daxa::TaskGraphDebugUi({
        .device = gpu_context->device,
        .imgui_renderer = imgui_renderer,
        .buffer_layout_cache_folder = "./tg_dbg_cache",
    });
}

void UIEngine::main_update(RenderContext & render_context, Scene & scene, ApplicationState & app_state, ThreadPool & threadpool)
{
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    if (app_state.screenshot_writing)
    {
        ImVec2 const display = ImGui::GetIO().DisplaySize;
        ImGui::SetNextWindowPos(ImVec2(display.x * 0.5f, display.y * 0.35f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
        ImGui::SetNextWindowBgAlpha(0.75f);
        ImGui::Begin("##screenshot_writing", nullptr,
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
            ImGuiWindowFlags_NoNav | ImGuiWindowFlags_AlwaysAutoResize |
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
            ImGuiWindowFlags_NoMove);
        ImGui::TextUnformatted("Writing screenshot...");
        ImGui::End();
    }

    // Clear Select Render Data
    render_context.render_data.cursor_uv = {
        std::clamp(s_cast<f32>(window->get_cursor_x()) / s_cast<f32>(window->get_width()), 0.0f, 1.0f),
        std::clamp(s_cast<f32>(window->get_cursor_y()) / s_cast<f32>(window->get_height()), 0.0f, 1.0f),
    };
    if (window->is_cursor_captured())
    {
        render_context.render_data.cursor_uv = { 0.5f, 0.5f };
    }
    render_context.render_data.hovered_entity_index = ~0u;
    render_context.render_data.selected_entity_index = ~0u;

    // RTGI debug ray picker: a click in the viewport picks the pixel, then its per frame result is collected over a window of frames.
    {
        auto & pick = rtgi_ray_pick_history;
        RtgiSettings & rtgi = render_context.render_data.rtgi_settings;
        if (rtgi.debug_ray_pick_enabled == 0)
        {
            pick = {};
        }
        else
        {
            if (!window->is_cursor_captured() && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !ImGui::GetIO().WantCaptureMouse)
            {
                rtgi.debug_ray_pixel_x = s_cast<i32>(std::floor(render_context.render_data.cursor_uv.x * s_cast<f32>(render_context.render_data.settings.render_target_size.x)));
                rtgi.debug_ray_pixel_y = s_cast<i32>(std::floor(render_context.render_data.cursor_uv.y * s_cast<f32>(render_context.render_data.settings.render_target_size.y)));
                rtgi.debug_ray_pick_frozen = 1;
                pick = {};
                pick.skip_frames = MAX_GPU_FRAMES_IN_FLIGHT + 1;
            }
            ReadbackValues const & rb = render_context.general_readback;
            if (rtgi.debug_ray_pick_frozen != 0 && rb.rtgi_debug_ray_info.w > 0.5f)
            {
                if (pick.skip_frames > 0)
                {
                    pick.skip_frames -= 1;
                }
                else
                {
                    pick.push({
                        .mean = {rb.rtgi_debug_ray_mean.x, rb.rtgi_debug_ray_mean.y, rb.rtgi_debug_ray_mean.z},
                        .luma = 0.2126f * rb.rtgi_debug_ray_mean.x + 0.7152f * rb.rtgi_debug_ray_mean.y + 0.0722f * rb.rtgi_debug_ray_mean.z,
                        .variance = rb.rtgi_debug_ray_variance.w,
                        .ray_count = s_cast<u32>(rb.rtgi_debug_ray_mean.w + 0.5f),
                    });
                }
            }
        }
    }

    // PGI probe inspection: while picking is on, the debug probe draw writes the probe under the cursor into the readback.
    {
        auto & inspect = render_context.pgi_inspect;
        render_context.render_data.pgi_settings.probe_inspect_pick = inspect.enabled;
        if (inspect.enabled && !window->is_cursor_captured() && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !ImGui::GetIO().WantCaptureMouse)
        {
            u64 const key = render_context.general_readback.pgi_hovered_probe;
            if (key != 0)
            {
                // The key holds the absolute probe grid coordinate modulo 256 per axis and the cascade. The full coordinate is the one
                // closest to the current window (the probe was picked a few frames ago, the window moved by far less than 128 probes since).
                u32 const packed = s_cast<u32>(key & 0xFFFFFFFFull);
                i32 const cascade_index = s_cast<i32>((packed >> 24u) & 0xFFu);
                if (cascade_index < render_context.render_data.pgi_settings.cascade_count)
                {
                    auto const & cascade = render_context.render_data.pgi_settings.cascades[cascade_index];
                    i32 const window_center[3] = {
                        cascade.window_to_stable_index_offset.x + 1,
                        cascade.window_to_stable_index_offset.y + 1,
                        cascade.window_to_stable_index_offset.z + 1,
                    };
                    for (u32 axis = 0; axis < 3; ++axis)
                    {
                        i32 const picked_mod = s_cast<i32>((packed >> (8u * axis)) & 0xFFu);
                        inspect.selected_grid_coord[axis] = window_center[axis] + s_cast<i32>(s_cast<i8>(s_cast<u8>(picked_mod - window_center[axis])));
                    }
                    inspect.selected_grid_coord[3] = cascade_index;
                    inspect.has_selection = true;
                }
            }
        }
    }

    ImGuiDockNodeFlags dockspace_flags = ImGuiDockNodeFlags_PassthruCentralNode;
    ImGuiWindowFlags window_flags =
        ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoBackground |
        ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse |
        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoNavFocus | ImGuiWindowFlags_NoBringToFrontOnFocus;
    ImGuiViewport const * viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::SetNextWindowViewport(viewport->ID);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGuiID dockspace_id = ImGui::GetID("MyDockSpace");

    ImGui::Begin("DockSpace Demo", nullptr, window_flags);
    ImGui::PopStyleVar(3);
    ImGui::DockSpace(dockspace_id, ImVec2(0.0f, 0.0f), dockspace_flags);
    ImGui::End();

    if (ImGui::BeginMainMenuBar())
    {
        if (ImGui::BeginMenu("File"))
        {
            if (ImGui::MenuItem("Open"))
            {
                app_state.desired_scene_path = open_file_dialog("GLTF\0*.gltf\0");
            }
            ImGui::MenuItem("Load and convert VDB", NULL, &convert_vdb_window);
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Widgets"))
        {
            ImGui::MenuItem("Settings", NULL, &renderer_settings);
            ImGui::MenuItem("Widget Settings", NULL, &widget_settings);
            ImGui::MenuItem("Renderer Statistics", NULL, &widget_renderer_statistics);
            ImGui::MenuItem("Scene Hierarchy", NULL, &widget_scene_interface);
            ImGui::MenuItem("Camera Path Editor", NULL, &widget_camera_path_editor);
            ImGui::MenuItem("Widget Property Viewer", NULL, &widget_property_viewer);
            ImGui::MenuItem("TaskGraphDebugUi", NULL, &tg_debug_ui);
            ImGui::MenuItem("Imgui Demo", NULL, &demo_window);
            ImGui::EndMenu();
        }
        ImGui::EndMainMenuBar();
    }
    if (widget_settings)
    {
        if (ImGui::Begin("Widget Settings", nullptr, ImGuiWindowFlags_NoCollapse))
        {
            ImGui::SeparatorText("Scene graph widget settings");
            ImGui::SliderFloat("icon size", &scene_graph.icon_size, 1.0f, 50.0f);
            ImGui::SliderFloat("spacing", &scene_graph.icon_text_spacing, 1.0f, 50.0f);
            ImGui::SliderFloat("indent", &scene_graph.indent, 1.0f, 50.0f);
            ImGui::Separator();
            ImGui::InputScalarN("resolution", ImGuiDataType_U32, &render_context.render_data.settings.render_target_size, 2);
        }
        ImGui::End();
    }
    if (widget_renderer_statistics)
    {
        ui_render_statistics(render_context, app_state);
    }
    if (widget_scene_interface)
    {
        ui_scene_graph(scene);
    }
    // Per-feature debug view selectors (renderer settings) override the main debug visualization for this frame.
    debug_visualization_index_override = 0;
    if (renderer_settings)
    {
        ui_renderer_settings(render_context, app_state);
    }
    render_context.render_data.settings.debug_draw_mode = debug_visualization_index_override != 0 ? debug_visualization_index_override : debug_visualization_index;
    if (vsm_windows.view_meta_memory || vsm_windows.view_page_table || vsm_windows.view_reconstructed_shadow_map)
    {
        ui_vsm_textures(render_context);
    }
    if (widget_camera_path_editor)
    {
        path_editor.render(render_context, app_state.cinematic_camera, app_state.camera_controller);
    }
    if (widget_property_viewer)
    {
        property_viewer.render(scene_interface, scene, render_context, app_state);
    }
    if (demo_window)
    {
        ImGui::ShowDemoWindow();
    }
    if (convert_vdb_window)
    {
        ui_convert_vdb_windw(app_state, &threadpool);
    }
    // tg_resource_debug_ui(
    //     imgui_renderer, 
    //     render_context.gpu_context->device, 
    //     render_context.gpu_context->lin_clamp_sampler, 
    //     render_context.gpu_context->nearest_clamp_sampler, 
    //     render_context.tg_debug, 
    //     app_state.frame_index, 
    //     tg_debug_ui);
}

void UIEngine::ui_scene_graph(Scene const & scene)
{
    if (scene._gltf_asset_manifest.empty())
    {
        return;
    }
    bool began = false;
    if (scene_graph.begin())
    {
        began = true;
        struct StackEntry
        {
            RenderEntityId id;
            bool is_first_child;
            bool is_last_child;
            i32 accumulated_indent;
        };
        // ROOT - first/last - indent and accumulate
        //  INNER - first - indent
        //    LEAF - first - indent and unindent
        //    INNER - last - indent and accumulate
        //      LEAF - first/last - indent once and unindent twice (one accumulated from parent INNER )
        //  INNER - middle - indent and unindent
        //  INNER - last - indent and unindent twice (one accumulated from ROOT)
        std::vector<StackEntry> entity_graph_stack;
        entity_graph_stack.push_back({scene._gltf_asset_manifest.at(0).root_render_entity, true, true, -1});

        while (!entity_graph_stack.empty())
        {
            auto const top_stack_entry = entity_graph_stack.back();
            entity_graph_stack.pop_back();

            auto const & entity = *scene._render_entities.slot(top_stack_entry.id);
            // Indent if this is a first child and is not root - we don't want to indent root
            if (top_stack_entry.is_first_child && entity.type != EntityType::ROOT)
            {
                scene_graph.add_level();
            }
            RetNodeState const result = scene_graph.add_node(entity, scene);

            // Check if we are both the last child and we will add no more of our own children to the stack
            bool const should_remove_indentation = top_stack_entry.is_last_child && result == RetNodeState::CLOSED;
            // If that is the case remove our own indentation + the accumulated indentation from our parents
            if (should_remove_indentation)
            {
                // Remove all the previous indentations that were accumulated as well as our own
                for (u32 pop_count = 0; pop_count < s_cast<u32>(top_stack_entry.accumulated_indent + 1); pop_count++)
                {
                    scene_graph.remove_level();
                }
            }
            // If this node was not opened on previous frame or it is a leaf (aka has no more children)
            // it is CLOSED (maybe COLLAPSED is a better name) and we don't want to continue to the next entry on stack
            if (result != RetNodeState::OPEN) { continue; }

            // Otherwise we find collect all of our children into a vector
            /// NOTE: We collect into a vector because we want our children to be processed in the order
            //        of first -> last, but if we just pushed them directly to the stack we would have the inverse order
            //        as the first child will be pushed first and latter children would be stacked on top of it
            RenderEntityId curr_child_index = entity.first_child.value();
            std::vector<StackEntry> child_entries = {};
            while (true)
            {
                RenderEntity const * curr_child = scene._render_entities.slot(curr_child_index);
                bool const is_first_child = child_entries.empty();
                bool const is_last_child = !curr_child->next_sibling.has_value();
                // If the curenntly processed (pop from stack) node was a last child and we are adding
                // it's own last child we should accumulate the indentation so that the leaf then knows
                // how many levels of indentation it should remove
                bool const should_accumulate_remove_indent = top_stack_entry.is_last_child && is_last_child;
                i32 const accumulated_indent = should_accumulate_remove_indent ? top_stack_entry.accumulated_indent + 1 : 0;
                child_entries.push_back({.id = curr_child_index,
                    .is_first_child = is_first_child,
                    .is_last_child = is_last_child,
                    .accumulated_indent = accumulated_indent});
                if (is_last_child) { break; }
                // Move on to the next child
                curr_child_index = curr_child->next_sibling.value();
            }
            entity_graph_stack.reserve(entity_graph_stack.size() + child_entries.size());
            entity_graph_stack.insert(entity_graph_stack.end(), child_entries.rbegin(), child_entries.rend());
        }
    }
    scene_graph.end(began);
}

void UIEngine::ui_renderer_settings(RenderContext & render_context, ApplicationState & app_state)
{
    RenderGlobalData & render_data = render_context.render_data;
    if (ImGui::Begin("Renderer Settings", nullptr, ImGuiWindowFlags_NoCollapse))
    {
        ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * 0.35f);
        ImGui::SeparatorText("General settings");
        {
            if (ImGui::Button("Take Screenshot (F1)")) { app_state.request_screenshot = true; }
            ImGui::Checkbox("enable reference path trace", reinterpret_cast<bool *>(&render_data.settings.enable_reference_path_trace));
            ImGui::Checkbox("decompose scene", r_cast<bool *>(&app_state.decompose_bistro));
            {
                // GPU selection: saved to GPU_PREFERENCE_PATH, applied on the next start.
                static std::string pending = load_gpu_preference();
                auto const devices = gpu_context->instance.list_devices_properties();
                auto device_name = [&](u32 i) { return std::string(reinterpret_cast<char const *>(devices[i].device_name)); };
                std::string const current = device_name(gpu_context->physical_device_index);
                std::string const shown = pending.empty() ? current : pending;
                if (ImGui::BeginCombo("GPU (next restart)", shown.c_str()))
                {
                    for (u32 i = 0; i < devices.size(); ++i)
                    {
                        std::string const name = device_name(i);
                        bool const selected = name == shown;
                        if (ImGui::Selectable(fmt::format("{}{}##gpu{}", name, i == gpu_context->physical_device_index ? "  (running)" : "", i).c_str(), selected))
                        {
                            pending = name;
                            save_gpu_preference(name);
                        }
                        if (selected) { ImGui::SetItemDefaultFocus(); }
                    }
                    ImGui::EndCombo();
                }
                ImGui::SetItemTooltip("Running on: %s. The choice is saved to %s and used when the app starts next.", current.c_str(), GPU_PREFERENCE_PATH);
                if (!pending.empty() && pending != current)
                {
                    ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.2f, 1.0f), "Restart to switch to %s", pending.c_str());
                }
            }
            if (ImGui::CollapsingHeader("Graphics Quality", ImGuiTreeNodeFlags_DefaultOpen))
            {
                // Which systems run follows from these (graphics_quality_apply).
                auto & quality = render_context.graphics_quality;
                std::array<char const * const, 3> diffuse_gi_names = {"Flat", "Probes", "Raytraced"};
                ImGui::Combo("Diffuse Global Illumination", reinterpret_cast<i32 *>(&quality.diffuse_gi), diffuse_gi_names.data(), s_cast<i32>(diffuse_gi_names.size()));
                ImGui::SetItemTooltip("Flat: sky ambient only. Probes: PGI irradiance. Raytraced: RTGI per pixel diffuse, its ray hits are shaded with PGI (PGI keeps running).");
                std::array<char const * const, 3> specular_gi_names = {"Off", "Flat", "Probes"};
                ImGui::Combo("Specular Global Illumination", reinterpret_cast<i32 *>(&quality.specular_gi), specular_gi_names.data(), s_cast<i32>(specular_gi_names.size()));
                ImGui::SetItemTooltip("Off: no indirect specular. Flat: sky ambient. Probes: PGI radiance in the reflection direction (bent towards the normal for rough surfaces).\nPGI and RTGI are both off only with Diffuse Flat and Specular Off or Flat.");
                ImGui::Checkbox("VSync", r_cast<bool *>(&render_data.settings.enable_vsync));
                std::array<char const * const, 2> aa_modes = {
                    "NONE",
                    "SUPER_SAMPLE",
                };
                ImGui::Combo("Anti Aliasing", &render_data.settings.anti_aliasing_mode, aa_modes.data(), s_cast<i32>(aa_modes.size()));
            }
            if (ImGui::CollapsingHeader("Lights Settings"))
            {
                {
                    auto & flashlight = render_context.flashlight;
                    ImGui::SeparatorText("Flashlight");
                    ImGui::Checkbox("Flashlight (F)", &flashlight.enabled);
                    if (flashlight.enabled && !render_context.flashlight_spot_index.has_value())
                    {
                        ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.2f, 1.0f), "No free spot light slot (max %i)", MAX_SPOT_LIGHTS);
                    }
                    ImGui::ColorEdit3("Flashlight Color", &flashlight.color.x);
                    ImGui::DragFloat("Flashlight Intensity (cd)", &flashlight.intensity, 10.0f, 0.0f, 1'000'000.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
                    ImGui::DragFloat("Flashlight Range", &flashlight.range, 0.5f, 0.1f, 1000.0f);
                    ImGui::SliderAngle("Flashlight Inner Angle", &flashlight.inner_cone_angle, 0.0f, 89.0f);
                    ImGui::SliderAngle("Flashlight Outer Angle", &flashlight.outer_cone_angle, 0.5f, 89.0f);
                    ImGui::DragFloat3("Flashlight Offset", &flashlight.offset.x, 0.01f, -2.0f, 2.0f);
                    ImGui::SetItemTooltip("Camera space: x right, y up, z backwards");
                    ImGui::Separator();
                }
                {
                    debug_mode_sub_selector("lights debug visualization", &lights_debug_visualization, {
                        DEBUG_DRAW_MODE_DIRECT_DIFFUSE,
                        DEBUG_DRAW_MODE_DIRECT_SPECULAR,
                        DEBUG_DRAW_MODE_INDIRECT_DIFFUSE,
                        DEBUG_DRAW_MODE_INDIRECT_DIFFUSE_AO,
                        DEBUG_DRAW_MODE_AO,
                        DEBUG_DRAW_MODE_INDIRECT_SPECULAR,
                        DEBUG_DRAW_MODE_ALL_DIFFUSE,
                        DEBUG_DRAW_MODE_ALL_SPECULAR,
                        DEBUG_DRAW_MODE_ALL_LIGHTING,
                        DEBUG_DRAW_MODE_SHADE_OPAQUE_CLOCKS,
                        DEBUG_DRAW_MODE_LIGHT_MASK_VOLUME,
                        DEBUG_DRAW_MODE_ALBEDO,
                        DEBUG_DRAW_MODE_ROUGHNESS,
                        DEBUG_DRAW_MODE_METALNESS,
                        DEBUG_DRAW_MODE_MAPPED_NORMAL,
                    }, debug_visualization_index_override);
                }
                ImGui::InputFloat3("Mask Volume Size", &render_data.light_settings.mask_volume_size.x);
                ImGui::InputInt3("Mask Volume Cell Count", &render_data.light_settings.mask_volume_cell_count.x);
                ImGui::Checkbox("Cull All Point Lights", r_cast<bool*>(&render_data.light_settings.cull_all_point_lights));
                ImGui::Checkbox("Cull All Spot Lights", r_cast<bool*>(&render_data.light_settings.cull_all_spot_lights));
                ImGui::Checkbox("Draw Point Light Influence", r_cast<bool*>(&render_data.light_settings.debug_draw_point_influence));
                ImGui::Checkbox("Draw Spot Light Influence", r_cast<bool*>(&render_data.light_settings.debug_draw_spot_influence));
                ImGui::Checkbox("Mark Influence", r_cast<bool*>(&render_data.light_settings.debug_mark_influence));
                ImGui::Checkbox("Mark Influence Shadowed", r_cast<bool*>(&render_data.light_settings.debug_mark_influence_shadowed));
                ImGui::SliderInt("Debug Point Light Idx", &render_data.light_settings.selected_debug_point_light, -1, render_data.light_settings.point_light_count-1);
                ImGui::SliderInt("Debug Spot Light Idx", &render_data.light_settings.selected_debug_spot_light, -1, render_data.light_settings.spot_light_count-1);
            }
            
            if (ImGui::CollapsingHeader("Debug"))
            {
                auto const & modes = DEBUG_DRAW_MODE_NAMES;
                tido::ui::filter_combo("debug visualization", &debug_visualization_index, modes.data(), s_cast<i32>(modes.size()));
                ImGui::InputFloat("debug visualization scale", &render_data.settings.debug_visualization_scale);
                ImGui::SliderFloat("debug visualization blend", &render_data.settings.debug_visualization_blend, 0.0f, 1.0f);
                ImGui::SetItemTooltip("0 = debug overlay blended max with normal image, 1 = full debug overlay");
                ImGui::SliderInt("debug visualization tile", &render_data.settings.debug_visualization_tile, -1, 15);
                ImGui::SetItemTooltip("-1 = full screen, 0-15 = draw into that tile slot (4x4 grid)");

                ImGui::SeparatorText("Debug Tape");
                ImGui::TextUnformatted("Graphs the per-frame general readback debug_value float4 (x=red, y=green, z=blue, w=yellow).");
                {
                    auto & debug_ctx = render_context.gpu_context->shader_debug_context;

                    daxa_f32vec4 const latest = render_context.general_readback.debug_value;
                    daxa_f32vec4 const smoothed = debug_ctx.tape_smoothed;
                    ImGui::Text("latest:   (% 10.4f, % 10.4f, % 10.4f, % 10.4f)", latest.x, latest.y, latest.z, latest.w);
                    ImGui::Text("smoothed: (% 10.4f, % 10.4f, % 10.4f, % 10.4f)", smoothed.x, smoothed.y, smoothed.z, smoothed.w);
                    ImGui::SetItemTooltip("Exponential moving average, blend factor 1/64 per frame.");

                    static int tape_history = 512;
                    static bool tape_auto_fit = true;
                    static float tape_y_scale = 1.0f;
                    ImGui::SliderInt("tape history (frames)", &tape_history, 16, SHADER_DEBUG_TAPE_SIZE);
                    ImGui::Checkbox("tape auto fit Y", &tape_auto_fit);
                    if (!tape_auto_fit)
                    {
                        ImGui::SameLine();
                        ImGui::SetNextItemWidth(200.0f);
                        ImGui::SliderFloat("Y scale", &tape_y_scale, 0.001f, 1000.0f, "%.3f", ImGuiSliderFlags_Logarithmic);
                    }

                    const i32 count = std::min<i32>(tape_history, SHADER_DEBUG_TAPE_SIZE);
                    const u32 frame_index = render_context.render_data.frame_index;
                    static std::vector<float> xs = {};
                    static std::array<std::vector<float>, 4> ys = {};
                    xs.resize(count);
                    for (auto & y : ys) { y.resize(count); }
                    // Unwrap the ring oldest -> newest. x is "frames ago" (negative), 0 = latest.
                    for (i32 i = 0; i < count; ++i)
                    {
                        const u32 slot = (frame_index - u32(count - 1 - i)) & (SHADER_DEBUG_TAPE_SIZE - 1);
                        const daxa_f32vec4 v = debug_ctx.tape[slot];
                        xs[i] = static_cast<float>(i - (count - 1));
                        ys[0][i] = v.x; ys[1][i] = v.y; ys[2][i] = v.z; ys[3][i] = v.w;
                    }

                    const ImVec4 line_colors[4] = {
                        ImVec4{1.0f, 0.0f, 0.0f, 1.0f}, // x -> red
                        ImVec4{0.0f, 1.0f, 0.0f, 1.0f}, // y -> green
                        ImVec4{0.2f, 0.4f, 1.0f, 1.0f}, // z -> blue
                        ImVec4{1.0f, 1.0f, 0.0f, 1.0f}, // w -> yellow
                    };
                    const char * const channel_names[4] = {"x", "y", "z", "w"};
                    if (ImPlot::BeginPlot("##debug_tape", {ImGui::GetContentRegionAvail().x, 200.0f}))
                    {
                        const ImPlotAxisFlags y_flags = tape_auto_fit ? ImPlotAxisFlags_AutoFit : ImPlotAxisFlags_None;
                        ImPlot::SetupAxes("frames ago", "value", ImPlotAxisFlags_AutoFit, y_flags);
                        if (!tape_auto_fit)
                        {
                            ImPlot::SetupAxisLimits(ImAxis_Y1, -tape_y_scale, tape_y_scale, ImGuiCond_Always);
                        }
                        for (i32 c = 0; c < 4; ++c)
                        {
                            ImPlot::PushStyleColor(ImPlotCol_Line, ImGui::ColorConvertFloat4ToU32(line_colors[c]));
                            ImPlot::PlotLine(channel_names[c], xs.data(), ys[c].data(), count);
                            ImPlot::PopStyleColor();
                        }
                        ImPlot::EndPlot();
                    }
                }
            }
            if (ImGui::CollapsingHeader("Shading Settings"))
            {
                auto debug_material_quality = std::array{
                    "NONE",           // SHADING_QUALITY_NONE
                    "LOW",            // SHADING_QUALITY_LOW
                    "HIGH",           // SHADING_QUALITY_HIGH
                };
                ImGui::Combo("debug material quality", &render_data.settings.debug_material_quality, debug_material_quality.data(), s_cast<i32>(debug_material_quality.size()));
                ImGui::Checkbox("enable emissives", r_cast<bool *>(&render_data.settings.enable_emissives));
                ImGui::SetItemTooltip("When off, emissive material contribution is dropped everywhere.");
            }
            if (ImGui::CollapsingHeader("Geometry"))
            {
                ImGui::InputInt("override_lod", &render_data.settings.lod_override);
                ImGui::InputFloat("lod_acceptable_pixel_error", &render_data.settings.lod_acceptable_pixel_error);
                ImGui::SetItemTooltip("Pixel errors below one are necessary to avoid shading issues as normals are more sensitive to lodding then positions");
                ImGui::Checkbox("auto lod bias", r_cast<bool *>(&render_data.settings.enable_auto_lod_bias));
                ImGui::SetItemTooltip("Raises the lod bias when the visbuffer mesh/meshlet buffers run above the usage soft limit (sharply above 100%%), slowly lowers it again otherwise.");
                ImGui::BeginDisabled(render_data.settings.enable_auto_lod_bias);
                ImGui::SliderFloat("lod bias", &render_data.settings.lod_bias, 0.0f, RenderContext::AUTO_LOD_BIAS_MAX);
                ImGui::SetItemTooltip("log2 scale on the acceptable pixel error.");
                ImGui::EndDisabled();
                ImGui::SameLine();
                if (ImGui::SmallButton("reset##lod_bias"))
                {
                    render_data.settings.lod_bias = 0.0f;
                }
            }
            if (ImGui::CollapsingHeader("Task Graph"))
            {
                ImGui::Checkbox("enable async compute", r_cast<bool *>(&render_data.settings.enable_async_compute));
                ImGui::Checkbox("enable memory aliasing", r_cast<bool *>(&render_data.settings.enable_memory_aliasing));
                ImGui::Checkbox("enable task reordering", r_cast<bool *>(&render_data.settings.enable_task_reordering));
                ImGui::Checkbox("optimize transient lifetimes", r_cast<bool *>(&render_data.settings.optimize_transient_lifetimes));
            }
        }
        ImGui::SeparatorText("Features");
        {
            if (ImGui::CollapsingHeader("Visbuffer Pipeline Settings"))
            {
                {
                    debug_mode_sub_selector("visbuffer debug visualization", &visbuffer_debug_visualization, {
                        DEBUG_DRAW_MODE_OVERDRAW,
                        DEBUG_DRAW_MODE_TRIANGLE_CONNECTIVITY,
                        DEBUG_DRAW_MODE_TRIANGLE_ID,
                        DEBUG_DRAW_MODE_MESHLET_ID,
                        DEBUG_DRAW_MODE_MESH_ID,
                        DEBUG_DRAW_MODE_MESH_GROUP_ID,
                        DEBUG_DRAW_MODE_ENTITY_ID,
                        DEBUG_DRAW_MODE_MESH_LOD,
                        DEBUG_DRAW_MODE_DEPTH,
                        DEBUG_DRAW_MODE_ALBEDO,
                        DEBUG_DRAW_MODE_ROUGHNESS,
                        DEBUG_DRAW_MODE_METALNESS,
                        DEBUG_DRAW_MODE_UV,
                        DEBUG_DRAW_MODE_FACE_NORMAL,
                        DEBUG_DRAW_MODE_SMOOTH_NORMAL,
                        DEBUG_DRAW_MODE_MAPPED_NORMAL,
                        DEBUG_DRAW_MODE_FACE_TANGENT,
                        DEBUG_DRAW_MODE_SMOOTH_TANGENT,
                    }, debug_visualization_index_override);
                }
                ImGui::Checkbox("enable_mesh_cull", reinterpret_cast<bool *>(&render_data.settings.enable_mesh_cull));
                ImGui::Checkbox("enable_meshlet_cull", reinterpret_cast<bool *>(&render_data.settings.enable_meshlet_cull));
                ImGui::Checkbox("enable_triangle_cull", reinterpret_cast<bool *>(&render_data.settings.enable_triangle_cull));
                ImGui::Checkbox("enable_separate_compute_meshlet_culling", reinterpret_cast<bool *>(&render_data.settings.enable_separate_compute_meshlet_culling));
                ImGui::Checkbox("enable_prefix_sum_work_expansion", reinterpret_cast<bool *>(&render_data.settings.enable_prefix_sum_work_expansion));
                ImGui::SliderFloat("buffer usage soft limit", &render_data.settings.visbuffer_usage_soft_limit, 0.1f, 1.0f, "%.2f");
                ImGui::SetItemTooltip("Relative mesh/meshlet buffer usage above which the auto lod bias starts rising.\nThe bias descends again once usage is 0.1 below this limit.");
            }
            if (ImGui::CollapsingHeader("PGI Settings"))
            {
                {
                    debug_mode_sub_selector("pgi debug visualization", &pgi_debug_visualization, {
                        DEBUG_DRAW_MODE_PGI_EVAL_CLOCKS,
                        DEBUG_DRAW_MODE_PGI_CASCADE_SMOOTH,
                        DEBUG_DRAW_MODE_PGI_CASCADE_ABSOLUTE,
                        DEBUG_DRAW_MODE_PGI_LOW_QUALITY_SAMPLING,
                        DEBUG_DRAW_MODE_PGI_IRRADIANCE,
                        DEBUG_DRAW_MODE_PGI_RADIANCE,
                        DEBUG_DRAW_MODE_PGI_REFLECTIONS,
                        DEBUG_DRAW_MODE_INDIRECT_DIFFUSE,
                        DEBUG_DRAW_MODE_INDIRECT_DIFFUSE_AO,
                        DEBUG_DRAW_MODE_AO,
                        DEBUG_DRAW_MODE_ALL_DIFFUSE,
                    }, debug_visualization_index_override);
                }
                ImGui::Checkbox("Enable Probe Repositioning", reinterpret_cast<bool *>(&render_data.pgi_settings.probe_repositioning));
                ImGui::Checkbox("Enable Probe Repositioning Spring", reinterpret_cast<bool *>(&render_data.pgi_settings.probe_repositioning_spring_force));
                ImGui::InputInt("Cascade Count", &render_data.pgi_settings.cascade_count);
                ImGui::SliderFloat("Cascade Blend", &render_data.pgi_settings.cascade_blend, 0.0f, 1.0f);
                auto update_rates = std::array{
                    "FULL",    // PGI_UPDATE_RATE_FULL
                    "1_OF_2",  // PGI_UPDATE_RATE_1_OF_2
                    "1_OF_8",  // PGI_UPDATE_RATE_1_OF_8
                    "1_OF_16", // PGI_UPDATE_RATE_1_OF_16
                    "1_OF_32", // PGI_UPDATE_RATE_1_OF_32
                    "1_OF_64", // PGI_UPDATE_RATE_1_OF_64
                };
                ImGui::Combo("Update Rate", &render_data.pgi_settings.update_rate, update_rates.data(), s_cast<i32>(update_rates.size()));
                ImGui::SliderFloat("Probe Atlas Size", &render_data.pgi_settings.probe_atlas_size, 0.01f, 1.0f, "%.2f");
                ImGui::SetItemTooltip("Probe atlas slots relative to the worst case (every probe of every cascade active).\nOnly active probes own a slot, requested probes that get none (atlas full) stay inactive.");
                ImGui::InputInt("Probe Resolution", &render_data.pgi_settings.probe_resolution);
                ImGui::SetItemTooltip("Texels per side of the probe radiance, visibility and trace.");
                ImGui::InputInt("Probe Irradiance Resolution", &render_data.pgi_settings.probe_irradiance_resolution);
                ImGui::Checkbox("Probe Firefly Filter", reinterpret_cast<bool *>(&render_data.pgi_settings.probe_firefly_filter));
                ImGui::SetItemTooltip("Scale down trace texels that are more than 32 times brighter than the texel's last irradiance before they are integrated.");
                ImGui::Checkbox("Probe Ray Guiding", reinterpret_cast<bool *>(&render_data.pgi_settings.probe_ray_guiding));
                ImGui::SetItemTooltip("Distribute the probe rays over the probe texels by the radiance of the texels (floored by the base fraction)\ninstead of one ray per texel. Needs the probe trace resolution to equal the probe surface resolution.");
                {
                    bool const guiding_active = render_data.pgi_settings.probe_ray_guiding;
                    ImGui::BeginDisabled(!guiding_active);
                    ImGui::InputFloat("Rays Per Texel", &render_data.pgi_settings.probe_rays_per_texel, 0.25f, 1.0f, "%.3f");
                    ImGui::EndDisabled();
                    ImGui::SetItemTooltip("Rays per probe trace texel (1 = one ray per texel on average). Only with probe ray guiding: the guiding distributes\nthe probe's ceil(texels * this) rays by the radiance of the texels. Without guiding every texel gets exactly one ray.\nRays per probe now: %u", render_data.pgi_settings.probe_ray_count);
                }
                ImGui::SliderFloat("Min Texel Importance", &render_data.pgi_settings.probe_ray_min_importance, 0.0f, 1.0f);
                ImGui::SetItemTooltip("Every probe texel gets at least this importance, exactly (a share of the rays is spread uniformly). Importance of a probe texel = its share of the probe's rays relative to a uniform spread. 1 = the mean: one ray per texel on average(this is then multiplied with Rays Per Texel).\nA clamp of importance 1 therefore shoots exactly 1 ray per texel (times Rays Per Texel), 16 = at most 16 times that.");
                ImGui::SliderFloat("Max Texel Importance", &render_data.pgi_settings.probe_ray_max_importance, 1.0f, 128.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
                ImGui::SetItemTooltip("No probe texel gets more than this importance, exactly: the texels above it are clamped to it and the freed rays go to the other texels. Importance of a probe texel = its share of the probe's rays relative to a uniform spread. 1 = the mean: one ray per texel on average(this is then multiplied with Rays Per Texel).\nA clamp of importance 1 therefore shoots exactly 1 ray per texel (times Rays Per Texel), 16 = at most 16 times that.");
                ImGui::Checkbox("Direct Trace Dispatch", reinterpret_cast<bool *>(&render_data.pgi_settings.probe_trace_direct_dispatch));
                ImGui::SetItemTooltip("Dispatch the probe rays directly over the worst case number of probes (update rate and update list size) and let the raygen exit early,\ninstead of the indirect dispatch over the exact number of rays.");
                ImGui::InputFloat3("Probe range", &render_data.pgi_settings.probe_range.x);
                ImGui::InputInt3("Probe Count", &render_data.pgi_settings.probe_count.x);
                ImGui::SeparatorText("Debug");
                // The influence lines are produced while sampling PGI for the screen (screen irradiance pass), which does not run while RTGI is on.
                ImGui::BeginDisabled(render_data.rtgi_settings.enabled != 0);
                ImGui::Checkbox("Debug Draw Probe Influence", reinterpret_cast<bool *>(&render_data.pgi_settings.debug_probe_influence));
                ImGui::EndDisabled();
                if (render_data.rtgi_settings.enabled != 0)
                {
                    ImGui::SetItemTooltip("RTGI must be off for this debug view to work: the probe influence is drawn while PGI is sampled for the screen, which does not happen while RTGI is on.");
                }
                ImGui::Checkbox("Debug Draw Probe Repositioning", reinterpret_cast<bool *>(&render_data.pgi_settings.debug_draw_repositioning));
                ImGui::Checkbox("Debug Draw Probe Repositioning Forces", reinterpret_cast<bool *>(&render_data.pgi_settings.debug_draw_repositioning_forces));
                ImGui::Checkbox("Debug Draw Probe Grid", reinterpret_cast<bool *>(&render_data.pgi_settings.debug_draw_grid));
                auto debug_daw_modes = std::array{
                    "OFF",                  // PGI_DEBUG_PROBE_DRAW_MODE_OFF
                    "IRRADIANCE",           // PGI_DEBUG_PROBE_DRAW_MODE_IRRADIANCE
                    "RADIANCE",             // PGI_DEBUG_PROBE_DRAW_MODE_RADIANCE
                    "RADIANCE_REFLECTION",  // PGI_DEBUG_PROBE_DRAW_MODE_RADIANCE_REFLECTION
                    "DISTANCE",             // PGI_DEBUG_PROBE_DRAW_MODE_DISTANCE
                    "UNCERTAINTY",          // PGI_DEBUG_PROBE_DRAW_MODE_UNCERTAINTY
                    "COLOR_TEXEL",          // PGI_DEBUG_PROBE_DRAW_MODE_COLOR_TEXEL
                    "DEPTH_TEXEL",          // PGI_DEBUG_PROBE_DRAW_MODE_DEPTH_TEXEL
                    "UV",                   // PGI_DEBUG_PROBE_DRAW_MODE_UV
                    "NORMAL",               // PGI_DEBUG_PROBE_DRAW_MODE_NORMAL
                    "HYSTERESIS",           // PGI_DEBUG_PROBE_DRAW_MODE_HYSTERESIS
                    "REQUEST_LIFETIME",     // PGI_DEBUG_PROBE_DRAW_MODE_REQUEST_LIFETIME
                };
                tido::ui::filter_combo("Debug Probe Draw", &render_data.pgi_settings.debug_probe_draw_mode, debug_daw_modes.data(), s_cast<i32>(debug_daw_modes.size()));
                ImGui::InputInt("Debug Force Cascade", &render_data.pgi_settings.debug_force_cascade);

                ImGui::SeparatorText("Probe Inspection");
                auto & inspect = render_context.pgi_inspect;
                ImGui::Checkbox("Pick Probes (click in viewport)", &inspect.enabled);
                ImGui::SetItemTooltip("Click a probe in the viewport to select it. The probes are picked even if the debug probe draw is off (then invisible).");
                ImGui::Checkbox("Show Probe Rays", &inspect.show_rays);
                ImGui::SetItemTooltip("Draws the rays the selected probe shot with its last trace. Color = radiance, dark red = backface hit.\nA probe is only traced on the frames it is updated (update rate).");
                if (inspect.has_selection)
                {
                    ImGui::SameLine();
                    if (ImGui::Button("Clear Selection"))
                    {
                        inspect.has_selection = false;
                    }
                }
                PGIInspectData const * data = inspect.data;
                bool const data_matches = inspect.has_selection && data != nullptr && data->valid != 0u &&
                    data->grid_coord.x == inspect.selected_grid_coord[0] && data->grid_coord.y == inspect.selected_grid_coord[1] &&
                    data->grid_coord.z == inspect.selected_grid_coord[2] && data->grid_coord.w == inspect.selected_grid_coord[3];
                bool const data_valid = data_matches && data->in_window != 0u;
                if (!inspect.has_selection)
                {
                    ImGui::TextUnformatted("No probe selected.");
                }
                else
                {
                    ImGui::Text("Selected probe grid coordinate (%d, %d, %d) cascade %d", inspect.selected_grid_coord[0], inspect.selected_grid_coord[1], inspect.selected_grid_coord[2], inspect.selected_grid_coord[3]);
                    if (data_matches && !data_valid)
                    {
                        ImGui::TextUnformatted("The probe is outside of the probe window.");
                    }
                    else if (!data_valid)
                    {
                        ImGui::TextUnformatted(inspect.enabled ? "Waiting for the inspection data..." : "Enable probe picking to inspect the probe.");
                    }
                }
                if (data_valid)
                {
                    u32 const frame_index = render_context.render_data.frame_index;
                    ImGui::Text("Position (%.2f, %.2f, %.2f)  validity %.2f", data->probe_position.x, data->probe_position.y, data->probe_position.z, data->validity);
                    if (data->ray_frame == 0xFFFFFFFFu)
                    {
                        ImGui::TextUnformatted("Rays: not traced since the selection (the probe is traced when it is updated).");
                    }
                    else
                    {
                        ImGui::Text("Rays: %u, traced %u frames ago", data->ray_count, frame_index - data->ray_frame);
                    }

                    {
                        // Request counters: the probe lives while any of the (up to 8) cells it is a vertex of has a running request timer.
                        // Overall metrics only: the longest timers over those cells.
                        ImGui::SeparatorText("Requests");
                        u32 max_direct = 0u;
                        u32 max_indirect = 0u;
                        for (u32 c = 0; c < 8; ++c)
                        {
                            if (data->request_cell_direct[c] != 0xFFFFFFFFu)
                            {
                                max_direct = std::max(max_direct, data->request_cell_direct[c]);
                                max_indirect = std::max(max_indirect, data->request_cell_indirect[c]);
                            }
                        }
                        // Same relative life as the REQUEST_LIFETIME probe draw: the longest timer relative to the value a request sets, 1 = just requested, 0 = deleted next.
                        f32 const direct_life = std::clamp(s_cast<f32>(max_direct) / s_cast<f32>(PGI_REQUEST_DIRECT_TIMER_MAX), 0.0f, 1.0f);
                        f32 const indirect_life = std::clamp(s_cast<f32>(max_indirect) / s_cast<f32>(PGI_REQUEST_INDIRECT_TIMER_MAX), 0.0f, 1.0f);
                        {
                            f32 const life = std::max(direct_life, indirect_life);
                            char overlay[64];
                            std::snprintf(overlay, sizeof(overlay), "life %.0f%% (%s)", life * 100.0f, direct_life >= indirect_life ? "direct" : "indirect only");
                            ImGui::ProgressBar(life, ImVec2(-FLT_MIN, 0.0f), overlay);
                            ImGui::SetItemTooltip("Relative life of the probe: the largest request timer of its cells relative to the value a request sets it to\n(direct 63, indirect 255). 100%% = just requested, 0%% = deleted on the next update. Same as the REQUEST_LIFETIME probe draw.");
                        }
                        {
                            char direct_text[32];
                            char indirect_text[32];
                            std::snprintf(direct_text, sizeof(direct_text), "%u / %d", max_direct, PGI_REQUEST_DIRECT_TIMER_MAX);
                            std::snprintf(indirect_text, sizeof(indirect_text), "%u / %d", max_indirect, PGI_REQUEST_INDIRECT_TIMER_MAX);
                            ImGui::ProgressBar(direct_life, ImVec2(ImGui::GetContentRegionAvail().x * 0.5f - ImGui::GetStyle().ItemSpacing.x * 0.5f, 0.0f), direct_text);
                            ImGui::SetItemTooltip("Longest direct request timer of the probe's cells.");
                            ImGui::SameLine();
                            ImGui::ProgressBar(indirect_life, ImVec2(-FLT_MIN, 0.0f), indirect_text);
                            ImGui::SetItemTooltip("Longest indirect request timer of the probe's cells.");
                        }
                        if (data->requested != 0u)
                        {
                            ImGui::Text("Requested, deleted in %u frames if nothing requests it again.", std::max(max_direct, max_indirect));
                        }
                        else if (data->is_new_probe != 0u)
                        {
                            ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.2f, 1.0f), "NEW probe: it came into existence by the window moving, no request yet.");
                        }
                        else
                        {
                            ImGui::TextColored(ImVec4(1.0f, 0.3f, 0.3f, 1.0f), "NOT requested: all cell timers are 0, the probe info is reset (deleted).");
                        }
                    }

                    u32 const res = std::min<u32>(data->color_resolution, 48u);
                    u32 const texel_count = res * res;
                    static bool normalize_view = true;
                    static f32 view_gain = 1.0f;
                    ImGui::Checkbox("Normalize View", &normalize_view);
                    ImGui::SetItemTooltip("Scales radiance and irradiance so the brightest texel is white.");
                    ImGui::SliderFloat("View Gain", &view_gain, 0.01f, 100.0f, "%.2f", ImGuiSliderFlags_Logarithmic);

                    // Flat octahedral view of the probe texels, nearest sampled. color_of(i) -> ImVec4, tooltip_of(i) draws the tooltip body.
                    // One size for all views: measured once here, the available width shrinks while views are placed on the same line.
                    f32 const view_size = std::clamp((ImGui::GetContentRegionAvail().x - 2.0f * ImGui::GetStyle().ItemSpacing.x) / 3.0f, 96.0f, 192.0f);
                    auto draw_octahedral = [&](char const * label, u32 const res, auto const & color_of, auto const & tooltip_of)
                    {
                        u32 const texel_count = res * res;
                        f32 const size = view_size;
                        ImGui::BeginGroup();
                        ImGui::TextUnformatted(label);
                        ImVec2 const origin = ImGui::GetCursorScreenPos();
                        ImGui::InvisibleButton(label, ImVec2(size, size));
                        ImDrawList * draw = ImGui::GetWindowDrawList();
                        f32 const cell = size / s_cast<f32>(res);
                        for (u32 i = 0; i < texel_count; ++i)
                        {
                            u32 const y = i / res;
                            u32 const x = i - y * res;
                            ImVec2 const min = ImVec2(origin.x + s_cast<f32>(x) * cell, origin.y + s_cast<f32>(y) * cell);
                            draw->AddRectFilled(min, ImVec2(min.x + cell, min.y + cell), ImGui::ColorConvertFloat4ToU32(color_of(i)));
                        }
                        if (ImGui::IsItemHovered())
                        {
                            ImVec2 const mouse = ImGui::GetMousePos();
                            u32 const x = std::min(res - 1u, s_cast<u32>(std::max(0.0f, (mouse.x - origin.x) / cell)));
                            u32 const y = std::min(res - 1u, s_cast<u32>(std::max(0.0f, (mouse.y - origin.y) / cell)));
                            if (ImGui::BeginTooltip())
                            {
                                ImGui::Text("texel (%u, %u)", x, y);
                                tooltip_of(y * res + x);
                                ImGui::EndTooltip();
                            }
                        }
                        ImGui::EndGroup();
                    };
                    auto const rgb_view = [&](daxa_f32vec4 const * texels)
                    {
                        f32 max_value = 0.0f;
                        for (u32 i = 0; i < texel_count; ++i)
                        {
                            max_value = std::max(max_value, std::max(texels[i].x, std::max(texels[i].y, texels[i].z)));
                        }
                        return (normalize_view ? (1.0f / std::max(max_value, 1e-8f)) : 1.0f) * view_gain;
                    };
                    auto const display = [](f32 v) { return std::pow(std::clamp(v, 0.0f, 1.0f), 1.0f / 2.2f); };
                    {
                        f32 const scale = rgb_view(data->radiance);
                        draw_octahedral("Radiance", res, [&](u32 i) { auto const & t = data->radiance[i]; return ImVec4(display(t.x * scale), display(t.y * scale), display(t.z * scale), 1.0f); },
                            [&](u32 i) { auto const & t = data->radiance[i]; ImGui::Text("radiance (%.4f, %.4f, %.4f)", t.x, t.y, t.z); });
                    }
                    ImGui::SameLine();
                    {
                        f32 const scale = rgb_view(data->irradiance);
                        draw_octahedral("Irradiance", std::clamp<u32>(data->irradiance_resolution, 1u, res), [&](u32 i) { auto const & t = data->irradiance[i]; return ImVec4(display(t.x * scale), display(t.y * scale), display(t.z * scale), 1.0f); },
                            [&](u32 i) { auto const & t = data->irradiance[i]; ImGui::Text("irradiance (%.4f, %.4f, %.4f)\nhysteresis %.3f", t.x, t.y, t.z, t.w); });
                    }
                    ImGui::SameLine();
                    {
                        // Ray sampling pdf relative to uniform from the cdf (1 = uniform).
                        auto const pdf_of = [&](u32 i)
                        {
                            u32 const previous = i == 0u ? 0u : data->cdf[i - 1u];
                            return s_cast<f32>(data->cdf[i] - previous) * s_cast<f32>(texel_count) / s_cast<f32>(1u << 24u);
                        };
                        f32 max_pdf = 1e-8f;
                        for (u32 i = 0; i < texel_count; ++i)
                        {
                            max_pdf = std::max(max_pdf, pdf_of(i));
                        }
                        draw_octahedral("Ray Sampling", res, [&](u32 i) { f32 const v = std::pow(pdf_of(i) / max_pdf, 1.0f / 2.2f); return ImVec4(v, v, v, 1.0f); },
                            [&](u32 i)
                            {
                                // Rays the texel gets: its share of the cdf times the rays of the probe (one ray per texel on average = x1).
                                f32 const rays_per_probe = s_cast<f32>(render_data.pgi_settings.probe_ray_count);
                                ImGui::Text("ray pdf %.3f x uniform\nexpected rays %.2f (of %.0f per probe, %.2f per texel on average)", pdf_of(i),
                                    pdf_of(i) * rays_per_probe / s_cast<f32>(texel_count), rays_per_probe, rays_per_probe / s_cast<f32>(texel_count));
                            });
                    }
                    {
                        // Second row: hysteresis (radiance .a = the irradiance texel's, the blend weight of the old value, 0..0.95) and depth (visibility mean ray distance).
                        f32 mean_hysteresis = 0.0f;
                        for (u32 i = 0; i < texel_count; ++i)
                        {
                            mean_hysteresis += data->radiance[i].w;
                        }
                        mean_hysteresis /= s_cast<f32>(texel_count);
                        draw_octahedral("Hysteresis", res, [&](u32 i) { f32 const v = std::clamp(data->radiance[i].w, 0.0f, 1.0f); return ImVec4(v, v, v, 1.0f); },
                            [&](u32 i) { ImGui::Text("hysteresis %.3f (probe mean %.3f)", data->radiance[i].w, mean_hysteresis); });
                    }
                    ImGui::SameLine();
                    {
                        // Depth: mean ray distance relative to the longest distance the probe rays are drawn at, backface hits (negative) in red.
                        u32 const vis_res = std::clamp<u32>(data->visibility_resolution, 1u, 48u);
                        f32 const depth_range = std::max(data->max_visibility_distance * 1.5f, 1e-6f);
                        draw_octahedral("Depth", vis_res, [&](u32 i)
                            {
                                f32 const d = data->visibility[i].x;
                                f32 const v = std::clamp(std::abs(d) / depth_range, 0.0f, 1.0f);
                                return d < 0.0f ? ImVec4(v, 0.0f, 0.0f, 1.0f) : ImVec4(v, v, v, 1.0f);
                            },
                            [&](u32 i)
                            {
                                auto const & t = data->visibility[i];
                                ImGui::Text("mean distance %.3f%s\ndeviation %.3f\n(white = %.2f)", std::abs(t.x), t.x < 0.0f ? " (backface)" : "", t.y, depth_range);
                            });
                    }
                }
            }
            if (ImGui::CollapsingHeader("RTGI Settings"))
            {
                debug_mode_sub_selector("rtgi debug visualization", &rtgi_debug_visualization, {
                    DEBUG_DRAW_MODE_RTGI_DEBUG_PRIMARY_TRACE,
                    DEBUG_DRAW_MODE_RTGI_TRACE_CLOCKS,
                    DEBUG_DRAW_MODE_RTGI_RAYS_SHOT,
                    DEBUG_DRAW_MODE_RTGI_RAYS_PER_TILE,
                    DEBUG_DRAW_MODE_RTGI_GUIDE_DIRECTION,
                    DEBUG_DRAW_MODE_RTGI_GUIDE_LOW_RES_DIRECTION,
                    DEBUG_DRAW_MODE_RTGI_DIFFUSE_AO_GUIDE,
                    DEBUG_DRAW_MODE_RTGI_DIFFUSE_PERCEPTUAL_MEAN,
                    DEBUG_DRAW_MODE_RTGI_DIFFUSE_AO_GUIDE_TEMPORAL,
                    DEBUG_DRAW_MODE_RTGI_DIFFUSE_PERCEPTUAL_MEAN_TEMPORAL,
                    DEBUG_DRAW_MODE_RTGI_DIFFUSE_SAMPLE_COUNT,
                    DEBUG_DRAW_MODE_RTGI_DIFFUSE_TEMPORAL_REACTIVITY,
                    DEBUG_DRAW_MODE_RTGI_HASH_GRID_CELLS,
                    DEBUG_DRAW_MODE_RTGI_HASH_GRID_RADIANCE,
                    DEBUG_DRAW_MODE_RTGI_HASH_GRID_SAMPLE_COUNT,
                    DEBUG_DRAW_MODE_RTGI_HASH_GRID_RADIANCE_JITTERED,
                    DEBUG_DRAW_MODE_INDIRECT_DIFFUSE,
                    DEBUG_DRAW_MODE_INDIRECT_DIFFUSE_AO,
                    DEBUG_DRAW_MODE_AO,
                    DEBUG_DRAW_MODE_DIRECT_SPECULAR,
                    DEBUG_DRAW_MODE_INDIRECT_SPECULAR,
                    DEBUG_DRAW_MODE_ALL_DIFFUSE,
                    DEBUG_DRAW_MODE_ALL_SPECULAR,
                    DEBUG_DRAW_MODE_ALL_LIGHTING,
                    DEBUG_DRAW_MODE_ROUGHNESS,
                    DEBUG_DRAW_MODE_METALNESS,
                }, debug_visualization_index_override);
                // Accumulated GPU time (microseconds) for a set of render-time slots.
                auto rtgi_section_us = [&](std::initializer_list<u32> indices) -> f32 {
                    u64 sum = 0;
                    for (u32 i : indices) { sum += render_context.render_times.get_average(i); }
                    return static_cast<f32>(sum) * 0.001f;
                };
                // Section tree node that shows the section's accumulated GPU time on its header line.
                auto rtgi_section = [&](char const * name, std::initializer_list<u32> indices) -> bool {
                    bool const open = ImGui::TreeNodeEx(name, ImGuiTreeNodeFlags_None);
                    if (indices.size() > 0) // sections without timers (e.g. Material Overrides) show no time
                    {
                        ImGui::SameLine();
                        ImGui::TextDisabled("%8.1f us", rtgi_section_us(indices));
                    }
                    return open;
                };
                // Per-category sub blocks (General / Diffuse / ...). PushID keeps same-named controls apart.
                auto rtgi_sub_begin = [](char const * label) { ImGui::SeparatorText(label); ImGui::PushID(label); };
                auto rtgi_sub_end = []() { ImGui::PopID(); };
                if (rtgi_section("Material Overrides", {}))
                {
                    // Art knobs applied in evaluate_material (all shading, not only RTGI).
                    ImGui::SliderFloat("Additive Upwards Gloss", &render_data.rtgi_settings.specular_upward_gloss, 0.0f, 1.0f);
                    ImGui::SetItemTooltip("Lowers roughness on surfaces facing up (wet / polished floors).");
                    ImGui::SliderFloat("Additive Total Gloss", &render_data.rtgi_settings.specular_total_gloss, 0.0f, 1.0f);
                    ImGui::SetItemTooltip("Lowers roughness on all surfaces (roughness *= 1 - gloss).");
                    ImGui::SliderFloat("Additive Metalness", &render_data.rtgi_settings.specular_additive_metalness, 0.0f, 1.0f);
                    ImGui::SetItemTooltip("Adds to material metalness on all surfaces (metalness = saturate(metalness + value)).");
                    ImGui::SliderFloat("Max Gloss", &render_data.rtgi_settings.specular_max_gloss, 0.0f, 1.0f);
                    ImGui::SetItemTooltip("Caps material gloss (1 - roughness) everywhere, applied after the additive gloss knobs.");
                    ImGui::TreePop();
                }
                if (rtgi_section("Trace", {
                        RenderTimes::index<"RTGI", "DISTRIBUTE_RAYS">(),
                        RenderTimes::index<"RTGI", "TRACE">(),
                        RenderTimes::index<"RTGI", "SHADE_HITS">(),
                        RenderTimes::index<"RTGI", "BLEND_RAYS">(),
                    }))
                {
                    rtgi_sub_begin("General");
                    ImGui::SliderFloat("Shading AO Range", &render_data.rtgi_settings.shading_ao_range, 0.0f, 4.0f);
                    ImGui::Checkbox("Use Repacked Ray Dispatch", reinterpret_cast<bool *>(&render_data.rtgi_settings.use_repacked_ray_dispatch));
                    ImGui::SetItemTooltip("Repacked: slim trace that only records hits, then specialized shade passes (sharp hits: full material + light shading, coarse hits: PGI radiance, misses: sky). Off: classic per-pixel trace that shades in the closest hit.");
                    ImGui::SliderFloat("Ray Budget (rays/pixel)", &render_data.rtgi_settings.ray_percentage, 0.0f, 4.0f);
                    ImGui::SliderFloat("Min Ray Budget (guaranteed frac)", &render_data.rtgi_settings.min_ray_budget, 0.0f, 1.0f);
                    ImGui::SliderInt("Max Rays Per Pixel", &render_data.rtgi_settings.max_rays_per_pixel, 1, 32);
                    ImGui::SetItemTooltip("Max rays (base included) a pixel may request per frame. A fully fresh pixel asks for exactly this many. Too many rays in one frame are temporally similar and form stripes.");
                    ImGui::Checkbox("Ray Redistribution", reinterpret_cast<bool *>(&render_data.rtgi_settings.use_ray_redistribution));
                    ImGui::Checkbox("Pioneer Guided Ray Bending", reinterpret_cast<bool *>(&render_data.rtgi_settings.pioneer_guiding_enabled));
                    ImGui::SliderFloat("Pioneer Trace Max Distance (m)", &render_data.rtgi_settings.guide_pioneer_trace_max_distance, 1.0f, 1024.0f);
                    rtgi_sub_end();
                    rtgi_sub_begin("Diffuse");
                    ImGui::Checkbox("Trace Use STBN", reinterpret_cast<bool *>(&render_data.rtgi_settings.trace_use_stbn));
                    ImGui::SliderFloat("Guide Concentration", &render_data.rtgi_settings.guide_concentration, 0.0f, 1.0f);
                    rtgi_sub_end();
                    rtgi_sub_begin("Debug Ray Picker");
                    {
                        RtgiSettings & rtgi = render_data.rtgi_settings;
                        ImGui::Checkbox("Pick Pixel Rays", reinterpret_cast<bool *>(&rtgi.debug_ray_pick_enabled));
                        ImGui::SetItemTooltip("Draws the rays shot from one pixel THIS frame as debug lines (origin to hit, colored by the ray radiance, circle at the hit) and reads back\nthe mean color and variance of its diffuse rays. The pixel is the one under the cursor, or the frozen one.");
                        if (rtgi.debug_ray_pick_enabled != 0)
                        {
                            if (rtgi.debug_ray_pick_frozen != 0)
                            {
                                ImGui::Text("Picked pixel %d, %d", rtgi.debug_ray_pixel_x, rtgi.debug_ray_pixel_y);
                                ImGui::SameLine();
                                if (ImGui::SmallButton("Clear Pick"))
                                {
                                    rtgi.debug_ray_pick_frozen = 0;
                                    rtgi_ray_pick_history = {};
                                }
                            }
                            else
                            {
                                ImGui::TextDisabled("Click in the viewport to pick a pixel (hovering shows the pixel under the cursor).");
                            }
                            ImGui::SliderFloat("Ray Draw Length (m)", &rtgi.debug_ray_length, 0.1f, 100.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
                            ImGui::SetItemTooltip("Rays that miss or hit further away are drawn up to this length.");

                            ReadbackValues const & rb_pick = render_context.general_readback;
                            if (rb_pick.rtgi_debug_ray_info.w > 0.5f)
                            {
                                u32 const ray_count = s_cast<u32>(rb_pick.rtgi_debug_ray_mean.w + 0.5f);
                                daxa_f32vec4 const mean = rb_pick.rtgi_debug_ray_mean;
                                daxa_f32vec4 const variance = rb_pick.rtgi_debug_ray_variance;
                                f32 const luma_mean = 0.2126f * mean.x + 0.7152f * mean.y + 0.0722f * mean.z;
                                // Standard error of the mean over the pixel's rays, relative to the mean (the noise a single frame of this pixel has).
                                f32 const std_error = ray_count > 0 ? std::sqrt(variance.w / s_cast<f32>(ray_count)) : 0.0f;
                                auto display = [](f32 v) { return std::clamp(std::pow(v / (1.0f + v), 1.0f / 2.2f), 0.0f, 1.0f); };
                                ImVec4 const swatch = ImVec4(display(mean.x), display(mean.y), display(mean.z), 1.0f);
                                ImGui::ColorButton("##rtgi_debug_ray_mean", swatch, ImGuiColorEditFlags_NoAlpha | ImGuiColorEditFlags_NoTooltip, ImVec2(32.0f, 32.0f));
                                ImGui::SetItemTooltip("Mean diffuse ray radiance (tone mapped with x / (1 + x), no exposure).");
                                ImGui::SameLine();
                                ImGui::BeginGroup();
                                ImGui::Text("Rays: %u (%u hit, %u miss)", ray_count, ray_count - std::min(ray_count, s_cast<u32>(rb_pick.rtgi_debug_ray_info.y)), s_cast<u32>(rb_pick.rtgi_debug_ray_info.y));
                                ImGui::Text("Mean color: %.4f %.4f %.4f (luma %.4f)", mean.x, mean.y, mean.z, luma_mean);
                                ImGui::Text("Mean hit distance: %.2f m", rb_pick.rtgi_debug_ray_info.x);
                                ImGui::EndGroup();
                                ImGui::Text("Variance: %.4g %.4g %.4g (luma %.4g)", variance.x, variance.y, variance.z, variance.w);
                                ImGui::SetItemTooltip("Unbiased sample variance of the diffuse ray radiance of the pixel this frame (needs 2+ rays).");
                                if (ray_count > 1 && luma_mean > 0.0f)
                                {
                                    ImGui::Text("Std dev %.4g (%.0f%% of mean), error of the mean %.4g (%.1f%%)", std::sqrt(variance.w), 100.0f * std::sqrt(variance.w) / luma_mean, std_error, 100.0f * std_error / luma_mean);
                                    ImGui::SetItemTooltip("Luminance. Error of the mean = std dev / sqrt(rays): the noise of this pixel's estimate this frame, before any denoising.");
                                }
                                else
                                {
                                    ImGui::TextDisabled("Variance estimate needs 2+ diffuse rays and a non-black mean.");
                                }
                            }
                            else
                            {
                                ImGui::TextDisabled("No geometry under the picked pixel (sky), or the pixel is not shot yet.");
                            }

                            auto const & hist = rtgi_ray_pick_history;
                            if (rtgi.debug_ray_pick_frozen != 0 && hist.count > 0)
                            {
                                u32 const n = hist.count;
                                f32 mean_luma = 0.0f;
                                f32 within_variance = 0.0f;
                                f32 min_luma = std::numeric_limits<f32>::max();
                                f32 max_luma = 0.0f;
                                daxa_f32vec3 mean_rgb = {0.0f, 0.0f, 0.0f};
                                std::array<f32, RtgiRayPickHistory::WINDOW> plot = {};
                                for (u32 i = 0; i < n; ++i)
                                {
                                    // Oldest first.
                                    auto const & smp = hist.samples[(hist.next + RtgiRayPickHistory::WINDOW - n + i) % RtgiRayPickHistory::WINDOW];
                                    plot[i] = smp.luma;
                                    mean_luma += smp.luma;
                                    within_variance += smp.variance;
                                    min_luma = std::min(min_luma, smp.luma);
                                    max_luma = std::max(max_luma, smp.luma);
                                    mean_rgb.x += smp.mean.x;
                                    mean_rgb.y += smp.mean.y;
                                    mean_rgb.z += smp.mean.z;
                                }
                                mean_luma /= s_cast<f32>(n);
                                within_variance /= s_cast<f32>(n);
                                mean_rgb = {mean_rgb.x / s_cast<f32>(n), mean_rgb.y / s_cast<f32>(n), mean_rgb.z / s_cast<f32>(n)};
                                f32 temporal_variance = 0.0f;
                                for (u32 i = 0; i < n; ++i)
                                {
                                    f32 const d = plot[i] - mean_luma;
                                    temporal_variance += d * d;
                                }
                                temporal_variance = n > 1 ? temporal_variance / s_cast<f32>(n - 1) : 0.0f;
                                f32 const temporal_std = std::sqrt(temporal_variance);
                                ImGui::SeparatorText("Window statistics");
                                ImGui::Text("Frames: %u / %u", n, RtgiRayPickHistory::WINDOW);
                                ImGui::Text("Mean color: %.4f %.4f %.4f (luma %.4f)", mean_rgb.x, mean_rgb.y, mean_rgb.z, mean_luma);
                                ImGui::SetItemTooltip("Mean over the window of the per frame mean diffuse ray radiance of the pixel.");
                                if (n > 1 && mean_luma > 0.0f)
                                {
                                    ImGui::Text("Frame to frame std dev %.4g (%.1f%% of mean), range %.4g .. %.4g", temporal_std, 100.0f * temporal_std / mean_luma, min_luma, max_luma);
                                    ImGui::SetItemTooltip("Spread of the per frame estimate (luminance) over the window = the noise of the raw rays frame to frame.");
                                    f32 const rays_mean = [&]() { f32 r = 0.0f; for (u32 i = 0; i < n; ++i) { r += s_cast<f32>(hist.samples[i].ray_count); } return r / s_cast<f32>(n); }();
                                    ImGui::Text("Mean within frame variance %.4g, rays per frame %.2f", within_variance, rays_mean);
                                    ImGui::SetItemTooltip("Average of the per frame ray variance. The frame to frame variance should be about this / rays per frame if the rays are independent.");
                                }
                                ImGui::PlotLines("##rtgi_pick_luma", plot.data(), s_cast<i32>(n), 0, "Frame mean luma", 0.0f, max_luma * 1.1f, ImVec2(0.0f, 60.0f));
                            }
                        }
                    }
                    rtgi_sub_end();
                    rtgi_sub_begin("Hit Shading");
                    ImGui::TextDisabled("Fine = full material + lights + shadow rays, coarse = PGI radiance only.");
                    {
                        char const * diffuse_modes[] = {"Coarse", "Fine"};
                        ImGui::Combo("Diffuse Hits", &render_data.rtgi_settings.diffuse_hit_shading, diffuse_modes, 2);
                        ImGui::SetItemTooltip("Shading of ray hits. The pioneer trace is always coarse.");
                    }
                    rtgi_sub_end();
                    ImGui::TreePop();
                }
                if (rtgi_section("Prefilter", { RenderTimes::index<"RTGI", "PRE_FILTER">() }))
                {
                    rtgi_sub_begin("Diffuse");
                    ImGui::Checkbox("Firefly Filter Enabled", reinterpret_cast<bool *>(&render_data.rtgi_settings.firefly_filter_enabled));
                    ImGui::RadioButton("Multichromatic", &render_data.rtgi_settings.firefly_clamp_mode, 0); ImGui::SameLine();
                    ImGui::RadioButton("Monochromatic", &render_data.rtgi_settings.firefly_clamp_mode, 1);
                    ImGui::SliderFloat("Firefly Perceptual Tolerance", &render_data.rtgi_settings.firefly_perceptual_tolerance, 0.25f, 16.0f);
                    ImGui::SliderFloat("Ambient Occlusion Guide Max Pixel Range", &render_data.rtgi_settings.max_visibility_pixel_range, 1.0f, 128.0f);
                    rtgi_sub_end();
                    ImGui::TreePop();
                }
                if (rtgi_section("Pre Blur", {
                        RenderTimes::index<"RTGI", "PRE_BLUR0">(),
                        RenderTimes::index<"RTGI", "PRE_BLUR1">(),
                        RenderTimes::index<"RTGI", "PRE_BLUR2">(),
                        RenderTimes::index<"RTGI", "PRE_BLUR3">(),
                    }))
                {
                    rtgi_sub_begin("General");
                    ImGui::Checkbox("Enabled", reinterpret_cast<bool *>(&render_data.rtgi_settings.pre_blur_enabled));
                    ImGui::SliderFloat("Base Width", &render_data.rtgi_settings.pre_blur_base_width, 1, 256);
                    ImGui::SliderInt("Sample Count", &render_data.rtgi_settings.pre_blur_sample_count, 1, 32);
                    ImGui::SliderInt("Iterations", &render_data.rtgi_settings.pre_blur_iterations, 1, 4);
                    ImGui::Checkbox("Ambient Occlusion Guide Radius Scaling", reinterpret_cast<bool *>(&render_data.rtgi_settings.pre_blur_ao_guiding));
                    ImGui::SetItemTooltip("Shrinks the blur radius in occluded areas (AO guide from the rays).");
                    ImGui::SliderFloat("Radius Scaling Floor", &render_data.rtgi_settings.ao_guide_floor, 0.0f, 1.0f);
                    ImGui::Checkbox("Ray Count Sample Weighting", reinterpret_cast<bool *>(&render_data.rtgi_settings.pre_blur_ray_count_sample_weighting));
                    ImGui::SetItemTooltip("Taps weighted by the rays they shot this frame.");
                    ImGui::Checkbox("Firefly Energy Compensation Enabled", reinterpret_cast<bool *>(&render_data.rtgi_settings.pre_blur_firefly_energy_compensation_enabled));
                    ImGui::SetItemTooltip("Iteration 0: the firefly clamp energy factor boosts the tap weights, spreading the clamped energy instead of losing it.");
                    rtgi_sub_end();
                    rtgi_sub_begin("Diffuse");
                    ImGui::Checkbox("Perceptual Radiance Difference Guiding", reinterpret_cast<bool *>(&render_data.rtgi_settings.pre_blur_perceptual_difference_guiding));
                    ImGui::SliderFloat("Perceptual Radiance Tolerance", &render_data.rtgi_settings.pre_blur_perceptual_radiance_guide_tolerance, 0.0f, 2.0f);
                    rtgi_sub_end();
                    ImGui::TreePop();
                }
                if (rtgi_section("Temporal", {
                        RenderTimes::index<"RTGI", "TEMPORAL_REPROJECT">(),
                        RenderTimes::index<"RTGI", "TEMPORAL_ACCUMULATION">(),
                        RenderTimes::index<"RTGI", "HASH_GRID_QUERY">(),
                        RenderTimes::index<"RTGI", "HASH_GRID_ALLOCATE">(),
                        RenderTimes::index<"RTGI", "HASH_GRID_SCATTER">(),
                        RenderTimes::index<"RTGI", "HASH_GRID_BLEND">(),
                        RenderTimes::index<"RTGI", "HASH_GRID_DEBUG">(),
                    }))
                {
                    rtgi_sub_begin("General");
                    ImGui::Checkbox("Temporal Noise Animation", reinterpret_cast<bool *>(&render_data.rtgi_settings.animate_noise));
                    rtgi_sub_end();
                    rtgi_sub_begin("Diffuse");
                    ImGui::Checkbox("Accumulation Enabled", reinterpret_cast<bool *>(&render_data.rtgi_settings.temporal_accumulation_enabled));
                    ImGui::SliderInt("Max Temporal Samples", &render_data.rtgi_settings.max_temporal_samples, 1, 255);
                    ImGui::SliderFloat("Fast Convergence Samples", &render_data.rtgi_settings.fast_convergence_samples, 1.0f, 128.0f);
                    ImGui::Checkbox("Fast History Enabled", reinterpret_cast<bool *>(&render_data.rtgi_settings.temporal_fast_history_enabled));
                    ImGui::SliderInt("Fast History Frames", &render_data.rtgi_settings.temporal_fast_history_frames, 1, 15);
                    ImGui::Checkbox("Temporal Firefly Filter Enabled", reinterpret_cast<bool *>(&render_data.rtgi_settings.temporal_firefly_filter_enabled));
                    ImGui::SliderFloat("Temporal Firefly Std Dev Clamp", &render_data.rtgi_settings.temporal_firefly_std_dev_clamp, 0.0f, 8.0f);
                    ImGui::SliderFloat("Variance Fast History Blend", &render_data.rtgi_settings.temporal_variance_fast_history_blend, 0.0f, 8.0f);
                    ImGui::SliderFloat("Parallax Penalty Strength", &render_data.rtgi_settings.temporal_parallax_penalty_strength, 0.0f, 4.0f);
                    rtgi_sub_end();
                    rtgi_sub_begin("Hash Grid");
                    ImGui::Checkbox("Enabled", reinterpret_cast<bool *>(&render_data.rtgi_settings.hash_grid_enabled));
                    ImGui::SetItemTooltip("World-space cascaded hash grid of diffuse radiance. Fallback only: disocclusion fill and failed upscale taps.");
                    ImGui::BeginDisabled(render_data.rtgi_settings.hash_grid_enabled == 0);
                    ImGui::Checkbox("Hash Grid Revive", reinterpret_cast<bool *>(&render_data.rtgi_settings.hash_grid_disocclusion_fill));
                    ImGui::SetItemTooltip("Temporal accumulate: every pixel reads its hash grid cell and re-initializes its temporal history from it (color, the cell's average sample count, fast history) whenever the cell's history is longer than its own.");
                    ImGui::EndDisabled();
                    ImGui::SliderFloat("Cell Size (px)", &render_data.rtgi_settings.hash_grid_cell_size_px, 1.0f, 64.0f);
                    ImGui::SetItemTooltip("Target cell edge in half-res pixels. Rounded up to the next cascade level (power of two).");
                    ImGui::SliderFloat("Min Cell Size (m)", &render_data.rtgi_settings.hash_grid_min_cell_size, 0.005f, 1.0f, "%.3f", ImGuiSliderFlags_Logarithmic);
                    ImGui::SetItemTooltip("Cell size of cascade 0. Changing cell sizes orphans all cells (they age out).");
                    ImGui::SliderInt("Max Untouched Frames", &render_data.rtgi_settings.hash_grid_max_untouched_frames, 1, 256);
                    ImGui::SetItemTooltip("Cells no pixel queried for this many frames in a row are freed.");
                    ImGui::Checkbox("Draw Cell AABBs", reinterpret_cast<bool *>(&render_data.rtgi_settings.hash_grid_debug_draw_cells));
                    ImGui::SetItemTooltip("Draw the world-space box of every cell queried this frame, colored per cell. Cells of different normal buckets share a box. Capped by the debug AABB draw capacity.");
                    rtgi_sub_end();
                    ImGui::TreePop();
                }
                if (rtgi_section("Post Blur", {
                        RenderTimes::index<"RTGI", "POST_BLUR_ATROUS">(),
                    }))
                {
                    rtgi_sub_begin("General");
                    ImGui::Checkbox("Enabled", reinterpret_cast<bool *>(&render_data.rtgi_settings.post_blur_enabled));
                    ImGui::Checkbox("Disocclusion Blur", reinterpret_cast<bool *>(&render_data.rtgi_settings.post_blur_disocclusion_blur_enabled));
                    {
                        ImGui::SliderInt("Atrous Iterations", &render_data.rtgi_settings.post_blur_atrous_iterations, 1, 8);
                        ImGui::Checkbox("Atrous Tap Jitter", reinterpret_cast<bool *>(&render_data.rtgi_settings.post_blur_atrous_jitter));
                        ImGui::SetItemTooltip("Moves every non-center tap by a random offset of up to %.0f%% of the step size (rounded to texels), so the far passes do not sample a fixed grid.", RTGI_ATROUS_TAP_JITTER_AMPLITUDE * 100.0f);
                        ImGui::Checkbox("Atrous Sparse Far Taps (4 instead of 8)", reinterpret_cast<bool *>(&render_data.rtgi_settings.post_blur_atrous_sparse_taps));
                        ImGui::SetItemTooltip("Passes with a step of %d half-res pixels or more sample 4 taps in an MSAA 4x rotated grid pattern instead of the 8 neighbors.", RTGI_ATROUS_SPARSE_TAPS_MIN_STEP);
                        {
                            // Effective filter reach per axis: the sum over all passes of the largest tap offset (+ jitter). The last pass (step 1) is the upscale.
                            i32 reach_half_res = 0;
                            for (i32 pass = 0; pass < render_data.rtgi_settings.post_blur_atrous_iterations; ++pass)
                            {
                                i32 const step = 1 << pass;
                                bool const sparse = render_data.rtgi_settings.post_blur_atrous_sparse_taps != 0 && step >= RTGI_ATROUS_SPARSE_TAPS_MIN_STEP;
                                f32 const tap_offset = sparse ? RTGI_ATROUS_SPARSE_PATTERN_SCALE * RTGI_ATROUS_SPARSE_PATTERN_MAX_COMPONENT * f32(step) : f32(step);
                                i32 const jitter = (render_data.rtgi_settings.post_blur_atrous_jitter != 0 && pass > 0) ? i32(std::round(RTGI_ATROUS_TAP_JITTER_AMPLITUDE * f32(step))) : 0;
                                reach_half_res += i32(std::round(tap_offset)) + jitter;
                            }
                            ImGui::Text("Effective reach: +-%d half res px (+-%d full res px)", reach_half_res, reach_half_res * 2);
                            ImGui::SetItemTooltip("Upper bound per axis: sum over all passes of the farthest tap offset (incl. jitter). The tap weights fall off quickly, most of the energy is much closer.");
                        }
                    }
                    ImGui::Checkbox("Ambient Occlusion Guide Radius Scaling", reinterpret_cast<bool *>(&render_data.rtgi_settings.post_blur_ao_guiding));
                    ImGui::SetItemTooltip("Shrinks the blur width in occluded areas (temporal AO guide).");
                    ImGui::SliderFloat("Radius Scaling Floor", &render_data.rtgi_settings.post_blur_ao_guide_floor, 0.0f, 1.0f);
                    rtgi_sub_end();
                    rtgi_sub_begin("Diffuse");
                    ImGui::Checkbox("Perceptual Radiance Difference Guiding", reinterpret_cast<bool *>(&render_data.rtgi_settings.post_blur_perceptual_difference_guiding));
                    ImGui::SliderFloat("Perceptual Radiance Difference Tolerance", &render_data.rtgi_settings.post_blur_perceptual_radiance_guide_tolerance, 0.0f, 2.0f);
                    rtgi_sub_end();
                    ImGui::TreePop();
                }
                if (rtgi_section("Upscaling", { RenderTimes::index<"RTGI", "UPSCALE">() }))
                {
                    rtgi_sub_begin("General");
                    ImGui::Checkbox("Enabled", reinterpret_cast<bool *>(&render_data.rtgi_settings.upscale_enabled));
                    ImGui::Checkbox("Wide 3x3 Footprint", reinterpret_cast<bool *>(&render_data.rtgi_settings.upscale_wide_footprint));
                    ImGui::SetItemTooltip("Weight all 9 half-res taps by a Gaussian of their distance to the full-res pixel. Off = classic tent, far-side taps get ~nothing (~2x2 footprint).");
                    ImGui::Checkbox("Sharp Weights", reinterpret_cast<bool *>(&render_data.rtgi_settings.upscale_sharp_weights));
                    ImGui::SetItemTooltip("Sharper upscale: squared spatial kernel (nearest taps dominate), soft plane distance falloff instead of a hard 3 px cutoff, and diffuse also compares the full-res detail normal against the tap's half-res detail normal.");
                    rtgi_sub_end();
                    rtgi_sub_begin("Diffuse");
                    ImGui::Checkbox("SH Resolve Enabled", reinterpret_cast<bool *>(&render_data.rtgi_settings.sh_resolve_enabled));
                    rtgi_sub_end();
                    ImGui::TreePop();
                }
            }
            if (ImGui::CollapsingHeader("VSM Settings"))
            {
                {
                    debug_mode_sub_selector("vsm debug visualization", &vsm_debug_visualization, {
                        DEBUG_DRAW_MODE_VSM_OVERDRAW,
                        DEBUG_DRAW_MODE_VSM_CLIP_LEVEL,
                        DEBUG_DRAW_MODE_VSM_SPOT_LEVEL,
                        DEBUG_DRAW_MODE_VSM_POINT_LEVEL,
                        DEBUG_DRAW_MODE_DIRECT_DIFFUSE,
                        DEBUG_DRAW_MODE_SHADE_OPAQUE_CLOCKS,
                        DEBUG_DRAW_MODE_LIGHT_MASK_VOLUME,
                        DEBUG_DRAW_MODE_MESHLET_ID,
                        DEBUG_DRAW_MODE_ENTITY_ID,
                        DEBUG_DRAW_MODE_MESH_LOD,
                    }, debug_visualization_index_override);
                }
                bool enable = s_cast<bool>(render_context.render_data.vsm_settings.enable);
                bool shadow_everything = s_cast<bool>(render_context.render_data.vsm_settings.shadow_everything);
                bool force_clip_level = s_cast<bool>(render_context.render_data.vsm_settings.force_clip_level);
                bool enable_directional_caching = s_cast<bool>(render_context.render_data.vsm_settings.enable_directional_caching);
                bool enable_point_caching = s_cast<bool>(render_context.render_data.vsm_settings.enable_point_caching);
                ImGui::BeginChild("Checkboxes", ImVec2(0, ImGui::CalcTextSize("a").y * 6.0f));
                {
                    ImGui::Text("Draw cascade frustum");
                    ImGui::SetWindowFontScale(0.5);
                    for (i32 clip = 0; clip < VSM_CLIP_LEVELS; clip++)
                    {
                        ImGui::Checkbox(fmt::format("##clips{}", clip).c_str(), &render_context.draw_clip_frustum.at(clip));
                        ImGui::SameLine();
                    }
                    ImGui::SetWindowFontScale(1.0);
                }
                ImGui::EndChild();

                ImGui::Checkbox("Enable VSM", &enable);

                ImGui::Checkbox("Shadow everything", &shadow_everything);
                ImGui::Checkbox("Force clip level", &force_clip_level);
                ImGui::SliderInt("Force mesh Lod", &render_context.render_data.vsm_settings.force_mesh_lod, -1, 15);
                ImGui::SliderFloat("Max acceptable mesh lod pixel error", &render_context.render_data.vsm_settings.mesh_lod_max_acceptable_pixel_error, 0.0f, 255.0f);
                ImGui::SliderInt("Vis point light idx", &render_context.render_data.vsm_settings.force_point_light_idx, -1, render_context.render_data.vsm_settings.point_light_count - 1);
                ImGui::SliderInt("Vis spot light idx", &render_context.render_data.vsm_settings.force_spot_light_idx, -1, render_context.render_data.vsm_settings.spot_light_count - 1);
                ImGui::Checkbox("Enable directional caching", &enable_directional_caching);
                ImGui::Checkbox("Enable point caching", &enable_point_caching);
                auto use_fixed_near_far = s_cast<bool>(render_context.render_data.vsm_settings.fixed_near_far);
                ImGui::Checkbox("Use fixed near far", &use_fixed_near_far);
                render_context.render_data.vsm_settings.fixed_near_far = use_fixed_near_far;
                ImGui::SliderFloat("Clip 0 scale", &render_context.render_data.vsm_settings.clip_0_frustum_scale, 0.1f, 20.0f);
                ImGui::SliderFloat("Clip selection bias", &render_context.render_data.vsm_settings.clip_selection_bias, -0.5f, 2.0f);
                ImGui::SliderFloat("Slope bias", &render_context.render_data.vsm_settings.slope_bias, 0.0, 10.0);
                ImGui::SliderFloat("Constant bias", &render_context.render_data.vsm_settings.constant_bias, 0.0, 20.0);
                ImGui::BeginDisabled(!force_clip_level);
                i32 forced_clip_level = render_context.render_data.vsm_settings.forced_clip_level;
                ImGui::SliderInt("Forced clip level", &forced_clip_level, 0, VSM_CLIP_LEVELS - 1);
                ImGui::EndDisabled();

                i32 forced_lower_point_mip_level = render_context.render_data.vsm_settings.forced_lower_point_mip_level;
                i32 forced_upper_point_mip_level = render_context.render_data.vsm_settings.forced_upper_point_mip_level;
                ImGui::SliderInt("Forced lower point mip level", &forced_lower_point_mip_level, 0, 6);
                ImGui::SliderInt("Forced upper point mip level", &forced_upper_point_mip_level, 0, 6);

                ImGui::InputInt("Debug cubemap face", &render_context.debug_frustum);
                ImGui::Checkbox("Visualize point frustum", &render_context.visualize_point_frustum);
                ImGui::Checkbox("Visualize spot frustum", &render_context.visualize_spot_frustum);
                render_context.debug_frustum = glm::clamp(render_context.debug_frustum, -1, 5);

                render_context.render_data.vsm_settings.enable = enable;
                render_context.render_data.vsm_settings.shadow_everything = shadow_everything;
                render_context.render_data.vsm_settings.force_clip_level = force_clip_level;
                render_context.render_data.vsm_settings.forced_clip_level = force_clip_level ? forced_clip_level : -1;
                render_context.render_data.vsm_settings.forced_lower_point_mip_level = std::min(forced_upper_point_mip_level, forced_lower_point_mip_level);
                render_context.render_data.vsm_settings.forced_upper_point_mip_level = std::max(forced_upper_point_mip_level, forced_lower_point_mip_level);
                render_context.render_data.vsm_settings.enable_directional_caching = enable_directional_caching;
                render_context.render_data.vsm_settings.enable_point_caching = enable_point_caching;

                ImGui::Checkbox("Show memory texture", &vsm_windows.view_meta_memory);
                ImGui::Checkbox("Show page texture", &vsm_windows.view_page_table);
                ImGui::Checkbox("Show reconstructed texture", &vsm_windows.view_reconstructed_shadow_map);

                u32 free_pages = render_context.general_readback.free_pages;
                u32 drawn_pages = render_context.general_readback.drawn_pages;
                u32 cached_pages = render_context.general_readback.cached_pages;
                u32 visible_pages = (VSM_META_MEMORY_TABLE_RESOLUTION * VSM_META_MEMORY_TABLE_RESOLUTION) - (cached_pages + free_pages);
                ImGui::Text("Drawn pages %i", drawn_pages);

                ImGui::Text("Free pages %i", free_pages);
                ImGui::Text("Cached not visible pages %i", cached_pages);
                ImGui::Text("Cached visible pages %i", visible_pages);
                ImGui::Text("Total %i", cached_pages + free_pages + visible_pages);

                u32 cached_point = render_context.general_readback.point_spot_cached_pages;
                u32 cached_point_visible = render_context.general_readback.point_spot_cached_visible_pages;
                u32 drawn_point = render_context.general_readback.drawn_point_spot_pages;
                u32 cached_directional = render_context.general_readback.directional_cached_pages;
                u32 cached_directional_visible = render_context.general_readback.directional_cached_visible_pages;
                u32 drawn_directional = render_context.general_readback.drawn_directional_pages;
                ImGui::Text("Cached point spot visible pages %i", cached_point_visible);
                ImGui::Text("Cached point spot pages %i", cached_point);
                ImGui::Text("Drawn point spot pages %i", drawn_point);
                ImGui::Text("Cached directional visible pages %i", cached_directional);
                ImGui::Text("Cached directional pages %i", cached_directional_visible);
                ImGui::Text("Drawn directional pages %i", drawn_directional);
                ImGui::Text("Drawn Total %i", drawn_directional + drawn_point);
                ImGui::Text("Cached Total %i", cached_point + cached_point_visible + cached_directional + cached_directional_visible);
                ImGui::Text("Total %i", cached_pages + free_pages + visible_pages);
            }
            if (ImGui::CollapsingHeader("Clouds Settings"))
            {
                bool enable = s_cast<bool>(render_context.render_data.volumetric_settings.enable);
                ImGui::Checkbox("Enable Volumetrics", &enable);

                ImGui::SeparatorText("Clouds");
                ImGui::Checkbox("Visualize bounds", &render_context.visualize_clouds_bounds);

                ImGui::Dummy({0.0, 3.0f});

                {
                    ImGui::Text("Max secondary ray march steps:");
                    ImGui::DragInt("##secondary_steps", &render_context.render_data.volumetric_settings.secondary_steps, 1, 0, 20);
                }

                {
                    f32 const indent_size = 10.0f;
                    ImGui::Indent(indent_size);
                    ImGui::SeparatorText("Phase function");

                    auto phase_functions = std::array{
                        "HENYEY_GREENSTEIN",
                        "HENYEY_GREENSTEIN_OCTAVES",
                        "DRAINE",
                    };
                    auto phase_function_mappings = std::array{
                        HENYEY_GREENSTEIN,
                        HENYEY_GREENSTEIN_OCTAVES,
                        DRAINE,
                    };

                    i32 & phase_model = render_context.render_data.volumetric_settings.phase_function_model;
                    ImGui::Combo("Model", &phase_model, phase_functions.data(), s_cast<int>(phase_functions.size()));

                    const i32 samples = 1000;
                    std::array<f32, samples> x_values = {};
                    std::array<f32, samples> y_values = {};

                    f32 & g = render_context.render_data.volumetric_settings.g;
                    f32 & diameter = render_context.render_data.volumetric_settings.diameter;

                    f32 & w_0 = render_context.render_data.volumetric_settings.w_0;
                    f32 & w_1 = render_context.render_data.volumetric_settings.w_1;
                    i32 & octaves = render_context.render_data.volumetric_settings.octaves;

                    static f32 extinction = 1.0f;

                    bool modulate_density = (render_context.render_data.volumetric_settings.use_density_modulated_g == 1u);
                    ImGui::Checkbox("Modulate g with density", &modulate_density);
                    render_context.render_data.volumetric_settings.use_density_modulated_g = modulate_density ? 1u : 0u;

                    switch(phase_model)
                    {
                        case HENYEY_GREENSTEIN:
                        {
                            ImGui::DragFloat("g", &g, 0.01f, 0.0f, 1.0f);
                            break;
                        }
                        case HENYEY_GREENSTEIN_OCTAVES:
                        {
                            ImGui::DragFloat("g", &g, 0.01f, 0.0f, 1.0f);
                            ImGui::DragFloat("w_0", &w_0, 0.01f, 0.0f, 10.0f);
                            ImGui::DragFloat("w_1", &w_1, 0.01f, 0.0f, 10.0f);
                            ImGui::InputInt("octaves", &octaves, 1, 1);
                            ImGui::DragFloat("extinction", &extinction, 0.1f, 0.0f, 100.0f);
                            break;
                        }
                        case DRAINE:
                        {
                            ImGui::DragFloat("g", &g, 0.01f, 0.0f, 1.0f);
                            ImGui::DragFloat("diameter", &diameter, 0.5f, 5.0f, 50.0f);
                        }
                    }

                    for (i32 i = 0; i < x_values.size(); i++)
                    {
                        f32 const angle_rad = (f32(i) / samples) * 2.0f * s_cast<f32>(PI);
                        f32 const cos_theta = std::cos(angle_rad);
                        f32 r = 1.0f;
                        switch(phase_model)
                        {
                            case HENYEY_GREENSTEIN: 
                            {
                                r = henyey_greenstein_phase(g, cos_theta);
                                break;
                            }
                            case HENYEY_GREENSTEIN_OCTAVES:
                            {
                                r = multi_octave_hg(g, cos_theta, extinction, w_0, w_1, octaves);
                                break;
                            }
                            case DRAINE:
                            {
                                r = draine_phase(diameter, g, cos_theta);
                                break;
                            }
                        }
                        x_values[i] = r * std::cos(angle_rad);
                        y_values[i] = r * std::sin(angle_rad);
                    }

                    ImPlot::PushStyleColor(ImPlotCol_FrameBg, bg_4);
                    f32 const size = ImGui::GetContentRegionAvail().x - 20.0f;
                    if (ImPlot::BeginPlot("##hg", {size, size}, ImPlotFlags_Equal))
                    {

                        ImPlot::PushStyleColor(ImPlotCol_Line, ImGui::ColorConvertFloat4ToU32(select_blue_1));
                        ImPlot::SetupAxes("##x", "##y", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
                        ImPlot::PlotLine("", x_values.data(), y_values.data(), samples);
                        ImPlot::PopStyleColor();

                        ImPlot::EndPlot();
                    }
                    ImPlot::PopStyleColor();
                    ImGui::Unindent(indent_size);
                }

                {
                    i32vec2 const screen_bounds = s_cast<i32vec2>(std::bit_cast<u32vec2>(render_context.render_data.settings.render_target_size));
                    f32 const text_size = s_cast<f32>(ImGui::GetContentRegionAvail().x * 0.4f);
                    f32 const drag_size = (s_cast<f32>(ImGui::GetContentRegionAvail().x) - text_size) * 0.5f;
                    ImGui::Text("Debug Pixel");
                    ImGui::SameLine();
                    ImGui::SetNextItemWidth(drag_size);
                    ImGui::DragInt("##debug_pixel_x", &render_context.render_data.volumetric_settings.debug_pixel.x, 10, -1, screen_bounds.x);
                    ImGui::SameLine();
                    ImGui::SetNextItemWidth(drag_size);
                    ImGui::DragInt("##debug_pixel_y", &render_context.render_data.volumetric_settings.debug_pixel.y, 10, -1, screen_bounds.y);
                }

                const bool debug_pixel_selected = 
                    render_context.render_data.volumetric_settings.debug_pixel.x > 0 &&
                    render_context.render_data.volumetric_settings.debug_pixel.y > 0;

                if (!app_state.draw_observer && debug_pixel_selected) 
                {
                    f32vec2 aabb_size = {
                        render_context.render_data.settings.render_target_size_inv.x,
                        render_context.render_data.settings.render_target_size_inv.y 
                    };
                    daxa_f32vec3 aabb_pos = {
                        ((s_cast<f32>(render_context.render_data.volumetric_settings.debug_pixel.x) + 0.5f) * aabb_size.x) * 2.0f - 1.0f,
                        ((s_cast<f32>(render_context.render_data.volumetric_settings.debug_pixel.y) + 0.5f) * aabb_size.y) * 2.0f - 1.0f,
                        0.5f,
                    };
                    render_context.gpu_context->shader_debug_context.aabb_draws.draw({
                        ShaderDebugAABBDraw{
                            .position = aabb_pos,
                            .size = {0.01f, 0.01f},
                            .color = {1.0f, 0.0f, 0.0f},
                            .coord_space = DEBUG_SHADER_DRAW_COORD_SPACE_NDC_MAIN_CAMERA,
                        }
                    });
                }
                
                render_context.render_data.volumetric_settings.enable = enable;
            }
        }
        ImGui::PopItemWidth();
    }
    ImGui::End();
}


void UIEngine::ui_vsm_textures(RenderContext & render_context)
{
    if(vsm_windows.view_page_table)
    {
        ImGui::Begin("VSM Page Texture", nullptr, 0);
        {
            ImGui::Image(
                imgui_renderer.create_texture_id({
                    .image_view = render_context.gpu_context->shader_debug_context.vsm_debug_page_table.id().default_view(),
                    .sampler = std::bit_cast<daxa::SamplerId>(render_context.render_data.samplers.nearest_clamp),
                }),
                ImVec2(ImGui::GetContentRegionAvail().x, ImGui::GetContentRegionAvail().x));
        }
        ImGui::End();
    }
    if(vsm_windows.view_meta_memory) 
    {
        ImGui::Begin("VSM Memory Texture", nullptr, 0);
        ImGui::Image(
            imgui_renderer.create_texture_id({
                .image_view = render_context.gpu_context->shader_debug_context.vsm_debug_meta_memory_table.id().default_view(),
                .sampler = std::bit_cast<daxa::SamplerId>(render_context.render_data.samplers.nearest_clamp),
            }),
            ImVec2(ImGui::GetContentRegionAvail().x, ImGui::GetContentRegionAvail().x));
        ImGui::End();
    }
    if(vsm_windows.view_reconstructed_shadow_map)
    {
        ImGui::Begin("VSM Reconstructed Directional Texture", nullptr, 0);
        ImGui::Image(
            imgui_renderer.create_texture_id({
                .image_view = render_context.gpu_context->shader_debug_context.vsm_recreated_shadowmap_memory_table.id().default_view(),
                .sampler = std::bit_cast<daxa::SamplerId>(render_context.render_data.samplers.nearest_clamp),
            }),
            ImVec2(ImGui::GetContentRegionAvail().x, ImGui::GetContentRegionAvail().x));
        ImGui::End();
    }
}

void UIEngine::ui_convert_vdb_windw(ApplicationState & app_state, ThreadPool * _threadpool)
{
    if(ImGui::Begin("Load and Convert VDB", nullptr, 0))
    {
#if TIDO_BUILT_WITH_UTILS_VDB_LOADER
        auto & vdb_state = app_state.vdb_management_state;
        bool load_metadata = false;
        // Input path
        {
            std::array<char, 512> in_path_buffer = {};
            std::memcpy(in_path_buffer.data(), vdb_state.desired_load_path.data(), vdb_state.desired_load_path.size());
            ImGui::Text("VDB file path:");
            ImGui::SameLine(200);
            ImGui::InputText("##In VDB Path", in_path_buffer.data(), in_path_buffer.size());
            vdb_state.desired_load_path = std::string(in_path_buffer.data());
            ImGui::SameLine();
            if(ImGui::Button("..."))
            {
                vdb_state.desired_load_path = open_file_dialog("VDB\0*.vdb\0");
                vdb_state.desired_save_path = std::filesystem::path(vdb_state.desired_load_path).replace_extension(".cloudbin").string();
                load_metadata = !vdb_state.desired_load_path.empty();
            }
        }

        {
            std::array<char, 512> out_path_buffer = {};
            std::memcpy(out_path_buffer.data(), vdb_state.desired_save_path.data(), vdb_state.desired_save_path.size());
            ImGui::Text("Result File Path:");
            ImGui::SameLine(200);
            ImGui::InputText("##Out VDB Path", out_path_buffer.data(), out_path_buffer.size());
            vdb_state.desired_save_path = std::string(out_path_buffer.data());
        }

        static bool attempted_vdb_header_load = false;
        if(ImGui::Button("Load VDB metadata") || load_metadata)
        {
            fmt::print("Requested VDB metadata load: {}\n", vdb_state.desired_load_path);
            vdb_state.vdb_grids_metadata = read_vdb_header(vdb_state.desired_load_path);
            attempted_vdb_header_load = true;
            if(! vdb_state.vdb_grids_metadata.empty())
            {
                vdb_state.grid_included_in_conversion.resize(vdb_state.vdb_grids_metadata.size());
                vdb_state.grids_to_load.resize(vdb_state.vdb_grids_metadata.size());
                std::fill(vdb_state.grid_included_in_conversion.begin(), vdb_state.grid_included_in_conversion.end(), true);
            }
        };

        if(vdb_state.vdb_grids_metadata.empty() && attempted_vdb_header_load)
        {
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertFloat4ToU32(ImVec4(1.00f, 0.37f, 0.37f, 1.00f)));
            ImGui::Text("File header could not be read");
            ImGui::PopStyleColor();
        }

        std::array<const char *, 2> conversion_formats = {
            to_string(TidoVolumetricCloudFileFormat::RAW).data(),
            to_string(TidoVolumetricCloudFileFormat::CLOUD_SDF_BC1_DATA_BC6).data(),
        };

        static const std::array<std::vector<ImVec4>, s_cast<TidoVolumetricCloudFileFormat>(TidoVolumetricCloudFileFormat::COUNT)> format_colors = {
            std::vector<ImVec4>{
                ImVec4(1.00f, 0.37f, 0.37f, 1.00f), // RAW
                ImVec4(1.00f, 0.37f, 0.37f, 1.00f), // RAW
                ImVec4(1.00f, 0.37f, 0.37f, 1.00f), // RAW
                ImVec4(1.00f, 0.37f, 0.37f, 1.00f), // RAW
            },
            std::vector<ImVec4>{
                ImVec4(0.078f, 0.106f, 0.961f, 1.0f), // BC6
                ImVec4(0.078f, 0.106f, 0.961f, 1.0f), // BC6
                ImVec4(0.078f, 0.106f, 0.961f, 1.0f), // BC6
                ImVec4(0.40f, 1.00f, 0.52f, 1.00f), // SDF BC1 
            },
        };

        i32 conversion_format = s_cast<i32>(vdb_state.conversion_format);
        ImGui::Combo("Conversion format", &conversion_format, conversion_formats.data(), s_cast<i32>(conversion_formats.size()));
        vdb_state.conversion_format = s_cast<TidoVolumetricCloudFileFormat>(conversion_format);
        auto const & format_coloring = format_colors[s_cast<u32>(vdb_state.conversion_format)];

        if(! vdb_state.vdb_grids_metadata.empty())
        {
            if (ImGui::BeginTable("Metadata", 5, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg))
            {
                ImGui::TableSetupColumn("Name", {});
                ImGui::TableSetupColumn("Min extents", {});
                ImGui::TableSetupColumn("Max extents", {});
                ImGui::TableSetupColumn("Include", {});
                ImGui::TableSetupColumn("Clamp Values", {});
                ImGui::TableHeadersRow();

                u32 active_grid_counter = 0;
                for(u32 grid_index = 0; grid_index < vdb_state.vdb_grids_metadata.size(); grid_index++)
                {
                    bool const grid_included_in_conversion = vdb_state.grid_included_in_conversion[grid_index];
                    auto & grid_metadata = vdb_state.vdb_grids_metadata[grid_index];

                    ImVec4 row_color = ImVec4(0.1f, 0.1f, 0.1f, 1.0f);
                    if(grid_included_in_conversion && active_grid_counter < format_coloring.size())
                    {
                        row_color = format_coloring[active_grid_counter];
                        active_grid_counter++;
                    }
                    ImGui::PushStyleColor(ImGuiCol_TableRowBg, row_color);
                    ImGui::PushStyleColor(ImGuiCol_TableRowBgAlt, row_color);

                    ImGui::TableNextRow();

                    // --- Column 0 (drag handle) ---
                    ImGui::TableSetColumnIndex(0);
                    ImGui::Selectable(grid_metadata.name.c_str(), false);

                    // Begin drag source
                    if (ImGui::BeginDragDropSource())
                    {
                        ImGui::SetDragDropPayload("ROW_INDEX", &grid_index, sizeof(u32));
                        ImGui::Text("Move row %d", grid_index);
                        ImGui::EndDragDropSource();
                    }

                    // Begin drop target
                    if (ImGui::BeginDragDropTarget())
                    {
                        if (const ImGuiPayload* payload =
                            ImGui::AcceptDragDropPayload("ROW_INDEX"))
                        {
                            u32 src_index = *(const u32*)payload->Data;

                            if (src_index != grid_index)
                            {
                                std::swap(vdb_state.vdb_grids_metadata[src_index], vdb_state.vdb_grids_metadata[grid_index]);
                            }
                        }
                        ImGui::EndDragDropTarget();
                    }

                    ImGui::TableSetColumnIndex(1);
                    ImGui::Text("%i, %i, %i", grid_metadata.min_extents.x, grid_metadata.min_extents.y, grid_metadata.min_extents.z);
                    ImGui::TableSetColumnIndex(2);
                    ImGui::Text("%i, %i, %i", grid_metadata.max_extents.x, grid_metadata.max_extents.y, grid_metadata.max_extents.z);
                    ImGui::TableSetColumnIndex(3);
                    bool check_value = vdb_state.grid_included_in_conversion[grid_index] != 0;
                    ImGui::Checkbox(fmt::format("##include{}", grid_metadata.name).c_str(), &check_value);
                    vdb_state.grid_included_in_conversion[grid_index] = check_value ? 1u : 0u;

                    ImGui::TableSetColumnIndex(4);
                    ImGui::InputFloat2(fmt::format("##clamp_values{}", grid_metadata.name).c_str(), &vdb_state.grids_to_load[grid_index].value_range.x);
                    ImGui::TableEndRow(ImGui::GetCurrentTable());

                    ImGui::PopStyleColor(2);
                }
                ImGui::EndTable();
            }
        }

        ImGui::BeginDisabled(vdb_state.convert_vdb_task != nullptr);
        if(ImGui::Button("Load and Convert"))
        {
            AssetProcessor::ConvertVDBTaskInfo task_info{
                .vdb_path = vdb_state.desired_load_path,
                .converted_result_path = vdb_state.desired_save_path,
                .output_format = vdb_state.conversion_format,
                .threadpool = _threadpool,
            };
            for(u32 grid_index = 0; grid_index < vdb_state.vdb_grids_metadata.size(); grid_index++)
            {
                if(vdb_state.grid_included_in_conversion[grid_index])
                {
                    bool const is_sdf_compressed = vdb_state.conversion_format == TidoVolumetricCloudFileFormat::CLOUD_SDF_BC1_DATA_BC6;
                    bool const is_sdf_channel = task_info.grids_to_convert.size() == 3;

                    // We don't convert to fp16 only if we are using a custom compression of the sdf values.
                    // This is because only BC1 sdf compression expects values to be in fp32.
                    bool const convert_to_fp16 = !(is_sdf_compressed && is_sdf_channel);
                    task_info.grids_to_convert.push_back(VDBGridInfo{
                        .name = vdb_state.vdb_grids_metadata[grid_index].name,
                        .value_range = vdb_state.grids_to_load[grid_index].value_range,
                        .convert_to_fp16 = convert_to_fp16,
                    });
                }
            }
            vdb_state.convert_vdb_task = std::make_shared<AssetProcessor::ConvertVDBTask>(task_info);
            _threadpool->async_dispatch(vdb_state.convert_vdb_task);
        }
        ImGui::EndDisabled();
        if(vdb_state.convert_vdb_task != nullptr)
        {
            // Position at bottom-right corner with padding
            ImVec2 work_pos = ImGui::GetMainViewport()->WorkPos;
            ImVec2 work_size = ImGui::GetMainViewport()->WorkSize;
            ImVec2 window_pos = ImVec2(work_pos.x + work_size.x - 10.0f, work_pos.y + work_size.y - 10.0f);
            ImGui::SetNextWindowPos(window_pos, ImGuiCond_Always, ImVec2(1.0f, 1.0f)); // pivot bottom-right
    
            ImGui::SetNextWindowBgAlpha(0.9f); // Slightly transparent
    
            static int ticks_since_finished = 0;
            if (ImGui::Begin("VDB Conversion", nullptr, 
                ImGuiWindowFlags_NoDecoration | 
                ImGuiWindowFlags_AlwaysAutoResize | 
                ImGuiWindowFlags_NoSavedSettings | 
                ImGuiWindowFlags_NoFocusOnAppearing | 
                ImGuiWindowFlags_NoNav))
            {
                if(vdb_state.convert_vdb_task->not_finished == 0)
                {
                    ticks_since_finished += 1;
                    if(vdb_state.convert_vdb_task->result)
                    {
                        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertFloat4ToU32(ImVec4(0.40f, 1.00f, 0.52f, 1.00f)));
                        ImGui::Text("VDB conversion finished successfully!");
                        ImGui::PopStyleColor();
                    }
                    else
                    {
                        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertFloat4ToU32(ImVec4(1.00f, 0.37f, 0.37f, 1.00f)));
                        ImGui::Text("VDB conversion failed!");
                        ImGui::Text(vdb_state.convert_vdb_task->error_message.c_str());
                        ImGui::PopStyleColor();
                    }
                }
                else
                {
                    ImGui::Text("VDB conversion in process!");
                    ImGui::Text(vdb_state.convert_vdb_task->progress_message.c_str());
                    Task * current_subtask = vdb_state.convert_vdb_task->current_subtask;
                    if(current_subtask)
                    {
                        ImGui::ProgressBar(
                            s_cast<f32>(current_subtask->chunk_count - current_subtask->not_finished) /
                            s_cast<f32>(current_subtask->chunk_count),
                        ImVec2(-1.0f, 15.0f));
                    }
                }
            }
            ImGui::End();
            if(ticks_since_finished > 1000)
            {
                ticks_since_finished = 0;
                vdb_state.convert_vdb_task = nullptr;
            }
        }
#else // TIDO_BUILT_WITH_UTILS_VDB_LOADER
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertFloat4ToU32(ImVec4(1.00f, 0.37f, 0.37f, 1.00f)));
        ImGui::Text("VDB loading and converting is not available in this build.");
        ImGui::PopStyleColor();
#endif // TIDO_BUILT_WITH_UTILS_VDB_LOADER
    }
    ImGui::End();
}

void UIEngine::ui_visbuffer_pipeline_statistics(RenderContext & render_context)
{
    // Calculate Statistics:
    u32 mesh_instance_count = render_context.mesh_instance_counts.mesh_instance_count;
    u32 first_pass_meshes_post_cull = render_context.general_readback.first_pass_mesh_count_post_cull[0] + render_context.general_readback.first_pass_mesh_count_post_cull[1];
    u32 first_pass_meshlets_pre_cull = render_context.general_readback.first_pass_meshlet_count_pre_cull[0] + render_context.general_readback.first_pass_meshlet_count_pre_cull[1];
    u32 first_pass_meshlets_post_cull = render_context.general_readback.first_pass_meshlet_count_post_cull;
    u32 second_pass_meshes_post_cull = render_context.general_readback.second_pass_mesh_count_post_cull[0] + render_context.general_readback.second_pass_mesh_count_post_cull[1];
    u32 second_pass_meshlets_pre_cull = render_context.general_readback.second_pass_meshlet_count_pre_cull[0] + render_context.general_readback.second_pass_meshlet_count_pre_cull[1];
    u32 second_pass_meshlets_post_cull = render_context.general_readback.second_pass_meshlet_count_post_cull;
    u32 total_meshlets_drawn = first_pass_meshlets_post_cull + second_pass_meshlets_post_cull;

    u32 meshlet_bitfield_used_size = ((FIRST_PASS_MESHLET_BITFIELD_U32_OFFSETS_SIZE + render_context.general_readback.first_pass_meshlet_bitfield_requested_dynamic_size) * 4u) / 1000u;
    u32 meshlet_bitfield_total_size = ((FIRST_PASS_MESHLET_BITFIELD_U32_SIZE) * 4u) / 1000u;
    struct VisbufferPipelineStat
    {
        char const * name = {};
        char const * unit = {};
        u32 value = {};
        u32 max_value = {};
    };
    std::array visbuffer_pipeline_stats = {
        VisbufferPipelineStat{"Mesh Instances Pre Cull", "", mesh_instance_count, MAX_MESH_INSTANCES},
        VisbufferPipelineStat{"First Pass Meshes Post Cull", "", first_pass_meshes_post_cull, MAX_MESH_INSTANCES},
        VisbufferPipelineStat{"Second Pass Meshes Post Cull", "", second_pass_meshes_post_cull, MAX_MESH_INSTANCES},
        VisbufferPipelineStat{"First Pass Meshlets Pre Cull", "", first_pass_meshlets_pre_cull, WORK_EXPANSION_PO2_MAX_TOTAL_EXPANDED_THREADS},
        VisbufferPipelineStat{"First Pass Meshlets Post Cull", "", first_pass_meshlets_post_cull, MAX_MESHLET_INSTANCES},
        VisbufferPipelineStat{"Second Pass Meshlets Pre Cull", "", second_pass_meshlets_pre_cull, WORK_EXPANSION_PO2_MAX_TOTAL_EXPANDED_THREADS},
        VisbufferPipelineStat{"Second Pass Meshlets Post Cull", "", second_pass_meshlets_post_cull, MAX_MESHLET_INSTANCES},
        VisbufferPipelineStat{"Total Meshlet Instances Post Cull", "", total_meshlets_drawn, MAX_MESHLET_INSTANCES},
        VisbufferPipelineStat{"First Pass Bitfield Use", "kb", meshlet_bitfield_used_size, meshlet_bitfield_total_size},
    };
    Settings const & settings = render_context.render_data.settings;
    f32 const soft_limit_percentage = settings.visbuffer_usage_soft_limit * 100.0f;
    ImVec4 const LOD_BIAS_RED = ImVec4(1.0f, 0.3f, 0.3f, 1.0f);
    ImVec4 const LOD_BIAS_ORANGE = ImVec4(1.0f, 0.6f, 0.15f, 1.0f);
    ImVec4 const LOD_BIAS_YELLOW = ImVec4(1.0f, 0.9f, 0.25f, 1.0f);
    ImVec4 const LOD_BIAS_GREEN = ImVec4(0.4f, 0.85f, 0.45f, 1.0f);

    // Short history for the lod bias / usage plots.
    static constexpr i32 LOD_BIAS_HISTORY_SIZE = 256;
    static std::array<f32, LOD_BIAS_HISTORY_SIZE> lod_bias_history = {};
    static std::array<f32, LOD_BIAS_HISTORY_SIZE> usage_history = {};
    static i32 lod_bias_history_offset = 0;
    lod_bias_history[lod_bias_history_offset] = settings.lod_bias;
    usage_history[lod_bias_history_offset] = render_context.lod_bias_max_usage * 100.0f;
    lod_bias_history_offset = (lod_bias_history_offset + 1) % LOD_BIAS_HISTORY_SIZE;

    if (ImGui::CollapsingHeader("Visbuffer Pipeline"))
    {
        if (ImGui::BeginTable("Visbuffer GPU Buffer Metrics", 4, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg))
        {
            ImGui::TableSetupColumn("Value Name", {});
            ImGui::TableSetupColumn("Value", {});
            ImGui::TableSetupColumn("Value Max", {});
            ImGui::TableSetupColumn("Value %", {});
            ImGui::TableHeadersRow();
            for (auto const & stat : visbuffer_pipeline_stats)
            {
                f32 const percentage = static_cast<f32>(stat.value) / static_cast<f32>(stat.max_value) * 100.0f;
                if (percentage > 100.0f)
                {
                    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetColorU32(ImVec4(1.0f, 0.0f, 0.0f, 1.0f)));
                }
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::Text(stat.name);
                ImGui::TableSetColumnIndex(1);
                ImGui::Text("%i%s", stat.value, stat.unit);
                ImGui::TableSetColumnIndex(2);
                ImGui::Text("%i%s", stat.max_value, stat.unit);
                ImGui::TableSetColumnIndex(3);
                bool const over_soft_limit = percentage <= 100.0f && percentage > soft_limit_percentage;
                if (over_soft_limit)
                {
                    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetColorU32(LOD_BIAS_ORANGE));
                }
                ImGui::Text("%f%%", percentage);
                if (over_soft_limit)
                {
                    ImGui::PopStyleColor();
                }
                if (percentage > 100.0f)
                {
                    ImGui::PopStyleColor();
                }
            }
            ImGui::EndTable();
        }

        ImGui::SeparatorText("Automatic Lod Bias");
        {
            using LodBiasState = RenderContext::LodBiasState;
            f32 const usage = render_context.lod_bias_max_usage;

            ImVec4 state_color = LOD_BIAS_GREEN;
            char const * state_name = "SETTLED";
            char const * state_tooltip = "Usage below the soft limit. The bias slowly descends.";
            if (!settings.enable_auto_lod_bias)
            {
                state_color = ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled);
                state_name = "OFF";
                state_tooltip = "Auto lod bias is disabled (Settings > Geometry).";
            }
            else
            {
                switch (render_context.lod_bias_state)
                {
                    case LodBiasState::SPIKE:
                        state_color = LOD_BIAS_RED;
                        state_name = "SPIKE";
                        state_tooltip = "Usage exceeded 100%. The bias was raised sharply.";
                        break;
                    case LodBiasState::RISING:
                        state_color = LOD_BIAS_ORANGE;
                        state_name = "RISING";
                        state_tooltip = "Usage above the soft limit. The bias slowly rises.";
                        break;
                    case LodBiasState::DECREASING:
                        state_color = LOD_BIAS_YELLOW;
                        state_name = "HOLDING";
                        state_tooltip = "Usage above the soft limit but already decreasing. The bias is held.";
                        break;
                    default: break;
                }
            }

            ImVec4 usage_color = LOD_BIAS_GREEN;
            if (usage > 1.0f)
            {
                usage_color = LOD_BIAS_RED;
            }
            else if (usage > settings.visbuffer_usage_soft_limit)
            {
                usage_color = LOD_BIAS_ORANGE;
            }

            if (ImGui::BeginTable("Lod Bias Status", 2, ImGuiTableFlags_SizingStretchProp))
            {
                ImGui::TableSetupColumn("label", ImGuiTableColumnFlags_WidthFixed);
                ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted("State");
                ImGui::TableSetColumnIndex(1);
                {
                    // Colored status chip.
                    ImVec4 const chip_bg = ImVec4(state_color.x, state_color.y, state_color.z, 0.25f);
                    ImGui::PushStyleColor(ImGuiCol_Button, chip_bg);
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, chip_bg);
                    ImGui::PushStyleColor(ImGuiCol_ButtonActive, chip_bg);
                    ImGui::PushStyleColor(ImGuiCol_Text, state_color);
                    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 8.0f);
                    ImGui::Button(state_name, ImVec2(ImGui::CalcTextSize("HOLDING").x + ImGui::GetStyle().FramePadding.x * 4.0f, 0.0f));
                    ImGui::PopStyleVar();
                    ImGui::PopStyleColor(4);
                    ImGui::SetItemTooltip("%s", state_tooltip);
                }

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted("Lod Bias");
                ImGui::TableSetColumnIndex(1);
                {
                    std::string const overlay = fmt::format("{:.3f}  (x{:.2f} pixel error)", settings.lod_bias, std::exp2(settings.lod_bias));
                    ImGui::PushStyleColor(ImGuiCol_PlotHistogram, state_color);
                    f32 const reset_width = ImGui::CalcTextSize("Reset").x + ImGui::GetStyle().FramePadding.x * 2.0f;
                    ImGui::ProgressBar(settings.lod_bias / RenderContext::AUTO_LOD_BIAS_MAX, ImVec2(-(reset_width + ImGui::GetStyle().ItemSpacing.x), 0.0f), overlay.c_str());
                    ImGui::PopStyleColor();
                    ImGui::SameLine();
                    if (ImGui::Button("Reset##lod_bias_stats"))
                    {
                        render_context.render_data.settings.lod_bias = 0.0f;
                    }
                }

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted("Max Buffer Usage");
                ImGui::TableSetColumnIndex(1);
                {
                    std::string const overlay = fmt::format("{:.1f}%  (soft limit {:.0f}%)", usage * 100.0f, soft_limit_percentage);
                    ImGui::PushStyleColor(ImGuiCol_PlotHistogram, usage_color);
                    ImGui::ProgressBar(std::min(usage, 1.0f), ImVec2(-FLT_MIN, 0.0f), overlay.c_str());
                    ImGui::PopStyleColor();
                    // Soft limit marker.
                    ImVec2 const bar_min = ImGui::GetItemRectMin();
                    ImVec2 const bar_max = ImGui::GetItemRectMax();
                    f32 const marker_x = bar_min.x + (bar_max.x - bar_min.x) * settings.visbuffer_usage_soft_limit;
                    ImGui::GetWindowDrawList()->AddLine(ImVec2(marker_x, bar_min.y), ImVec2(marker_x, bar_max.y), ImGui::GetColorU32(LOD_BIAS_ORANGE), 2.0f);
                }

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextUnformatted("History");
                ImGui::TableSetColumnIndex(1);
                {
                    ImGui::PushStyleColor(ImGuiCol_PlotLines, state_color);
                    ImGui::PlotLines("##lod_bias_history", lod_bias_history.data(), LOD_BIAS_HISTORY_SIZE, lod_bias_history_offset, "lod bias", 0.0f, RenderContext::AUTO_LOD_BIAS_MAX, ImVec2(-FLT_MIN, 40.0f));
                    ImGui::PopStyleColor();
                    ImGui::PushStyleColor(ImGuiCol_PlotLines, usage_color);
                    ImGui::PlotLines("##usage_history", usage_history.data(), LOD_BIAS_HISTORY_SIZE, lod_bias_history_offset, "buffer usage %", 0.0f, 100.0f, ImVec2(-FLT_MIN, 40.0f));
                    ImGui::PopStyleColor();
                }
                ImGui::EndTable();
            }
        }
    }
}

void UIEngine::ui_pgi_statistics(RenderContext & render_context)
{
    if (ImGui::CollapsingHeader("Probe Global Illumination"))
    {
        auto const & render_data = render_context.render_data;
        auto const & pgi = render_data.pgi_settings;
        if (!pgi.enabled)
        {
            ImGui::TextDisabled("PGI is disabled.");
            return;
        }
        i32 const cascade_count = std::clamp(pgi.cascade_count, 1, PGI_MAX_CASCADES);

        // Per cascade counters of the pre update (readback). Snapshot every few frames so the numbers stay readable.
        struct CascadeStats
        {
            u32 active = 0;
            u32 direct = 0;
            u32 valid = 0;
            u32 fresh = 0;
            u32 updated = 0;
            u32 direct_cells = 0;
            u32 indirect_cells = 0;
            u32 failed = 0;
        };
        static std::array<CascadeStats, PGI_MAX_CASCADES> stats = {};
        static u32 atlas_used_slots = 0;
        static u32 atlas_allocations = 0;
        static u32 atlas_frees = 0;
        if ((render_data.frame_index % 10) == 0)
        {
            auto const & rb = render_context.general_readback;
            for (i32 c = 0; c < PGI_MAX_CASCADES; ++c)
            {
                stats[c] = CascadeStats{
                    .active = rb.pgi_active_probes[c],
                    .direct = rb.pgi_direct_probes[c],
                    .valid = rb.pgi_valid_probes[c],
                    .fresh = rb.pgi_fresh_probes[c],
                    .updated = rb.pgi_updated_probes[c],
                    .direct_cells = rb.pgi_direct_request_cells[c],
                    .indirect_cells = rb.pgi_indirect_request_cells[c],
                    .failed = rb.pgi_atlas_failed_probes[c],
                };
            }
            atlas_used_slots = rb.pgi_atlas_used_slots;
            atlas_allocations = rb.pgi_atlas_allocations;
            atlas_frees = rb.pgi_atlas_frees;
        }
        CascadeStats total = {};
        for (i32 c = 0; c < cascade_count; ++c)
        {
            total.active += stats[c].active;
            total.direct += stats[c].direct;
            total.valid += stats[c].valid;
            total.fresh += stats[c].fresh;
            total.updated += stats[c].updated;
            total.direct_cells += stats[c].direct_cells;
            total.indirect_cells += stats[c].indirect_cells;
            total.failed += stats[c].failed;
        }
        u64 const grid_probes = static_cast<u64>(pgi.probe_count.x) * static_cast<u64>(pgi.probe_count.y) * static_cast<u64>(pgi.probe_count.z);
        u64 const total_probes = grid_probes * static_cast<u64>(cascade_count);
        auto pct = [](f64 part, f64 whole) -> f64 { return whole > 0.0 ? 100.0 * part / whole : 0.0; };

        static constexpr std::array<char const *, 6> update_rate_names = {"full", "1 of 2", "1 of 8", "1 of 16", "1 of 32", "1 of 64"};
        char const * const update_rate_name = (pgi.update_rate >= 0 && pgi.update_rate < static_cast<i32>(update_rate_names.size())) ? update_rate_names[pgi.update_rate] : "?";
        ImGui::Text("%d cascades of %d x %d x %d probes (%llu probes), update rate %s", cascade_count, pgi.probe_count.x, pgi.probe_count.y, pgi.probe_count.z,
            static_cast<unsigned long long>(total_probes), update_rate_name);
        ImGui::Text("Texels: irradiance %d, radiance / visibility / trace %d, %u rays per probe", pgi.probe_irradiance_resolution, pgi.probe_resolution, pgi.probe_ray_count);

        ImGui::SeparatorText("Probe usage");
        ImGuiTableFlags const table_flags = ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV;
        if (ImGui::BeginTable("##pgi_cascade_stats", 9, table_flags))
        {
            ImGui::TableSetupColumn("Cascade");
            ImGui::TableSetupColumn("Spacing");
            ImGui::TableSetupColumn("Active");
            ImGui::TableSetupColumn("Load");
            ImGui::TableSetupColumn("Direct");
            ImGui::TableSetupColumn("Valid");
            ImGui::TableSetupColumn("Fresh");
            ImGui::TableSetupColumn("Updated");
            ImGui::TableSetupColumn("Requests");
            ImGui::TableHeadersRow();
            static constexpr std::array<char const *, 9> column_tooltips = {
                "",
                "Probe spacing of the cascade (largest axis).",
                "Probes requested this frame (directly or indirectly): the probes PGI keeps alive and may update.",
                "Active / existing probes of the cascade. Red: requested probes of the cascade got no atlas slot (atlas full), they are ignored.",
                "Active probes requested directly (by screen shading). The rest are only requested indirectly (by probe and ray hit shading).",
                "Active probes with validity >= 1: placed, no longer repositioning.",
                "Active probes with validity < 0.5: new or reset (they update at 1 of 2 and take every new value completely).",
                "Probes scheduled for an update this frame, and in brackets the mean frames between two updates of an active probe (active / updated).",
                "Cells (8 probes each) whose request timer got refreshed during the last frame: direct / indirect.",
            };
            for (i32 col = 1; col < static_cast<i32>(column_tooltips.size()); ++col)
            {
                ImGui::TableSetColumnIndex(col);
                ImGui::TableHeader(ImGui::TableGetColumnName(col));
                ImGui::SetItemTooltip("%s", column_tooltips[col]);
            }
            auto row = [&](char const * label, f32 spacing, CascadeStats const & s, u64 existing)
            {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(label);
                ImGui::TableNextColumn();
                if (spacing > 0.0f)
                {
                    ImGui::Text("%.2f m", spacing);
                }
                ImGui::TableNextColumn();
                ImGui::Text("%u", s.active);
                ImGui::TableNextColumn();
                if (s.failed > 0)
                {
                    ImGui::TextColored(ImVec4(1.0f, 0.2f, 0.2f, 1.0f), "%.1f%% (%u failed)", pct(f64(s.active), f64(existing)), s.failed);
                }
                else
                {
                    ImGui::Text("%.1f%%", pct(f64(s.active), f64(existing)));
                }
                ImGui::TableNextColumn();
                ImGui::Text("%u", s.direct);
                ImGui::TableNextColumn();
                ImGui::Text("%u", s.valid);
                ImGui::TableNextColumn();
                ImGui::Text("%u", s.fresh);
                ImGui::TableNextColumn();
                if (s.updated > 0)
                {
                    ImGui::Text("%u (%.1f)", s.updated, f32(s.active) / f32(s.updated));
                }
                else
                {
                    ImGui::Text("0");
                }
                ImGui::TableNextColumn();
                ImGui::Text("%u / %u", s.direct_cells, s.indirect_cells);
            };
            for (i32 c = 0; c < cascade_count; ++c)
            {
                auto const & spacing = pgi.cascades[c].probe_spacing;
                char label[16];
                std::snprintf(label, sizeof(label), "%d", c);
                row(label, std::max(spacing.x, std::max(spacing.y, spacing.z)), stats[c], grid_probes);
            }
            row("Total", 0.0f, total, total_probes);
            ImGui::EndTable();
        }

        ImGui::SeparatorText("This frame");
        {
            // Lists past their capacity silently drop probes: warn.
            ImVec4 const warn_color = ImVec4(1.0f, 0.35f, 0.2f, 1.0f);
            bool const active_over = total.active > PGI_MAX_REQUESTED_PROBES;
            bool const updates_over = total.updated > PGI_MAX_UPDATES_PER_FRAME;
            ImGui::TextColored(active_over ? warn_color : ImGui::GetStyleColorVec4(ImGuiCol_Text), "Active list %u / %u (%.1f%%)%s", total.active, PGI_MAX_REQUESTED_PROBES,
                pct(f64(total.active), f64(PGI_MAX_REQUESTED_PROBES)), active_over ? " FULL: probes dropped" : "");
            ImGui::TextColored(updates_over ? warn_color : ImGui::GetStyleColorVec4(ImGuiCol_Text), "Update list %u / %u (%.1f%%)%s", total.updated, PGI_MAX_UPDATES_PER_FRAME,
                pct(f64(total.updated), f64(PGI_MAX_UPDATES_PER_FRAME)), updates_over ? " FULL: updates dropped" : "");
            u64 const rays = static_cast<u64>(std::min(total.updated, PGI_MAX_UPDATES_PER_FRAME)) * static_cast<u64>(pgi.probe_ray_count);
            ImVec4 const ray_color = rays > 1024000u ? ImVec4(1.0f, 0.0f, 0.0f, 1.0f) : (rays > 512000u ? ImVec4(1.0f, 1.0f, 0.0f, 1.0f) : ImGui::GetStyleColorVec4(ImGuiCol_Text));
            ImGui::TextColored(ray_color, "Rays %llu (%.1f per active probe and frame)", static_cast<unsigned long long>(rays), total.active > 0 ? f32(rays) / f32(total.active) : 0.0f);
            ImGui::Text("Updated %.1f%% of the active probes, %.2f%% of all probes", pct(f64(total.updated), f64(total.active)), pct(f64(total.updated), f64(total_probes)));
        }

        ImGui::SeparatorText("Probe atlas");
        {
            u32 const capacity = pgi.probe_atlas_capacity;
            bool const atlas_full = total.failed > 0;
            ImVec4 const fill_color = atlas_full ? ImVec4(1.0f, 0.2f, 0.2f, 1.0f) : ImGui::GetStyleColorVec4(ImGuiCol_Text);
            ImGui::TextColored(fill_color, "Slots %u / %u used (%.1f%%), %d layers%s", atlas_used_slots, capacity, pct(f64(atlas_used_slots), f64(capacity)),
                pgi.probe_atlas_layers, atlas_full ? " FULL" : "");
            ImGui::Text("This frame: %u allocated, %u freed, %u failed", atlas_allocations, atlas_frees, total.failed);
            char overlay[48];
            std::snprintf(overlay, sizeof(overlay), "%.1f%% of the atlas in use", pct(f64(atlas_used_slots), f64(capacity)));
            ImGui::ProgressBar(capacity > 0u ? f32(f64(atlas_used_slots) / f64(capacity)) : 0.0f, ImVec2(-FLT_MIN, 0.0f), overlay);
        }

        ImGui::SeparatorText("Memory (persistent probe data)");
        {
            // Texels live in the atlas (per slot), probe info and cell requests stay dense (per probe of the grids).
            u64 const color_res = static_cast<u64>(pgi.probe_resolution);
            u64 const visibility_res = static_cast<u64>(pgi.probe_resolution);
            u64 const color_bytes = 8u * (color_res + 2u) * (color_res + 2u) * 2u; // R16G16B16A16, irradiance + radiance layers, 1 texel border
            u64 const visibility_bytes = 4u * (visibility_res + 2u) * (visibility_res + 2u); // R16G16, 1 texel border
            u64 const cdf_bytes = 4u * color_res * color_res; // ray guiding cdf
            u64 const slot_bytes = color_bytes + visibility_bytes + cdf_bytes + 2u * 4u; // + free and dead list entry
            u64 const dense_bytes = 16u + 4u; // probe info (R32G32B32A32_UINT) + cell requests (R32)
            u64 const atlas_bytes = slot_bytes * static_cast<u64>(pgi.probe_atlas_capacity);
            u64 const grid_bytes = dense_bytes * total_probes;
            u64 const total_bytes = atlas_bytes + grid_bytes;
            u64 const used_bytes = slot_bytes * static_cast<u64>(atlas_used_slots) + dense_bytes * static_cast<u64>(total.active);
            u64 const wasted_bytes = total_bytes > used_bytes ? total_bytes - used_bytes : 0u;
            u64 const dense_equivalent_bytes = (slot_bytes + dense_bytes) * total_probes;
            auto mib = [](u64 bytes) -> f64 { return f64(bytes) / (1024.0 * 1024.0); };
            ImGui::Text("Per slot %.2f KiB (irradiance + radiance %.2f, visibility %.2f, cdf %.2f), per probe %llu B (info + requests)", f64(slot_bytes) / 1024.0,
                f64(color_bytes) / 1024.0, f64(visibility_bytes) / 1024.0, f64(cdf_bytes) / 1024.0, static_cast<unsigned long long>(dense_bytes));
            ImGui::Text("Total %.1f MiB (atlas %.1f, grids %.1f), dense would be %.1f MiB", mib(total_bytes), mib(atlas_bytes), mib(grid_bytes), mib(dense_equivalent_bytes));
            ImGui::Text("Used %.1f MiB, wasted %.1f MiB (%.1f%%), waste factor %.1fx", mib(used_bytes), mib(wasted_bytes), pct(f64(wasted_bytes), f64(total_bytes)),
                used_bytes > 0u ? f64(total_bytes) / f64(used_bytes) : 0.0);
            ImGui::SetItemTooltip("Used = slots in use + the info of the active probes. Waste factor = allocated / used.");
        }
    }
}

void ui_rtgi_statistics(RenderContext & render_context)
{
    if (ImGui::CollapsingHeader("Ray Traced Global Illumination"))
    {
        auto & render_data = render_context.render_data;
        {
            auto const & rb = render_context.general_readback;
            u32 const base_rays = rb.rtgi_requested_base_rays;
            u32 const extra_rays = rb.rtgi_requested_extra_rays;
            u32 const budget = rb.rtgi_ray_budget;
            f32 const half_res_pixels = std::max(1.0f, static_cast<f32>((render_data.settings.render_target_size.x / 2) * (render_data.settings.render_target_size.y / 2)));
            u32 const requested = base_rays + extra_rays;
            u32 const requested_rays = rb.rtgi_requested_rays;
            u32 const shot = rb.rtgi_shot_rays;
            auto pct = [](u32 part, u32 whole) -> f32 { return whole > 0 ? 100.0f * static_cast<f32>(part) / static_cast<f32>(whole) : 0.0f; };
            ImGui::SeparatorText("Rays this frame");
            ImGui::Text("Requested %u, shot %u (%.0f%% fulfilled), %.2f shot / half-res px", requested_rays, shot, pct(shot, requested_rays), static_cast<f32>(shot) / half_res_pixels);
            ImGui::Text("Requested base %u + extra %u, budget %u", base_rays, extra_rays, budget);
            if (render_data.rtgi_settings.use_repacked_ray_dispatch != 0)
            {
                u32 const shade_sharp = rb.rtgi_shade_sharp_rays;
                u32 const shade_coarse = rb.rtgi_shade_coarse_rays;
                u32 const shade_miss = rb.rtgi_shade_miss_rays;
                u32 const shade_total = shade_sharp + shade_coarse + shade_miss;
                ImGui::Text("Hit shading: sharp %u (%.0f%%), coarse %u (%.0f%%), miss %u (%.0f%%)", shade_sharp, pct(shade_sharp, shade_total), shade_coarse, pct(shade_coarse, shade_total), shade_miss, pct(shade_miss, shade_total));
                ImGui::SetItemTooltip("Rays shaded with full material + light shading (sharp) vs PGI radiance (coarse) vs sky (miss) this frame.");
            }
            {
                // Sum over geometry pixels of min(history / max history, 1), averaged.
                f32 const conv_pixels = static_cast<f32>(rb.rtgi_convergence_pixels) * static_cast<f32>(RTGI_CONVERGENCE_SCALE);
                f32 const convergence = conv_pixels > 0.0f ? static_cast<f32>(rb.rtgi_convergence_sum) / conv_pixels : 0.0f;
                ImGui::SeparatorText("Ray distribution & history length");
                ImGui::Text("Mean convergence: %.1f%%", 100.0f * convergence);
                // Percent of geometry pixels per bucket of history / fast convergence target: buckets 0..14 split
                // [0, target) evenly, bucket 15 = at or above the target (no extra rays requested).
                constexpr int bucket_count = RTGI_CONVERGENCE_BUCKETS;
                f32 const pixel_count = std::max(1.0f, static_cast<f32>(rb.rtgi_convergence_pixels));
                std::array<f32, bucket_count> hist = {};
                for (int b = 0; b < bucket_count; ++b)
                {
                    hist[b] = 100.0f * static_cast<f32>(rb.rtgi_convergence_histogram[b]) / pixel_count;
                }
                f32 const target = std::max(render_data.rtgi_settings.fast_convergence_samples, 1.0f);
                constexpr int line_points = bucket_count - 1; // last bucket (>= target) is shown as text, not on the line
                std::array<f32, line_points> line_x = {};
                for (int b = 0; b < line_points; ++b)
                {
                    line_x[b] = 100.0f * (static_cast<f32>(b) + 0.5f) / static_cast<f32>(line_points); // bucket center, % of target
                }
                ImGui::Text("At target (no extra rays): %.1f%%", hist[bucket_count - 1]);

                // Left: requested vs shot rays per half-res pixel (blocks), budget as a line. Right: history distribution.
                if (ImGui::BeginTable("##rtgi_ray_plots", 2, ImGuiTableFlags_SizingStretchSame))
                {
                    constexpr f32 plot_height = 200.0f;
                    ImGui::TableNextColumn();
                    if (ImPlot::BeginPlot("Samples / half-res px##rtgi_ray_blocks", ImVec2(-1.0f, plot_height), ImPlotFlags_NoMouseText))
                    {
                        // Requested / shot / revived (samples the hash grid revive wrote this frame).
                        f32 const revived_samples = static_cast<f32>(rb.rtgi_revived_samples) / static_cast<f32>(RTGI_REVIVE_SAMPLE_SCALE);
                        std::array<f32, 3> blocks = {
                            static_cast<f32>(requested_rays) / half_res_pixels,
                            static_cast<f32>(shot) / half_res_pixels,
                            revived_samples / half_res_pixels,
                        };
                        static char const * const block_series[] = {"samples"};
                        static constexpr double group_ticks[] = {0.0, 1.0, 2.0};
                        static char const * const group_labels[] = {"requested", "shot", "revived"};
                        double const budget_per_px = static_cast<double>(budget) / static_cast<double>(half_res_pixels);
                        // Left axis: samples per half-res pixel. Right axis: the same range as total samples (left
                        // value x half-res pixel count). Both get the same explicit limits so their ticks line up.
                        double y_max = budget_per_px;
                        for (f32 const v : blocks) { y_max = std::max(y_max, static_cast<double>(v)); }
                        y_max = y_max > 0.0 ? y_max * 1.15 : 1.0;
                        static double total_samples_scale = 1.0;
                        total_samples_scale = static_cast<double>(half_res_pixels);
                        ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_None, ImPlotAxisFlags_None);
                        ImPlot::SetupAxisLimits(ImAxis_X1, -0.6, 2.6, ImGuiCond_Always);
                        ImPlot::SetupAxisTicks(ImAxis_X1, group_ticks, 3, group_labels);
                        ImPlot::SetupAxisLimits(ImAxis_Y1, 0.0, y_max, ImGuiCond_Always);
                        ImPlot::SetupAxis(ImAxis_Y2, nullptr, ImPlotAxisFlags_AuxDefault | ImPlotAxisFlags_NoGridLines);
                        ImPlot::SetupAxisLimits(ImAxis_Y2, 0.0, y_max, ImGuiCond_Always);
                        ImPlot::SetupAxisFormat(ImAxis_Y2, [](double value, char * buff, int size, void * user_data) -> int
                        {
                            double const total = value * *static_cast<double const *>(user_data);
                            if (std::abs(total) >= 1e6) { return std::snprintf(buff, size, "%.2fM", total / 1e6); }
                            if (std::abs(total) >= 1e3) { return std::snprintf(buff, size, "%.0fK", total / 1e3); }
                            return std::snprintf(buff, size, "%.0f", total);
                        }, &total_samples_scale);
                        ImPlot::SetupLegend(ImPlotLocation_NorthEast);
                        ImPlot::PlotBarGroups(block_series, blocks.data(), 1, 3, 0.7);
                        ImPlot::PlotInfLines("budget", &budget_per_px, 1, ImPlotInfLinesFlags_Horizontal);
                        ImPlot::EndPlot();
                    }
                    ImGui::SetItemTooltip("Samples per half-res pixel this frame (a traced ray is one sample): requested, shot, and revived (history samples the hash grid revive wrote, %u pixels). Horizontal line = hard sample budget. Left axis: samples per half-res pixel, right axis: total samples.", rb.rtgi_revived_pixels);
                    ImGui::TableNextColumn();
                    if (ImPlot::BeginPlot("History distribution##rtgi_history_lines", ImVec2(-1.0f, plot_height), ImPlotFlags_NoMouseText))
                    {
                        char label[48];
                        std::snprintf(label, sizeof(label), "history (target %.0f)", target);
                        // Fixed scale on both axes (locked, no auto fit / pan / zoom) so frames and A/B runs compare directly.
                        ImPlot::SetupAxes("history, % of target", "% of pixels", ImPlotAxisFlags_Lock, ImPlotAxisFlags_Lock);
                        ImPlot::SetupAxisLimits(ImAxis_X1, 0.0, 100.0, ImGuiCond_Always);
                        ImPlot::SetupAxisLimits(ImAxis_Y1, 0.0, 25.0, ImGuiCond_Always);
                        ImPlot::SetupLegend(ImPlotLocation_NorthEast);
                        ImPlot::PlotLine(label, line_x.data(), hist.data(), line_points);
                        ImPlot::EndPlot();
                    }
                    ImGui::SetItemTooltip("Geometry pixels per history bucket below the fast convergence target (the ray demand target): %d buckets of %.2f samples. Pixels at or above the target are listed above. %u pixels.",
                        line_points, target / line_points, rb.rtgi_convergence_pixels);
                    ImGui::EndTable();
                }
            }
            if (render_data.rtgi_settings.hash_grid_enabled)
            {
                ImGui::SeparatorText("Hash grid");
                f32 const occupancy = static_cast<f32>(rb.rtgi_hash_grid_live_cells) / static_cast<f32>(RTGI_HASH_GRID_CAPACITY);
                char grid_overlay[64];
                std::snprintf(grid_overlay, sizeof(grid_overlay), "%u / %u cells live", rb.rtgi_hash_grid_live_cells, RTGI_HASH_GRID_CAPACITY);
                ImGui::ProgressBar(occupancy, ImVec2(-FLT_MIN, 0.0f), grid_overlay);
                ImGui::Text("Touched this frame: %u", rb.rtgi_hash_grid_touched_cells);
                ImGui::Text("Failed queries:     %u px", rb.rtgi_hash_grid_failed_queries);
                ImGui::SetItemTooltip("Geometry pixels whose probe window had no free slot.");
            }
            f32 const coverage = static_cast<f32>(budget) / std::max(1.0f, static_cast<f32>(requested));
            char overlay[32];
            std::snprintf(overlay, sizeof(overlay), "budget covers %.0f%%", 100.0f * coverage);
            ImGui::ProgressBar(std::min(coverage, 1.0f), ImVec2(-FLT_MIN, 0.0f), overlay);
        }
    }
}

void ui_light_statistics(RenderContext & render_context)
{
    if (ImGui::CollapsingHeader("Lights"))
    {
        ImGui::Text("Max Point Lights: %i", MAX_POINT_LIGHTS);
        ImGui::Text("Max Spot Lights: %i", MAX_SPOT_LIGHTS);
        ImGui::Text("Max Light Instances: %i", MAX_LIGHT_INSTANCES_PER_FRAME);
        ImGui::Text("Point Lights: %i", render_context.render_data.light_settings.point_light_count);
        ImGui::Text("Spot Lights: %i", render_context.render_data.light_settings.spot_light_count);
    }
}

void UIEngine::ui_render_statistics(RenderContext & render_context, ApplicationState & app_state)
{
    static float t = 0;
    t += gather_perm_measurements ? render_context.render_data.delta_time : 0.0f;
    bool auto_reset_timings = false;
    if (ImGui::Begin("Render statistics", nullptr, ImGuiWindowFlags_NoCollapse))
    {
        static float history = 20.0f;
        // Copies the shown part of a scrolling buffer (x >= the interval start) into plain arrays, oldest point first,
        // reduced to at most MAX_PLOT_POINTS buckets. Each bucket keeps its largest sample so spikes stay visible.
        // `band` is a second buffer written in lockstep with `buffer` (same size, same frames); it is read at the
        // indices picked from `buffer`. Copying everything every frame was expensive in Debug with 10000 point buffers.
        static constexpr i32 MAX_PLOT_POINTS = 1024;
        f32 const interval_start = show_entire_interval ? -std::numeric_limits<f32>::infinity() : t - history;
        auto unroll = [&](auto const & buffer, auto const & band, std::vector<f32> & xs, std::vector<f32> & ys, std::vector<f32> & band_ys)
        {
            i32 const size = static_cast<i32>(buffer.data.size());
            i32 const count = buffer.wrapped ? size : buffer.offset;
            i32 const start = buffer.wrapped ? buffer.offset : 0;
            auto at = [&](i32 i) { return (start + i) % size; };
            i32 first = count;
            while (first > 0 && buffer.data[at(first - 1)].x >= interval_start) { --first; }
            i32 const shown = count - first;
            i32 const buckets = std::min(shown, MAX_PLOT_POINTS);
            xs.resize(buckets);
            ys.resize(buckets);
            band_ys.resize(buckets);
            for (i32 b = 0; b < buckets; ++b)
            {
                i32 const begin = first + static_cast<i32>(static_cast<i64>(b) * shown / buckets);
                i32 const end = first + static_cast<i32>(static_cast<i64>(b + 1) * shown / buckets);
                i32 best = at(begin);
                for (i32 i = begin + 1; i < end; ++i)
                {
                    if (buffer.data[at(i)].y > buffer.data[best].y) { best = at(i); }
                }
                xs[b] = buffer.data[best].x;
                ys[b] = buffer.data[best].y;
                band_ys[b] = band.data[best].y;
            }
        };
        // Line + shaded +-1 std dev band in the same color.
        auto plot_with_band = [&](char const * label, i32 color_index, auto const & line_buffer, auto const & std_dev_buffer)
        {
            static std::vector<f32> xs, ys, std_ys, low, high;
            unroll(line_buffer, std_dev_buffer, xs, ys, std_ys);
            i32 const count = static_cast<i32>(xs.size());
            if (count == 0) { return; }
            low.resize(count);
            high.resize(count);
            for (i32 i = 0; i < count; ++i)
            {
                low[i] = std::max(0.0f, ys[i] - std_ys[i]);
                high[i] = ys[i] + std_ys[i];
            }
            ImVec4 const color = ImPlot::GetColormapColor(color_index);
            ImPlot::SetNextFillStyle(color, 0.25f);
            ImPlot::PlotShaded(label, xs.data(), low.data(), high.data(), count);
            ImPlot::SetNextLineStyle(color);
            ImPlot::PlotLine(label, xs.data(), ys.data(), count);
        };
        auto setup_time_axes = [&](f32 first_t)
        {
            ImPlot::SetupAxes("Timeline", "Execution time", ImPlotAxisFlags_None, ImPlotAxisFlags_AutoFit);
            if (!show_entire_interval)
            {
                ImPlot::SetupAxisLimits(ImAxis_X1, t - history, t, ImGuiCond_Always);
            }
            else
            {
                ImPlot::SetupAxisLimits(ImAxis_X1, first_t, t, ImGuiCond_Always);
            }
            ImPlot::SetupAxisFormat(ImAxis_Y1, "%.0f us");
            ImPlot::SetupAxisFormat(ImAxis_X1, "%.0fs");
        };

        ImGui::SeparatorText("CPU Group Timings");
        {
            {
                // Total frame rate: frames counted over a FPS_WINDOW_S window, refreshed once per window (no long smoothing lag).
                static constexpr f64 FPS_WINDOW_S = 0.25;
                static f64 window_time = 0.0;
                static f64 window_time_sq = 0.0;
                static u32 window_frames = 0;
                static f64 fps = 0.0;
                static f64 window_frame_ms = 0.0;
                static f64 window_frame_std_dev_ms = 0.0;
                f64 const delta = static_cast<f64>(app_state.delta_time);
                window_time += delta;
                window_time_sq += delta * delta;
                window_frames += 1;
                if (window_time >= FPS_WINDOW_S)
                {
                    f64 const mean = window_time / static_cast<f64>(window_frames);
                    fps = static_cast<f64>(window_frames) / window_time;
                    window_frame_ms = mean * 1000.0;
                    window_frame_std_dev_ms = std::sqrt(std::max(0.0, window_time_sq / static_cast<f64>(window_frames) - mean * mean)) * 1000.0;
                    window_time = 0.0;
                    window_time_sq = 0.0;
                    window_frames = 0;
                }
                ImGui::Text("Total FPS:                    %.1f  (frame time %.2f ms, std dev %.2f ms)", fps, window_frame_ms, window_frame_std_dev_ms);
                ImGui::Text("Last frame:                   %.2f ms (%.1f fps)", app_state.delta_time * 1000.0f, 1.0f / app_state.delta_time);
            }
            ImGui::Text("CPU Windowing:                %fms", app_state.time_taken_cpu_windowing * 1000.0f);
            ImGui::Text("CPU Application:              %fms", app_state.time_taken_cpu_application * 1000.0f);
            ImGui::Text("CPU Wait For GPU:             %fms", app_state.time_taken_cpu_wait_for_gpu * 1000.0f);
            ImGui::Text("CPU Renderer Prepare:         %fms", app_state.time_taken_cpu_renderer_prepare * 1000.0f);
            ImGui::Text("CPU Renderer Record + Submit: %fms", app_state.time_taken_cpu_renderer_record * 1000.0f);
        }
        ImGui::SeparatorText("GPU Group Timings");
        {
            if (gather_perm_measurements)
            {
                if (ImGui::Button("Stop gathering")) { gather_perm_measurements = false; }
            }
            else
            {
                if (ImGui::Button("Start gathering"))
                {
                    gather_perm_measurements = true;
                    auto_reset_timings = true;
                }
            }

            ImGui::SameLine();
            if (ImGui::Button("Reset timings") || auto_reset_timings)
            {
                t = 0;
                for (i32 i = 0; i < render_times_history.scrolling_ewa.size(); i++)
                {
                    render_times_history.scrolling_ewa.at(i).erase();
                    render_times_history.scrolling_mean.at(i).erase();
                    render_times_history.scrolling_raw.at(i).erase();
                    render_times_history.scrolling_std_dev.at(i).erase();
                }
                for (u32 i = 0; i < RenderTimes::FLAT_TIMINGS_COUNT; i++)
                {
                    render_times_history.pass_average.at(i).erase();
                    render_times_history.pass_std_dev.at(i).erase();
                }
            }
            ImGui::SameLine();
            ImGui::Checkbox("Show entire measured interval", &show_entire_interval);

            // ==== update scrolling times for render time groups =====

            f32 const rolling_mean_weight = s_cast<f32>(render_times_history.mean_sample_count) / s_cast<f32>(render_times_history.mean_sample_count + 1);
            f32 const ewa_weight = 0.95f;
            for (u32 group_i = 0; group_i < RenderTimes::GROUP_COUNT; ++group_i)
            {
                u32 group_first_idx = RenderTimes::group_first_flat_index(group_i);
                u32 group_size = RenderTimes::group_size(group_i);

                f32 raw = 0.0f;
                for (u32 time = group_first_idx; time < (group_first_idx + group_size); ++time)
                {
                    raw += static_cast<u32>(render_context.render_times.get(time)) * 0.001f;
                }
                render_times_history.scrolling_raw.at(group_i).add_point(ImVec2(t, raw));

                f32 const new_rolling_average = render_times_history.scrolling_mean.at(group_i).back().y * rolling_mean_weight + raw * (1.0f - rolling_mean_weight);
                render_times_history.scrolling_mean.at(group_i).add_point(ImVec2(t, new_rolling_average));

                f32 const new_ewa = render_times_history.scrolling_ewa.at(group_i).back().y * ewa_weight + (1.0f - ewa_weight) * raw;
                render_times_history.scrolling_ewa.at(group_i).add_point(ImVec2(t, new_ewa));

                // Variance is in ns^2: std dev in us = sqrt(variance) * 0.001.
                f32 const group_std_dev = static_cast<f32>(std::sqrt(static_cast<f64>(render_context.render_times.get_group_variance(group_i)))) * 0.001f;
                render_times_history.scrolling_std_dev.at(group_i).add_point(ImVec2(t, group_std_dev));
                for (u32 time = group_first_idx; time < (group_first_idx + group_size); ++time)
                {
                    f32 const average = static_cast<f32>(render_context.render_times.get_average(time)) * 0.001f;
                    f32 const std_dev = static_cast<f32>(std::sqrt(static_cast<f64>(render_context.render_times.get_variance(time)))) * 0.001f;
                    render_times_history.pass_average.at(time).add_point(ImVec2(t, average));
                    render_times_history.pass_std_dev.at(time).add_point(ImVec2(t, std_dev));
                }
            }
            render_times_history.mean_sample_count += 1;

            // ========================================================

            static i32 selected_item = 0;
            std::array<char const *, 3> items = {"exp. weight average", "rolling average", "raw values"};
            if (ImGui::BeginCombo("##combo", items.at(selected_item)))
            {
                for (int i = 0; i < 3; i++)
                {
                    bool is_selected = (selected_item == i);
                    if (ImGui::Selectable(items[i], is_selected))
                    {
                        selected_item = i;
                    }
                    if (is_selected)
                    {
                        ImGui::SetItemDefaultFocus();
                    }
                }
                ImGui::EndCombo();
            }
            static bool calculate_percentiles = false;
            if (selected_item == 2)
            {
                ImGui::SameLine();
                ImGui::Checkbox("calculate percentiles", &calculate_percentiles);
            }
            else
            {
                calculate_percentiles = false;
            }

            // Groups: selected series with a +-1 std dev band (smoothed variance of the group sum).
            if (ImPlot::BeginPlot("##Scrolling"))
            {
                decltype(render_times_history.scrolling_ewa) * measurements_scrolling_selected = {};
                if (selected_item == 0) { measurements_scrolling_selected = &render_times_history.scrolling_ewa; }
                else if (selected_item == 1) { measurements_scrolling_selected = &render_times_history.scrolling_mean; }
                else { measurements_scrolling_selected = &render_times_history.scrolling_raw; }
                setup_time_axes(measurements_scrolling_selected->at(0).front().x);
                for (i32 i = 0; i < s_cast<i32>(RenderTimes::GROUP_COUNT); i++)
                {
                    plot_with_band(std::string(RenderTimes::group_name(i)).c_str(), i,
                        measurements_scrolling_selected->at(i), render_times_history.scrolling_std_dev.at(i));
                }
                ImPlot::EndPlot();
            }

            for (i32 group_i = 0; group_i < RenderTimes::GROUP_COUNT; group_i++)
            {
                bool open = ImGui::CollapsingHeader(fmt::format("{:<25}", RenderTimes::group_name(group_i)).c_str());
                ImGui::SameLine();
                ImGui::Text("%8.1fus", render_context.render_times.get_group_average(group_i) * 0.001f);
                if (open)
                {
                    if (ImGui::BeginTable("Detail Timings", 4, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg))
                    {
                        ImGui::TableSetupColumn("Timing", {});
                        ImGui::TableSetupColumn("Average", {});
                        ImGui::TableSetupColumn("Std Dev", {});
                        ImGui::TableSetupColumn("Raw", {});
                        ImGui::TableHeadersRow();
                        for (u32 in_group_i = 0; in_group_i < RenderTimes::group_size(group_i); ++in_group_i)
                        {
                            u32 timing_index = RenderTimes::group_first_flat_index(group_i) + in_group_i;
                            std::string_view name = RenderTimes::group_names(group_i)[in_group_i];

                            bool skip = render_context.render_times.get(timing_index) == 0;
                            ImGui::TableNextRow();
                            ImGui::TableSetColumnIndex(0);
                            ImGui::Text("%s", name.data());
                            ImGui::TableSetColumnIndex(1);
                            if (skip)
                                ImGui::Text("-");
                            else
                                ImGui::Text("%8.1fus", static_cast<f32>(render_context.render_times.get_average(timing_index)) * 0.001f);
                            ImGui::TableSetColumnIndex(2);
                            if (skip)
                                ImGui::Text("-");
                            else
                                ImGui::Text("%8.1fus", std::sqrt(static_cast<f32>(render_context.render_times.get_variance(timing_index))) * 0.001f);
                            ImGui::TableSetColumnIndex(3);
                            if (skip)
                                ImGui::Text("-");
                            else
                                ImGui::Text("%8.1fus", static_cast<f32>(render_context.render_times.get(timing_index)) * 0.001f);
                        }
                        ImGui::EndTable();
                    }
                    // Passes of this group: smoothed average with a +-1 std dev band. Passes that did not run are skipped.
                    if (ImPlot::BeginPlot(fmt::format("##passes{}", group_i).c_str(), ImVec2(-1, 220)))
                    {
                        u32 const first = RenderTimes::group_first_flat_index(group_i);
                        setup_time_axes(render_times_history.pass_average.at(first).front().x);
                        for (u32 in_group_i = 0; in_group_i < RenderTimes::group_size(group_i); ++in_group_i)
                        {
                            u32 const timing_index = first + in_group_i;
                            if (render_context.render_times.get_average(timing_index) == 0) { continue; }
                            std::string const name{RenderTimes::group_names(group_i)[in_group_i]};
                            plot_with_band(name.c_str(), s_cast<i32>(in_group_i),
                                render_times_history.pass_average.at(timing_index), render_times_history.pass_std_dev.at(timing_index));
                        }
                        ImPlot::EndPlot();
                    }
                }
                if (calculate_percentiles)
                {
                    auto sorted_values = render_times_history.scrolling_raw.at(group_i).data;
                    std::sort(sorted_values.begin(), sorted_values.end(),
                        [](auto const & a, auto const & b) -> bool
                        { return a.y < b.y; });
                    ImGui::TextUnformatted(fmt::format("{:<30} {:>10.2f} us", "\t 95th percentile: ", sorted_values.at(s_cast<u64>(sorted_values.size() * 0.95f)).y).c_str());
                    ImGui::TextUnformatted(fmt::format("{:<30} {:>10.2f} us", "\t 99th percentile: ", sorted_values.at(s_cast<u64>(sorted_values.size() * 0.99f)).y).c_str());
                }
            }
        }
        ImGui::SeparatorText("Render System Statistics");
        {
            ui_visbuffer_pipeline_statistics(render_context);
            ui_pgi_statistics(render_context);
            ui_rtgi_statistics(render_context);
            ui_light_statistics(render_context);
        }
        ImGui::SeparatorText("Device Memory Use");
        {
            auto mem_report = render_context.gpu_context->device.device_memory_report_convenient();

            {
                bool open = (ImGui::CollapsingHeader("Total Buffer VRAM Use:        "));
                ImGui::SameLine();
                ImGui::Text(fmt::format("{:>10.2f} mb", s_cast<f32>(mem_report.total_buffer_device_memory_use) / 1024.0f  / 1024.0f).c_str());
                if (open){
                    std::stable_sort(mem_report.buffer_list.begin(), mem_report.buffer_list.end(), [](auto& a, auto& b){ return a.size > b.size; });
                    usize const list_len_max = 30;
                    usize const list_len = std::min(list_len_max, mem_report.buffer_list.size());
                    if (ImGui::BeginTable("Buffer Mem Use", 3, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg))
                    {
                        ImGui::TableSetupColumn("Name", {});
                        ImGui::TableSetupColumn("Size", {});
                        ImGui::TableSetupColumn("Block Allocated?", {});
                        ImGui::TableHeadersRow();
                        for (auto i = 0; i < list_len; ++i)
                        {
                            auto buf = mem_report.buffer_list[i];
                            char const * name = render_context.gpu_context->device.buffer_info(buf.buffer).value().name.data();
    
                            ImGui::TableNextRow();
                            ImGui::TableSetColumnIndex(0);
                            ImGui::Text("%s", name);
                            ImGui::TableSetColumnIndex(1);
                            ImGui::Text("%fmb", s_cast<f32>(buf.size) / 1024.0f / 1024.0f);
                            ImGui::TableSetColumnIndex(2);
                            ImGui::Text(buf.block_allocated ? "Yes" : "No");
                        }
                    }
                    ImGui::EndTable();
                }
            }
            {
                bool open = (ImGui::CollapsingHeader("Total Image VRAM Use:         "));
                ImGui::SameLine();
                ImGui::Text(fmt::format("{:>10.2f} mb", s_cast<f32>(mem_report.total_image_device_memory_use) / 1024.0f  / 1024.0f).c_str());
                if (open){
                    std::stable_sort(mem_report.image_list.begin(), mem_report.image_list.end(), [](auto& a, auto& b){ return a.size > b.size; });
                    usize const list_len_max = 30;
                    usize const list_len = std::min(list_len_max, mem_report.image_list.size());
                    if (ImGui::BeginTable("Image Mem Use", 3, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg))
                    {
                        ImGui::TableSetupColumn("Name", {});
                        ImGui::TableSetupColumn("Size", {});
                        ImGui::TableSetupColumn("Block Allocated?", {});
                        ImGui::TableHeadersRow();
                        for (auto i = 0; i < list_len; ++i)
                        {
                            auto img = mem_report.image_list[i];
                            char const * name = render_context.gpu_context->device.image_info(img.image).value().name.data();
    
                            ImGui::TableNextRow();
                            ImGui::TableSetColumnIndex(0);
                            ImGui::Text("%s", name);
                            ImGui::TableSetColumnIndex(1);
                            ImGui::Text("%fmb", s_cast<f32>(img.size) / 1024.0f / 1024.0f);
                            ImGui::TableSetColumnIndex(2);
                            ImGui::Text(img.block_allocated ? "Yes" : "No");
                        }
                    }
                    ImGui::EndTable();
                }
            }
            {
                bool open = (ImGui::CollapsingHeader("Total Aliased Tlas VRAM Use:   "));
                ImGui::SameLine();
                ImGui::Text(fmt::format("{:>10.2f} mb", s_cast<f32>(mem_report.total_aliased_tlas_device_memory_use) / 1024.0f  / 1024.0f).c_str());
                if (open){
                    std::stable_sort(mem_report.tlas_list.begin(), mem_report.tlas_list.end(), [](auto& a, auto& b){ return a.size > b.size; });
                    usize const list_len_max = 30;
                    usize const list_len = std::min(list_len_max, mem_report.tlas_list.size());
                    if (ImGui::BeginTable("Tlas Aliased Mem Use", 3, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg))
                    {
                        ImGui::TableSetupColumn("Name", {});
                        ImGui::TableSetupColumn("Size", {});
                        ImGui::TableSetupColumn("Buffer Allocated?", {});
                        ImGui::TableHeadersRow();
                        for (auto i = 0; i < list_len; ++i)
                        {
                            auto tlas = mem_report.tlas_list[i];
                            char const * name = render_context.gpu_context->device.tlas_info(tlas.tlas).value().name.data();
    
                            ImGui::TableNextRow();
                            ImGui::TableSetColumnIndex(0);
                            ImGui::Text("%s", name);
                            ImGui::TableSetColumnIndex(1);
                            ImGui::Text("%fmb", s_cast<f32>(tlas.size) / 1024.0f / 1024.0f);
                            ImGui::TableSetColumnIndex(2);
                            ImGui::Text("Yes");
                        }
                    }
                    ImGui::EndTable();
                }
            }
            {
                bool open = (ImGui::CollapsingHeader("Total Aliased Blas VRAM Use:   "));
                ImGui::SameLine();
                ImGui::Text(fmt::format("{:>10.2f} mb", s_cast<f32>(mem_report.total_aliased_blas_device_memory_use) / 1024.0f  / 1024.0f).c_str());
                if (open){
                    std::stable_sort(mem_report.blas_list.begin(), mem_report.blas_list.end(), [](auto& a, auto& b){ return a.size > b.size; });
                    usize const list_len_max = 30;
                    usize const list_len = std::min(list_len_max, mem_report.blas_list.size());
                    if (ImGui::BeginTable("Blas Aliased Mem Use", 3, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg))
                    {
                        ImGui::TableSetupColumn("Name", {});
                        ImGui::TableSetupColumn("Size", {});
                        ImGui::TableSetupColumn("Buffer Allocated?", {});
                        ImGui::TableHeadersRow();
                        for (auto i = 0; i < list_len; ++i)
                        {
                            auto blas = mem_report.blas_list[i];
                            char const * name = render_context.gpu_context->device.blas_info(blas.blas).value().name.data();
    
                            ImGui::TableNextRow();
                            ImGui::TableSetColumnIndex(0);
                            ImGui::Text("%s", name);
                            ImGui::TableSetColumnIndex(1);
                            ImGui::Text("%fmb", s_cast<f32>(blas.size) / 1024.0f / 1024.0f);
                            ImGui::TableSetColumnIndex(2);
                            ImGui::Text("Yes");
                        }
                    }
                    ImGui::EndTable();
                }
            }
            ImGui::CollapsingHeader(fmt::format("Total  Block VRAM Use:        {:>10.2f} mb", s_cast<f32>(mem_report.total_memory_block_device_memory_use) / 1024.0f / 1024.0f ).c_str());
            ImGui::CollapsingHeader(fmt::format("Total  VRAM Use:              {:>10.2f} mb", s_cast<f32>(mem_report.total_device_memory_use) / 1024.0f / 1024.0f ).c_str());
        }
    }
    ImGui::End();
}

UIEngine::~UIEngine()
{
    for (u32 icon_idx = 0; icon_idx < s_cast<u32>(ICONS::SIZE); icon_idx++)
    {
        if (!icons.at(icon_idx).is_empty())
        {
            gpu_context->device.destroy_image(icons.at(icon_idx));
        }
    }
    ImPlot::DestroyContext();
}