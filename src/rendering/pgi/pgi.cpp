#include "pgi.hpp"
#include <iostream>

// Debug probe sphere: UV sphere, poles on +-z, PROBE_MESH_SEGMENTS around, PROBE_MESH_RINGS from pole to pole.
// Generated at compile time. Triangles wind counter clockwise seen from outside (the debug draw culls back faces).
static constexpr u32 PROBE_MESH_SEGMENTS = 32;
static constexpr u32 PROBE_MESH_RINGS = 16;
static constexpr u32 PROBE_MESH_VERTEX_COUNT = PROBE_MESH_SEGMENTS * (PROBE_MESH_RINGS - 1) + 2;
static constexpr u32 PROBE_MESH_TRIANGLE_COUNT = 2 * PROBE_MESH_SEGMENTS * (PROBE_MESH_RINGS - 1);
static_assert(PROBE_MESH_TRIANGLE_COUNT == PGI_DEBUG_PROBE_MESH_INDICES, "PGI_DEBUG_PROBE_MESH_INDICES (pgi.inl) is the triangle count of the debug probe mesh");

struct PGIProbeMesh
{
    std::array<daxa_f32vec3, PROBE_MESH_VERTEX_COUNT> positions = {};
    std::array<daxa_i32, PROBE_MESH_TRIANGLE_COUNT * 3> indices = {};
};

// std::sin / std::cos are not constexpr: Taylor series after reducing x to [-pi, pi] (double precision long before 30 terms).
static constexpr f64 PROBE_MESH_PI = 3.14159265358979323846;

static constexpr auto pgi_constexpr_sin(f64 x) -> f64
{
    while (x > PROBE_MESH_PI)
    {
        x -= 2.0 * PROBE_MESH_PI;
    }
    while (x < -PROBE_MESH_PI)
    {
        x += 2.0 * PROBE_MESH_PI;
    }
    f64 term = x;
    f64 sum = x;
    for (i32 n = 1; n < 30; ++n)
    {
        term *= -x * x / static_cast<f64>((2 * n) * (2 * n + 1));
        sum += term;
    }
    return sum;
}

static constexpr auto pgi_constexpr_cos(f64 x) -> f64
{
    return pgi_constexpr_sin(x + PROBE_MESH_PI * 0.5);
}

static constexpr auto pgi_generate_probe_mesh() -> PGIProbeMesh
{
    PGIProbeMesh mesh = {};
    // Vertex 0 = north pole, then the rings (ring r, segment s at 1 + (r - 1) * segments + s), last = south pole.
    mesh.positions[0] = daxa_f32vec3{0.0f, 0.0f, 1.0f};
    for (u32 r = 1; r < PROBE_MESH_RINGS; ++r)
    {
        f64 const theta = PROBE_MESH_PI * static_cast<f64>(r) / static_cast<f64>(PROBE_MESH_RINGS);
        for (u32 s = 0; s < PROBE_MESH_SEGMENTS; ++s)
        {
            f64 const phi = 2.0 * PROBE_MESH_PI * static_cast<f64>(s) / static_cast<f64>(PROBE_MESH_SEGMENTS);
            mesh.positions[1 + (r - 1) * PROBE_MESH_SEGMENTS + s] = daxa_f32vec3{
                static_cast<f32>(pgi_constexpr_sin(theta) * pgi_constexpr_cos(phi)),
                static_cast<f32>(pgi_constexpr_sin(theta) * pgi_constexpr_sin(phi)),
                static_cast<f32>(pgi_constexpr_cos(theta)),
            };
        }
    }
    u32 const south_pole = PROBE_MESH_VERTEX_COUNT - 1;
    mesh.positions[south_pole] = daxa_f32vec3{0.0f, 0.0f, -1.0f};

    auto vertex = [](u32 r, u32 s) -> daxa_i32
    {
        return static_cast<daxa_i32>(1 + (r - 1) * PROBE_MESH_SEGMENTS + (s % PROBE_MESH_SEGMENTS));
    };
    u32 i = 0;
    auto triangle = [&](daxa_i32 a, daxa_i32 b, daxa_i32 c)
    {
        mesh.indices[i++] = a;
        mesh.indices[i++] = b;
        mesh.indices[i++] = c;
    };
    for (u32 s = 0; s < PROBE_MESH_SEGMENTS; ++s)
    {
        triangle(0, vertex(1, s), vertex(1, s + 1));
        triangle(static_cast<daxa_i32>(south_pole), vertex(PROBE_MESH_RINGS - 1, s + 1), vertex(PROBE_MESH_RINGS - 1, s));
    }
    for (u32 r = 1; r < PROBE_MESH_RINGS - 1; ++r)
    {
        for (u32 s = 0; s < PROBE_MESH_SEGMENTS; ++s)
        {
            triangle(vertex(r, s), vertex(r + 1, s), vertex(r + 1, s + 1));
            triangle(vertex(r, s), vertex(r + 1, s + 1), vertex(r, s + 1));
        }
    }
    return mesh;
}

static constexpr PGIProbeMesh PROBE_MESH = pgi_generate_probe_mesh();

static constexpr inline char const PGI_SHADER_PATH[] = "./src/rendering/pgi/pgi_debug_draw_probes.hlsl";

MAKE_COMPUTE_COMPILE_INFO(pgi_update_probe_texels_pipeline_compile_info, "./src/rendering/pgi/pgi_update.hlsl", "entry_update_probe_texels")
MAKE_COMPUTE_COMPILE_INFO(pgi_update_probes_compile_info, "./src/rendering/pgi/pgi_update.hlsl", "entry_update_probe")
MAKE_COMPUTE_COMPILE_INFO(pgi_inspect_compile_info, "./src/rendering/pgi/pgi_update.hlsl", "entry_pgi_inspect")
MAKE_COMPUTE_COMPILE_INFO(pgi_trace_integrate_compile_info, "./src/rendering/pgi/pgi_update.hlsl", "entry_pgi_trace_integrate")
MAKE_COMPUTE_COMPILE_INFO(pgi_atlas_maintenance_compile_info, "./src/rendering/pgi/pgi_update.hlsl", "entry_pgi_atlas_maintenance")
MAKE_COMPUTE_COMPILE_INFO(pgi_pre_update_probes_compute_compile_info, "./src/rendering/pgi/pgi_update.hlsl", "entry_pre_update_probes")

MAKE_COMPUTE_COMPILE_INFO(pgi_eval_screen_irradiance_compute_compile_info, "./src/rendering/pgi/pgi_eval_screen_irradiance.hlsl", "enty_eval_screen_irradiance")

auto pgi_trace_probe_lighting_pipeline_compile_info() -> daxa::RayTracingPipelineCompileInfo2
{
    return {
        .ray_gen_infos = {{.source = daxa::ShaderFile{"./src/rendering/pgi/pgi_trace_probe_lighting.hlsl"}, .entry_point = "entry_ray_gen", .language = daxa::ShaderLanguage::SLANG}},
        .any_hit_infos = {{.source = daxa::ShaderFile{"./src/rendering/pgi/pgi_trace_probe_lighting.hlsl"}, .entry_point = "entry_any_hit", .language = daxa::ShaderLanguage::SLANG}},
        .closest_hit_infos = {{.source = daxa::ShaderFile{"./src/rendering/pgi/pgi_trace_probe_lighting.hlsl"}, .entry_point = "entry_closest_hit", .language = daxa::ShaderLanguage::SLANG}},
        .miss_hit_infos = {{.source = daxa::ShaderFile{"./src/rendering/pgi/pgi_trace_probe_lighting.hlsl"},  .entry_point = "entry_miss", .language = daxa::ShaderLanguage::SLANG}},
        .shader_groups_infos = {
            // Gen Group
            daxa::RayTracingShaderGroupInfo{.type = daxa::ShaderGroup::GENERAL,.general_shader_index = 0},
            // Miss group
            daxa::RayTracingShaderGroupInfo{.type = daxa::ShaderGroup::GENERAL,.general_shader_index = 3},
            // Hit group
            daxa::RayTracingShaderGroupInfo{.type = daxa::ShaderGroup::TRIANGLES_HIT_GROUP,.closest_hit_shader_index = 2},
            daxa::RayTracingShaderGroupInfo{.type = daxa::ShaderGroup::TRIANGLES_HIT_GROUP,.closest_hit_shader_index = 2,.any_hit_shader_index = 1},
        },
        .max_ray_recursion_depth = 1,
        .push_constant_size = sizeof(PGITraceProbeLightingPush),
        .name = std::string{PGITraceProbeLightingH::Info::NAME},
    };
}

auto pgi_draw_debug_probes_compile_info() -> daxa::RasterPipelineCompileInfo2
{
    auto ret = daxa::RasterPipelineCompileInfo2{};
    // Probes draw into the debug image (not the color image) so they end up on top of the debug views, see the fragment shader.
    ret.color_attachments = std::vector{
        daxa::RenderAttachment{
            .format = daxa::Format::R32G32B32A32_SFLOAT,
        },
    };
    ret.depth_test = {
        .depth_attachment_format = daxa::Format::D32_SFLOAT,
        .enable_depth_write = true,
        .depth_test_compare_op = daxa::CompareOp::GREATER,
        .min_depth_bounds = 0.0f,
        .max_depth_bounds = 1.0f,
    };
    ret.raster = {
        .primitive_topology = daxa::PrimitiveTopology::TRIANGLE_LIST,
        .primitive_restart_enable = {},
        .polygon_mode = daxa::PolygonMode::FILL,
        .face_culling = daxa::FaceCullFlagBits::BACK_BIT,
        .front_face_winding = daxa::FrontFaceWinding::COUNTER_CLOCKWISE,
        .depth_clamp_enable = {},
        .rasterizer_discard_enable = {},
        .depth_bias_enable = {},
        .depth_bias_constant_factor = 0.0f,
        .depth_bias_clamp = 0.0f,
        .depth_bias_slope_factor = 0.0f,
        .line_width = 1.0f,
    };
    ret.fragment_shader_info = daxa::ShaderCompileInfo2{
        .source = daxa::ShaderFile{PGI_SHADER_PATH},
        .entry_point = "entry_fragment_draw_debug_probes",
        .language = daxa::ShaderLanguage::SLANG,
    };
    ret.vertex_shader_info = daxa::ShaderCompileInfo2{
        .source = daxa::ShaderFile{PGI_SHADER_PATH},
        .entry_point = "entry_vertex_draw_debug_probes",
        .language = daxa::ShaderLanguage::SLANG,
    };
    ret.push_constant_size = sizeof(PGIDrawDebugProbesPush);
    ret.name = "PGIDrawDebugProbes";
    return ret;
}

void pgi_draw_debug_probes_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state)
{
    auto const & AT = PGIDrawDebugProbesH::Info::AT;
    auto & gpu_context = render_context->gpu_context;
    auto const colorImageSize = ti.info(AT.color_image).value().size;
    daxa::RenderPassBeginInfo render_pass_begin_info{
        .color_attachments = {
            daxa::RenderAttachmentInfo{
                .image_view = ti.view(AT.color_image),
                .load_op = daxa::AttachmentLoadOp::LOAD,
                .store_op = daxa::AttachmentStoreOp::STORE,
                .clear_value = daxa::ClearValue{std::array<u32, 4>{0, 0, 0, 0}},
            },
        },
        .depth_attachment =
            daxa::RenderAttachmentInfo{
                .image_view = ti.view(AT.depth_image),
                .load_op = daxa::AttachmentLoadOp::LOAD,
                .store_op = daxa::AttachmentStoreOp::STORE,
                .clear_value = daxa::DepthValue{0.0f, 0},
            },
        .render_area = daxa::Rect2D{.width = colorImageSize.x, .height = colorImageSize.y},
    };
    auto render_cmd = std::move(ti.recorder).begin_renderpass(render_pass_begin_info);

    render_cmd.set_pipeline(*gpu_context->raster_pipelines.at(pgi_draw_debug_probes_compile_info().name));

    PGIDrawDebugProbesPush push{
        .attach = ti.attachment_shader_blob,
        .probe_mesh_positions = pgi_state->debug_probe_mesh_vertex_positions_addr,
    };
    render_cmd.push_constant(push);

    render_cmd.set_index_buffer({
        .buffer = pgi_state->debug_probe_mesh_buffer,
    }); 

    {
        render_cmd.draw_indirect({
            .draw_command_buffer = ti.id(AT.probe_indirections),
            .indirect_buffer_offset = offsetof(PGIIndirections, probe_debug_draw_dispatch),
            .draw_count = 1,
            .is_indexed = true,
        });
    }

    ti.recorder = std::move(render_cmd).end_renderpass();
}

void pgi_update_probe_texels_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state)
{
    auto const & AT = PGIUpdateProbeTexelsH::Info::AT;
    auto gpu_timer = render_context->render_times.scoped_gpu_timer(ti.recorder, RenderTimes::index<"PGI","UPDATE_PROBE_TEXELS">());
    auto & gpu_context = render_context->gpu_context;
    ti.recorder.set_pipeline(*gpu_context->compute_pipelines.at(pgi_update_probe_texels_pipeline_compile_info().name));
    PGIUpdateProbeTexelsPush push = {};
    push.attach = ti.attachment_shader_blob;


    push.update_radiance = true;
    ti.recorder.push_constant(push);
    ti.recorder.dispatch_indirect({
        .indirect_buffer = ti.id(AT.probe_indirections),
        .offset = offsetof(PGIIndirections, probe_color_update_dispatch),
    });  

    push.update_radiance = false;
    ti.recorder.push_constant(push);
    ti.recorder.dispatch_indirect({
        .indirect_buffer = ti.id(AT.probe_indirections),
        .offset = offsetof(PGIIndirections, probe_visibility_update_dispatch),
    });
}

void pgi_update_probes_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state)
{
    auto const & AT = PGIUpdateProbesH::Info::AT;
    auto gpu_timer = render_context->render_times.scoped_gpu_timer(ti.recorder, RenderTimes::index<"PGI","UPDATE_PROBES">());
    auto & gpu_context = render_context->gpu_context;
    {
        PGIUpdateProbesPush push = {};
        push.attach = ti.attachment_shader_blob;
        ti.recorder.set_pipeline(*gpu_context->compute_pipelines.at(pgi_update_probes_compile_info().name));
        ti.recorder.push_constant(push);
        push.attach = ti.attachment_shader_blob;
        ti.recorder.dispatch_indirect({
            .indirect_buffer = ti.id(AT.probe_indirections),
            .offset = offsetof(PGIIndirections, probe_update_dispatch),
        });
    }
}

void pgi_trace_integrate_callback(daxa::TaskInterface ti, RenderContext* render_context, [[maybe_unused]] PGIState* pgi_state)
{
    auto const & AT = PGITraceIntegrateH::Info::AT;
    auto gpu_timer = render_context->render_times.scoped_gpu_timer(ti.recorder, RenderTimes::index<"PGI","TRACE_INTEGRATE">());
    PGITraceIntegratePush push = {};
    push.attach = ti.attachment_shader_blob;
    ti.recorder.set_pipeline(*render_context->gpu_context->compute_pipelines.at(pgi_trace_integrate_compile_info().name));
    ti.recorder.push_constant(push);
    ti.recorder.dispatch_indirect({
        .indirect_buffer = ti.id(AT.probe_indirections),
        .offset = offsetof(PGIIndirections, probe_trace_integrate_dispatch),
    });
}

void pgi_inspect_callback(daxa::TaskInterface ti, RenderContext* render_context, [[maybe_unused]] PGIState* pgi_state)
{
    auto const & inspect = render_context->pgi_inspect;
    if (!inspect.enabled || !inspect.has_selection)
    {
        return;
    }
    PGIInspectPush push = {};
    auto alloc = ti.allocator->allocate(ti.attachment_shader_blob.size()).value();
    std::memcpy(alloc.host_address, ti.attachment_shader_blob.data(), ti.attachment_shader_blob.size());
    push.attach = alloc.device_address;
    for (u32 i = 0; i < 4; ++i)
    {
        push.grid_coord[i] = inspect.selected_grid_coord[i];
    }
    push.show_rays = inspect.show_rays ? 1u : 0u;
    ti.recorder.set_pipeline(*render_context->gpu_context->compute_pipelines.at(pgi_inspect_compile_info().name));
    ti.recorder.push_constant(push);
    ti.recorder.dispatch({1, 1, 1});
}

void pgi_pre_update_probes_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state)
{
    auto const & AT = PGIPreUpdateProbesH::Info::AT;
    auto gpu_timer = render_context->render_times.scoped_gpu_timer(ti.recorder, RenderTimes::index<"PGI","PRE_UPDATE_PROBES">());
    auto & gpu_context = render_context->gpu_context;
    auto & render_data = render_context->render_data;
    ti.recorder.set_pipeline(*gpu_context->compute_pipelines.at(pgi_pre_update_probes_compute_compile_info().name));
    auto const x = render_data.pgi_settings.probe_count.x;
    auto const y = render_data.pgi_settings.probe_count.y;
    auto const z = render_data.pgi_settings.probe_count.z;
    auto const dispatch_x = round_up_div(x, PGI_PRE_UPDATE_XYZ);
    auto const dispatch_y = round_up_div(y, PGI_PRE_UPDATE_XYZ);
    auto const dispatch_z = round_up_div(z * render_data.pgi_settings.cascade_count, PGI_PRE_UPDATE_XYZ);
    PGIPreUpdateProbesPush push = {};
    push.attach = ti.attachment_shader_blob;
    push.workgroups_finished = reinterpret_cast<u32*>(ti.allocator->allocate_fill(0u).value().device_address);
    push.total_workgroups = dispatch_x * dispatch_y * dispatch_z;
    ti.recorder.push_constant(push);
    ti.recorder.dispatch({dispatch_x,dispatch_y,dispatch_z});
}

void pgi_atlas_maintenance_callback(daxa::TaskInterface ti, RenderContext* render_context, [[maybe_unused]] PGIState* pgi_state)
{
    auto gpu_timer = render_context->render_times.scoped_gpu_timer(ti.recorder, RenderTimes::index<"PGI","ATLAS_MAINTENANCE">());
    PGIAtlasMaintenancePush push = {};
    push.attach = ti.attachment_shader_blob;
    ti.recorder.set_pipeline(*render_context->gpu_context->compute_pipelines.at(pgi_atlas_maintenance_compile_info().name));
    ti.recorder.push_constant(push);
    ti.recorder.dispatch({1, 1, 1});
}

void pgi_trace_probe_rays_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state)
{
    auto const & AT = PGITraceProbeLightingH::Info::AT;
    auto gpu_timer = render_context->render_times.scoped_gpu_timer(ti.recorder, RenderTimes::index<"PGI","TRACE_SHADE_RAYS">());
    auto & gpu_context = render_context->gpu_context;
    auto& pipeline = gpu_context->ray_tracing_pipelines.at(pgi_trace_probe_lighting_pipeline_compile_info().name);
    ti.recorder.set_pipeline(*pipeline.pipeline);

    PGITraceProbeLightingPush push = {};
    push.attach = ti.allocator->allocate_fill(PGITraceProbeLightingH::AttachmentShaderBlob{ti.attachment_shader_blob}).value().device_address;
    // push.scene = render_data.scene;
    ti.recorder.push_constant(push);

    auto const & settings = render_context->render_data.pgi_settings;
    if (settings.probe_trace_direct_dispatch)
    {
        // Direct dispatch over the worst case number of updated probes, the raygen exits for the rays past the real update count.
        // Worst case of probes updated in one frame:
        // - update rate FULL: every probe can be updated.
        // - otherwise: probes that are not valid yet are updated at least at 1_OF_2 (see the pre update), so up to half of the probes.
        // - never more than the update list / trace result atlas hold (PGI_MAX_UPDATES_PER_FRAME).
        u64 const total_probes = static_cast<u64>(settings.probe_count.x) * static_cast<u64>(settings.probe_count.y) *
                                 static_cast<u64>(settings.probe_count.z) * static_cast<u64>(settings.cascade_count);
        u64 const rate_limited_probes = settings.update_rate == PGI_UPDATE_RATE_FULL ? total_probes : (total_probes + 1u) / 2u;
        u64 const max_probes = std::min<u64>(rate_limited_probes, PGI_MAX_UPDATES_PER_FRAME);
        u64 const rays_per_probe = static_cast<u64>(settings.probe_ray_count);
        ti.recorder.trace_rays({
            .width = static_cast<u32>(max_probes * rays_per_probe),
            .height = 1,
            .depth = 1,
            .shader_binding_table = pipeline.sbt,
        });
    }
    else
    {
        ti.recorder.trace_rays_indirect({
            .indirect_device_address = ti.device_address(AT.probe_indirections).value() + offsetof(PGIIndirections, probe_trace_dispatch),
            .shader_binding_table = pipeline.sbt,
        });
    }
}

void pgi_eval_screen_irradiance_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state)
{
    auto const & AT = PGIEvalScreenIrradianceH::Info::AT;
    auto gpu_timer = render_context->render_times.scoped_gpu_timer(ti.recorder, RenderTimes::index<"PGI","EVAL_SCREEN_IRRADIANCE">());
    auto & gpu_context = render_context->gpu_context;
    auto & render_data = render_context->render_data;
    ti.recorder.set_pipeline(*gpu_context->compute_pipelines.at(pgi_eval_screen_irradiance_compute_compile_info().name));

    PGIEvalScreenIrradiancePush push = {};
    push.attach = ti.attachment_shader_blob;
    push.render_target_size = render_data.settings.render_target_size;
    push.irradiance_image_size = { 
        render_data.settings.render_target_size.x,
        render_data.settings.render_target_size.y
    };
    ti.recorder.push_constant(push);
    
    auto const dispatch_x = round_up_div(push.irradiance_image_size.x, PGI_EVAL_SCREEN_IRRADIANCE_XY);
    auto const dispatch_y = round_up_div(push.irradiance_image_size.y, PGI_EVAL_SCREEN_IRRADIANCE_XY);
    
    ti.recorder.dispatch({dispatch_x, dispatch_y, 1});
}

auto pgi_significant_settings_change(PGISettings const & prev, PGISettings const & curr) -> bool
{
    bool const significant_settings_changed = 
        prev.probe_count.x != curr.probe_count.x ||
        prev.probe_count.y != curr.probe_count.y ||
        prev.probe_count.z != curr.probe_count.z ||
        prev.cascade_count != curr.cascade_count ||
        prev.probe_color_resolution != curr.probe_color_resolution ||
        prev.probe_trace_resolution != curr.probe_trace_resolution ||
        prev.probe_visibility_resolution != curr.probe_visibility_resolution ||
        prev.probe_atlas_layers != curr.probe_atlas_layers ||
        prev.enabled != curr.enabled;
    return significant_settings_changed;
}

void pgi_resolve_settings(PGISettings const & prev_settings, RenderGlobalData & render_data)
{
    render_data.pgi_settings.probe_count.x = std::max(1u, round_up_to_po2(render_data.pgi_settings.probe_count.x));
    render_data.pgi_settings.probe_count.y = std::max(1u, round_up_to_po2(render_data.pgi_settings.probe_count.y));
    render_data.pgi_settings.probe_count.z = std::max(1u, round_up_to_po2(render_data.pgi_settings.probe_count.z));
    render_data.pgi_settings.probe_count_log2.x = msb_index(render_data.pgi_settings.probe_count.x); // As the probe count is a po2, msb gives the exact log2.
    render_data.pgi_settings.probe_count_log2.y = msb_index(render_data.pgi_settings.probe_count.y); // As the probe count is a po2, msb gives the exact log2.
    render_data.pgi_settings.probe_count_log2.z = msb_index(render_data.pgi_settings.probe_count.z); // As the probe count is a po2, msb gives the exact log2.
    render_data.pgi_settings.cascade_count = std::clamp(render_data.pgi_settings.cascade_count, 1, PGI_MAX_CASCADES);

    auto constrain_resolution = [&](auto resolution) {
        auto valid_resolutions = std::array{ 48, 24, 16, 12, 8, 6, 4 };

        for (auto valid_resolution : valid_resolutions)
        {
            if (resolution >= valid_resolution)
            {
                return valid_resolution;
            }
        }
        return valid_resolutions.back();
    };

    render_data.pgi_settings.probe_color_resolution = constrain_resolution(render_data.pgi_settings.probe_color_resolution);
    render_data.pgi_settings.probe_visibility_resolution = constrain_resolution(render_data.pgi_settings.probe_visibility_resolution);

    {
        // Ray count per probe: the rays per texel factor only exists with ray guiding (same condition as pgi_ray_guiding_active in the shaders).
        auto & pgi = render_data.pgi_settings;
        pgi.probe_trace_resolution = std::max(1, pgi.probe_trace_resolution);
        pgi.probe_rays_per_texel = std::clamp(pgi.probe_rays_per_texel, 0.125f, 16.0f);
        u32 const trace_res = static_cast<u32>(pgi.probe_trace_resolution);
        u32 const texels = trace_res * trace_res;
        bool const guided = pgi.probe_ray_guiding != 0 && pgi.probe_trace_resolution == pgi.probe_color_resolution;
        pgi.probe_ray_count = guided ? std::max(1u, static_cast<u32>(std::ceil(pgi.probe_rays_per_texel * static_cast<f32>(texels)))) : texels;
        pgi.probe_ray_rows = round_up_div(pgi.probe_ray_count, trace_res);
    }

    for (i32 c = 0; c < render_data.pgi_settings.cascade_count; ++c)
    {
        PGICascade& cascade = render_data.pgi_settings.cascades[c];
        PGICascade const& prev_cascade = prev_settings.cascades[c];
        cascade.probe_spacing = {
            static_cast<f32>(render_data.pgi_settings.probe_range.x * s_cast<f32>(1u << c)) / static_cast<f32>(render_data.pgi_settings.probe_count.x - 1),
            static_cast<f32>(render_data.pgi_settings.probe_range.y * s_cast<f32>(1u << c)) / static_cast<f32>(render_data.pgi_settings.probe_count.y - 1),
            static_cast<f32>(render_data.pgi_settings.probe_range.z * s_cast<f32>(1u << c)) / static_cast<f32>(render_data.pgi_settings.probe_count.z - 1),
        };    
        cascade.probe_spacing_rcp = {
            1.0f / static_cast<f32>(cascade.probe_spacing.x),
            1.0f / static_cast<f32>(cascade.probe_spacing.y),
            1.0f / static_cast<f32>(cascade.probe_spacing.z),
        };
        cascade.max_visibility_distance = glm::length(glm::vec3{
            cascade.probe_spacing.x,
            cascade.probe_spacing.y,
            cascade.probe_spacing.z,
        }) * 1.01f;
        cascade.window_to_stable_index_offset = {
            static_cast<i32>(std::floor(render_data.main_camera.position.x * cascade.probe_spacing_rcp.x)),
            static_cast<i32>(std::floor(render_data.main_camera.position.y * cascade.probe_spacing_rcp.y)),
            static_cast<i32>(std::floor(render_data.main_camera.position.z * cascade.probe_spacing_rcp.z)),
        };
        cascade.window_base_position = {
            (cascade.window_to_stable_index_offset.x - (render_data.pgi_settings.probe_count.x / 2) + 1) * cascade.probe_spacing.x,
            (cascade.window_to_stable_index_offset.y - (render_data.pgi_settings.probe_count.y / 2) + 1) * cascade.probe_spacing.y,
            (cascade.window_to_stable_index_offset.z - (render_data.pgi_settings.probe_count.z / 2) + 1) * cascade.probe_spacing.z,
        };
        cascade.window_movement_frame_to_frame = {
            cascade.window_to_stable_index_offset.x - prev_cascade.window_to_stable_index_offset.x,
            cascade.window_to_stable_index_offset.y - prev_cascade.window_to_stable_index_offset.y,
            cascade.window_to_stable_index_offset.z - prev_cascade.window_to_stable_index_offset.z,
        };
    }
    //auto const & cas = render_data.pgi_settings.cascades;
    //std::cout << fmt::format("basepositions: c0 ({:10.7},{:10.7},{:10.7}), c1 ({:10.7},{:10.7},{:10.7}), c2 ({:10.7},{:10.7},{:10.7}), c3 ({:10.7},{:10.7},{:10.7})",
    //    cas[0].window_base_position.x, cas[0].window_base_position.y, cas[0].window_base_position.z, 
    //    cas[1].window_base_position.x, cas[1].window_base_position.y, cas[1].window_base_position.z, 
    //    cas[2].window_base_position.x, cas[2].window_base_position.y, cas[2].window_base_position.z, 
    //    cas[3].window_base_position.x, cas[3].window_base_position.y, cas[3].window_base_position.z
    //) << std::endl;
    
    render_data.pgi_settings.probe_count_rcp = {
        1.0f / static_cast<float>(render_data.pgi_settings.probe_count.x),
        1.0f / static_cast<float>(render_data.pgi_settings.probe_count.y),
        1.0f / static_cast<float>(render_data.pgi_settings.probe_count.z),
    };
    render_data.pgi_settings.irradiance_resolution_w_border = static_cast<float>(render_data.pgi_settings.probe_color_resolution + 2);
    render_data.pgi_settings.irradiance_resolution_w_border_rcp = 1.0f / static_cast<float>(render_data.pgi_settings.probe_color_resolution + 2);;
    render_data.pgi_settings.visibility_resolution_w_border = static_cast<float>(render_data.pgi_settings.probe_visibility_resolution + 2);
    render_data.pgi_settings.visibility_resolution_w_border_rcp = 1.0f / static_cast<float>(render_data.pgi_settings.probe_visibility_resolution + 2);

    {
        // The atlas has the layout of the probe textures, the worst case (every probe active) are probe_count.z * cascade_count layers.
        auto & pgi = render_data.pgi_settings;
        pgi.probe_atlas_size = std::clamp(pgi.probe_atlas_size, 0.01f, 1.0f);
        i32 const worst_case_layers = pgi.probe_count.z * pgi.cascade_count;
        pgi.probe_atlas_layers = std::clamp(static_cast<i32>(std::ceil(pgi.probe_atlas_size * static_cast<f32>(worst_case_layers))), 1, worst_case_layers);
        pgi.probe_atlas_capacity = static_cast<u32>(pgi.probe_atlas_layers * pgi.probe_count.x * pgi.probe_count.y);
    }
}

void PGIState::initialize(daxa::Device& device)
{
    this->debug_probe_mesh_triangles = PROBE_MESH_TRIANGLE_COUNT;
    auto const probe_triangles_mem_size = sizeof(PROBE_MESH.indices);
    this->debug_probe_mesh_vertices = PROBE_MESH_VERTEX_COUNT;
    auto const probe_vertex_mem_size = sizeof(PROBE_MESH.positions);

    this->debug_probe_mesh_buffer = device.create_buffer({
        .size = probe_triangles_mem_size + probe_vertex_mem_size,
        .memory_flags = daxa::MemoryFlagBits::HOST_ACCESS_SEQUENTIAL_WRITE,
        .name = "pgi probe debug mesh buffer",
    });

    std::byte* host_addr = device.buffer_host_address(this->debug_probe_mesh_buffer).value();
    std::memcpy(host_addr, PROBE_MESH.indices.data(), probe_triangles_mem_size);
    std::memcpy(host_addr + probe_triangles_mem_size, PROBE_MESH.positions.data(), probe_vertex_mem_size);

    daxa::DeviceAddress device_addr = device.buffer_device_address(this->debug_probe_mesh_buffer).value();

    this->debug_probe_mesh_vertex_positions_addr = reinterpret_cast<daxa_f32vec3*>(device_addr + probe_triangles_mem_size);
}

void PGIState::recreate_and_clear(daxa::Device& device, PGISettings const & settings)
{
    if (!this->probe_color.id().is_empty() && !this->probe_color.id().is_empty())
    {
        device.destroy_image(this->probe_color.id());
    }
    if (!this->probe_visibility.id().is_empty() && !this->probe_visibility.id().is_empty())
    {
        device.destroy_image(this->probe_visibility.id());
    }
    if (!this->probe_info.id().is_empty() && !this->probe_info.id().is_empty())
    {
        device.destroy_image(this->probe_info.id());
    }
    if (!this->cell_requests.id().is_empty() && !this->cell_requests.id().is_empty())
    {
        device.destroy_image(this->cell_requests.id());
    }
    if (!this->probe_ray_cdf.id().is_empty())
    {
        device.destroy_buffer(this->probe_ray_cdf.id());
    }
    if (!this->probe_atlas_allocator.id().is_empty())
    {
        device.destroy_buffer(this->probe_atlas_allocator.id());
    }

    daxa::ImageId probe_color_image = device.create_image({
        .dimensions = 2,
        .format = daxa::Format::R16G16B16A16_SFLOAT,
        .size = {
            static_cast<u32>(settings.probe_count.x * (settings.probe_color_resolution + 2)),
            static_cast<u32>(settings.probe_count.y * (settings.probe_color_resolution + 2)),
            1
        },
        .array_layer_count = static_cast<u32>(settings.probe_atlas_layers * 2),
        .usage = daxa::ImageUsageFlagBits::TRANSFER_DST | 
                daxa::ImageUsageFlagBits::TRANSFER_SRC | 
                daxa::ImageUsageFlagBits::SHADER_STORAGE |
                daxa::ImageUsageFlagBits::SHADER_SAMPLED,
        .name = "pgi probe color",
    });
    daxa::ImageId probe_visibility_image = device.create_image({
        .dimensions = 2,
        .format = daxa::Format::R16G16_SFLOAT,
        .size = {
            static_cast<u32>(settings.probe_count.x * (settings.probe_visibility_resolution + 2)),
            static_cast<u32>(settings.probe_count.y * (settings.probe_visibility_resolution + 2)),
            1
        },
        .array_layer_count = static_cast<u32>(settings.probe_atlas_layers),
        .usage = daxa::ImageUsageFlagBits::TRANSFER_DST | 
                daxa::ImageUsageFlagBits::TRANSFER_SRC | 
                daxa::ImageUsageFlagBits::SHADER_STORAGE |
                daxa::ImageUsageFlagBits::SHADER_SAMPLED,
        .name = "pgi probe visibility",
    });
    daxa::ImageId probe_info_image = device.create_image({
        .dimensions = 2,
        .format = daxa::Format::R32G32B32A32_UINT,
        .size = {
            static_cast<u32>(settings.probe_count.x),
            static_cast<u32>(settings.probe_count.y),
            1
        },
        .array_layer_count = static_cast<u32>(settings.probe_count.z * settings.cascade_count),
        .usage = daxa::ImageUsageFlagBits::TRANSFER_DST | 
                daxa::ImageUsageFlagBits::TRANSFER_SRC | 
                daxa::ImageUsageFlagBits::SHADER_STORAGE |
                daxa::ImageUsageFlagBits::SHADER_SAMPLED,
        .name = "pgi probe info tex",
    });
    daxa::ImageId cell_requests_image = device.create_image({
        .dimensions = 2,
        .format = daxa::Format::R32_UINT,
        .size = {
            static_cast<u32>(settings.probe_count.x),
            static_cast<u32>(settings.probe_count.y),
            1
        },
        .array_layer_count = static_cast<u32>(settings.probe_count.z * settings.cascade_count),
        .usage = daxa::ImageUsageFlagBits::TRANSFER_DST | 
                daxa::ImageUsageFlagBits::TRANSFER_SRC | 
                daxa::ImageUsageFlagBits::SHADER_STORAGE |
                daxa::ImageUsageFlagBits::SHADER_SAMPLED,
        .name = "pgi cell requests tex",
    });
    // Never written probes read as 0, which the consumer treats as "no cdf yet".
    daxa::BufferId probe_ray_cdf_buffer = device.create_buffer({
        .size = static_cast<u64>(settings.probe_atlas_capacity) * static_cast<u64>(settings.probe_color_resolution * settings.probe_color_resolution) * sizeof(u32),
        .name = "pgi probe ray cdf",
    });
    // Cleared = not initialized, the atlas maintenance fills the free list.
    daxa::BufferId probe_atlas_allocator_buffer = device.create_buffer({
        .size = sizeof(PGIAtlasAllocator) + static_cast<u64>(settings.probe_atlas_capacity) * 2 * sizeof(u32),
        .name = "pgi probe atlas allocator",
    });

    this->probe_color = daxa::ExternalTaskImage({
        .image = probe_color_image,
        .name = "pgi probe color",
    });
    this->probe_visibility = daxa::ExternalTaskImage({
        .image = probe_visibility_image,
        .name = "pgi probe visibility",
    });
    this->probe_info = daxa::ExternalTaskImage({
        .image =  probe_info_image,
        .name = "pgi probe info tex",
    });
    this->cell_requests = daxa::ExternalTaskImage({
        .image =  cell_requests_image,
        .name = "pgi cell requests tex",
    });
    this->probe_ray_cdf = daxa::ExternalTaskBuffer({
        .buffer = probe_ray_cdf_buffer,
        .name = "pgi probe ray cdf",
    });
    this->probe_atlas_allocator = daxa::ExternalTaskBuffer({
        .buffer = probe_atlas_allocator_buffer,
        .name = "pgi probe atlas allocator",
    });

    probe_color_view = this->probe_color.view().layers(0, static_cast<u32>(settings.probe_atlas_layers * 2));
    probe_visibility_view = this->probe_visibility.view().layers(0, static_cast<u32>(settings.probe_atlas_layers));
    probe_info_view = this->probe_info.view().layers(0, static_cast<u32>(settings.probe_count.z * settings.cascade_count));
    cell_requests_view = this->cell_requests.view().layers(0, static_cast<u32>(settings.probe_count.z * settings.cascade_count));

    daxa::TaskGraph tg{{
        .device = device,
        .name = "clear pgi resources",
    }};
    tg.register_image(probe_color);
    tg.register_image(probe_visibility);
    tg.register_image(probe_info);
    tg.register_image(cell_requests);
    tg.register_buffer(probe_ray_cdf);
    tg.register_buffer(probe_atlas_allocator);
    tg.clear_image({.view = probe_color_view, .name = "clear pgi color"});
    tg.clear_image({.view = probe_visibility_view, .name = "clear pgi visibility"});
    tg.clear_image({.view = probe_info_view, .clear_value = std::array{0u, 0u, PGI_PROBE_ATLAS_SLOT_NONE, 0u}, .name = "clear pgi info"});
    tg.clear_image({.view = cell_requests_view, .name = "clear pgi cell requests"});
    tg.clear_buffer({.buffer = probe_ray_cdf, .name = "clear pgi probe ray cdf"});
    tg.clear_buffer({.buffer = probe_atlas_allocator, .name = "clear pgi probe atlas allocator"});
    tg.submit({});
    tg.complete({});
    tg.execute({});
}

void PGIState::cleanup(daxa::Device& device)
{
    if (!this->debug_probe_mesh_buffer.is_empty())
    {
        device.destroy_buffer(this->debug_probe_mesh_buffer);
    }
    if (!this->probe_color.id().is_empty() && !this->probe_color.id().is_empty())
    {
        device.destroy_image(this->probe_color.id());
        probe_color_view = daxa::NullTaskImage;
    }
    if (!this->probe_visibility.id().is_empty() && !this->probe_visibility.id().is_empty())
    {
        device.destroy_image(this->probe_visibility.id());
        probe_visibility_view = daxa::NullTaskImage;
    }
    if (!this->probe_info.id().is_empty() && !this->probe_info.id().is_empty())
    {
        device.destroy_image(this->probe_info.id());
        probe_info_view = daxa::NullTaskImage;
    }
    if (!this->cell_requests.id().is_empty() && !this->cell_requests.id().is_empty())
    {
        device.destroy_image(this->cell_requests.id());
        cell_requests_view = daxa::NullTaskImage;
    }
    if (!this->probe_ray_cdf.id().is_empty())
    {
        device.destroy_buffer(this->probe_ray_cdf.id());
    }
    if (!this->probe_atlas_allocator.id().is_empty())
    {
        device.destroy_buffer(this->probe_atlas_allocator.id());
    }
    if (!this->inspect_buffer.id().is_empty())
    {
        device.destroy_buffer(this->inspect_buffer.id());
    }
    *this = {};
}

auto pgi_create_trace_result_texture(daxa::TaskGraph& tg, PGISettings& settings, [[maybe_unused]] PGIState& state) -> daxa::TaskImageView
{
    // One slot per ray: the tile of a probe is trace_res wide and probe_ray_rows (= trace_res without more than one ray per texel) tall.
    return tg.create_task_image({
        .format = daxa::Format::R16G16B16A16_SFLOAT,
        .size = { 
            static_cast<u32>(settings.probe_trace_resolution * PGI_TRACE_TEX_PROBES_X),
            static_cast<u32>(settings.probe_ray_rows * (PGI_MAX_UPDATES_PER_FRAME / PGI_TRACE_TEX_PROBES_X)),
            1,
        },
        .array_layer_count = 1,
        .name = "pgi traced probe lighting and depth",
    });
}

auto pgi_create_trace_summary_texture(daxa::TaskGraph& tg, PGISettings& settings, [[maybe_unused]] PGIState& state) -> daxa::TaskImageView
{
    return tg.create_task_image({
        .format = daxa::Format::R16G16B16A16_SFLOAT,
        .size = {
            static_cast<u32>(settings.probe_trace_resolution * PGI_TRACE_TEX_PROBES_X),
            static_cast<u32>(settings.probe_trace_resolution * (PGI_MAX_UPDATES_PER_FRAME / PGI_TRACE_TEX_PROBES_X)),
            1,
        },
        .array_layer_count = 1,
        .name = "pgi traced probe summary (integrated rays per trace texel)",
    });
}

auto pgi_create_trace_summary_count_texture(daxa::TaskGraph& tg, PGISettings& settings, [[maybe_unused]] PGIState& state) -> daxa::TaskImageView
{
    return tg.create_task_image({
        .format = daxa::Format::R16_UINT,
        .size = {
            static_cast<u32>(settings.probe_trace_resolution * PGI_TRACE_TEX_PROBES_X),
            static_cast<u32>(settings.probe_trace_resolution * (PGI_MAX_UPDATES_PER_FRAME / PGI_TRACE_TEX_PROBES_X)),
            1,
        },
        .array_layer_count = 1,
        .name = "pgi traced probe summary ray count",
    });
}

auto pgi_create_probe_info_texture(daxa::TaskGraph& tg, PGISettings& settings,  [[maybe_unused]] PGIState& state) -> daxa::TaskImageView
{
    return tg.create_task_image({
        .dimensions = 2,
        .format = daxa::Format::R32G32B32A32_UINT,
        .size = {
            static_cast<u32>(settings.probe_count.x),
            static_cast<u32>(settings.probe_count.y),
            1
        },
        .array_layer_count = static_cast<u32>(settings.probe_count.z * settings.cascade_count),
        .name = "pgi probe info tex prev frame",
    });
}

auto pgi_create_probe_indirections(daxa::TaskGraph& tg, PGISettings& settings,  [[maybe_unused]] PGIState& state) -> daxa::TaskBufferView
{
    return tg.create_task_buffer({
        .size = static_cast<u32>(sizeof(PGIIndirections) + sizeof(daxa_u32) * (PGI_MAX_REQUESTED_PROBES + PGI_MAX_UPDATES_PER_FRAME /*contains two arrays, for requested and updated*/)),
        .name = "pgi indirections",
    });
}

auto pgi_create_half_screen_irradiance(daxa::TaskGraph& tg, RenderGlobalData const& render_data) -> daxa::TaskImageView
{
    return tg.create_task_image({
        .dimensions = 2,
        .format = daxa::Format::R16G16B16A16_SFLOAT, // TODO(pahrens): make U32 Packed exposure encoded
        .size = {
            static_cast<u32>(render_data.settings.render_target_size.x/2),
            static_cast<u32>(render_data.settings.render_target_size.y/2),
            1
        },
        .name = "pgi probe half screen irradiance",
    });
}

auto pgi_create_screen_irradiance(daxa::TaskGraph& tg, RenderGlobalData const & render_data) -> daxa::TaskImageView
{
    return tg.create_task_image({
        .dimensions = 2,
        .format = daxa::Format::R16G16B16A16_SFLOAT, // TODO(pahrens): make U32 Packed exposure encoded
        .size = {
            static_cast<u32>(render_data.settings.render_target_size.x),
            static_cast<u32>(render_data.settings.render_target_size.y),
            1
        },
        .name = "pgi probe screen irradiance",
    });
}

auto task_pgi_main(TaskPgiUpdateInfo const & info) -> TaskPGIUpdateOut
{
    daxa::TaskBufferView pgi_indirections = pgi_create_probe_indirections(info.tg, info.render_context->render_data.pgi_settings, info.pgi_state);
    info.tg.clear_buffer({.buffer=pgi_indirections,.name="clear pgi indirections"});
    daxa::TaskImageView probe_info_copy = pgi_create_probe_info_texture(info.tg, info.render_context->render_data.pgi_settings, info.pgi_state);
    info.tg.add_task(daxa::HeadTask<PGIPreUpdateProbesH::Info>()
            .head_views(PGIPreUpdateProbesH::Info::Views{
                .globals = info.render_context->tgpu_render_data.view(),
                .probe_info = info.pgi_state.probe_info_view,
                .probe_info_copy = probe_info_copy,
                .requests = info.pgi_state.cell_requests_view,
                .probe_indirections = pgi_indirections,
                .probe_atlas_allocator = info.pgi_state.probe_atlas_allocator.view(),
                .probe_ray_cdf = info.pgi_state.probe_ray_cdf.view(),
            })
            .executes(pgi_pre_update_probes_callback, info.render_context, &info.pgi_state));
    daxa::TaskImageView pgi_trace_result = pgi_create_trace_result_texture(info.tg, info.render_context->render_data.pgi_settings, info.pgi_state);
    info.tg.add_task(daxa::HeadTask<PGITraceProbeLightingH::Info>()
            .head_views(PGITraceProbeLightingH::Info::Views{
                .globals = info.render_context->tgpu_render_data.view(),
                .probe_indirections = pgi_indirections,
                .light_mask_volume = info.light_mask_volume,
                .probe_color = info.pgi_state.probe_color_view,
                .probe_visibility = info.pgi_state.probe_visibility_view,
                .probe_info = info.pgi_state.probe_info_view,
                .probe_requests = info.pgi_state.cell_requests_view,
                .sky_transmittance = info.sky_transmittance,
                .sky = info.sky,
                .tlas = info.tlas,
                .trace_result = pgi_trace_result,
                .mesh_instances = info.mesh_instances,
                .vsm_globals = info.vsm_globals,
                .vsm_point_lights = info.vsm_point_lights,
                .vsm_spot_lights = info.vsm_spot_lights,
                .vsm_memory_block = info.vsm_memory_block,
                .vsm_point_spot_page_table = info.vsm_point_spot_page_table,
                .probe_ray_cdf = info.pgi_state.probe_ray_cdf.view(),
            })
            .executes(pgi_trace_probe_rays_callback, info.render_context, &info.pgi_state));
    // Integrates the rays of every trace texel. Must run before the probe update rewrites the ray distribution (cdf) the trace used.
    daxa::TaskImageView pgi_trace_summary = pgi_create_trace_summary_texture(info.tg, info.render_context->render_data.pgi_settings, info.pgi_state);
    daxa::TaskImageView pgi_trace_summary_count = pgi_create_trace_summary_count_texture(info.tg, info.render_context->render_data.pgi_settings, info.pgi_state);
    info.tg.add_task(daxa::HeadTask<PGITraceIntegrateH::Info>()
            .head_views(PGITraceIntegrateH::Info::Views{
                .globals = info.render_context->tgpu_render_data.view(),
                .probe_indirections = pgi_indirections,
                .trace_result = pgi_trace_result,
                .trace_summary = pgi_trace_summary,
                .trace_summary_count = pgi_trace_summary_count,
                .probe_ray_cdf = info.pgi_state.probe_ray_cdf.view(),
                .probe_info = info.pgi_state.probe_info_view,
            })
            .executes(pgi_trace_integrate_callback, info.render_context, &info.pgi_state));

    // Probe inspection: always in the graph (no graph rebuild when it is toggled), the callback skips the dispatch while it is off.
    // Before the probe update: that one rewrites the probe ray cdf, the inspection needs the cdf this frame's trace used to show its rays.
    if (info.pgi_state.inspect_buffer.id().is_empty())
    {
        auto & device = info.render_context->gpu_context->device;
        info.pgi_state.inspect_buffer.set_buffer(device.create_buffer({
            .size = sizeof(PGIInspectData),
            .memory_flags = daxa::MemoryFlagBits::HOST_ACCESS_RANDOM,
            .name = "pgi probe inspect",
        }));
        auto * host = device.buffer_host_address_as<PGIInspectData>(info.pgi_state.inspect_buffer.id()).value();
        std::memset(host, 0, sizeof(PGIInspectData));
        info.render_context->pgi_inspect.data = host;
    }
    info.tg.register_buffer(info.pgi_state.inspect_buffer);
    info.tg.add_task(daxa::HeadTask<PGIInspectH::Info>()
            .head_views(PGIInspectH::Info::Views{
                .globals = info.render_context->tgpu_render_data.view(),
                .probe_indirections = pgi_indirections,
                .probe_color = info.pgi_state.probe_color_view,
                .probe_info = info.pgi_state.probe_info_view,
                .probe_visibility = info.pgi_state.probe_visibility_view,
                .probe_requests = info.pgi_state.cell_requests_view,
                .trace_result = pgi_trace_result,
                .probe_ray_cdf = info.pgi_state.probe_ray_cdf.view(),
                .inspect = info.pgi_state.inspect_buffer.view(),
            })
            .executes(pgi_inspect_callback, info.render_context, &info.pgi_state));
    //info.tg.copy_image_to_image({info.pgi_state.probe_info_view, probe_info_copy, "copy over probe info prev frame"});
    info.tg.add_task(daxa::HeadTask<PGIUpdateProbesH::Info>()
            .head_views(PGIUpdateProbesH::Info::Views{
                .globals = info.render_context->tgpu_render_data.view(),
                .probe_indirections = pgi_indirections,
                .probe_info = info.pgi_state.probe_info_view,
                .probe_info_copy = probe_info_copy,
                .trace_result = pgi_trace_summary,
                .requests = info.pgi_state.cell_requests_view,
                .probe_color = info.pgi_state.probe_color_view,
                .probe_ray_cdf = info.pgi_state.probe_ray_cdf.view(),
                .trace_count = pgi_trace_summary_count,
            })
            .executes(pgi_update_probes_callback, info.render_context, &info.pgi_state));
    info.tg.add_task(daxa::HeadTask<PGIUpdateProbeTexelsH::Info>()
            .head_views(PGIUpdateProbeTexelsH::Info::Views{
                .globals = info.render_context->tgpu_render_data.view(),
                .probe_indirections = pgi_indirections,
                .probe_color = info.pgi_state.probe_color_view,
                .probe_visibility = info.pgi_state.probe_visibility_view,
                .probe_info = info.pgi_state.probe_info_view,
                .trace_result = pgi_trace_summary,
                .trace_count = pgi_trace_summary_count,
            })
            .executes(pgi_update_probe_texels_callback, info.render_context, &info.pgi_state));
    info.tg.add_task(daxa::HeadTask<PGIAtlasMaintenanceH::Info>()
            .head_views(PGIAtlasMaintenanceH::Info::Views{
                .globals = info.render_context->tgpu_render_data.view(),
                .probe_atlas_allocator = info.pgi_state.probe_atlas_allocator.view(),
            })
            .executes(pgi_atlas_maintenance_callback, info.render_context, &info.pgi_state));


    TaskPGIUpdateOut ret = {};
    ret.pgi_indirections = pgi_indirections;
    ret.pgi_color = info.pgi_state.probe_color_view;
    ret.pgi_visibility = info.pgi_state.probe_visibility_view;
    ret.pgi_info = info.pgi_state.probe_info_view;
    ret.pgi_requests = info.pgi_state.cell_requests_view;
    return ret;
}

auto task_pgi_eval_screen_irradiance(TaskPGIEvalScreenIrradianceInfo const & info) -> daxa::TaskImageView
{
    auto pgi_screen_irrdiance = pgi_create_screen_irradiance(info.tg, info.render_context->render_data);
    info.tg.add_task(daxa::HeadTask<PGIEvalScreenIrradianceH::Info>()
            .head_views(PGIEvalScreenIrradianceH::Info::Views{
                .globals = info.render_context->tgpu_render_data.view(),
                .debug_image = info.debug_image,
                .main_cam_depth = info.view_camera_depth,
                .main_cam_face_normals = info.view_camera_face_normal_image,
                .main_cam_detail_normals = info.view_camera_detail_normal_image,
                .probe_info = info.pgi_state.probe_info_view,
                .probe_color = info.pgi_state.probe_color_view,
                .probe_visibility = info.pgi_state.probe_visibility_view,
                .probe_requests = info.pgi_state.cell_requests_view,
                .irradiance_depth = pgi_screen_irrdiance,
            })
            .executes(pgi_eval_screen_irradiance_callback, info.render_context, &info.pgi_state));
    return pgi_screen_irrdiance;
}