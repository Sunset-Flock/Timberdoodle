#pragma once
#include <daxa/daxa.inl>
#include <daxa/utils/task_graph.inl>
#include "../../gpu_context.hpp"
#include "../../shader_shared/vsm_shared.inl"
#include "../../shader_shared/vsm_shared.inl"
#include "../../shader_shared/gpu_work_expansion.inl"
#include "../tasks/misc.hpp"
#include "../../scene/scene.hpp"
#include "pgi_update.inl"
#include "pgi_trace_probe_lighting.hlsl"
#include "../../daxa_helper.hpp"

struct PGIState
{
    daxa::BufferId debug_probe_mesh_buffer = {};
    daxa::u32 debug_probe_mesh_triangles = {};
    daxa::u32 debug_probe_mesh_vertices = {};
    daxa_f32vec3* debug_probe_mesh_vertex_positions_addr = {};

    // TODO(pahrens): rename to irradiance
    daxa::ExternalTaskImage probe_color = daxa::ExternalTaskImage(daxa::ExternalTaskImageInfo{.name = "default init pgi probe radiance texture"});
    daxa::TaskImageView probe_color_view = daxa::NullTaskImage;
    daxa::ExternalTaskImage probe_visibility = daxa::ExternalTaskImage(daxa::ExternalTaskImageInfo{.name = "default init pgi probe visibility texture"});
    daxa::TaskImageView probe_visibility_view = daxa::NullTaskImage;
    daxa::ExternalTaskImage probe_info = daxa::ExternalTaskImage(daxa::ExternalTaskImageInfo{.name = "default init pgi probe info texture"});
    daxa::TaskImageView probe_info_view = daxa::NullTaskImage;
    daxa::ExternalTaskImage cell_requests = daxa::ExternalTaskImage(daxa::ExternalTaskImageInfo{.name = "default init pgi cell requests texture"});
    daxa::TaskImageView cell_requests_view = daxa::NullTaskImage;
    // Flat buffer, per probe texel inclusive prefix sum of the radiance luma weights (texel_count u32 per probe in stable probe order),
    // the cdf used to importance sample probe rays.
    daxa::ExternalTaskBuffer probe_ray_cdf = daxa::ExternalTaskBuffer(daxa::ExternalTaskBufferInfo{.name = "default init pgi probe ray cdf buffer"});
    // PGIAtlasAllocator + free list + dead list (probe_atlas_capacity u32 each).
    daxa::ExternalTaskBuffer probe_atlas_allocator = daxa::ExternalTaskBuffer(daxa::ExternalTaskBufferInfo{.name = "default init pgi probe atlas allocator buffer"});
    // Host visible data of the selected probe (PGIInspectData), made with the first graph.
    daxa::ExternalTaskBuffer inspect_buffer = daxa::ExternalTaskBuffer(daxa::ExternalTaskBufferInfo{.name = "pgi probe inspect"});

    void initialize(daxa::Device& device);
    void recreate_and_clear(daxa::Device& device, PGISettings const & settings);
    void cleanup(daxa::Device& device);
    void destroy_probe_resources(daxa::Device& device);
};

#include "../scene_renderer_context.hpp"
#include "../../daxa_helper.hpp"

auto pgi_update_probe_texels_pipeline_compile_info() -> daxa::ComputePipelineCompileInfo2 const&;

auto pgi_update_probes_compile_info() -> daxa::ComputePipelineCompileInfo2 const&;

auto pgi_inspect_compile_info() -> daxa::ComputePipelineCompileInfo2 const&;

auto pgi_trace_integrate_compile_info() -> daxa::ComputePipelineCompileInfo2 const&;

auto pgi_pre_update_probes_compute_compile_info() -> daxa::ComputePipelineCompileInfo2 const&;

auto pgi_atlas_maintenance_compile_info() -> daxa::ComputePipelineCompileInfo2 const&;

auto pgi_eval_screen_irradiance_compute_compile_info() -> daxa::ComputePipelineCompileInfo2 const&;

auto pgi_draw_debug_probes_compile_info() -> daxa::RasterPipelineCompileInfo2;

auto pgi_trace_probe_lighting_pipeline_compile_info() -> daxa::RayTracingPipelineCompileInfo2;

// Task callbacks (head kept; struct-task wrappers removed)
void pgi_draw_debug_probes_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state);
void pgi_update_probe_texels_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state);
void pgi_update_probes_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state);
void pgi_inspect_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state);
void pgi_trace_integrate_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state);
void pgi_trace_probe_rays_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state);
void pgi_pre_update_probes_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state);
void pgi_atlas_maintenance_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state);
void pgi_eval_screen_irradiance_callback(daxa::TaskInterface ti, RenderContext* render_context, PGIState* pgi_state);

auto pgi_significant_settings_change(PGISettings const & prev, PGISettings const & curr) -> bool;

// Fills any auto calculated setting fields.
// Correctly constrains all input values to valid ones.
void pgi_resolve_settings(PGISettings const & prev_settings, RenderGlobalData & render_data);

auto pgi_create_trace_result_texture(daxa::TaskGraph& tg, PGISettings& settings, PGIState& state) -> daxa::TaskImageView;

// Same layout as the trace result: the rays of every trace texel integrated into one value (read by the probe update passes).
auto pgi_create_trace_summary_texture(daxa::TaskGraph& tg, PGISettings& settings, PGIState& state) -> daxa::TaskImageView;

// Same layout again: the number of valid rays integrated into every trace texel of the summary (0 = no data).
auto pgi_create_trace_summary_count_texture(daxa::TaskGraph& tg, PGISettings& settings, PGIState& state) -> daxa::TaskImageView;

auto pgi_create_probe_info_texture(daxa::TaskGraph& tg, PGISettings& settings, PGIState& state) -> daxa::TaskImageView;

auto pgi_create_probe_indirections(daxa::TaskGraph& tg, PGISettings& settings, PGIState& state) -> daxa::TaskBufferView;

auto pgi_create_half_screen_irradiance(daxa::TaskGraph& tg, RenderGlobalData const& render_data) -> daxa::TaskImageView;

auto pgi_create_screen_irradiance(daxa::TaskGraph& tg, RenderGlobalData const& render_data) -> daxa::TaskImageView;

struct TaskPgiUpdateInfo
{
    daxa::TaskGraph& tg;
    RenderContext* render_context = {};
    PGIState& pgi_state;
    daxa::TaskImageView light_mask_volume = {};
    daxa::TaskBufferView mesh_instances = {};
    daxa::TaskTlasView tlas = {};
    daxa::TaskImageView sky_transmittance = {};
    daxa::TaskImageView sky = {};
    // VSM:
    daxa::TaskBufferView vsm_globals = {};
    daxa::TaskBufferView vsm_point_lights = {};
    daxa::TaskBufferView vsm_spot_lights = {};
    daxa::TaskImageView vsm_memory_block = {};
    daxa::TaskImageView vsm_point_spot_page_table = {};
};
struct TaskPGIUpdateOut
{
    daxa::TaskBufferView pgi_indirections = {};
    daxa::TaskImageView pgi_color = {};
    daxa::TaskImageView pgi_visibility = {};
    daxa::TaskImageView pgi_info = {};
    daxa::TaskImageView pgi_requests = {};
};
auto task_pgi_main(TaskPgiUpdateInfo const & info) -> TaskPGIUpdateOut;

struct TaskPGIEvalScreenIrradianceInfo
{
    daxa::TaskGraph& tg;
    RenderContext* render_context = {};
    PGIState& pgi_state;
    daxa::TaskImageView view_camera_depth = {};
    daxa::TaskImageView view_camera_face_normal_image = {};
    daxa::TaskImageView view_camera_detail_normal_image = {};
    daxa::TaskImageView debug_image = {};
    daxa::TaskImageView pgi_color = {};
    daxa::TaskImageView pgi_visibility = {};
    daxa::TaskImageView pgi_info = {};
    daxa::TaskImageView pgi_requests = {};
};
auto task_pgi_eval_screen_irradiance(TaskPGIEvalScreenIrradianceInfo const & info) -> daxa::TaskImageView;