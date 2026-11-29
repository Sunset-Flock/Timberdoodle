#pragma once

#include "daxa/daxa.inl"
#include "shared.inl"

#define PGI_DEBUG_PROBE_DRAW_MODE_OFF 0
#define PGI_DEBUG_PROBE_DRAW_MODE_IRRADIANCE 1
#define PGI_DEBUG_PROBE_DRAW_MODE_RADIANCE 2
#define PGI_DEBUG_PROBE_DRAW_MODE_RADIANCE_REFLECTION 3
#define PGI_DEBUG_PROBE_DRAW_MODE_DISTANCE 4
#define PGI_DEBUG_PROBE_DRAW_MODE_UNCERTAINTY 5
#define PGI_DEBUG_PROBE_DRAW_MODE_COLOR_TEXEL 6
#define PGI_DEBUG_PROBE_DRAW_MODE_DEPTH_TEXEL 7
#define PGI_DEBUG_PROBE_DRAW_MODE_UV 8
#define PGI_DEBUG_PROBE_DRAW_MODE_NORMAL 9
#define PGI_DEBUG_PROBE_DRAW_MODE_HYSTERESIS 10
#define PGI_DEBUG_PROBE_DRAW_MODE_REQUEST_LIFETIME 11 // bright = just requested, dark = about to be deleted
// Longest values of the request timers of a cell (see pgi_request_probes): direct requests set 63, indirect requests set 255.
#define PGI_REQUEST_DIRECT_TIMER_MAX 63
#define PGI_REQUEST_INDIRECT_TIMER_MAX 255

#define PGI_UPDATE_RATE_FULL 0
#define PGI_UPDATE_RATE_1_OF_2 1
#define PGI_UPDATE_RATE_1_OF_8 2
#define PGI_UPDATE_RATE_1_OF_16 3
#define PGI_UPDATE_RATE_1_OF_32 4
#define PGI_UPDATE_RATE_1_OF_64 5

#define PGI_DEBUG_PROBE_MESH_INDICES 960
#define PGI_MAX_UPDATES_PER_FRAME (1u << 14u)
#define PGI_TRACE_TEX_PROBES_X (1u << 8u)
#define PGI_MAX_REQUESTED_PROBES (1u << 18u)
#define PGI_MAX_CASCADES (16)
// Probe info atlas slot of a probe without one.
#define PGI_PROBE_ATLAS_SLOT_NONE (~0u)

// greater precision for depth testing, leaks less, requires less rays.
// makes direct use of probe irradiance look visible uglier due to non smooth depth interpolation.
#define PGI_SHARP_DEPTH 1

#if PGI_SHARP_DEPTH
    #define PGI_TRACE_RES 12
    #define PGI_DEPTH_RES 12
#else
    #define PGI_TRACE_RES 16
    #define PGI_DEPTH_RES 16
#endif

struct PGICascade
{
    daxa_i32vec3 window_to_stable_index_offset;
    daxa_f32vec3 window_base_position;
    daxa_i32vec3 window_movement_frame_to_frame;
    daxa_f32vec3 probe_spacing;             // probe_range / probe_count
    daxa_f32vec3 probe_spacing_rcp;         // 1.0f / probe_spacing
    daxa_f32 max_visibility_distance;       // length(probe_spacing) * 1.5f
};

struct PGISettings
{
    daxa_b32 enabled TIDO_DEFAULT_VALUE(true);
    daxa_i32 update_rate TIDO_DEFAULT_VALUE(PGI_UPDATE_RATE_1_OF_8);
    daxa_i32 debug_force_cascade TIDO_DEFAULT_VALUE(-1);
    daxa_i32 debug_probe_draw_mode TIDO_DEFAULT_VALUE(PGI_DEBUG_PROBE_DRAW_MODE_OFF);
    daxa_b32 debug_probe_influence TIDO_DEFAULT_VALUE(false);
    daxa_b32 debug_draw_repositioning TIDO_DEFAULT_VALUE(false);
    daxa_b32 debug_draw_grid TIDO_DEFAULT_VALUE(false);
    daxa_b32 debug_draw_repositioning_forces TIDO_DEFAULT_VALUE(false);
    // Set by the probe inspection UI: the debug probe draw runs (even with draw mode off, invisible) and writes the probe under the cursor.
    daxa_b32 probe_inspect_pick TIDO_DEFAULT_VALUE(false);
    daxa_i32 probe_color_resolution TIDO_DEFAULT_VALUE(12);
    daxa_i32 probe_trace_resolution TIDO_DEFAULT_VALUE(PGI_TRACE_RES);
    daxa_i32 probe_visibility_resolution TIDO_DEFAULT_VALUE(PGI_DEPTH_RES);
    daxa_b32 probe_repositioning TIDO_DEFAULT_VALUE(true);
    daxa_b32 probe_repositioning_spring_force TIDO_DEFAULT_VALUE(true);
    // Trace the probe rays with a direct dispatch over the worst case size that relies on the raygen early out
    // instead of the indirect dispatch over the exact number of rays.
    daxa_b32 probe_trace_direct_dispatch TIDO_DEFAULT_VALUE(false);
    // Probe ray guiding: the probe rays are distributed over the probe texels by the radiance of the texels (the probe ray cdf)
    // instead of one ray per texel. Needs the trace resolution to be the probe color resolution (else it is off).
    daxa_b32 probe_ray_guiding TIDO_DEFAULT_VALUE(true);
    // Rays per probe trace texel (only with ray guiding, without it every texel gets exactly one ray). The probe shoots ceil(texels * this) rays.
    daxa_f32 probe_rays_per_texel TIDO_DEFAULT_VALUE(0.5f);
    // Derived by the CPU (pgi_resolve_settings) from the settings above: rays per probe and rows of the ray atlas tile of a probe
    // (the tile is probe_trace_resolution wide, ray r sits at (r % trace_res, r / trace_res)).
    daxa_u32 probe_ray_count TIDO_DEFAULT_VALUE(PGI_TRACE_RES * PGI_TRACE_RES / 2);
    daxa_u32 probe_ray_rows TIDO_DEFAULT_VALUE(PGI_TRACE_RES / 2);
    daxa_i32 cascade_count TIDO_DEFAULT_VALUE(6);
    // Probe texels (color, visibility, ray cdf) live in an atlas shared by all cascades. Only active probes own an atlas slot.
    // Size of the atlas relative to the worst case (every probe of every cascade active).
    daxa_f32 probe_atlas_size TIDO_DEFAULT_VALUE(0.2f);
    daxa_f32 cascade_blend TIDO_DEFAULT_VALUE(0.3f);
    // Non photorealistic factor.
    // Allows lights past the cosine cutoff to still contribute to a probes lighting.
    // Helps a lot with edge lighting where the probe resolution is not good enough to calculate bounce light.
    daxa_f32 cos_wrap_around TIDO_DEFAULT_VALUE(0.0f);
    // Probe ray guiding: importance of a probe texel = its share of the probe's rays relative to a uniform spread (1 = the average: one ray per texel,
    // multiplied by probe_rays_per_texel). The ray distribution is clamped to [min, max] importance exactly (see pgi_update_probe_ray_cdf).
    daxa_f32 probe_ray_min_importance TIDO_DEFAULT_VALUE(0.2f);
    daxa_f32 probe_ray_max_importance TIDO_DEFAULT_VALUE(10.0f);
    daxa_f32vec3 probe_range TIDO_DEFAULT_VALUE(64 TIDO_COMMA 64 TIDO_COMMA 64);
    daxa_i32vec3 probe_count TIDO_DEFAULT_VALUE(32 TIDO_COMMA 32 TIDO_COMMA 32);
    daxa_i32vec3 debug_probe_index TIDO_DEFAULT_VALUE(0 TIDO_COMMA 0 TIDO_COMMA 0);
    // Calculated by Renderer
    daxa_f32vec3 probe_count_rcp;
    daxa_u32vec3 probe_count_log2; 
    daxa_f32 irradiance_resolution_w_border;
    daxa_f32 irradiance_resolution_w_border_rcp;
    daxa_f32 visibility_resolution_w_border;
    daxa_f32 visibility_resolution_w_border_rcp;
    // The atlas has the layout of the probe textures (probe_count.xy probes per layer), only the layer count differs.
    daxa_i32 probe_atlas_layers;
    daxa_u32 probe_atlas_capacity;
    PGICascade cascades[PGI_MAX_CASCADES];
};

// Probe atlas slot allocator. Followed by two u32 arrays of probe_atlas_capacity entries: the free list and the dead list.
// The pre update pops slots for new probes from the end of the free list and pushes the slots of dying probes into the dead list.
// The atlas maintenance afterwards removes the popped slots from the free list and appends the dead list to it.
struct PGIAtlasAllocator
{
    daxa_u32 initialized;
    daxa_u32 free_count;
    daxa_u32 pop_count;     // Can be larger than free_count, the pops past it failed (atlas full).
    daxa_u32 dead_count;
};
DAXA_DECL_BUFFER_PTR(PGIAtlasAllocator)