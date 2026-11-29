#pragma once

#include "daxa/daxa.inl"
#include "shared.inl"

#define RTGI_PIXEL_SCALE_DIV 2

// The indirect ray list holds the whole global ray budget for one frame. The budget is ray_percentage
// rays per half-res pixel (slider max = this value), so the list holds up to this many x the half-res
// pixel count. NOTE: this scales the ray_list + ray_result VRAM linearly.
#define RTGI_RAY_LIST_CAPACITY_MUL 4

// Ray t of a hit is always below RTGI_RAY_T_MAX, a miss reports RTGI_RAY_MISS_T.
#define RTGI_RAY_T_MAX 100000000000.0f
#define RTGI_RAY_MISS_T 1000000000000.0f

// RtgiSettings::diffuse_hit_shading
#define RTGI_HIT_SHADING_DIFFUSE_COARSE 0
#define RTGI_HIT_SHADING_DIFFUSE_FINE 1


// A-trous post blur tap pattern (shared by the shader and the UI reach estimate).
// Tap jitter: every non-center tap moves by a random offset of up to RTGI_ATROUS_TAP_JITTER_AMPLITUDE * step_size texels (per axis, rounded).
#define RTGI_ATROUS_TAP_JITTER_AMPLITUDE 0.35f
// Sparse taps (setting post_blur_atrous_sparse_taps): passes with step_size >= RTGI_ATROUS_SPARSE_TAPS_MIN_STEP use the center plus 4 taps in the
// MSAA 4x rotated grid pattern (offsets (-1,-3) (3,-1) (-3,1) (1,3) / 8) scaled by RTGI_ATROUS_SPARSE_PATTERN_SCALE * step_size, instead of the 8 neighbors.
#define RTGI_ATROUS_SPARSE_TAPS_MIN_STEP 4
#define RTGI_ATROUS_SPARSE_PATTERN_SCALE 3.0f
#define RTGI_ATROUS_SPARSE_PATTERN_MAX_COMPONENT 0.375f

struct RtgiSettings
{
    daxa_i32 enabled;
    daxa_f32 shading_ao_range;
    daxa_i32 firefly_filter_enabled;
    daxa_f32 firefly_perceptual_tolerance; // perceptual-space headroom added above the neighborhood mean before a ray is clamped
    daxa_i32 firefly_clamp_mode; // 0=multichromatic, 1=monochromatic
    daxa_i32 pre_blur_enabled;
    daxa_i32 pre_blur_ao_guiding;
    daxa_i32 pre_blur_perceptual_difference_guiding;
    daxa_i32 pre_blur_ray_count_sample_weighting;
    daxa_f32 pre_blur_perceptual_radiance_guide_tolerance;
    daxa_f32 pre_blur_base_width;
    daxa_i32 pre_blur_sample_count;
    daxa_i32 pre_blur_iterations;
    daxa_i32 temporal_accumulation_enabled;
    daxa_i32 temporal_fast_history_enabled;
    daxa_i32 temporal_fast_history_frames; // fast-history window length in frames (max 15)
    daxa_i32 temporal_firefly_filter_enabled;
    daxa_f32 temporal_firefly_std_dev_clamp;
    daxa_f32 temporal_variance_fast_history_blend;
    // Parallax stretch penalty: when camera motion makes a grazing surface much less grazing (its thin
    // previous-frame strip gets reprojected/stretched across many current pixels), scale down the
    // reprojected history so those pixels re-converge instead of smearing. 0 = disabled, higher = stronger.
    daxa_f32 temporal_parallax_penalty_strength;
    daxa_i32 max_temporal_samples; // history length in 1-ray frames; with RTGI_RAY_WEIGHTED_HISTORY the count may exceed it at >1 ray/frame (time window stays this long)
    // Sample count a pixel must accumulate before it stops requesting extra rays (its demand ramps
    // linearly from this many extra rays at 0 samples down to 0 extra rays at this count). Decoupled
    // from max_temporal_samples so ray-boost aggressiveness can be tuned independently of history length.
    daxa_f32 fast_convergence_samples;
    daxa_i32 post_blur_enabled;
    daxa_i32 post_blur_ao_guiding;
    daxa_f32 post_blur_ao_guide_floor;   // radius-scaling floor for post blur (analogous to ao_guide_floor for pre blur)
    daxa_i32 post_blur_perceptual_difference_guiding;
    daxa_f32 post_blur_perceptual_radiance_guide_tolerance;
    daxa_f32 ao_guide_floor;             // radius-scaling floor for pre blur
    // Max ray hit distance (in half-res pixel widths) that still counts as a "near" hit for the ray
    // shortness the denoiser guide uses. Rays at/beyond this contribute 0 shortness. (calc_ray_shortness)
    daxa_f32 max_visibility_pixel_range;
    daxa_i32 post_blur_disocclusion_blur_enabled;
    daxa_i32 post_blur_atrous_iterations;
    daxa_i32 post_blur_atrous_jitter;       // 1 = jitter the a-trous taps
    daxa_i32 post_blur_atrous_sparse_taps;  // 1 = 4 instead of 8 neighbor taps for the far steps
    daxa_i32 upscale_enabled;
    // 1 = upscale weights all 9 half-res taps of the 3x3 footprint (distance Gaussian), 0 = classic tent (~2x2).
    daxa_i32 upscale_wide_footprint;
    // 1 = sharper upscale weights: squared spatial kernel, soft (gaussian) plane distance falloff instead of a binary 3 px
    // test, and the full-res detail normal against the tap's half-res detail normal for diffuse too.
    daxa_i32 upscale_sharp_weights;
    daxa_i32 sh_resolve_enabled;
    daxa_i32 pre_blur_firefly_energy_compensation_enabled;
    daxa_i32 animate_noise;

    daxa_f32 ray_percentage;

    // Guaranteed minimum fraction of geometry pixels that trace a ray every frame, independent of the
    // demand-scaled ray budget. 0.5 -> a rotating checkerboard (2 of every 4 pixels in a quad) always
    // traces, so converged pixels can never be starved below half coverage by disocclusion bursts.
    daxa_f32 min_ray_budget;
    // Max rays (base included) one pixel may request per frame (rtgi_calc_ray_demand). Many
    // rays in one frame are too temporally similar and form stripes. Also sets the demand curve amplitude.
    daxa_i32 max_rays_per_pixel;

    // 0 = classic per-pixel trace (one dispatch per pixel), 1 = repacked ray-list dispatch
    // (reproject demand -> allocate -> trace-from-list -> blend). Only one path runs per frame.
    daxa_i32 use_repacked_ray_dispatch;

    // Hit shading: FINE = full material + lights + shadow rays (rtgi_shade_sharp_hit), COARSE = PGI radiance only (rtgi_shade_coarse_hit).
    // The repacked path always traces split: a slim trace pipeline (no shading code, minimal payload) only records the hit
    // (rtgi_ray_hits) and bins it into a SHARP (fine) list, a COARSE list or the MISS list (sky); one specialized compute shade
    // pass per list, dispatched indirectly. Both trace paths read the mode below, the pioneer trace is always coarse.
    // diffuse_hit_shading: RTGI_HIT_SHADING_DIFFUSE_*.
    daxa_i32 diffuse_hit_shading;

    // 1 = each tile's ray budget is proportional to its demand (disoccluded tiles get more rays).
    // 0 = every tile gets the same fixed budget regardless of demand (uniform ray rate per tile).
    daxa_i32 use_ray_redistribution;

    // 1 = draw ray directions from spatiotemporal blue-noise (stbnCosDir) during tracing, 0 = plain
    // per-thread hash cosine sampling. STBN gives lower-variance, better-distributed samples per frame.
    daxa_i32 trace_use_stbn;

    // Pioneer guiding: bends every diffuse ray toward a guide direction built by a same-frame, sparse
    // pioneer trace + spatial RIS resample (rtgi_guide_resample.hlsl), instead of sampling a plain
    // cosine hemisphere. See rtgi_sample_guided_diffuse_dir in rtgi_guided_sampling.hlsl. 0 = off
    // (plain cosine/STBN sampling only), 1 = on.
    daxa_i32 pioneer_guiding_enabled;

    // How hard every ray bends toward its guide direction, only meaningful while pioneer_guiding_enabled --
    // NOT derived from how directional any individual pixel's own history reads. [0,1]: 0 = identity
    // (plain cosine hemisphere), 1 = collapsed onto the guide point. See rtgi_concentration_to_kappa in
    // rtgi_guided_sampling.hlsl for the exact mapping.
    daxa_f32 guide_concentration;


    // Max ray length (in meters/world units) for the spatial-pretrace pioneer rays (ray_gen_pioneer). The
    // pioneer trace only needs to find NEARBY bounce lighting to build a useful direction guide -- unlike
    // the main trace's effectively-unbounded rays, letting a pioneer ray travel arbitrarily far just
    // spends its budget on a direction irrelevant to the guided pixel's local neighborhood. A plain value
    // (not a graph-shape setting), read straight into ray.TMax every frame -- no rebuild trigger needed.
    daxa_f32 guide_pioneer_trace_max_distance;

    // == Material overrides ================================================================================
    // Art knobs, applied in evaluate_material (primary shading, the g-buffer and ray hits all agree). Not RTGI signal
    // settings (RTGI has no specular signal any more); kept here for now.
    // Lowers material roughness on upward facing surfaces (roughness *= 1 - gloss * up^2, up = saturate(normal.z)),
    // e.g. for wet / polished floors. 0 = off.
    daxa_f32 specular_upward_gloss;
    // Lowers material roughness on ALL surfaces (roughness *= 1 - gloss), after specular_upward_gloss, before specular_max_gloss.
    daxa_f32 specular_total_gloss;
    // Added to material metalness on ALL surfaces (saturated).
    daxa_f32 specular_additive_metalness;
    // Max gloss (1 - roughness) of any material, applied after upward gloss.
    daxa_f32 specular_max_gloss;

    // == Hash grid =========================================================================================
    // World-space cascaded hash grid of diffuse radiance (SH-Y + CoCg), set from the temporally accumulated diffuse
    // after the temporal accumulation (rtgi_hash_grid.hlsl). Graph shape setting (rebuild trigger).
    daxa_i32 hash_grid_enabled;
    // Target cell edge length in half-res pixels at the cell's distance; the cascade level is this rounded UP to
    // a power of two multiple of hash_grid_min_cell_size, so cells cover this many to twice this many pixels.
    daxa_f32 hash_grid_cell_size_px;
    daxa_f32 hash_grid_min_cell_size; // world units, cell size of cascade 0
    // A cell no pixel queried for more than this many frames in a row is freed.
    daxa_i32 hash_grid_max_untouched_frames;
    // Temporal accumulate revive: every pixel reads its own (unjittered) hash grid cell and re-initializes its temporal
    // state from it whenever the cell's history is longer than its own. Needs hash_grid_enabled. Not graph shape.
    daxa_i32 hash_grid_disocclusion_fill;
    // Debug: the query pass draws the world-space AABB of every cell queried this frame (debug line draws).
    daxa_i32 hash_grid_debug_draw_cells;
    // == Debug ray picker ==================================================================================
    // The rays shot from one pixel this frame are drawn as debug lines (origin -> hit, colored by the ray radiance) by the blend rays pass,
    // which also writes the mean color / variance of the pixel's diffuse rays into the general readback (rtgi_debug_ray_*).
    daxa_i32 debug_ray_pick_enabled;
    // 0 = the pixel under the cursor, 1 = the pixel stored in debug_ray_pixel (full res pixel coordinates).
    daxa_i32 debug_ray_pick_frozen;
    daxa_i32 debug_ray_pixel_x;
    daxa_i32 debug_ray_pixel_y;
    daxa_f32 debug_ray_length; // world units, misses / longer rays are drawn up to this length
};

// == Hash grid ==============================================================================================
// Open addressing, linear probing over RTGI_HASH_GRID_MAX_PROBES slots. Must stay a power of two.
#define RTGI_HASH_GRID_CAPACITY (1u << 20u)
#define RTGI_HASH_GRID_MAX_PROBES 16
#define RTGI_HASH_GRID_MAX_LEVEL 15
#define RTGI_HASH_GRID_INVALID_CELL 0xFFFFFFFFu

struct RtgiHashGridCell
{
    daxa_f32vec4 sh_y;              // accumulated diffuse SH-Y (dir * y in .xyz, y in .w), RTGI_RADIANCE_SCALE scaled
    daxa_f32vec2 cocg;
    daxa_f32 sample_count;          // average temporal sample count of the cell's pixels when written; > 0 == holds data
    daxa_u32 frames_untouched;      // frames in a row without a query; freed past hash_grid_max_untouched_frames
    daxa_u32 key;                   // checksum of the cell key, 0 == empty slot
    daxa_u32 pixel_count;           // pixels that queried this cell this frame (atomic in query), reset by the blend pass
    daxa_u32 list_offset;           // start of this frame's pixel list segment in the pixel list (allocate pass)
};

// Per-frame pixel list allocation. One fused 64 bit atomic does both 32 bit adds at once (like the prefix sum work
// expansion): high 32 bits = touched cell (segment) count, low 32 bits = pixel list offset (prefix sum of pixel_count).
struct RtgiHashGridListHeader
{
    daxa_u64 merged_segment_count_pixel_offset;
};

struct RtgiRayCounters
{
    daxa_u32 total_extra_rays; // sum of (desired_rays - 1) per geometry pixel, written by reproject
    daxa_u32 ray_list_count;   // atomic write cursor filled by the allocate pass
    daxa_u32 total_geo_rays;   // number of geometry (non-sky) pixels = base ray count, written by reproject
    // Statistics (readback only, copied by the pre-filter): demand (base + extras, reproject) and the rays actually put
    // into the ray list (distribute / classic trace).
    daxa_u32 requested_rays;
    daxa_u32 shot_rays;
    // Convergence statistics (accumulate): per geometry pixel min(history / max history, 1) in 1/RTGI_CONVERGENCE_SCALE
    // fixed point, summed; copied to the general readback by the upscale.
    daxa_u32 convergence_sum;
    daxa_u32 convergence_pixels;
    // History length distribution: geometry pixels per bucket of min(history / max history, 1), 16 equal buckets.
    daxa_u32 convergence_histogram[16];
    // Hash grid revive statistics (accumulate): revived pixels and the sum of their written sample counts in
    // 1/RTGI_REVIVE_SAMPLE_SCALE fixed point; copied to the general readback by the upscale.
    daxa_u32 revived_pixels;
    daxa_u32 revived_samples;
    daxa_u32 pad0;
};
#define RTGI_CONVERGENCE_SCALE 1024
#define RTGI_CONVERGENCE_BUCKETS 16
#define RTGI_REVIVE_SAMPLE_SCALE 4 // sample counts are stored in 0.25 steps

// One entry in the flat ray list built by the allocate pass.
struct RtgiRayEntry
{
    daxa_u32 packed_xy;    // (x & 0xFFFF) | ((y & 0xFFFF) << 16), half-res pixel coords
    daxa_u32 sample_index; // which sample of this pixel this entry represents
};

struct RtgiRayResult
{
    daxa_f32vec3 radiance;
    daxa_f32 t;             // raw ray hit distance; the blend pass converts it to shortness [0,1] per ray
    daxa_u32 packed_dir;    // octahedral-packed sample direction (for directional SH in the blend pass)
};

// Split trace / shade (repacked ray-list path): the slim trace records the hit of ray-list entry i in
// rtgi_ray_hits[i]; the shade passes reconstruct the hit point from it. ray_result[i] meanwhile holds .t, .packed_dir
// and the ray's sampling weight in .radiance.x; the shade pass overwrites .radiance with the final value.
#define RTGI_RAY_HIT_MISS 0xFFFFFFFFu // instance_id of a ray that hit nothing (shaded as sky)
struct RtgiRayHit
{
    daxa_u32 instance_id; // TLAS custom instance index (= mesh instance index), RTGI_RAY_HIT_MISS on miss
    daxa_u32 primitive_index; // no geometry index: one geometry per BLAS (rt_get_triangle_geo ignores it)
    daxa_f32vec2 barycentrics;
};

// Shade work lists of the split trace / shade mode. The trace appends ray-list indices. rtgi_shade_list is two ray
// lists long: in the first half coarse hits grow from the FRONT and sharp hits from the BACK (index capacity - 1 - k),
// the second half holds the misses. See rtgi_shade_list_slot (rtgi_shared.hlsl).
// The dispatches are (min(groups, RTGI_SHADE_DISPATCH_X_MAX), ceil(groups / RTGI_SHADE_DISPATCH_X_MAX), 1),
// grown with atomic max by the trace (z is set to 1 by ray 0).
#define RTGI_SHADE_HITS_X 64
#define RTGI_SHADE_DISPATCH_X_MAX 4096
#define RTGI_SHADE_COARSE 0u
#define RTGI_SHADE_SHARP 1u
#define RTGI_SHADE_MISS 2u
struct RtgiShadeCounters
{
    DispatchIndirectStruct sharp_dispatch;
    DispatchIndirectStruct coarse_dispatch;
    DispatchIndirectStruct miss_dispatch;
    daxa_u32 sharp_count;
    daxa_u32 coarse_count;
    daxa_u32 miss_count;
};

// Per-pixel ray-list offset written by the allocate pass, read by the blend pass. The ray count is
// stored separately in ray_count_image (not duplicated here).
struct RtgiPixelRayAlloc
{
    daxa_u32 ray_offset; // first index in the ray list for this pixel
};
