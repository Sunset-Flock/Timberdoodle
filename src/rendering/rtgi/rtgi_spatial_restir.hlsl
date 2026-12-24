#pragma once

#define DAXA_RAY_TRACING 1

#include <daxa/daxa.inl>

#include "rtgi_spatial_restir.inl"

#include "shader_lib/misc.hlsl"
#include "shader_lib/transform.hlsl"
#include "shader_lib/raytracing.hlsl"
#include "shader_lib/debug.glsl"

#include "rtgi_shared.hlsl"

// Spatial ReSTIR mode: populate (quarter res candidates) -> spatial ReSTIR (one thread per diffuse ray) -> ray integrate
// (half res, per pixel ray merge). See rtgi_spatial_restir.inl for the pass overview.
//
// The resampling, per diffuse ray (receiver = the ray's pixel, initial reservoir = the ray itself):
//   A candidate is the first ray of another pixel: radiance R_n (this pixel's estimate of the cosine weighted mean
//   radiance, R_n = L cos_n / (pi pdf_n), guided sampling weights included), sampled direction w_n around face normal n_n,
//   hit point x_s with face normal n_s (or a sky direction). Reconnected to the receiver (x_c, n_c) it estimates the
//   receiver's integral as
//       c = R_n * cos_c / cos_n * J,   J = cos(n_s, x_s -> x_c) / cos(n_s, x_s -> x_n) * |x_s - x_n|^2 / |x_s - x_c|^2
//   (sky candidates: same direction, J = 1). With the target function p_hat = luminance(c) the RIS weight of a candidate
//   is luminance(c), and the resampled estimate is c_selected / luminance(c_selected) * sum(weights) / M, M = candidates
//   that were usable at the receiver (the ray itself included). Optionally everything runs on Reinhard mapped
//   contributions c / (1 + luminance(c)) (exposed units) and the estimate is mapped back at the end.
//   Visibility variant: RIS within each group of RTGI_SPATIAL_RESTIR_GROUP_SIZE taps, one shadow ray for the group winner, merged into the running
//   reservoir only when visible.

// Compile time variant, set by the pipeline compile info (RtgiSettings::spatial_restir_visibility picks the pipeline).
#ifndef RTGI_SPATIAL_RESTIR_VISIBILITY
#define RTGI_SPATIAL_RESTIR_VISIBILITY 0
#endif

// Candidate rejection by the similarity of the candidate's source pixel and the receiver: face normal dot product and
// plane distance (RTGI_SPATIAL_RESTIR_PLANE_SLOPE x the distance between both points + RTGI_SPATIAL_RESTIR_PLANE_PIXELS
// half res pixel widths of the receiver). Rejected candidates do not count into M.
#define RTGI_SPATIAL_RESTIR_MIN_NORMAL_DOT 0.8f
#define RTGI_SPATIAL_RESTIR_PLANE_SLOPE 0.1f
#define RTGI_SPATIAL_RESTIR_PLANE_PIXELS 2.0f
// A hit closer to the receiver than this many half res pixel widths is not reconnected (the Jacobian explodes).
#define RTGI_SPATIAL_RESTIR_MIN_RECONNECTION_PIXELS 1.0f
// Upper bound of the shift factor cos_c / cos_n * J.
#define RTGI_SPATIAL_RESTIR_MAX_SHIFT 4.0f
// 1 = an occluded group still counts its candidates into M (they contribute 0, darkens where the reuse is occluded),
// 0 = an occluded group is dropped like rejected candidates.
#define RTGI_SPATIAL_RESTIR_OCCLUDED_GROUP_COUNTS 1
// Taps per group: the inner (unrolled) tap loop; the visibility variant traces one shadow ray per group.
#define RTGI_SPATIAL_RESTIR_GROUP_SIZE 8u
// Debug: draws the spiral taps of the screen center pixel as a panel in the top left corner (ray integrate pass).
#define RTGI_SPATIAL_RESTIR_DEBUG_SPIRAL 1
#define RTGI_SPATIAL_RESTIR_DEBUG_SPIRAL_ZOOM 4
// Distance of a sky candidate (shadow rays are capped at spatial_restir_visibility_max_length anyway).
#define RTGI_SPATIAL_RESTIR_SKY_DISTANCE 1e10f
// Diffuse ray results with t at or above this are misses: the trace stores RTGI_RAY_MISS_T (1e12, rtgi_trace.inl) for
// them, hits are below RTGI_RAY_T_MAX (1e11).
#define RTGI_SPATIAL_RESTIR_MISS_T 5e11f

[[vk::push_constant]] RtgiSpatialRestirPopulatePush rtgi_spatial_restir_populate_push;
[[vk::push_constant]] RtgiSpatialRestirPush rtgi_spatial_restir_push;
[[vk::push_constant]] RtgiRayIntegratePush rtgi_ray_integrate_push;

static const float3 RTGI_SPATIAL_RESTIR_LUMA = float3(0.2126f, 0.7152f, 0.0722f);

// Golden angle spiral, sorted from the center outwards: tap i sits at radius (i + 0.5) / 64, linear in i, so every radius
// ring gets the same share of taps (denser inside, unlike a uniform-area sqrt spiral). The first N taps scaled by 64 / N
// are exactly the N tap spiral (radius (i + 0.5) / N), so one table serves every tap count.
static const float2 RTGI_SPATIAL_RESTIR_SPIRAL[RTGI_SPATIAL_RESTIR_MAX_TAPS] =
{
    float2(+0.0078125, +0.0000000),
    float2(-0.0172821, +0.0158318),
    float2(+0.0034151, -0.0389129),
    float2(+0.0332740, +0.0434000),
    float2(-0.0692377, -0.0122472),
    float2(+0.0725102, -0.0461251),
    float2(-0.0263661, +0.0980804),
    float2(-0.0540125, -0.1039979),
    float2(+0.1247536, +0.0455598),
    float2(-0.1372075, +0.0566373),
    float2(+0.0695372, -0.1485970),
    float2(+0.0537776, +0.1714514),
    float2(-0.1689866, -0.0979312),
    float2(+0.2060175, -0.0452924),
    float2(-0.1303028, +0.1853423),
    float2(-0.0311237, -0.2401793),
    float2(+0.1971361, +0.1661465),
    float2(-0.2732040, +0.0112978),
    float2(+0.2048960, -0.2038989),
    float2(-0.0140740, +0.3043623),
    float2(-0.2052271, -0.2459307),
    float2(+0.3329374, +0.0447963),
    float2(-0.2885830, +0.2007885),
    float2(+0.0805908, -0.3582343),
    float2(+0.1903271, +0.3321461),
    float2(-0.3795885, -0.1210991),
    float2(+0.3758823, -0.1736671),
    float2(-0.1658856, +0.3963752),
    float2(-0.1507170, -0.4190317),
    float2(+0.4080170, +0.2144423),
    float2(-0.4608216, +0.1214711),
    float2(+0.2661936, -0.4139922),
    float2(+0.0860113, +0.5004754),
    float2(-0.4138418, -0.3205024),
    float2(+0.5372220, -0.0445077),
    float2(-0.3766768, +0.4071766),
    float2(+0.0027821, -0.5703057),
    float2(+0.3936827, +0.4339777),
    float2(-0.5989955, -0.0555148),
    float2(+0.4916265, -0.3731270),
    float2(-0.1132630, +0.6225939),
    float2(-0.3453614, -0.5488139),
    float2(+0.6404466, +0.1755198),
    float2(-0.6047087, +0.3103265),
    float2(+0.2417023, -0.6519505),
    float2(+0.2680538, +0.6584674),
    float2(-0.6565625, -0.3111572),
    float2(+0.7092438, -0.2186675),
    float2(-0.3831669, +0.6538065),
    float2(-0.1623850, -0.7561988),
    float2(+0.6432809, +0.4569566),
    float2(-0.7985101, +0.0995168),
    float2(+0.5317015, -0.6246648),
    float2(+0.0304643, +0.8353822),
    float2(-0.5977234, -0.6065356),
    float2(+0.8660562, +0.0442820),
    float2(-0.6805603, +0.5623128),
    float2(+0.1241462, -0.8898189),
    float2(+0.5183837, +0.7528536),
    float2(-0.9060124, -0.2084713),
    float2(+0.8224805, -0.4659846),
    float2(-0.2965250, +0.9140426),
    float2(-0.4052628, -0.8885023),
    float2(+0.9133869, +0.3875053),
};

// == Shared helpers ================================================================================================

// Ray origin of a half res pixel's diffuse rays, same as rtgi_diffuse_ray_desc (rtgi_trace.hlsl): the 2x2 center,
// back offset one pixel width along the view ray.
func rtgi_spatial_restir_ray_origin(CameraInfo camera, uint2 pixel, float depth, float3 face_normal, float ws_px_size) -> float3
{
    const float2 ndc = (float2(pixel * 2u) + 1.0f) * camera.inv_screen_size * 2.0f - 1.0f;
    const float3 world_position = rtgi_half_res_depth_to_world_space(camera, ndc, depth);
    const float3 primary_ray = normalize(world_position - camera.position);
    return rt_calc_ray_start(world_position, face_normal, primary_ray) - primary_ray * ws_px_size;
}

// 8:8 octahedral normal (16 bit), from / to the 16:16 octahedral encoding.
func rtgi_spatial_restir_pack_normal8(float3 n) -> uint
{
    const uint oct = compress_normal_octahedral_32(n);
    const uint x = min(((oct & 0xFFFFu) + 128u) >> 8u, 255u);
    const uint y = min(((oct >> 16u) + 128u) >> 8u, 255u);
    return x | (y << 8u);
}

func rtgi_spatial_restir_unpack_normal8(uint v) -> float3
{
    const uint x = ((v & 0xFFu) << 8u) | 0x80u;
    const uint y = (((v >> 8u) & 0xFFu) << 8u) | 0x80u;
    return uncompress_normal_octahedral_32(x | (y << 16u));
}

// Luminance based Reinhard (hue preserving) on exposed radiance.
func rtgi_spatial_restir_tonemap(float3 c) -> float3
{
    return c * rcp(1.0f + dot(c, RTGI_SPATIAL_RESTIR_LUMA));
}

func rtgi_spatial_restir_inverse_tonemap(float3 m) -> float3
{
    return m * rcp(max(1.0f - dot(m, RTGI_SPATIAL_RESTIR_LUMA), 1e-3f));
}

// == Populate ======================================================================================================

[shader("compute")]
[numthreads(RTGI_SPATIAL_RESTIR_POPULATE_X, RTGI_SPATIAL_RESTIR_POPULATE_Y, 1)]
func entry_spatial_restir_populate(uint2 dtid : SV_DispatchThreadID)
{
    let push = rtgi_spatial_restir_populate_push;
    const uint2 half_res_size = push.attach.globals.settings.render_target_size >> 1u;
    const uint ray_limit = min(push.attach.ray_counters->ray_list_count, rtgi_ray_list_limit(half_res_size, push.attach.globals.rtgi_settings));

    // Indirect dispatch of the spatial ReSTIR pass: one thread per ray list entry (the specular entries exit early there).
    if (all(dtid == uint2(0, 0)))
    {
        // One thread per ray list entry + one per half res pixel (pixels without diffuse rays resample themselves).
        const uint groups = round_up_div(ray_limit + half_res_size.x * half_res_size.y, RTGI_SPATIAL_RESTIR_X);
        push.attach.restir_dispatch->x = min(groups, RTGI_SHADE_DISPATCH_X_MAX);
        push.attach.restir_dispatch->y = round_up_div(groups, RTGI_SHADE_DISPATCH_X_MAX);
        push.attach.restir_dispatch->z = 1u;
    }

    if (any(dtid >= push.size))
    {
        return;
    }

    // Rotating pick of the 2x2 block's source pixel: the first pixel with a diffuse ray, starting at a per frame random one.
    const uint frame = push.attach.globals.rtgi_settings.animate_noise != 0 ? uint(push.attach.globals.trunk_flt_frame_index) : 0u;
    rand_seed(frame * 257u + dtid.x * 9629u + dtid.y * 10069u + 0x3C6EF372u);
    const uint start = min(uint(rand() * 4.0f), 3u);
    uint2 source_pixel = uint2(0, 0);
    uint ray_index = 0u;
    float depth = 0.0f;
    bool found = false;
    for (uint k = 0u; k < 4u; ++k)
    {
        const uint sub = (start + k) & 3u;
        const uint2 pixel = dtid * 2u + uint2(sub & 1u, sub >> 1u);
        if (any(pixel >= half_res_size))
        {
            continue;
        }
        const float pixel_depth = push.attach.view_cam_half_res_depth.get()[pixel];
        if (pixel_depth == 0.0f || push.attach.ray_count_image.get()[pixel] == 0u)
        {
            continue;
        }
        const uint pixel_ray_index = push.attach.pixel_ray_alloc.get()[pixel];
        if (pixel_ray_index >= ray_limit)
        {
            continue;
        }
        source_pixel = pixel;
        ray_index = pixel_ray_index;
        depth = pixel_depth;
        found = true;
        break;
    }

    if (!found)
    {
        push.attach.restir_hit.get()[dtid] = float4(0.0f, 0.0f, 0.0f, -2.0f);
        push.attach.restir_ray.get()[dtid] = uint4(0u, 0u, 0u, 0u);
        return;
    }

    const CameraInfo camera = push.attach.globals.view_camera;
    const float2 half_res_inv_render_target_size = push.attach.globals.settings.render_target_size_inv * 2.0f;
    const float ws_px_size = rtgi_half_res_pixel_width_ws(half_res_inv_render_target_size, camera.near_plane, depth);
    const uint packed_face_normal = push.attach.view_cam_half_res_face_normals.get()[source_pixel];
    const float3 face_normal = uncompress_normal_octahedral_32(packed_face_normal);
    const float3 origin = rtgi_spatial_restir_ray_origin(camera, source_pixel, depth, face_normal, ws_px_size);

    const RtgiRayResult result = push.attach.ray_result[ray_index];
    const float3 direction = uncompress_normal_octahedral_32(result.packed_dir);
    float3 exposed_radiance = result.radiance * (push.attach.globals.exposure * rcp(RTGI_RADIANCE_SCALE));
    if (!all(isfinite(exposed_radiance)))
    {
        exposed_radiance = float3(0.0f, 0.0f, 0.0f);
    }
    exposed_radiance = clamp(exposed_radiance, 0.0f, 65000.0f); // f16 storage

    float4 hit = float4(origin, -1.0f); // miss
    uint hit_normal = 0u;
    // Miss test on t: the split trace only writes rtgi_ray_hits for hits, a miss entry holds stale data of earlier frames.
    if (result.t < RTGI_SPATIAL_RESTIR_MISS_T)
    {
        const RtgiRayHit ray_hit = push.attach.ray_hits[ray_index];
        float3 hit_position;
        float3 hit_face_normal;
        rt_get_triangle_position_face_normal(
            rt_get_triangle_geo(
                ray_hit.barycentrics,
                ray_hit.instance_id,
                0u, // geometry index, unused (one geometry per BLAS)
                ray_hit.primitive_index,
                push.attach.globals.scene.meshes,
                push.attach.globals.scene.entity_to_meshgroup,
                push.attach.globals.scene.mesh_groups,
                push.attach.mesh_instances.instances),
            push.attach.globals.scene.meshes,
            push.attach.globals.scene.entity_combined_transforms,
            hit_position,
            hit_face_normal);
        // Face normal towards the ray origin (the side the ray hit).
        if (dot(hit_face_normal, direction) > 0.0f)
        {
            hit_face_normal = -hit_face_normal;
        }
        hit = float4(hit_position, length(hit_position - origin));
        hit_normal = rtgi_spatial_restir_pack_normal8(hit_face_normal);
    }

    push.attach.restir_hit.get()[dtid] = hit;
    push.attach.restir_ray.get()[dtid] = uint4(
        f32tof16(exposed_radiance.r) | (f32tof16(exposed_radiance.g) << 16u),
        f32tof16(exposed_radiance.b) | (hit_normal << 16u),
        packed_face_normal,
        result.packed_dir);
}

// == Spatial ReSTIR ================================================================================================

struct RtgiSpatialRestirReceiver
{
    uint2 pixel;
    float3 origin;
    float3 normal;
    float ws_px_size;
    bool has_own_ray;
    uint packed_dir; // the ray's own direction (has_own_ray): the ray may sit in the candidate image itself
    bool reinhard;
};

struct RtgiSpatialRestirCandidate
{
    float3 contribution; // estimate at the receiver (exposed, Reinhard mapped when enabled)
    float weight;        // RIS weight = luminance(contribution)
    float3 direction;    // receiver -> sample
    float distance;      // receiver -> sample (RTGI_SPATIAL_RESTIR_SKY_DISTANCE for sky samples)
    float count;         // 1 = usable at the receiver (counts into M, even with zero contribution), 0 = rejected
};

// Resampling state of one receiver, registers only.
struct RtgiSpatialRestirReservoir
{
    float3 selected;           // contribution of the selected sample
    float3 selected_direction; // receiver -> selected sample
    float weight_sum;
    float count;               // M
    float shortness_sum;       // ray shortness of the usable candidates reconnected to the receiver (AO guide of pixels without rays)
    float shortness_count;
};

func rtgi_spatial_restir_empty_reservoir(float3 normal) -> RtgiSpatialRestirReservoir
{
    RtgiSpatialRestirReservoir r;
    r.selected = float3(0.0f, 0.0f, 0.0f);
    r.selected_direction = normal;
    r.weight_sum = 0.0f;
    r.count = 0.0f;
    r.shortness_sum = 0.0f;
    r.shortness_count = 0.0f;
    return r;
}

// Streaming RIS: adds a sample (or a whole group reservoir) with its weight and confidence.
func rtgi_spatial_restir_add(inout RtgiSpatialRestirReservoir r, float3 contribution, float3 direction, float weight, float count)
{
    r.count += count;
    if (weight > 0.0f)
    {
        r.weight_sum += weight;
        if (rand() * r.weight_sum < weight)
        {
            r.selected = contribution;
            r.selected_direction = direction;
        }
    }
}

func rtgi_spatial_restir_candidate(RtgiSpatialRestirReceiver receiver, int2 texel, float4 hit, uint4 ray) -> RtgiSpatialRestirCandidate
{
    RtgiSpatialRestirCandidate candidate;
    candidate.contribution = float3(0.0f, 0.0f, 0.0f);
    candidate.weight = 0.0f;
    candidate.direction = receiver.normal;
    candidate.distance = 0.0f;
    candidate.count = 0.0f;
    if (hit.w < -1.5f)
    {
        return candidate; // no candidate in this texel
    }
    if (receiver.has_own_ray && all(texel == int2(receiver.pixel >> 1u)) && ray.w == receiver.packed_dir)
    {
        return candidate; // the receiving ray itself
    }

    const bool miss = hit.w < 0.0f;
    const float3 source_direction = uncompress_normal_octahedral_32(ray.w);
    const float3 source_normal = uncompress_normal_octahedral_32(ray.z);
    const float3 source_origin = miss ? hit.xyz : hit.xyz - source_direction * hit.w;

    // Geometric similarity of the source pixel and the receiver.
    if (dot(receiver.normal, source_normal) < RTGI_SPATIAL_RESTIR_MIN_NORMAL_DOT)
    {
        return candidate;
    }
    const float3 to_source = source_origin - receiver.origin;
    if (abs(dot(to_source, receiver.normal)) > RTGI_SPATIAL_RESTIR_PLANE_SLOPE * length(to_source) + RTGI_SPATIAL_RESTIR_PLANE_PIXELS * receiver.ws_px_size)
    {
        return candidate;
    }

    float3 direction = source_direction;
    float distance = RTGI_SPATIAL_RESTIR_SKY_DISTANCE;
    float jacobian = 1.0f;
    if (!miss)
    {
        const float3 to_hit = hit.xyz - receiver.origin;
        distance = length(to_hit);
        if (distance < RTGI_SPATIAL_RESTIR_MIN_RECONNECTION_PIXELS * receiver.ws_px_size)
        {
            return candidate;
        }
        direction = to_hit * rcp(distance);
        const float3 hit_normal = rtgi_spatial_restir_unpack_normal8(ray.y >> 16u);
        const float cos_hit_receiver = max(-dot(hit_normal, direction), 0.0f); // 0: the receiver sees the back side
        const float cos_hit_source = max(-dot(hit_normal, source_direction), 1e-2f);
        jacobian = cos_hit_receiver * rcp(cos_hit_source) * square(hit.w * rcp(distance));
    }
    candidate.count = 1.0f;
    candidate.direction = direction;
    candidate.distance = distance;

    const float cos_receiver = max(dot(receiver.normal, direction), 0.0f);
    const float cos_source = max(dot(source_normal, source_direction), 1e-2f);
    const float shift = min(cos_receiver * rcp(cos_source) * jacobian, RTGI_SPATIAL_RESTIR_MAX_SHIFT);
    const float3 radiance = float3(f16tof32(ray.x & 0xFFFFu), f16tof32(ray.x >> 16u), f16tof32(ray.y & 0xFFFFu));
    float3 contribution = radiance * shift;
    if (receiver.reinhard)
    {
        contribution = rtgi_spatial_restir_tonemap(contribution);
    }
    if (!all(isfinite(contribution)))
    {
        contribution = float3(0.0f, 0.0f, 0.0f);
    }
    candidate.contribution = contribution;
    candidate.weight = dot(contribution, RTGI_SPATIAL_RESTIR_LUMA);
    return candidate;
}

#if RTGI_SPATIAL_RESTIR_VISIBILITY
// Shadow ray from the receiver's ray origin to the sample (alpha tested): true when nothing blocks it. The ray is capped at
// spatial_restir_visibility_max_length receiver half res pixel widths; reaching that cap counts as visible.
func rtgi_spatial_restir_visible(RtgiSpatialRestirReceiver receiver, float3 direction, float distance) -> bool
{
    let push = rtgi_spatial_restir_push;
    RayDesc ray = {};
    ray.Origin = receiver.origin;
    ray.Direction = direction;
    ray.TMin = receiver.ws_px_size * 0.5f;
    // Stop short of the surface the sample sits on.
    ray.TMax = min(distance * 0.98f, max(push.attach.globals.rtgi_settings.spatial_restir_visibility_max_length, 0.0f) * receiver.ws_px_size);
    if (ray.TMax <= ray.TMin)
    {
        return true;
    }
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(RaytracingAccelerationStructure::get(push.attach.tlas), 0, 0xFF, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            rt_is_alpha_hit(
                push.attach.globals,
                push.attach.mesh_instances,
                push.attach.globals.scene.meshes,
                push.attach.globals.scene.materials,
                q.CandidateTriangleBarycentrics(),
                q.CandidatePrimitiveIndex(), q.CandidateInstanceID(), ray.Origin, ray.Direction, q.CandidateTriangleRayT()))
        {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    return q.CommittedStatus() == COMMITTED_NOTHING;
}
#endif

// Resamples the spiral candidates around the receiver into r (rand() must be seeded).
func rtgi_spatial_restir_gather(RtgiSpatialRestirReceiver receiver, inout RtgiSpatialRestirReservoir r)
{
    let push = rtgi_spatial_restir_push;
    const float max_visibility_pixel_range = push.attach.globals.rtgi_settings.max_visibility_pixel_range;

    float rotation_sin;
    float rotation_cos;
    sincos(rand() * 6.28318531f, rotation_sin, rotation_cos);
    const float2x2 rotation = float2x2(rotation_cos, -rotation_sin, rotation_sin, rotation_cos);

    // Tap count rounded up to a multiple of RTGI_SPATIAL_RESTIR_GROUP_SIZE: outer loop over the groups, inner loop over the group taps (unrolled).
    const uint groups = min((uint(max(push.attach.globals.rtgi_settings.spatial_restir_tap_count, 0)) + RTGI_SPATIAL_RESTIR_GROUP_SIZE - 1u) / RTGI_SPATIAL_RESTIR_GROUP_SIZE, uint(RTGI_SPATIAL_RESTIR_MAX_TAPS) / RTGI_SPATIAL_RESTIR_GROUP_SIZE);
    const float spiral_scale = max(push.attach.globals.rtgi_settings.spatial_restir_radius, 0.0f) * (float(RTGI_SPATIAL_RESTIR_MAX_TAPS) * rcp(float(max(groups * RTGI_SPATIAL_RESTIR_GROUP_SIZE, 1u))));
    const float2 center = float2(receiver.pixel) + 0.5f;
    [loop]
    for (uint group = 0u; group < groups; ++group)
    {
        // Fetch all 4 candidates of the group first (overlapping texture latency), then resample them.
        int2 texels[RTGI_SPATIAL_RESTIR_GROUP_SIZE];
        float4 hits[RTGI_SPATIAL_RESTIR_GROUP_SIZE];
        uint4 rays[RTGI_SPATIAL_RESTIR_GROUP_SIZE];
        [unroll]
        for (uint j = 0u; j < RTGI_SPATIAL_RESTIR_GROUP_SIZE; ++j)
        {
            const float2 offset = mul(rotation, RTGI_SPATIAL_RESTIR_SPIRAL[group * RTGI_SPATIAL_RESTIR_GROUP_SIZE + j]) * spiral_scale;
            const int2 texel = int2(floor((center + offset) * 0.5f)); // half res position -> quarter res texel
            const bool inside = all(texel >= int2(0, 0)) && all(texel < int2(push.size));
            const int2 clamped = clamp(texel, int2(0, 0), int2(push.size) - 1);
            texels[j] = texel;
            hits[j] = push.attach.restir_hit.get()[clamped];
            rays[j] = push.attach.restir_ray.get()[clamped];
            if (!inside)
            {
                hits[j].w = -2.0f;
            }
        }

#if RTGI_SPATIAL_RESTIR_VISIBILITY
        // RIS within the group, one shadow ray for its winner, merge into the running reservoir only when visible.
        RtgiSpatialRestirReservoir group_reservoir = rtgi_spatial_restir_empty_reservoir(receiver.normal);
        float group_distance = 0.0f;
        [unroll]
        for (uint j = 0u; j < RTGI_SPATIAL_RESTIR_GROUP_SIZE; ++j)
        {
            const RtgiSpatialRestirCandidate candidate = rtgi_spatial_restir_candidate(receiver, texels[j], hits[j], rays[j]);
            r.shortness_sum += candidate.count * calc_ray_shortness(candidate.distance, receiver.ws_px_size, max_visibility_pixel_range);
            r.shortness_count += candidate.count;
            group_reservoir.count += candidate.count;
            if (candidate.weight > 0.0f)
            {
                group_reservoir.weight_sum += candidate.weight;
                if (rand() * group_reservoir.weight_sum < candidate.weight)
                {
                    group_reservoir.selected = candidate.contribution;
                    group_reservoir.selected_direction = candidate.direction;
                    group_distance = candidate.distance;
                }
            }
        }
        if (group_reservoir.weight_sum > 0.0f)
        {
            if (rtgi_spatial_restir_visible(receiver, group_reservoir.selected_direction, group_distance))
            {
                rtgi_spatial_restir_add(r, group_reservoir.selected, group_reservoir.selected_direction, group_reservoir.weight_sum, group_reservoir.count);
            }
            else
            {
#if RTGI_SPATIAL_RESTIR_OCCLUDED_GROUP_COUNTS
                r.count += group_reservoir.count;
#endif
            }
        }
        else
        {
            r.count += group_reservoir.count;
        }
#else
        [unroll]
        for (uint j = 0u; j < RTGI_SPATIAL_RESTIR_GROUP_SIZE; ++j)
        {
            const RtgiSpatialRestirCandidate candidate = rtgi_spatial_restir_candidate(receiver, texels[j], hits[j], rays[j]);
            r.shortness_sum += candidate.count * calc_ray_shortness(candidate.distance, receiver.ws_px_size, max_visibility_pixel_range);
            r.shortness_count += candidate.count;
            rtgi_spatial_restir_add(r, candidate.contribution, candidate.direction, candidate.weight, candidate.count);
        }
#endif
    }
}

// Resampled estimate (RTGI_RADIANCE_SCALE scaled radiance): selected contribution normalized to its target, times the mean
// RIS weight; mapped back from Reinhard space when enabled.
func rtgi_spatial_restir_estimate(RtgiSpatialRestirReservoir r, bool reinhard, float exposure_scale) -> float3
{
    float3 estimate = float3(0.0f, 0.0f, 0.0f);
    const float selected_weight = dot(r.selected, RTGI_SPATIAL_RESTIR_LUMA);
    if (r.weight_sum > 0.0f && selected_weight > 0.0f && r.count > 0.0f)
    {
        estimate = r.selected * (r.weight_sum * rcp(r.count * selected_weight));
    }
    if (reinhard)
    {
        estimate = rtgi_spatial_restir_inverse_tonemap(estimate);
    }
    return estimate * rcp(exposure_scale);
}

// Thread space, dispatched indirectly (written by the populate pass) as
// (min(groups, RTGI_SHADE_DISPATCH_X_MAX), ceil(groups / RTGI_SHADE_DISPATCH_X_MAX), 1):
//   [0, ray list count):                   one thread per ray list entry. Diffuse rays resample with the ray as the
//                                          initial reservoir and write the estimate back into their ray_result entry;
//                                          specular entries exit.
//   [ray list count, + half res pixels):   one thread per half res pixel (row major). Geometry pixels WITHOUT a diffuse ray
//                                          resample from an empty reservoir and write rtgi_spatial_restir_fill, so every
//                                          pixel gets a fresh estimate every frame.
[shader("compute")]
[numthreads(RTGI_SPATIAL_RESTIR_X, 1, 1)]
func entry_spatial_restir(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    let push = rtgi_spatial_restir_push;
    const uint2 half_res_size = push.attach.globals.settings.render_target_size >> 1u;
    const uint ray_limit = min(push.attach.ray_counters->ray_list_count, rtgi_ray_list_limit(half_res_size, push.attach.globals.rtgi_settings));
    const uint thread_index = (gid.y * RTGI_SHADE_DISPATCH_X_MAX + gid.x) * RTGI_SPATIAL_RESTIR_X + gtid.x;

    uint2 pixel;
    uint sample_index;
    const bool has_own_ray = thread_index < ray_limit;
    if (has_own_ray)
    {
        const RtgiRayEntry entry = push.attach.ray_list[thread_index];
        pixel = uint2(entry.packed_xy & 0xFFFFu, entry.packed_xy >> 16u);
        sample_index = entry.sample_index;
        // A pixel's entries are [diffuse 0..n_d) then [specular 0..n_s): specular rays pass through untouched.
        if (sample_index >= push.attach.ray_count_image.get()[pixel])
        {
            return;
        }
    }
    else
    {
        const uint pixel_index = thread_index - ray_limit;
        if (pixel_index >= half_res_size.x * half_res_size.y)
        {
            return;
        }
        pixel = uint2(pixel_index % half_res_size.x, pixel_index / half_res_size.x);
        if (push.attach.ray_count_image.get()[pixel] != 0u)
        {
            return; // its rays resample themselves
        }
        sample_index = 0xFFFFu; // own random stream
    }
    const float depth = push.attach.view_cam_half_res_depth.get()[pixel];
    if (depth == 0.0f)
    {
        return;
    }

    const CameraInfo camera = push.attach.globals.view_camera;
    const float2 half_res_inv_render_target_size = push.attach.globals.settings.render_target_size_inv * 2.0f;
    RtgiSpatialRestirReceiver receiver;
    receiver.pixel = pixel;
    receiver.normal = uncompress_normal_octahedral_32(push.attach.view_cam_half_res_face_normals.get()[pixel]);
    receiver.ws_px_size = rtgi_half_res_pixel_width_ws(half_res_inv_render_target_size, camera.near_plane, depth);
    receiver.origin = rtgi_spatial_restir_ray_origin(camera, pixel, depth, receiver.normal, receiver.ws_px_size);
    receiver.has_own_ray = has_own_ray;
    receiver.packed_dir = 0u;
    receiver.reinhard = push.attach.globals.rtgi_settings.spatial_restir_reinhard != 0;
    const float exposure_scale = push.attach.globals.exposure * rcp(RTGI_RADIANCE_SCALE);

    RtgiSpatialRestirReservoir r = rtgi_spatial_restir_empty_reservoir(receiver.normal);
    RtgiRayResult own = RtgiRayResult(float3(0.0f, 0.0f, 0.0f), 0.0f, 0u);
    if (has_own_ray)
    {
        // Initial reservoir: the ray itself (shift 1, weight luminance(R)).
        own = push.attach.ray_result[thread_index];
        receiver.packed_dir = own.packed_dir;
        float3 own_contribution = own.radiance * exposure_scale;
        if (receiver.reinhard)
        {
            own_contribution = rtgi_spatial_restir_tonemap(own_contribution);
        }
        if (!all(isfinite(own_contribution)))
        {
            return;
        }
        rtgi_spatial_restir_add(r, own_contribution, uncompress_normal_octahedral_32(own.packed_dir), dot(own_contribution, RTGI_SPATIAL_RESTIR_LUMA), 1.0f);
    }

    const uint frame = push.attach.globals.rtgi_settings.animate_noise != 0 ? uint(push.attach.globals.trunk_flt_frame_index) : 0u;
    rand_seed(frame * 257u + pixel.x * 9629u + pixel.y * 10069u + sample_index * 1000003u + 0x2545F491u);
    rtgi_spatial_restir_gather(receiver, r);

    float3 estimate = rtgi_spatial_restir_estimate(r, receiver.reinhard, exposure_scale);
    if (has_own_ray)
    {
        if (!all(isfinite(estimate)))
        {
            return; // keeps the raw ray
        }
        push.attach.ray_result[thread_index] = RtgiRayResult(estimate, own.t, compress_normal_octahedral_32(r.selected_direction));
    }
    else
    {
        if (!all(isfinite(estimate)))
        {
            estimate = float3(0.0f, 0.0f, 0.0f);
        }
        // Exposed, f16 (see the populate pass), + mean ray shortness of the reconnected candidates.
        const float3 exposed = clamp(estimate * exposure_scale, 0.0f, 65000.0f);
        const float shortness = r.shortness_count > 0.0f ? r.shortness_sum * rcp(r.shortness_count) : 0.0f;
        push.attach.restir_fill.get()[pixel] = uint4(
            f32tof16(exposed.r) | (f32tof16(exposed.g) << 16u),
            f32tof16(exposed.b) | (f32tof16(shortness) << 16u),
            compress_normal_octahedral_32(r.selected_direction),
            0u);
    }
}

// == Ray integrate =================================================================================================

// Per half res pixel: diffuse = mean of its resampled rays (SH-Y + CoCg), or its own resampled estimate from
// rtgi_spatial_restir_fill when it shot no diffuse ray, so every geometry pixel carries fresh data of this frame. Specular =
// mean of its specular rays (rgb + hit distance); a pixel without specular rays COPIES the specular of a same surface pixel
// of its 2x2 screen quad, else of the same position of the horizontally paired quad (copy, never blend, as the pre filter).
// Thread -> pixel reswizzle as in the pre filter, so hardware quads are screen 2x2 blocks and lane ^ 8 is the quad two
// pixels to the side (wave size >= 16). No early outs: every lane takes part in the quad / wave reads.
[shader("compute")]
[numthreads(RTGI_RAY_INTEGRATE_X, RTGI_RAY_INTEGRATE_Y, 1)]
func entry_ray_integrate(uint2 gtid_raw : SV_GroupThreadID, uint2 gid : SV_GroupID)
{
    let push = rtgi_ray_integrate_push;
    let rtgi_settings = push.attach.globals.rtgi_settings;

    // Ray statistics: this pass runs after both trace paths, so the counters are final here (the pre filter does it otherwise).
    if (all(gid == uint2(0, 0)) && all(gtid_raw == uint2(0, 0)))
    {
        push.attach.globals.readback.rtgi_requested_diffuse_rays = push.attach.ray_counters->requested_diffuse_rays;
        push.attach.globals.readback.rtgi_requested_specular_rays = push.attach.ray_counters->requested_specular_rays;
        push.attach.globals.readback.rtgi_shot_diffuse_rays = push.attach.ray_counters->shot_diffuse_rays;
        push.attach.globals.readback.rtgi_shot_specular_rays = push.attach.ray_counters->shot_specular_rays;
    }

    const uint2 gtid = uint2(
        (gtid_raw.x & 4u) | ((gtid_raw.y & 1u) << 1u) | (gtid_raw.x & 1u),
        (gtid_raw.y & 6u) | ((gtid_raw.x & 2u) >> 1u));
    const uint2 dtid = gid * uint2(RTGI_RAY_INTEGRATE_X, RTGI_RAY_INTEGRATE_Y) + gtid;
    const bool in_bounds = all(dtid < push.size);
    const uint2 pixel = min(dtid, push.size - 1u);

    const float depth = push.attach.view_cam_half_res_depth.get()[pixel];
    const bool geometry = in_bounds && depth != 0.0f;
    const CameraInfo camera = push.attach.globals.view_camera;
    const float2 half_res_inv_render_target_size = push.attach.globals.settings.render_target_size_inv * 2.0f;
    const float ws_px_size = rtgi_half_res_pixel_width_ws(half_res_inv_render_target_size, camera.near_plane, depth);
    const float2 ndc = (float2(pixel * 2u) + 1.0f) * camera.inv_screen_size * 2.0f - 1.0f;
    const float3 world_position = geometry ? rtgi_half_res_depth_to_world_space(camera, ndc, depth) : float3(0.0f, 0.0f, 0.0f);
    const float3 face_normal = uncompress_normal_octahedral_32(push.attach.view_cam_half_res_face_normals.get()[pixel]);

    const uint ray_offset = push.attach.pixel_ray_alloc.get()[pixel];
    const uint diffuse_rays = geometry ? push.attach.ray_count_image.get()[pixel] : 0u;
    const uint specular_rays = geometry && rtgi_settings.specular_enabled != 0 ? push.attach.specular_ray_count_image.get()[pixel] : 0u;
    const float inv_exposure = push.attach.globals.inv_exposure;

    float4 diffuse = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float2 diffuse2 = float2(0.0f, 0.0f);
    float perceptual = linear_to_perceptual(0.0f, inv_exposure);
    float ao_guide = 1.0f;
    if (diffuse_rays > 0u)
    {
        const float inv_count = rcp(float(diffuse_rays));
        float3 mean_perceptual_rgb = float3(0.0f, 0.0f, 0.0f);
        for (uint s = 0u; s < diffuse_rays; ++s)
        {
            const RtgiRayResult res = push.attach.ray_result[ray_offset + s];
            float4 sh_y;
            float2 cocg;
            radiance_to_y_co_cg_sh(res.radiance, uncompress_normal_octahedral_32(res.packed_dir), sh_y, cocg);
            diffuse += sh_y * inv_count;
            diffuse2 += cocg * inv_count;
            mean_perceptual_rgb += linear_to_perceptual_rgb(res.radiance, inv_exposure) * inv_count;
        }
        perceptual = perceptual_radiance_from_rgb(mean_perceptual_rgb);
        ao_guide = 1.0f - sqrt(push.attach.perceptual_rgb_shortness.get()[pixel].a);
    }
    else if (geometry)
    {
        // Own resampled estimate of a pixel without diffuse rays (written by the spatial ReSTIR pass this frame).
        const uint4 fill = push.attach.restir_fill.get()[pixel];
        const float3 exposed = float3(f16tof32(fill.x & 0xFFFFu), f16tof32(fill.x >> 16u), f16tof32(fill.y & 0xFFFFu));
        const float3 radiance = exposed * (RTGI_RADIANCE_SCALE * inv_exposure);
        radiance_to_y_co_cg_sh(radiance, uncompress_normal_octahedral_32(fill.z), diffuse, diffuse2);
        perceptual = perceptual_radiance_from_rgb(linear_to_perceptual_rgb(radiance, inv_exposure));
        ao_guide = 1.0f - sqrt(saturate(f16tof32(fill.y >> 16u)));
    }

    float4 specular = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float3 mean_specular_perceptual_rgb = float3(0.0f, 0.0f, 0.0f);
    if (specular_rays > 0u)
    {
        const float inv_count = rcp(float(specular_rays));
        for (uint s = 0u; s < specular_rays; ++s)
        {
            const RtgiRayResult res = push.attach.ray_result[ray_offset + diffuse_rays + s];
            specular += float4(res.radiance, res.t) * inv_count;
            mean_specular_perceptual_rgb += linear_to_perceptual_rgb(res.radiance, inv_exposure) * inv_count;
        }
    }

    bool has_specular = specular_rays > 0u;
    const float rcp_ws_px_size = rcp(max(ws_px_size, 1e-8f));

    // === Specular 2x2 screen quad fill ===
    // cand[k] is quad position pi_self ^ k (k = 1: across x, 2: across y, 3: diagonal).
    {
        const float4 cand_specular[4]     = { specular, QuadReadAcrossX(specular), QuadReadAcrossY(specular), QuadReadAcrossDiagonal(specular) };
        const bool   cand_has_specular[4] = { has_specular, QuadReadAcrossX(has_specular), QuadReadAcrossY(has_specular), QuadReadAcrossDiagonal(has_specular) };
        const float3 cand_position[4] = { world_position, QuadReadAcrossX(world_position), QuadReadAcrossY(world_position), QuadReadAcrossDiagonal(world_position) };
        const float3 cand_normal[4]   = { face_normal, QuadReadAcrossX(face_normal), QuadReadAcrossY(face_normal), QuadReadAcrossDiagonal(face_normal) };

        if (geometry && !has_specular)
        {
            for (uint k = 1u; k < 4u; ++k)
            {
                if (!cand_has_specular[k])
                {
                    continue;
                }
                if (calc_similar_surface_weight(rcp_ws_px_size, world_position, face_normal, cand_position[k], cand_normal[k], 4.0f) <= 0.5f)
                {
                    continue;
                }
                specular = cand_specular[k];
                has_specular = true;
                break;
            }
        }
    }

    // === Specular horizontal quad pair fill (see rtgi_pre_filter.hlsl) ===
    {
        const uint pair_lane = WaveGetLaneIndex() ^ 8u;
        const float4 pair_specular     = WaveReadLaneAt(specular, pair_lane);
        const bool   pair_has_specular = WaveReadLaneAt(has_specular, pair_lane);
        const float3 pair_position     = WaveReadLaneAt(world_position, pair_lane);
        const float3 pair_normal       = WaveReadLaneAt(face_normal, pair_lane);
        if (geometry && !has_specular && pair_has_specular &&
            calc_similar_surface_weight(rcp_ws_px_size, world_position, face_normal, pair_position, pair_normal, 4.0f) > 0.5f)
        {
            specular = pair_specular;
        }
    }

    if (!in_bounds)
    {
        return;
    }
    push.attach.pre_filtered_diffuse_image.get()[dtid] = diffuse;
    push.attach.pre_filtered_diffuse2_image.get()[dtid] = diffuse2;
    push.attach.pre_filtered_specular_image.get()[dtid] = specular;
    push.attach.perceptual_radiance_image.get()[dtid] = perceptual;
    push.attach.ao_guide_image.get()[dtid] = ao_guide;

    RWTexture2D<float4> dbg = push.attach.debug_image.get();
    const float debug_alpha = 1.0f + push.attach.globals.settings.debug_visualization_blend;
    let debug_mode = push.attach.globals.settings.debug_draw_mode;
    if (debug_mode == DEBUG_DRAW_MODE_RTGI_DIFFUSE_AO_GUIDE)
    {
        write_debug_image(dbg, push.attach.globals.settings.debug_visualization_tile, dtid, float4(Heatmap(ao_guide), debug_alpha), 2);
    }
    else if (debug_mode == DEBUG_DRAW_MODE_RTGI_SPECULAR_HIT_DISTANCE)
    {
        const float3 color = geometry ? rtgi_hit_distance_debug_color(specular.a) : float3(0.0f, 0.0f, 0.0f);
        write_debug_image(dbg, push.attach.globals.settings.debug_visualization_tile, dtid, float4(color, debug_alpha), 2);
    }
    else if (debug_mode == DEBUG_DRAW_MODE_RTGI_DIFFUSE_PERCEPTUAL_MEAN)
    {
        write_debug_image(dbg, push.attach.globals.settings.debug_visualization_tile, dtid, float4(perceptual_radiance_colormap(perceptual, push.attach.globals.exposure), debug_alpha + 1.0f), 2);
    }
    else if (debug_mode == DEBUG_DRAW_MODE_RTGI_SPECULAR_PERCEPTUAL_MEAN)
    {
        const float specular_perceptual = specular_rays > 0u ? perceptual_radiance_from_rgb(mean_specular_perceptual_rgb) : linear_to_perceptual(0.0f, inv_exposure);
        write_debug_image(dbg, push.attach.globals.settings.debug_visualization_tile, dtid, float4(perceptual_radiance_colormap(specular_perceptual, push.attach.globals.exposure), debug_alpha + 1.0f), 2);
    }

#if RTGI_SPATIAL_RESTIR_DEBUG_SPIRAL
    // Debug panel, top left: the spiral taps of the screen center pixel this frame (its first ray, or its own resample when it
    // shot no diffuse ray), red on black, RTGI_SPATIAL_RESTIR_DEBUG_SPIRAL_ZOOM screen pixels per half res pixel.
    {
        const float radius = max(rtgi_settings.spatial_restir_radius, 0.0f);
        const int extent = int(ceil(radius)) + 1; // half res pixels from the center to the panel edge
        const int2 cell = int2(dtid * 2u) / RTGI_SPATIAL_RESTIR_DEBUG_SPIRAL_ZOOM - extent; // half res offset this pixel shows
        if (all(abs(cell) <= extent))
        {
            const uint2 center_pixel = push.size / 2u;
            const bool center_has_ray = push.attach.ray_count_image.get()[center_pixel] != 0u;
            const uint sample_index = center_has_ray ? 0u : 0xFFFFu;
            const uint frame = rtgi_settings.animate_noise != 0 ? uint(push.attach.globals.trunk_flt_frame_index) : 0u;
            rand_seed(frame * 257u + center_pixel.x * 9629u + center_pixel.y * 10069u + sample_index * 1000003u + 0x2545F491u);
            float rotation_sin;
            float rotation_cos;
            sincos(rand() * 6.28318531f, rotation_sin, rotation_cos); // same first draw as rtgi_spatial_restir_gather
            const float2x2 rotation = float2x2(rotation_cos, -rotation_sin, rotation_sin, rotation_cos);
            const uint taps = min((uint(max(rtgi_settings.spatial_restir_tap_count, 0)) + RTGI_SPATIAL_RESTIR_GROUP_SIZE - 1u) / RTGI_SPATIAL_RESTIR_GROUP_SIZE, uint(RTGI_SPATIAL_RESTIR_MAX_TAPS) / RTGI_SPATIAL_RESTIR_GROUP_SIZE) * RTGI_SPATIAL_RESTIR_GROUP_SIZE;
            const float spiral_scale = radius * (float(RTGI_SPATIAL_RESTIR_MAX_TAPS) * rcp(float(max(taps, 1u))));
            bool hit_tap = false;
            for (uint i = 0u; i < taps; ++i)
            {
                const float2 offset = mul(rotation, RTGI_SPATIAL_RESTIR_SPIRAL[i]) * spiral_scale;
                const int2 tap_cell = int2(floor(float2(center_pixel) + 0.5f + offset)) - int2(center_pixel);
                if (all(tap_cell == cell))
                {
                    hit_tap = true;
                }
            }
            write_debug_image(dbg, -1, dtid, float4(hit_tap ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 0.0f, 0.0f), 3.0f), 2);
        }
    }
#endif
}
