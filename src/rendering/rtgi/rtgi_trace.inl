#pragma once

#define DAXA_RAY_TRACING 1

#include <daxa/daxa.inl>
#include <daxa/utils/task_graph.inl>

#include "../../shader_shared/shared.inl"
#include "../../shader_shared/globals.inl"
#include "../../shader_shared/geometry.inl"
#include "../../shader_shared/scene.inl"
#include "../../shader_shared/raytracing.inl"

DAXA_DECL_RAY_TRACING_TASK_HEAD_BEGIN(RtgiTraceH)
DAXA_TH_BUFFER_PTR(READ_WRITE_CONCURRENT, daxa_RWBufferPtr(RenderGlobalData), globals)
DAXA_TH_IMAGE_TYPED(READ_WRITE_CONCURRENT, daxa::RWTexture2DId<daxa_f32vec4>, debug_image)
DAXA_TH_IMAGE_TYPED(WRITE, daxa::RWTexture2DId<daxa_f32vec4>, perceptual_rgb_shortness)
DAXA_TH_IMAGE_TYPED(READ_WRITE, daxa::RWTexture2DId<daxa_u32>, ray_count_image)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DId<daxa_u32>, rtgi_sample_count)
DAXA_TH_BUFFER_PTR(READ_WRITE, daxa_RWBufferPtr(RtgiRayCounters), ray_counters)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(RtgiRayEntry), ray_list)
DAXA_TH_BUFFER_PTR(READ_WRITE_CONCURRENT, daxa_RWBufferPtr(RtgiRayResult), ray_result)
DAXA_TH_IMAGE_TYPED(WRITE, daxa::RWTexture2DIndex<daxa_u32>, pixel_ray_alloc)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DId<daxa_f32>, view_cam_half_res_depth)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DId<daxa_u32>, view_cam_half_res_face_normals)
// Pioneer guide direction, gated by rtgi_settings.pioneer_guiding_enabled. Written by the pioneer
// raygen (ray_gen_pioneer, sparse grid) and rtgi_guide_resample.hlsl (full half-res,
// spatial RIS over the pioneer grid). See rtgi_guide_resample.inl.
// .xyz = the pioneer ray's actual hit position (world space), .w = direction-independent brightness Y
// at that hit (Lambertian exitant radiance is the same in every exit direction, so no direction is
// baked in here) -- a reconnection payload, not a baked SH-Y lobe. Every stage downstream reuses (X, Y)
// as-is; only rtgi_fetch_ray_guide (trace) ever turns it into a real direction, computed fresh relative to
// whichever half-res pixel actually consumes it as a guide. See rtgi_guide_resample.hlsl.
DAXA_TH_IMAGE_TYPED(WRITE, daxa::RWTexture2DId<daxa_f32vec4>, pioneer_hit_y)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(MeshletInstancesBufferHead), meshlet_instances)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(MeshInstancesBufferHead), mesh_instances)
DAXA_TH_IMAGE_ID(SAMPLE, REGULAR_2D, sky)
DAXA_TH_IMAGE_ID(SAMPLE, REGULAR_2D, sky_transmittance)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DArrayIndex<daxa_u32vec4>, light_mask_volume)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DArrayIndex<daxa_f32vec4>, pgi_color)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DArrayIndex<daxa_f32vec2>, pgi_visibility)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DArrayIndex<daxa_f32vec4>, pgi_info)
DAXA_TH_IMAGE_TYPED(READ_WRITE, daxa::RWTexture2DArrayIndex<daxa_u32>, pgi_requests)
DAXA_TH_TLAS_PTR(READ, tlas)
// VSM:
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(VSMGlobals), vsm_globals)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(VSMPointLight), vsm_point_lights)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(VSMSpotLight), vsm_spot_lights)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DId<daxa_f32>, vsm_memory_block)
DAXA_TH_IMAGE_TYPED_MIP_ARRAY(READ, daxa::RWTexture2DArrayId<daxa_u32>, vsm_point_spot_page_table, 8)
// Pioneer-resolution guide picks (vertical resample output: hit position + brightness), read by the stochastic
// guide fetch (rtgi_settings.guide_stochastic_fetch). Unused by the pioneer trace itself.
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_f32vec4>, pioneer_guide_hit_y)
// Split trace / shade only (repacked ray-list trace, null for the pioneer / classic trace): per ray hit record, the sharp / coarse
// shade lists and their counters + indirect dispatches. See RtgiShadeCounters.
DAXA_TH_BUFFER_PTR(READ_WRITE, daxa_RWBufferPtr(RtgiRayHit), ray_hits)
DAXA_TH_BUFFER_PTR(READ_WRITE, daxa_RWBufferPtr(daxa_u32), shade_list)
DAXA_TH_BUFFER_PTR(READ_WRITE, daxa_RWBufferPtr(RtgiShadeCounters), shade_counters)
DAXA_DECL_TASK_HEAD_END

struct RtgiTracePush
{
    daxa_BufferPtr(RtgiTraceH::AttachmentShaderBlob) attach;
    daxa::b32 debug_primary_trace;
};

#if DAXA_SHADER
// Shared by the ray generation / any hit shaders (rtgi_trace.hlsl) and the closest hit / miss shaders of the shading
// pipelines (rtgi_shade.hlsl).

[[vk::push_constant]] RtgiTracePush rtgi_trace_push;

// Payload of the shading pipelines ("Trace RTGI", "Trace RTGI Pioneer").
struct RtgiRayPayload
{
    float3 color;
    float t;
};
#endif // #if DAXA_SHADER
