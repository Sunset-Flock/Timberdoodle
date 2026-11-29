#pragma once

#define DAXA_RAY_TRACING 1

#include <daxa/daxa.inl>
#include <daxa/utils/task_graph.inl>

#include "../../shader_shared/shared.inl"
#include "../../shader_shared/globals.inl"
#include "../../shader_shared/geometry.inl"
#include "../../shader_shared/scene.inl"
#include "../../shader_shared/raytracing.inl"
#include "../../shader_shared/rtgi.inl"

// Spatial ReSTIR mode (RtgiSettings::spatial_restir_enabled, repacked ray dispatch only), between the trace (blend rays)
// and the pre filter -> pre blur (spatial_restir_prefilter on) or, off, instead of both (rtgi_spatial_restir.hlsl):
//   entry_spatial_restir_populate: QUARTER res (half of half res). Every texel takes the first diffuse ray of one half
//       res pixel of its 2x2 block (rotating pick among the pixels that shot one) and stores it as a reuse candidate
//       (rtgi_spatial_restir_hit + rtgi_spatial_restir_ray). Also writes the indirect dispatch of the next pass.
//   entry_spatial_restir: ONE THREAD PER DIFFUSE RAY of the ray list. Spatial only ReSTIR GI, everything in registers
//       (no reservoir textures): the ray is the initial reservoir, candidates from a stochastic spiral over the quarter
//       res candidates are reconnected to the ray's pixel and resampled. Writes the resampled estimate back into the
//       ray's ray_result entry (radiance + direction).
//   entry_ray_integrate: half res, merges each pixel's rays (diffuse SH + CoCg, specular mean) into the pre filter
//       outputs the temporal accumulation reads; pixels without rays copy a same surface neighbor of their 2x2 quad.

#define RTGI_SPATIAL_RESTIR_POPULATE_X 8
#define RTGI_SPATIAL_RESTIR_POPULATE_Y 8
#define RTGI_SPATIAL_RESTIR_X 64
#define RTGI_RAY_INTEGRATE_X 8
#define RTGI_RAY_INTEGRATE_Y 8

DAXA_DECL_COMPUTE_TASK_HEAD_BEGIN(RtgiSpatialRestirPopulateH)
DAXA_TH_BUFFER_PTR(READ_WRITE_CONCURRENT, daxa_RWBufferPtr(RenderGlobalData), globals)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(RtgiRayCounters), ray_counters)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(RtgiRayResult), ray_result)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(RtgiRayHit), ray_hits)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(MeshInstancesBufferHead), mesh_instances)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_u32>, pixel_ray_alloc)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_u32>, ray_count_image)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_f32>, view_cam_half_res_depth)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_u32>, view_cam_half_res_face_normals)
// Candidate per quarter res texel. hit: .xyz = hit position, .w = distance ray origin -> hit. miss: .xyz = ray origin, .w = -1.
// No candidate: .w = -2.
DAXA_TH_IMAGE_TYPED(WRITE, daxa::RWTexture2DIndex<daxa_f32vec4>, restir_hit)
// .x = f16 r | f16 g, .y = f16 b | 8:8 octahedral hit face normal (facing the ray origin) << 16, .z = octahedral face normal of
// the source pixel, .w = octahedral ray direction. Radiance is exposed (x exposure / RTGI_RADIANCE_SCALE) so it fits f16.
DAXA_TH_IMAGE_TYPED(WRITE, daxa::RWTexture2DIndex<daxa_u32vec4>, restir_ray)
DAXA_TH_BUFFER_PTR(WRITE, daxa_RWBufferPtr(DispatchIndirectStruct), restir_dispatch)
DAXA_DECL_TASK_HEAD_END

struct RtgiSpatialRestirPopulatePush
{
    daxa_BufferPtr(RtgiSpatialRestirPopulateH::AttachmentShaderBlob) attach;
    daxa_u32vec2 size; // quarter res
};

DAXA_DECL_COMPUTE_TASK_HEAD_BEGIN(RtgiSpatialRestirH)
DAXA_TH_BUFFER_PTR(READ_WRITE_CONCURRENT, daxa_RWBufferPtr(RenderGlobalData), globals)
DAXA_TH_BUFFER_PTR(READ | INDIRECT_COMMAND_READ, daxa_BufferPtr(DispatchIndirectStruct), restir_dispatch)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(RtgiRayCounters), ray_counters)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(RtgiRayEntry), ray_list)
DAXA_TH_BUFFER_PTR(READ_WRITE, daxa_RWBufferPtr(RtgiRayResult), ray_result)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_u32>, ray_count_image)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_f32>, view_cam_half_res_depth)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_u32>, view_cam_half_res_face_normals)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_f32vec4>, restir_hit)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_u32vec4>, restir_ray)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(MeshInstancesBufferHead), mesh_instances)
DAXA_TH_TLAS_PTR(READ, tlas)
// Half res, geometry pixels WITHOUT diffuse rays: own resampled estimate. .x = f16 r | f16 g, .y = f16 b | f16 mean ray shortness,
// .z = octahedral direction. Radiance exposed like restir_ray.
DAXA_TH_IMAGE_TYPED(WRITE, daxa::RWTexture2DIndex<daxa_u32vec4>, restir_fill)
DAXA_DECL_TASK_HEAD_END

struct RtgiSpatialRestirPush
{
    daxa_BufferPtr(RtgiSpatialRestirH::AttachmentShaderBlob) attach;
    daxa_u32vec2 size; // quarter res (candidate images)
};

DAXA_DECL_COMPUTE_TASK_HEAD_BEGIN(RtgiRayIntegrateH)
DAXA_TH_BUFFER_PTR(READ_WRITE_CONCURRENT, daxa_RWBufferPtr(RenderGlobalData), globals)
DAXA_TH_IMAGE_TYPED(READ_WRITE_CONCURRENT, daxa::RWTexture2DId<daxa_f32vec4>, debug_image)
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(RtgiRayCounters), ray_counters) // statistics -> general readback
DAXA_TH_BUFFER_PTR(READ, daxa_BufferPtr(RtgiRayResult), ray_result)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_u32>, pixel_ray_alloc)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_u32>, ray_count_image)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_u32>, specular_ray_count_image)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_f32>, view_cam_half_res_depth)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_u32>, view_cam_half_res_face_normals)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_f32vec4>, perceptual_rgb_shortness) // .a = mean ray shortness (blend rays)
DAXA_TH_IMAGE_TYPED(SAMPLE, daxa::Texture2DIndex<daxa_u32vec4>, restir_fill)
DAXA_TH_IMAGE_TYPED(WRITE, daxa::RWTexture2DIndex<daxa_f32vec4>, pre_filtered_diffuse_image)
DAXA_TH_IMAGE_TYPED(WRITE, daxa::RWTexture2DIndex<daxa_f32vec2>, pre_filtered_diffuse2_image)
DAXA_TH_IMAGE_TYPED(WRITE, daxa::RWTexture2DIndex<daxa_f32vec4>, pre_filtered_specular_image)
DAXA_TH_IMAGE_TYPED(WRITE, daxa::RWTexture2DIndex<daxa_f32>, perceptual_radiance_image)
DAXA_TH_IMAGE_TYPED(WRITE, daxa::RWTexture2DIndex<daxa_f32>, ao_guide_image)
DAXA_DECL_TASK_HEAD_END

struct RtgiRayIntegratePush
{
    daxa_BufferPtr(RtgiRayIntegrateH::AttachmentShaderBlob) attach;
    daxa_u32vec2 size;
};
