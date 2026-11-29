#pragma once

#define DAXA_RAY_TRACING 1
#include <daxa/daxa.inl>
#include <daxa/utils/task_graph.inl>

#include "../../shader_shared/shared.inl"
#include "../../shader_shared/globals.inl"
#include "pgi_update.inl"
#include "../../shader_lib/pgi.hlsl"
#include "../../shader_lib/debug.glsl"
#include "../../shader_lib/misc.hlsl"
#include "../../shader_lib/transform.hlsl"

[[vk::push_constant]] PGIEvalScreenIrradiancePush enty_eval_screen_irradiance_push;

[shader("compute")]
[numthreads(PGI_EVAL_SCREEN_IRRADIANCE_XY, PGI_EVAL_SCREEN_IRRADIANCE_XY, 1)]
func enty_eval_screen_irradiance(uint2 dtid : SV_DispatchThreadID)
{
    let push = enty_eval_screen_irradiance_push;

    let clk_start = clockARB();

    if (any(dtid >= push.irradiance_image_size))
    {
        return;
    }

    const bool is_center_pixel = all(dtid == push.irradiance_image_size/2);
    if (is_center_pixel)
    {
        debug_pixel = true;
    }

    rand_seed(asuint(dtid.x + dtid.y * 13136.1235f) * push.attach.globals.frame_index);

    float depth = push.attach.main_cam_depth.get()[dtid];
    float3 face_normal = uncompress_normal_octahedral_32(push.attach.main_cam_face_normals.get()[dtid]);
    float3 detail_normal = uncompress_normal_octahedral_32(push.attach.main_cam_detail_normals.get()[dtid]);

    let camera = &push.attach.globals.main_camera;
    float3 ws_position = pixel_index_to_world_space(*camera, dtid, depth);
    float3 primary_ray = normalize(ws_position - camera.position);

    PGISampleInfo pgi_sample_info = PGISampleInfo();
    float3 pgi_indirect_irradiance = pgi_sample_probe_volume(
        push.attach.globals, &push.attach.globals.pgi_settings, pgi_sample_info,
        ws_position, camera.position, detail_normal, face_normal, 
        push.attach.probe_color.get(), push.attach.probe_visibility.get(), push.attach.probe_info.get(), push.attach.probe_requests.get_formatted()
    );

    push.attach.irradiance_depth.get()[dtid] = float4(pgi_indirect_irradiance, depth);

    if (push.attach.globals.settings.debug_draw_mode == DEBUG_DRAW_MODE_PGI_EVAL_CLOCKS)
    {
        let clk_end = clockARB();
        const uint clocks = uint(clk_end - clk_start);
        write_debug_image(push.attach.debug_image.get(), push.attach.globals.settings.debug_visualization_tile, dtid, float4(Heatmap(clocks * 0.0001f * push.attach.globals.settings.debug_visualization_scale), 1.0f + push.attach.globals.settings.debug_visualization_blend), 1);
    }
}
