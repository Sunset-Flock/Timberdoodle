#pragma once

#include "../timberdoodle.hpp"
#include "../shader_shared/globals.inl"

using namespace tido::types;

// The values are the indices of the UI combos and the GI_DIFFUSE_* / GI_SPECULAR_* the shaders see.
enum struct DiffuseGIQuality : i32
{
    FLAT = GI_DIFFUSE_FLAT,
    PROBES = GI_DIFFUSE_PROBES,
    RAYTRACED = GI_DIFFUSE_RAYTRACED,
};

enum struct SpecularGIQuality : i32
{
    OFF = GI_SPECULAR_OFF,
    FLAT = GI_SPECULAR_FLAT,
    PROBES = GI_SPECULAR_PROBES,
};

// The graphics quality picked by the user (UI: Renderer Settings -> Graphics Quality).
// The enable switches of the render systems are derived from it in graphics_quality_apply, they are never set anywhere else.
struct GraphicsQuality
{
    DiffuseGIQuality diffuse_gi = DiffuseGIQuality::RAYTRACED;
    SpecularGIQuality specular_gi = SpecularGIQuality::PROBES;
};

// THE derivation of which systems run for which graphics quality. Called every frame before the settings are resolved and the graph is recorded.
inline void graphics_quality_apply(GraphicsQuality const & quality, RenderGlobalData & render_data)
{
    bool const diffuse_pgi = quality.diffuse_gi == DiffuseGIQuality::PROBES;
    bool const diffuse_rtgi = quality.diffuse_gi == DiffuseGIQuality::RAYTRACED;
    bool const specular_pgi = quality.specular_gi == SpecularGIQuality::PROBES;

    // shade_opaque picks its indirect diffuse and specular by these. Flat = the sky ibl, specular off = no indirect specular, no GI system runs for them.
    render_data.settings.diffuse_gi = static_cast<i32>(quality.diffuse_gi);
    render_data.settings.specular_gi = static_cast<i32>(quality.specular_gi);
    // RTGI: ray traced per pixel diffuse.
    render_data.rtgi_settings.enabled = diffuse_rtgi;
    // PGI:
    // - diffuse PGI: the probe irradiance shades the screen (screen irradiance pass, runs only for diffuse PGI).
    // - diffuse RTGI: the RTGI ray hits are shaded with the probes (coarse hits, misses into the probe radiance).
    // - specular PGI: shade_opaque samples the probe radiance in the reflection direction.
    render_data.pgi_settings.enabled = diffuse_pgi || diffuse_rtgi || specular_pgi;
}
