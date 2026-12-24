#pragma once

// Octahedral mapping: normal compression, octahedral uv mapping and octahedral texel wrapping.

/// ===== From Shadertoy: https://www.shadertoy.com/view/llfcRl =====

uint packSnorm2x12(float2 v) 
{ 
    uint2 d = uint2(round(2047.5 + v*2047.5));
    return d.x|(d.y<<12u);
}

float2 unpackSnorm2x12(uint d) 
{
    return float2(uint2(d,d>>12)&4095u)/2047.5 - 1.0;
}

float msign( float v )
{
    return (v.x>=0.0) ? 1.0 : -1.0;
}

float2 msign2( float2 v )
{
    return float2( (v.x>=0.0) ? 1.0 : -1.0, 
                 (v.y>=0.0) ? 1.0 : -1.0 );
}

uint compress_normal_octahedral_24( in float3 nor )
{
    nor /= ( abs( nor.x ) + abs( nor.y ) + abs( nor.z ) );
    nor.xy = (nor.z >= 0.0) ? nor.xy : (1.0-abs(nor.yx))*msign2(nor.xy);
    return packSnorm2x12(nor.xy);
}

float3 uncompress_normal_octahedral_24( uint data )
{
    float2 v = unpackSnorm2x12(data);
    float3 nor = float3(v, 1.0 - abs(v.x) - abs(v.y));
    float t = max(-nor.z,0.0);
    nor.x += (nor.x>0.0)?-t:t;
    nor.y += (nor.y>0.0)?-t:t;
    return normalize( nor );
}

uint compress_normal_octahedral_32( in float3 nor )
{
    nor.xy /= ( abs( nor.x ) + abs( nor.y ) + abs( nor.z ) );
    nor.xy  = (nor.z >= 0.0) ? nor.xy : (1.0-abs(nor.yx))*msign2(nor.xy);
    uint2 d = uint2(round(32767.5 + nor.xy*32767.5));  
    return d.x|(d.y<<16u);
}

float3 uncompress_normal_octahedral_32( uint data )
{
    uint2 iv = uint2( data, data>>16u ) & 65535u;
    float2 v = float2(iv)/32767.5 - 1.0;
    float3 nor = float3(v, 1.0 - abs(v.x) - abs(v.y));
    float t = max(-nor.z,0.0);
    nor.x += (nor.x>0.0)?-t:t;
    nor.y += (nor.y>0.0)?-t:t;
    return normalize( nor );
}


float2 map_octahedral(float3 nor) {
    const float fac = 1.0f / (abs(nor.x) + abs(nor.y) + abs(nor.z));
    nor.x *= fac;
    nor.y *= fac;
    if (nor.z < 0.0f) {
        const float2 temp = nor.xy;
        nor.x = (1.0f - abs(temp.y)) * msign(temp.x);
        nor.y = (1.0f - abs(temp.x)) * msign(temp.y);
    }
    return float2(nor.x, nor.y) * 0.5f + 0.5f;
}

float3 unmap_octahedral(float2 v) {
    v = v * 2.0f - 1.0f;
    float3 nor = float3(v, 1.0f - abs(v.x) - abs(v.y)); // Rune Stubbe's version,
    float t = max(-nor.z, 0.0f);                        // much faster than original
    nor.x += (nor.x > 0.0f) ? -t : t;                   // implementation of this
    nor.y += (nor.y > 0.0f) ? -t : t;                   // technique
    return normalize(nor);
}

// Octahedral texel wrapping across the map edges: a texel just outside an edge is the mirrored texel on the other side.
func octahedral_texel_wrap(int2 index, int resolution) -> int2
{
    // Octahedral texel clamping is very strange..
    if (index.y >= resolution)
    {
        // Flip y on the edge of the texture
        index.y = (resolution-1) - (index.y-resolution);

        // Flip x on the middle of the texture.
        index.x = resolution - 1 - index.x;
    }
    
    if (index.y < 0)
    {
        // Flip y on the edge of the texture
        index.y = -index.y - 1;

        // Flip x on the middle of the texture.
        index.x = resolution - 1 - index.x;
    }

    if (index.x >= resolution)
    {
        // Flip x on the edge of the texture
        index.x = (resolution-1) - (index.x-resolution);

        // Flip y on the middle of the texture.
        index.y = resolution - 1 - index.y;
    }
    
    if (index.x < 0)
    {
        // Flip x on the edge of the texture
        index.x = -index.x - 1;

        // Flip y on the middle of the texture.
        index.y = resolution - 1 - index.y;
    }

    return index;
}
