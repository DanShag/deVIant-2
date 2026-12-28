// 8bbcbda6008eaa37, compute: volumetric cloud / atmosphere ray march (class 2, 8x4 threads).
// Shares the unified Pascal-friendly low-VGPR march kernel in cloud_march_common.hlsli with
// sibling 776d835da5ffa646 while preserving 8bbcbda6's exact root-signature bindings:
// - b0 space0: ud[3] (12 dwords: ud[1].y table 1, ud[1].w group base, ud[2].x raw SRV shifts).
// - t0..t27 space2 bound; t28..t30 via t_tables (t252, table 1 entries 4, 6, 8).
// - u0..u9 space2 bound (u8 = radianceOut, u9 = clearOut).

cbuffer UserData : register(b0, space0) { uint4 ud[3]; };

RWTexture2D<float4> u8 : register(u8, space2);
RWTexture2D<float4> u9 : register(u9, space2);

#define CLOUD_TILE_CLASS_STRIDE 2u
#define CLOUD_BIAS_BITS         (ud[2].x)
#define CLOUD_T28               (cloud_table1_tex(4u))
#define CLOUD_T29               (cloud_table1_tex(6u))
#define CLOUD_T30               (cloud_table1_tex(8u))
#define CLOUD_WRITE_RADIANCE(px, val) do { u8[(px)] = (val); } while (false)
#define CLOUD_WRITE_CLEAR(px, val)    do { u9[(px)] = (val); } while (false)

Texture2D<float4> cloud_table1_tex(uint entry);

#include "cloud_march_common.hlsli"

Texture2D<float4> cloud_table1_tex(uint entry)
{
    uint slot = min(t_tables.Load(((ud[1].y >> 5u) + entry) << 2u), NULL_SLOT);
    Texture2D<float4> t = ResourceDescriptorHeap[slot];
    return t;
}
