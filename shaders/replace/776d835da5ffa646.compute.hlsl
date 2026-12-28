// 776d835da5ffa646, compute: CS_Gather_Classified_18 (class 18, 8x4 threads).
// Shares the unified Pascal-friendly low-VGPR march kernel in cloud_march_common.hlsli with
// sibling 8bbcbda6008eaa37 while preserving 776d835d's exact root-signature bindings:
// - b0 space0: ud[2] (8 dwords: ud[1].y table 1, ud[1].z raw SRV shifts, ud[1].w group base).
// - t0..t30 space2 bound.
// - u0..u7 space2 bound; u8/u9 via t_tables (t252, table 1 entries 16, 17).

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

Texture2D<float4> t28 : register(t28, space2);
Texture2D<float4> t29 : register(t29, space2);
Texture2D<float4> t30 : register(t30, space2);

#define CLOUD_TILE_CLASS_STRIDE 18u
#define CLOUD_BIAS_BITS         (ud[1].z)
#define CLOUD_T28               t28
#define CLOUD_T29               t29
#define CLOUD_T30               t30
#define CLOUD_WRITE_RADIANCE(px, val) \
    uint2 _cloud_out_slots = t_tables.Load2(((ud[1].y >> 5u) << 2u) + 64u); \
    RWTexture2D<float4> _cloud_rad = ResourceDescriptorHeap[min(_cloud_out_slots.x & 0x0fffffffu, NULL_SLOT)]; \
    _cloud_rad[(px)] = (val)
#define CLOUD_WRITE_CLEAR(px, val) \
    RWTexture2D<float4> _cloud_clr = ResourceDescriptorHeap[min(_cloud_out_slots.y & 0x0fffffffu, NULL_SLOT)]; \
    _cloud_clr[(px)] = (val)

#include "cloud_march_common.hlsli"
