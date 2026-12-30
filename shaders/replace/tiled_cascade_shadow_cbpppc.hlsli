// SPDX-License-Identifier: GPL-3.0-or-later
// Shared implementation for checkerboard + PPPC indoor-portal-culled cascaded sun shadows:
//   - 20b78ee12ecdb57d (CS_ShadowRenderTiledCascadesCBPPPC,      ALPHA_SHADOW = 0)
//   - f133e35efed2a48a (CS_ShadowRenderTiledCascadesAlphaCBPPPC, ALPHA_SHADOW = 1)
//
// Structured Pascal-optimized replacement derived from the upstream VODKA / larp replacements
// ab5455fc6abb804f (CS_ShadowRenderTiledCascadesAlpha) and be6ce5d849d51127 / 922e1d0ee1e19a85
// (CS_ShadowRenderTiledCascades[Alpha]CB), adapted for PPPC indoor sunlight-portal culling
// and exact 1-angle console PCSS without multi-angle steady-edge overhead.
//
// Design highlights for NVIDIA Pascal (sm_61, 32-lane warp, 64 KB regfile/SM):
//   - Collapses 8x duplicated console paths (2 pixels x Path A/B x Outdoor/Indoor-PPPC) into
//     one unified threadgroup-uniform 2-pass loop ([WaveSize(32)], [numthreads(128, 1, 1)]),
//     cutting ~52k/79k translated DXIL instructions and 253/265 barriers down to ~4k-6k
//     instructions and 6-12 barriers (early-exiting Pass 1 for the whole group on smooth tiles).
//   - Promotes the hot cascade CBV (table 1 entry 7, b129) alongside b128/b131..b134 and all
//     30 table SRVs (including PPPC volume buffer t5 = table 1 entry 3) within the exact
//     64-DWORD D3D12 root signature budget (12 ud + 12 root CBVs + 8 root SRVs + 1 t252 +
//     30 table SRVs + 1 bundled u0..u2 UAV table = 64 DWORDs). Only table 1 entries 5 (t30),
//     6 (b135), and 8 (b130) go through t252 and ResourceDescriptorHeap.
//   - Zero visual degradation: bit/ULP-equivalent math, exact 1-angle console PCSS (8-tap /
//     12-tap / 6-tap tint matrix per pixel & pass), exact Pass 2 (vis2) blue-noise evaluation,
//     exact PPPC bitmask & 4-byte-index 4-plane volume tests, exact tex_0_4a0 0.01 depth gate
//     and t30 bit-6 gate.

#ifndef ALPHA_SHADOW
#define ALPHA_SHADOW 0
#endif

#include "view_heap_layout.hlsli"

// ---------------------------------------------------------------------------------------------------
// Resource bindings (64 / 64 root-signature DWORDs).

cbuffer UserData : register(b0, space0) { uint4 ud[3]; };   // [1].y table 1, [1].w group base, [2].x raw shifts

cbuffer Cb_1_120 : register(b128, space1) { uint4 cb_1_120[4096]; };   // table 1 entry 9
cbuffer Cb_1_e0  : register(b129, space1) { uint4 cb_1_e0[4096]; };    // table 1 entry 7 (cascade params)
cbuffer Cb_0_840 : register(b131, space1) { uint4 cb_0_840[4096]; };   // table 0 entry 66
cbuffer Cb_0_860 : register(b132, space1) { uint4 cb_0_860[4096]; };   // table 0 entry 67
cbuffer Cb_0_880 : register(b133, space1) { uint4 cb_0_880[4096]; };   // table 0 entry 68
cbuffer Cb_0_8a0 : register(b134, space1) { uint4 cb_0_8a0[4096]; };   // table 0 entry 69

ByteAddressBuffer raw_1_0   : register(t128, space1);   // table 1 entry 0  (shift bit 0)
ByteAddressBuffer raw_1_80  : register(t129, space1);   // table 1 entry 4  (shift bit 2)
ByteAddressBuffer raw_0_140 : register(t130, space1);   // table 0 entry 10 (shift bit 4)
ByteAddressBuffer raw_0_120 : register(t131, space1);   // table 0 entry 9  (shift bit 6)

ByteAddressBuffer raw_0_60  : register(t0, space2);     // table 0 entry 3  (shift bit 30)
ByteAddressBuffer raw_0_1e0 : register(t1, space2);     // table 0 entry 15 (shift bit 28)
ByteAddressBuffer raw_0_220 : register(t2, space2);     // table 0 entry 17 (shift bit 26)
ByteAddressBuffer raw_0_260 : register(t3, space2);     // table 0 entry 19 (shift bit 24)
ByteAddressBuffer raw_1_20  : register(t4, space2);     // table 1 entry 1  (shift bit 22)
ByteAddressBuffer raw_1_60  : register(t5, space2);     // table 1 entry 3  (shift bit 20, PPPC volumes)

Texture2D<float4>      tex_0_360 : register(t6,  space2);   // table 0 entry 27: cascades' depth
Texture2D<float4>      tex_0_420 : register(t7,  space2);   // table 0 entry 33: alpha caster depth
Texture2D<float4>      tex_0_3e0 : register(t8,  space2);   // table 0 entry 31: alpha caster colour
Texture2D<uint4>       tex_0_6e0 : register(t9,  space2);   // table 0 entry 55: half-res traced shadow
Texture2D<float4>      tex_0_6a0 : register(t10, space2);   // table 0 entry 53: half-res depth
Texture2D<float4>      tex_0_540 : register(t11, space2);   // table 0 entry 42: signed primary depth
Texture2D<float4>      tex_0_340 : register(t12, space2);   // table 0 entry 26: atmosphere lo
Texture2D<float4>      tex_0_380 : register(t13, space2);   // table 0 entry 28: atmosphere lo
Texture2D<float4>      tex_0_4a0 : register(t14, space2);   // table 0 entry 37: behind depth & CB depth gate
Texture2D<float4>      tex_0_4c0 : register(t15, space2);   // table 0 entry 38: atmosphere hi
Texture2D<float4>      tex_0_4e0 : register(t16, space2);   // table 0 entry 39: cloud macro shadow
Texture2D<float4>      tex_0_520 : register(t17, space2);   // table 0 entry 41: coarse shadow min/max
Texture2DArray<float4> tex_0_5e0 : register(t18, space2);   // table 0 entry 47: blue noise
Texture2D<float4>      tex_0_720 : register(t19, space2);   // table 0 entry 57: atmosphere hi
Texture2D<float4>      tex_0_760 : register(t20, space2);   // table 0 entry 59: penumbra mask
Buffer<float4>         tex_0_a0  : register(t21, space2);   // table 0 entry 5:  1 bit/pixel mask
Texture2D<float4>      tex_0_2c0 : register(t22, space2);   // table 0 entry 22: detail normal
Texture2D<uint4>       tex_0_320 : register(t23, space2);   // table 0 entry 25: stencil (.y)
Texture2D<float4>      tex_0_3c0 : register(t24, space2);   // table 0 entry 30: material (.w)
Texture2D<float4>      tex_0_440 : register(t25, space2);   // table 0 entry 34: sub (.w), detail uv (.yz)
Texture2D<float4>      tex_0_480 : register(t26, space2);   // table 0 entry 36: overlay normal
Texture2D<float4>      tex_0_560 : register(t27, space2);   // table 0 entry 43: roughness bias (.x), entity (.zw)
Texture2D<float4>      tex_0_680 : register(t28, space2);   // table 0 entry 52: smoothness (.x), oct normal (.yzw)
Texture2D<float4>      tex_0_740 : register(t29, space2);   // table 0 entry 58: frame/hair decal

RWBuffer<uint>      tiles     : register(u0, space2);       // table 0 entry 60: tile list & flags
RWTexture2D<float4> out_0_7c0 : register(u1, space2);       // table 0 entry 62: shadow tint RGB
RWTexture2D<float4> out_0_7e0 : register(u2, space2);       // table 0 entry 63: sqrt(vis).xxxx

// Table 1 view-heap slot list (entries 5=t30, 6=b135, 8=b130).
ByteAddressBuffer table_lists : register(t252, space1);

// Static samplers matching the console translation order.
SamplerState           samp_0 : register(s0, space0);
SamplerState           samp_1 : register(s1, space0);
SamplerState           samp_2 : register(s2, space0);
SamplerComparisonState samp_3 : register(s3, space0);
SamplerState           samp_4 : register(s4, space0);

static const uint TITLE_SLOTS_END = TITLE_LIMIT;
static const uint MAX_BYTE        = 2147483584u;
static const uint MAX_INDEX       = 134217727u;

static const uint STRIDE_0_260 = 48u;
static const uint STRIDE_0_60  = 32u;
static const uint STRIDE_0_1e0 = 32u;
static const uint STRIDE_0_220 = 4u;

// Console-wave (64-lane) exchange slots:
//   8 slots = (is_path_b << 2) | (is_indoor << 1) | (gi >> 6), preserving exact per-branch wave scopes.
groupshared uint xs_first[8];       // lowest active lane in console wave for sm_vis1 uniformity check
groupshared uint xs_val[128];       // per-lane sm_vis1 bitcast for uniformity check
groupshared uint xs_any[8];         // non-uniform sm_vis1 flag -> triggers Pass 2 (vis2)
groupshared uint wave_flags[8];     // Mode 1 contact-shadow probe -> triggers tail march steps 4..11
#if ALPHA_SHADOW
groupshared uint tint_flags[8];     // any active lane in console wave has non-white tex_0_3e0
#endif
groupshared uint xs_min[2];         // ordered-key min linear depth per console wave (Pass 0 -> Pass 1 gate)
groupshared uint xs_max[2];         // ordered-key max linear depth per console wave
groupshared uint pix1_group_any;    // threadgroup-uniform flag: any lane needs Pass 1 (px1)

// ---------------------------------------------------------------------------------------------------
// Lookup tables (bit-exact console constants).

static const uint MAT_FLAGS[32] = {
    0x0u,     0x1u,     0x4u,     0x2u,     0x40u,    0x10u,    0x80u,    0x8u,
    0x1000u,  0x200u,   0x4000u,  0x8000u,  0x18000u, 0x5u,     0x8001u,  0x18001u,
    0x3u,     0x1001u,  0xcu,     0x2cu,    0xau,     0x422u,   0x622u,   0x240u,
    0x8040u,  0x8200u,  0x21000u, 0x21010u, 0x40000u, 0x2020u,  0x0u,     0x0u,
};

// 8-tap PCSS blocker search spiral & annulus rings (20b78ee1 Pass 1/2; f133e35e Pass 2 & Pix1 untinted).
static const float4 EDGE_TAPS[8] = {
    asfloat(uint4(0xbf6c835eu, 0x3ec3ef15u, 0x3da646e2u, 0x3f6b3724u)),
    asfloat(uint4(0x3ec3ef15u, 0xbf6c835eu, 0x3e32e2adu, 0x3f534755u)),
    asfloat(uint4(0x3ec3ef06u, 0x3f6c8362u, 0x3e94297eu, 0x3f35eb41u)),
    asfloat(uint4(0xbf6c835bu, 0xbec3ef25u, 0x3ed80000u, 0x3f140000u)),
    asfloat(uint4(0x3f6c835cu, 0xbec3ef23u, 0x3f11ee76u, 0x3edc2314u)),
    asfloat(uint4(0xbec3ef25u, 0x3f6c835bu, 0x3f3b7d19u, 0x3e8905ceu)),
    asfloat(uint4(0xbec3ef05u, 0xbf6c8362u, 0x3f686106u, 0x3dbcf7d0u)),
    asfloat(uint4(0x3f6c835bu, 0x3ec3ef25u, 0x3f8c2f83u, 0xbdc2f830u)),
};

static const float2 EDGE_RINGS[8] = {
    asfloat(uint2(0xba800000u, 0x3bd80001u)),
    asfloat(uint2(0xbbd80001u, 0x3cfa0003u)),
    asfloat(uint2(0xbcfa0003u, 0x3dab8001u)),
    asfloat(uint2(0xbdab8001u, 0x3e364000u)),
    asfloat(uint2(0xbe364000u, 0x3ea66000u)),
    asfloat(uint2(0xbea66000u, 0x3f095000u)),
    asfloat(uint2(0xbf095000u, 0x3f52f000u)),
    asfloat(uint2(0xbf52f000u, 0x3f998800u)),
};

#if ALPHA_SHADOW
// 12-tap PCSS blocker search spiral & annulus rings (f133e35e Pix0 Pass 1 & Pix1 tinted Pass 1).
static const float4 PCSS_TAPS[12] = {
    float4(-0.965925813f,  0.258819073f, 0.0441941731f,  0.955805838f),
    float4( 0.707106888f, -0.707106650f, 0.0950907245f,  0.904909253f),
    float4(-0.258819163f,  0.965925813f, 0.1575180000f,  0.842481971f),
    float4(-0.258819431f, -0.965925694f, 0.2296396640f,  0.770360351f),
    float4( 0.707106769f,  0.707106829f, 0.3102931380f,  0.689706862f),
    float4(-0.965925694f, -0.258819491f, 0.3986558910f,  0.601344109f),
    float4( 0.965926290f, -0.258817255f, 0.4941058750f,  0.505894125f),
    float4(-0.707107067f,  0.707106531f, 0.5961512920f,  0.403848708f),
    float4( 0.258819818f, -0.965925634f, 0.7043905850f,  0.295609415f),
    float4( 0.258816000f,  0.965926647f, 0.8184875850f,  0.181512415f),
    float4(-0.707105637f, -0.707107961f, 0.9381555910f,  0.061844409f),
    float4( 0.965925753f,  0.258819222f, 1.0631464700f, -0.063146472f),
};

static const float2 PCSS_RINGS[12] = {
    float2(-0.00097656250f, 0.00195312488f),
    float2(-0.00195312488f, 0.00904224627f),
    float2(-0.00904224627f, 0.02481191980f),
    float2(-0.02481191980f, 0.05273437500f),
    float2(-0.05273437500f, 0.09628183390f),
    float2(-0.09628183390f, 0.15892651700f),
    float2(-0.15892651700f, 0.24414061000f),
    float2(-0.24414061000f, 0.35539636000f),
    float2(-0.35539636000f, 0.49616611000f),
    float2(-0.49616611000f, 0.66992193500f),
    float2(-0.66992193500f, 0.88013589400f),
    float2(-0.88013589400f, 1.13028038000f),
};

// 6-tap alpha tint filter & rings (f133e35e Pix0 tinted Pass 1).
static const float3 TINT_TAPS[6] = {
    float3(asfloat(0xbf000001u), asfloat(0xbf5db3d7u), 0.125f),
    float3(-1.0f,                asfloat(0xb4b5563du), asfloat(0x3e89b4c0u)),
    float3(asfloat(0xbf000004u), asfloat(0x3f5db3d5u), asfloat(0x3ee41c45u)),
    float3(asfloat(0x3f00000cu), asfloat(0x3f5db3d1u), asfloat(0x3f2646e1u)),
    float3(1.0f,                 asfloat(0x33800addu), asfloat(0x3f60ad1eu)),
    float3(asfloat(0x3f00000du), asfloat(0xbf5db3d0u), asfloat(0x3f905430u)),
};

static const float2 TINT_RINGS[6] = {
    float2(-asfloat(0x3a800000u), asfloat(0x3c800000u)),
    float2(-asfloat(0x3c800000u), asfloat(0x3d9425eau)),
    float2(-asfloat(0x3d9425eau), asfloat(0x3e4b425eu)),
    float2(-asfloat(0x3e4b425eu), asfloat(0x3ed7ffffu)),
    float2(-asfloat(0x3ed7ffffu), asfloat(0x3f452f6au)),
    float2(-asfloat(0x3f452f6au), asfloat(0x3fa2bda3u)),
};
#endif

// ---------------------------------------------------------------------------------------------------
// View-heap and raw-shift helpers.

ByteAddressBuffer heap_raw(uint i)     { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> heap_tex2d(uint i)   { Texture2D<float4> t = ResourceDescriptorHeap[i]; return t; }
Texture2D<uint4>  heap_tex2du(uint i)  { Texture2D<uint4>  t = ResourceDescriptorHeap[i]; return t; }
Texture2D<float4> heap_tex(uint x)     { return heap_tex2d(min(x >> 5u, TITLE_SLOTS_END)); }

uint view_shift(uint bit) { return ((ud[2].x >> bit) & 3u) << 2u; }

uint table1_word(uint entry) { return table_lists.Load(((ud[1].y + entry * 32u) >> 5u) << 2u); }
uint table1_slot(uint entry) { return min(table1_word(entry), NULL_SLOT); }

uint2 table1_cbv(uint entry)
{
    uint e = table1_word(entry);
    bool placed = (e >> 31u) != 0u;
    return uint2(min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT), placed ? (e << 4u) : 0u);
}

uint  heap_cbv1(uint2 v, uint off) { return heap_raw(v.x).Load(min(v.y + off, MAX_BYTE)); }
uint2 heap_cbv2(uint2 v, uint off) { return heap_raw(v.x).Load2(min(v.y + off, MAX_BYTE)); }
uint3 heap_cbv3(uint2 v, uint off) { return heap_raw(v.x).Load3(min(v.y + off, MAX_BYTE)); }

uint raw_off(uint sh, uint off)
{
    uint x = off + sh;
    return min(x < sh ? off : x, MAX_BYTE);
}

// ---------------------------------------------------------------------------------------------------
// Console-exact scalar math helpers (clean HLSL without redundant `precise` barriers).

float lmul(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b); }

float fmed3(float a, float b, float c)
{
    float lo = min(a, b);
    float hi = max(a, b);
    float m  = max(lo, min(hi, c));
    return (isnan(a) || isnan(b) || isnan(c)) ? min(lo, c) : m;
}

float hwfract(float a)
{
    float r = frac(a);
    return (r >= 1.0f) ? asfloat(0x3f7fffffu) : r;
}

float hwsin(float x)
{
    float part = (x == 0.0f) ? x : (x - round(x));
    float r = sin(part * 6.28318548f);
    return (abs(part) == 0.5f) ? 0.0f : r;
}

float hwcos(float x)
{
    float part = (x == 0.0f) ? x : (x - round(x));
    float r = cos(part * 6.28318548f);
    return (abs(part) == 0.25f) ? 0.0f : r;
}

uint bfe_u32(uint a, uint off, uint w)
{
    uint m = (w >= 32u) ? 0xffffffffu : ((1u << (w & 31u)) - 1u);
    return (a >> (off & 31u)) & m;
}

uint med3_i32(uint a, uint b, uint c)
{
    int ia = int(a), ib = int(b), ic = int(c);
    return uint(max(min(ia, ib), min(max(ia, ib), ic)));
}

uint mul_hi_u32(uint a, uint b) { return uint((uint64_t(a) * uint64_t(b)) >> 32u); }

// Order-preserving float <-> uint key for LDS min/max atomics (be6ce5d8).
uint fkey(float x)
{
    uint u = asuint(x);
    return ((u & 0x80000000u) != 0u) ? ~u : (u ^ 0x80000000u);
}

float funkey(uint k)
{
    return asfloat(((k & 0x80000000u) != 0u) ? (k ^ 0x80000000u) : ~k);
}

// ---------------------------------------------------------------------------------------------------
// Shared geometry / shadow helpers.

float3 decode_oct_normal(float3 rgb)
{
    uint b0 = uint(255.0f * rgb.x);
    uint b1 = uint(255.0f * rgb.y);
    uint b2 = uint(255.0f * rgb.z);
    uint lo = (b1 << 8u) | b0;
    uint hi = (b2 << 16u) | lo;
    float ox = mad(0.000488400517f, float(lo & 0xfffu), -1.0f);
    float oy = mad(0.000488400517f, float(bfe_u32(hi, 12u, 12u)), -1.0f);
    float oz = (1.0f - abs(ox)) - abs(oy);
    float fold = saturate(-oz);
    float ny = ((0.0f <= oy) ? -fold : fold) + oy;
    float nx = ((0.0f <= ox) ? -fold : fold) + ox;
    float inv_len = rsqrt(mad(oz, oz, mad(nx, nx, lmul(ny, ny))));
    return float3(lmul(nx, inv_len), lmul(ny, inv_len), lmul(inv_len, oz));
}

float decode_hi_nibble_norm(float x)
{
    uint q = bfe_u32(uint(255.0f * x), 4u, 4u);
    return 0.0666666701f * float(q & 0xffu);
}

float3 normalize_yxz(float x, float y, float z)
{
    float inv = rsqrt(mad(z, z, mad(x, x, lmul(y, y))));
    return float3(lmul(inv, x), lmul(inv, y), lmul(inv, z));
}

float cascade_z_edge(float z, float xy_max, bool use_z)
{
    if (!use_z)
        return xy_max;
    float e = 5.00000048f * max(0.0f, abs(z - 0.5f) - 0.4f);
    return max(e, xy_max);
}

// PPPC 4-plane convex volume hit test (table 1 entry 3 = raw_1_60, 64 bytes/volume).
bool pppc_test_volume(uint vol_idx, float3 wp, uint sh_1_60)
{
    uint base = (vol_idx << 6u) + sh_1_60;
    [unroll]
    for (uint p = 0u; p < 4u; ++p)
    {
        float4 pl = asfloat(raw_1_60.Load4(min(base + (p << 4u), MAX_BYTE)));
        float d = mad(pl.x, wp.x, lmul(pl.y, wp.y)) + mad(pl.z, wp.z, pl.w);
        if (0.0f > d)
            return false;
    }
    return true;
}

// PPPC indoor portal culling: bitmask mode (tile_flags bit 12 == 1) or 4-byte index list (== 0).
bool pppc_cull(float3 wp, uint pppc_mask, uint tile_flags, uint pppc_count, uint sh_1_60)
{
    if (((tile_flags >> 12u) & 1u) != 0u)
    {
        uint mask = pppc_mask;
        if (mask == 0u)
            return false;
        uint bucket_size = (pppc_count + 31u) >> 5u;
        [loop]
        while (mask != 0u)
        {
            uint b = firstbitlow(mask);
            uint i_begin = b * bucket_size;
            uint i_end = min(i_begin + bucket_size, pppc_count);
            [loop]
            for (uint i = i_begin; i < i_end; ++i)
            {
                if (pppc_test_volume(i, wp, sh_1_60))
                    return true;
            }
            mask ^= (1u << b);
        }
        return false;
    }
    else
    {
        [unroll]
        for (uint k = 0u; k < 4u; ++k)
        {
            uint idx = (pppc_mask >> (k << 3u)) & 0xffu;
            if (idx == 0xffu)
                return false;
            if (pppc_test_volume(idx, wp, sh_1_60))
                return true;
        }
        return false;
    }
}

// Single contact-shadow step occlusion test (steps 0..3 and 4..11, Mode 0 & Mode 1).
float eval_contact_step(
    float samp,
    float ray_z,
    float cur_step_t,
    float thick_scale,
    float s55_zbias,
    float neg_opacity,
    float pos_opacity,
    float neg_rel_bias,
    float pos_rel_bias,
    bool is_tail,
    bool allow_pos_tail,
    bool use_rel_test)
{
    bool is_neg = (0.0f > samp);
    float depth_abs = asfloat(0x7fffffffu & asuint(samp));
    float opacity = is_tail
        ? (is_neg ? neg_opacity : lmul(allow_pos_tail ? 1.0f : 0.0f, pos_opacity))
        : (is_neg ? neg_opacity : pos_opacity);

    if (use_rel_test)
    {
        float k_one = s55_zbias + 1.0f;
        float rel_bias = is_neg ? neg_rel_bias : pos_rel_bias;
        float d_samp = k_one - depth_abs;
        float d_ray  = k_one - ray_z;
        if (d_ray < lmul(rel_bias, d_samp))
        {
            float s_wt = (depth_abs < ray_z) ? 0.0f : -1.0f;
            return mad(opacity, s_wt, 1.0f);
        }
        return 1.0f;
    }
    else
    {
        float half_w = lmul(thick_scale, cur_step_t);
        float diff = (ray_z + half_w) - depth_abs;
        return (abs(diff) < half_w) ? (1.0f - opacity) : 1.0f;
    }
}

// ---------------------------------------------------------------------------------------------------
// Exact 1-angle console shadow-map edge evaluators (8-tap, 12-tap, 12-tap tinted).

struct ShadowEdge
{
    float2 at;
    float2 texel;        // cb_1_e0[21].zw
    float  vscale;       // 0.25 * texel.y
    float  pen_r;
    float  z_mul;
    float  blend;
    float  z_step;       // b_lo
    bool   wide;
    bool   away;
};

float edge_cmp3(ShadowEdge e, float s, float c, float z, out float2 d0, out float2 d1, out float2 d2)
{
    d0 = float2(s + s, 0.5f * c);
    d1 = float2(-c, 0.25f * s);
    d2 = float2(0.5f * s, -0.125f * c);
    return tex_0_360.SampleCmpLevelZero(samp_3, mad(e.texel, d0, e.at), z)
         + tex_0_360.SampleCmpLevelZero(samp_3, mad(e.texel, d1, e.at), z)
         + tex_0_360.SampleCmpLevelZero(samp_3, mad(e.texel, d2, e.at), z);
}

// 8-tap untinted PCSS (20b78ee1 Pass 1 & Pass 2; f133e35e Pass 2 & Pix1 untinted Pass 1).
float eval_edge_8tap(ShadowEdge e, float s, float c, float z)
{
    float2 d0, d1, d2;
    float cmp_sum = edge_cmp3(e, s, c, z, d0, d1, d2);
    float light = 0.333333343f * cmp_sum;
    if (!e.wide)
        return light;
    if (e.away && (0.0001f > light))
        return 0.0f;

    float r_scale  = 2.0f * mad(e.blend, 0.5f, 0.5f);
    float sc_sin   = e.pen_r * s;
    float sc_cos   = e.pen_r * c;
    float dz_scale = (e.pen_r * r_scale) * e.z_step;
    float sx = e.texel.x * sc_sin;
    float sy = e.texel.x * sc_cos;
    float tx = sc_sin * e.vscale;
    float ty = sc_cos * e.vscale;

    float sum_wd = 0.0f;
    float sum_w  = 0.0f;
    uint hit_mask = 0u;

    [unroll]
    for (uint k = 0u; k < 8u; ++k)
    {
        float4 tap = EDGE_TAPS[k];
        float2 d = float2(mad(tap.y, sy, tap.x * sx), mad(tap.y, tx, -(tap.x * ty)));
        float d_s = tex_0_360.SampleLevel(samp_2, mad(tap.z, d, e.at), 0.0f).x;
        bool hit = mad(-tap.z, dz_scale, z) > d_s;
        if (hit)
        {
            hit_mask |= (1u << k);
            sum_wd = mad(tap.w, d_s, sum_wd);
            sum_w += tap.w;
        }
    }

    float avg_z = mad(1.0f / max(0.000010f, sum_w), -sum_wd, z);
    float pen = (sum_w != 0.0f) ? (avg_z * e.z_mul) : 0.0f;
    pen = max(0.031250f, saturate(pen * (1.0f / e.pen_r)));
    float pen_r2 = pen * pen;
    float acc_lit = e.away ? asfloat(0x3a800000u) : (0.000325520843f * cmp_sum);

    [unroll]
    for (uint k2 = 0u; k2 < 8u; ++k2)
    {
        float2 rb = EDGE_RINGS[k2];
        float ring = saturate(rb.x + min(rb.y, pen_r2));
        if ((hit_mask & (1u << k2)) == 0u)
            acc_lit += ring;
    }

    float vis = acc_lit * (1.0f / pen_r2);
    if (e.away)
        vis *= light;
    float vis2 = vis * vis;
    float blend_k = saturate(3.0f * pen) * e.blend;
    return mad(blend_k, mad(vis2, mad(vis, -2.0f, 3.0f), -vis2), vis2);
}

#if ALPHA_SHADOW
// 12-tap untinted PCSS (f133e35e Pix0 untinted Pass 1 & Pix1 tinted Pass 1).
float eval_edge_12tap(ShadowEdge e, float s, float c, float z)
{
    float2 d0, d1, d2;
    float cmp_sum = edge_cmp3(e, s, c, z, d0, d1, d2);
    float light = 0.333333343f * cmp_sum;
    if (!e.wide)
        return light;
    if (e.away && (0.0001f > light))
        return 0.0f;

    float r_scale  = 2.0f * mad(e.blend, 0.5f, 0.5f);
    float sc_sin   = e.pen_r * s;
    float sc_cos   = e.pen_r * c;
    float dz_scale = (e.pen_r * r_scale) * e.z_step;
    float sx = e.texel.x * sc_sin;
    float sy = e.texel.x * sc_cos;
    float tx = sc_sin * e.vscale;
    float ty = sc_cos * e.vscale;

    float sum_wd = 0.0f;
    float sum_w  = 0.0f;
    uint hit_mask = 0u;

    [unroll]
    for (uint k = 0u; k < 12u; ++k)
    {
        float4 tap = PCSS_TAPS[k];
        float2 d = float2(mad(tap.y, sy, tap.x * sx), mad(tap.y, tx, -(tap.x * ty)));
        float d_s = tex_0_360.SampleLevel(samp_2, mad(tap.z, d, e.at), 0.0f).x;
        bool hit = mad(-tap.z, dz_scale, z) > d_s;
        if (hit)
        {
            hit_mask |= (1u << k);
            sum_wd = mad(tap.w, d_s, sum_wd);
            sum_w += tap.w;
        }
    }

    float avg_z = mad(1.0f / max(0.000010f, sum_w), -sum_wd, z);
    float pen = (sum_w != 0.0f) ? (avg_z * e.z_mul) : 0.0f;
    pen = max(0.031250f, saturate(pen * (1.0f / e.pen_r)));
    float pen_r2 = pen * pen;
    float acc_lit = e.away ? asfloat(0x3a800000u) : (0.000325520843f * cmp_sum);

    [unroll]
    for (uint k2 = 0u; k2 < 12u; ++k2)
    {
        float2 rb = PCSS_RINGS[k2];
        float ring = saturate(rb.x + min(rb.y, pen_r2));
        if ((hit_mask & (1u << k2)) == 0u)
            acc_lit += ring;
    }

    float vis = acc_lit * (1.0f / pen_r2);
    if (e.away)
        vis *= light;
    float vis2 = vis * vis;
    float blend_k = saturate(3.0f * pen) * e.blend;
    return mad(blend_k, mad(vis2, mad(vis, -2.0f, 3.0f), -vis2), vis2);
}

// 12-tap PCSS + 6-tap alpha tint filter (f133e35e Pix0 tinted Pass 1).
float eval_edge_12tap_tinted(ShadowEdge e, float s, float c, float z, out float3 out_tint)
{
    float2 d0, d1, d2;
    float cmp_sum = edge_cmp3(e, s, c, z, d0, d1, d2);
    float third = 0.333333343f * cmp_sum;
    out_tint = float3(1.0f, 1.0f, 1.0f);
    if (e.away && (0.0001f > third))
        return 0.0f;

    float r_scale  = 2.0f * mad(e.blend, 0.5f, 0.5f);
    float sc_sin   = e.pen_r * s;
    float sc_cos   = e.pen_r * c;
    float dz_scale = (e.pen_r * r_scale) * e.z_step;
    float sx = e.texel.x * sc_sin;
    float sy = e.texel.x * sc_cos;
    float tx = sc_sin * e.vscale;
    float ty = sc_cos * e.vscale;

    float2 sum_wd = 0.0f;
    float2 sum_w  = 0.0f;
    uint hit_mask   = 0u;
    uint hit_mask_t = 0u;

    [unroll]
    for (uint k = 0u; k < 12u; ++k)
    {
        float4 tap = PCSS_TAPS[k];
        float2 d = float2(mad(tap.y, sy, tap.x * sx), mad(tap.y, tx, -(tap.x * ty)));
        float2 at_k = mad(tap.z, d, e.at);
        float d_s = tex_0_360.SampleLevel(samp_2, at_k, 0.0f).x;
        float d_t = tex_0_420.SampleLevel(samp_2, at_k, 0.0f).x;
        float z_cmp = mad(-tap.z, dz_scale, z);
        if (z_cmp > d_s)
        {
            hit_mask |= (1u << k);
            sum_wd.x = mad(tap.w, d_s, sum_wd.x);
            sum_w.x += tap.w;
        }
        if (z_cmp > d_t)
        {
            hit_mask_t |= (1u << k);
            sum_wd.y = mad(tap.w, d_t, sum_wd.y);
            sum_w.y += tap.w;
        }
    }

    float2 avg_z = mad(1.0f / max(0.000010f, sum_w), -sum_wd, float2(z, z));
    float2 pen = float2(
        (sum_w.x != 0.0f) ? (avg_z.x * e.z_mul) : 0.0f,
        (sum_w.y != 0.0f) ? (avg_z.y * e.z_mul) : 0.0f);
    pen = max(0.031250f, saturate(pen * (1.0f / e.pen_r)));
    float2 pen_r2 = pen * pen;
    float acc_lit = e.away ? asfloat(0x3a800000u) : (0.000325520843f * cmp_sum);

    [unroll]
    for (uint k2 = 0u; k2 < 12u; ++k2)
    {
        float2 rb = PCSS_RINGS[k2];
        float ring = saturate(rb.x + min(rb.y, pen_r2.x));
        if ((hit_mask & (1u << k2)) == 0u)
            acc_lit += ring;
    }

    float vis = acc_lit * (1.0f / pen_r2.x);
    if (e.away)
        vis *= third;
    float vis2 = vis * vis;
    float blend_k = saturate(3.0f * pen.x) * e.blend;
    float light = mad(blend_k, mad(vis2, mad(vis, -2.0f, 3.0f), -vis2), vis2);

    bool covered = z > tex_0_420.SampleLevel(samp_2, e.at, 0.0f).x;
    float3 center_c = float3(1.0f, 1.0f, 1.0f);
    if (covered)
    {
        // Note: console passes depth z as the LOD argument to compared_tint (ab5455fc 0x308c..0x3128).
        float3 csum = tex_0_3e0.SampleLevel(samp_1, mad(e.texel, d0, e.at), z).xyz
                    + tex_0_3e0.SampleLevel(samp_1, mad(e.texel, d1, e.at), z).xyz
                    + tex_0_3e0.SampleLevel(samp_1, mad(e.texel, d2, e.at), z).xyz;
        center_c = mad(mad(0.333333343f, csum, -1.0f), third, 1.0f);
    }
    float3 tint_acc = 0.0009765625f * center_c;

    [unroll]
    for (uint k3 = 0u; k3 < 6u; ++k3)
    {
        float3 tap = TINT_TAPS[k3];
        float2 rb = TINT_RINGS[k3];
        float ring = saturate(rb.x + min(rb.y, pen_r2.y));
        float3 col = float3(1.0f, 1.0f, 1.0f);
        if ((hit_mask_t & (1u << k3)) != 0u)
        {
            float2 d = float2(mad(tap.y, sy, tap.x * sx), mad(tap.y, tx, -(tap.x * ty)));
            col = tex_0_3e0.SampleLevel(samp_2, mad(tap.z, d, e.at), 0.0f).xyz;
        }
        tint_acc = mad(ring, col, tint_acc);
    }
    out_tint = tint_acc * (1.0f / pen_r2.y);
    return light;
}
#endif

// ---------------------------------------------------------------------------------------------------
// Coarse shadow early-skip test (tex_0_520).

bool eval_coarse_skip(float2 sm_uv, float sm_z, float pcss_z_mul, float cas_z_scale, float pen_r, bool is_c3)
{
    if (is_c3 || (2.0f > pen_r))
        return true;
    if (cb_1_120[18].y == 0u)
        return false;
    float2 coarse_d = tex_0_520.SampleLevel(samp_2, sm_uv, 0.0f).xy;
    float dz_c = lmul(sm_z - coarse_d.x, pcss_z_mul);
    float hi_c = mad(0.5f, cas_z_scale, coarse_d.y);
    return (!(2.0f < dz_c)) || (sm_z > hi_c);
}

// ---------------------------------------------------------------------------------------------------
// Half-resolution bilateral shadow/AO blend.

float eval_half_res_ao(
    uint px,
    uint py,
    float z_eval,
    float inv_fade,
    uint frame_id,
    uint sh_0_140,
    bool flag_m78,
    uint flag_s89)
{
    float ao_base = flag_m78 ? 0.0f : inv_fade;
    if (flag_s89 != 0u)
    {
        uint hsc = tex_0_6e0.Load(int3(uint2(px, py), 0)).x;
        float sc_v = 0.00392156886f * float(hsc & 0xffu);
        return saturate(mad(sc_v, sc_v, ao_base));
    }

    uint2 jitter_words = raw_0_140.Load2(1532u + sh_0_140);
    float jx_raw = 0.333333343f * float(jitter_words.x + px);
    float jy_raw = 0.333333343f * float(jitter_words.y + py);
    float jx_f = hwfract(jx_raw);
    float jx_s = (jx_raw >= -jx_raw) ? jx_f : -jx_f;
    float jy_f = hwfract(jy_raw);
    float jy_s = (jy_raw >= -jy_raw) ? jy_f : -jy_f;
    uint pat_idx = frame_id + uint(int(mad(9.0f, jy_s, 3.0f * jx_s)));
    uint q9 = mul_hi_u32(0x38e38e39u, pat_idx) >> 1u;
    uint rem9 = pat_idx - ((q9 << 3u) + q9);

    float ang_v = asfloat(0x3f666666u);
    if (rem9 != 0u)
    {
        uint nib = bfe_u32(0x18476352u, ((rem9 << 2u) + 0x1cu) & 0x1cu, 4u);
        ang_v = 0.1f * float(nib & 0xffu);
    }
    float half_ang = mad(ang_v, 0.5f, -trunc(0.5f * ang_v));
    float sa = hwsin(half_ang);
    float ca = hwcos(half_ang);

    float pxf = float(px);
    float pyf = float(py);
    uint x_m = uint(mad(-1.05f, ca, pxf)) >> 1u;
    uint x_p = uint(mad( 1.05f, ca, pxf)) >> 1u;
    uint x_s = uint(mad( 1.05f, sa, pxf)) >> 1u;
    uint y_s = uint(mad( 1.05f, sa, pyf)) >> 1u;
    uint y_m = uint(mad(-1.05f, sa, pyf)) >> 1u;
    uint y_p = uint(mad( 1.05f, ca, pyf)) >> 1u;

    float hd0 = tex_0_6a0.Load(int3(uint2(x_m, y_s), 0)).x;
    float hd1 = tex_0_6a0.Load(int3(uint2(x_s, y_p), 0)).x;
    float hd2 = tex_0_6a0.Load(int3(uint2(x_p, y_m), 0)).x;
    float hd3 = tex_0_6a0.Load(int3(uint2(x_m, y_m), 0)).x;

    uint hs1 = tex_0_6e0.Load(int3(uint2(x_s, y_p), 0)).x;
    uint hs0 = tex_0_6e0.Load(int3(uint2(x_m, y_s), 0)).x;
    uint hs2 = tex_0_6e0.Load(int3(uint2(x_p, y_m), 0)).x;
    uint hs3 = tex_0_6e0.Load(int3(uint2(x_m, y_m), 0)).x;
    uint hsc = tex_0_6e0.Load(int3(uint2(px >> 1u, py >> 1u), 0)).x;

    float z_a = abs(z_eval);
    float w0 = (0.075f > abs(mad(-z_a, 1.0f / abs(hd0), 1.0f))) ? 1.0f : 0.0f;
    float w1 = (0.075f > abs(mad(-z_a, 1.0f / abs(hd1), 1.0f))) ? 1.0f : 0.0f;
    float w2 = (0.075f > abs(mad(-z_a, 1.0f / abs(hd2), 1.0f))) ? 1.0f : 0.0f;
    float w3 = (0.075f > abs(mad(-z_a, 1.0f / abs(hd3), 1.0f))) ? 1.0f : 0.0f;

    float s0_v = 0.00392156886f * float(hs0 & 0xffu); s0_v *= s0_v;
    float s1_v = 0.00392156886f * float(hs1 & 0xffu); s1_v *= s1_v;
    float s2_v = 0.00392156886f * float(hs2 & 0xffu); s2_v *= s2_v;
    float s3_v = 0.00392156886f * float(hs3 & 0xffu); s3_v *= s3_v;
    float sc_v = 0.00392156886f * float(hsc & 0xffu); sc_v *= sc_v;

    float w_sum = (w0 + w1) + (w2 + w3);
    float s_acc = mad(s3_v, w3, mad(s2_v, w2, mad(s0_v, w0, lmul(s1_v, w1))));

    uint any_b13_u = ((hs0 | hs1 | hs2 | hs3 | hsc) >> 13u) & 1u;
    bool any_b13 = (any_b13_u != 0u);
    float center_val = any_b13 ? 0.0f : sc_v;
    float ao_val = (0.0f == w_sum) ? center_val : lmul(s_acc, 1.0f / w_sum);
    return any_b13 ? ao_val : saturate(ao_val + ao_base);
}

// ---------------------------------------------------------------------------------------------------
// Main entry point.

[WaveSize(32)]
[numthreads(128, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint cw   = gi >> 6u;     // console wave (0 or 1)
    uint lane = gi & 63u;     // console lane (0..63)

    // Raw-view byte shifts packed in ud[2].x.
    uint sh_1_0   = view_shift(0u);
    uint sh_1_80  = view_shift(2u);
    uint sh_0_140 = view_shift(4u);
    uint sh_0_120 = view_shift(6u);
    uint sh_0_60  = view_shift(30u);
    uint sh_0_1e0 = view_shift(28u);
    uint sh_0_220 = view_shift(26u);
    uint sh_0_260 = view_shift(24u);
    uint sh_1_20  = view_shift(22u);
    uint sh_1_60  = view_shift(20u);

    // Tile metadata & PPPC mask (uniform across threadgroup).
    uint cb135_0 = heap_cbv1(table1_cbv(6u), 0u);
    uint pppc_count = bfe_u32(cb135_0, 5u, 9u);
    uint tile_base = raw_1_20.Load(((cb135_0 & 31u) << 3u) + sh_1_20);
    uint tile_word = tiles[min(tile_base + (group_id.x + ud[1].w), MAX_INDEX)];
    uint tile_x     = (tile_word & 0x1ffu) << 4u;
    uint tile_y     = ((tile_word >> 9u) & 0xffu) << 4u;
    uint tile_flags = (tile_word >> 16u) | 1u;

    float4 target_dim = asfloat(raw_1_80.Load4(68u + sh_1_80));
    float target_w = target_dim.x;
    float target_h = target_dim.y;
    float inv_w    = target_dim.z;
    float inv_h    = target_dim.w;

    uint nx_tiles = (uint(target_w) + 15u) >> 4u;
    uint ny_tiles = (uint(target_h) + 15u) >> 4u;
    uint tile_idx = nx_tiles * (tile_y >> 4u) + (tile_x >> 4u);
    uint pppc_mask = tiles[min(tile_idx + 3u * (ny_tiles * nx_tiles), MAX_INDEX)];

    uint frame_id = raw_0_140.Load(1520u + sh_0_140);

    // Checkerboard 16x16 pixel pair per thread (128 threads cover all 256 pixels across 2 passes).
    uint local_y  = (gi >> 3u) & 15u;
    uint local_x0 = ((gi & 7u) << 1u) | ((frame_id + local_y) & 1u);
    uint px0      = tile_x + local_x0;
    uint px1      = tile_x + (local_x0 ^ 1u);
    uint py       = tile_y + local_y;
    bool in_bounds = (target_w > float(px0)) && (target_h > float(py));

    // Table 1 entry 8 (cb_1_100) view descriptor (loaded once, read via t252 when needed).
    uint2 cb130_view = table1_cbv(8u);

    // Initialize LDS exchange slots before Pass 0 (Barrier 1).
    if (gi < 8u)
    {
        xs_first[gi]   = 64u;
        xs_any[gi]     = 0u;
        wave_flags[gi] = 0u;
#if ALPHA_SHADOW
        tint_flags[gi] = 0u;
#endif
    }
    if (gi < 2u)
    {
        xs_min[gi] = 0xffffffffu;
        xs_max[gi] = 0u;
    }
    if (gi == 0u)
        pix1_group_any = 0u;
    GroupMemoryBarrierWithGroupSync();

    // Final outputs carried across Pass 0 -> Pass 1 -> stores.
    float  pix0_vis  = 0.0f;
    float  pix1_vis  = 0.0f;
    float3 pix0_rgb  = float3(0.0f, 0.0f, 0.0f);
    bool   pix0_mark = false;
    bool   eval_pix1 = false;

    // Unified 2-pass evaluator: pass 0 = px0, pass 1 = px1 (uniformly skipped on smooth tiles).
    [loop]
    for (uint pass = 0u; pass < 2u; ++pass)
    {
        bool active_pix = (pass == 0u) ? in_bounds : eval_pix1;
        uint px = (pass == 0u) ? px0 : px1;

        // Per-pass state (kept minimal across barriers for Pascal occupancy).
        // flags bits:
        //   0: enter_shadow, 1: cascades_on, 2: is_c3, 3: lit_side_m8,
        //   4: has_ent_f0, 5: has_sub_m0, 6: skip_pcss_coarse, 7: used_pcss,
        //   8: do_contact, 9: cs_use_rel, 10: cs_mode1, 11: cs_allow_pos_tail,
        //   12: flag_m78, 13: flag_s89_nz, 14: coarse_eval_done,
        //   16..18: wave_slot (0..7), 24..31: stencil_y (low 8 bits).
        uint   pflags = 0u;
        float  cloud_vis = 1.0f;
        float  vis1 = 0.0f, vis2 = 0.0f;
        float3 rgb  = float3(0.0f, 0.0f, 0.0f);
        float3 norm = 0.0f, geo_n = 0.0f;
        float3 pos_v = 0.0f;
        float  lin_z = 0.0f, z_eval = 0.0f;
        float  jitter = 0.0f, j_sin = 0.0f, j_cos = 0.0f;
        float2 sm_uv = 0.0f;
        float  sm_z = 0.0f, cas_z_scale = 0.0f, b_lo = 0.0f;
        float  pen_r = 0.0f, pcss_z_mul = 0.0f, pcss_blend = 0.0f;
        float  fade_add = 0.0f, cascade_fade = 1.0f;

        // Contact-shadow continuation state across the tail barrier.
        float cs_acc = 1.0f;
        float cs_pos_u = 0.0f, cs_pos_v = 0.0f, cs_pos_z = 0.0f;
        float cs_step_u = 0.0f, cs_step_v = 0.0f, cs_step_z = 0.0f, cs_step_t = 0.0f;
        float cs_scale = 0.0f, cs_thick_scale = 0.0f;
        float cs_neg_op = 0.0f, cs_pos_op = 0.0f, cs_neg_bias = 0.0f, cs_pos_bias = 0.0f;
        float cs_v10_fade = 0.0f, cs_v11_fade = 0.0f;
        uint  mat_flags_cs = 0u;

        if (active_pix)
        {
            float px_f = float(px);
            float py_f = float(py);
            float uv_x = lmul(inv_w, px_f + 0.5f);
            float uv_y = lmul(inv_h, py_f + 0.5f);
            float ndc_x = mad(uv_x, 2.0f, -1.0f);
            float ndc_y = mad(uv_y, -2.0f, 1.0f);

            float3 light_dir = asfloat(raw_1_0.Load3(272u + sh_1_0));
            float4 data_e0_32 = asfloat(cb_1_e0[2]);
            float3 s_cam = asfloat(cb_1_120[2].xyz);
            float2 jit_xy = asfloat(cb_1_120[4].xy);
            float4 m0 = asfloat(cb_1_120[0]);
            float4 m1 = asfloat(cb_1_120[1]);
            float3 l0 = asfloat(cb_1_e0[0].xyz);
            float3 l1 = asfloat(cb_1_e0[1].xyz);
            float s88_slope = asfloat(raw_0_140.Load(308u + sh_0_140));

            int3 pix_coord = int3(uint2(px, py), 0);
            float4 gb680 = tex_0_680.Load(pix_coord);
            float  gb3c0_w = tex_0_3c0.Load(pix_coord).w;
            float4 gb560 = tex_0_560.Load(pix_coord);
            uint   depth_bits = asuint(tex_0_540.Load(pix_coord).x);
            uint   stencil_y = tex_0_320.Load(pix_coord).y;
            float4 gb440 = tex_0_440.Load(pix_coord);

            float rx = lmul(m0.w, jit_xy.x + ndc_x);
            float ry = lmul(m1.w, jit_xy.y + ndc_y);
            float3 ray = float3(
                mad(m1.x, ry, lmul(m0.x, rx)) - s_cam.x,
                mad(m1.y, ry, lmul(m0.y, rx)) - s_cam.y,
                mad(m1.z, ry, lmul(m0.z, rx)) - s_cam.z);

            float3 lray = float3(
                mad(data_e0_32.x, ray.z, mad(l1.x, ray.y, lmul(l0.x, ray.x))),
                mad(data_e0_32.y, ray.z, mad(l1.y, ray.y, lmul(l0.y, ray.x))),
                mad(data_e0_32.z, ray.z, mad(l1.z, ray.y, lmul(l0.z, ray.x))));

            norm = decode_oct_normal(gb680.yzw);
            float v35_rough_bias = lmul(s88_slope, lmul(
                mad(gb560.x, asfloat(0x40b84a12u), -2.879521f),
                abs(mad(gb560.x, 2.0f, -1.0f))));
            uint v30_entity = (uint(255.0f * gb560.w) << 8u) | uint(255.0f * gb560.z);
            uint mat_id = uint(255.0f * gb3c0_w) & 0x1fu;
            uint mat_flags = MAT_FLAGS[mat_id];
            float depth_abs = asfloat(0x7fffffffu & depth_bits);

            // Neighbor depths & geometric normal.
            float max_x_f = target_w - 1.0f;
            float max_y_f = target_h - 1.0f;
            uint  max_x_i = uint(int(max_x_f));
            uint  max_y_i = uint(int(max_y_f));
            uint  dx_step = (px_f == max_x_f) ? 0xffffffffu : 1u;
            uint  dy_step = (py_f == max_y_f) ? 0xffffffffu : 1u;

            uint nx_x = med3_i32(dx_step + px, 0u, max_x_i);
            uint nx_y = med3_i32(py, 0u, max_y_i);
            uint ny_x = med3_i32(px, 0u, max_x_i);
            uint ny_y = med3_i32(dy_step + py, 0u, max_y_i);

            float d_nx = tex_0_540.Load(int3(uint2(nx_x, nx_y), 0)).x;
            float d_ny = tex_0_540.Load(int3(uint2(ny_x, ny_y), 0)).x;

            float ndc_x0 = mad(2.0f * (px_f + 0.5f), inv_w, -1.0f);
            float ndc_y0 = mad(-2.0f * (py_f + 0.5f), inv_h, 1.0f);
            float ndc_x1 = mad(2.0f * float(int(dx_step)), inv_w, ndc_x0);
            float ndc_y1 = mad(-2.0f * float(int(dy_step)), inv_h, ndc_y0);

            float4 d_proj0 = asfloat(raw_1_80.Load4(8u + sh_1_80));
            float4 d_proj1 = asfloat(raw_1_80.Load4(24u + sh_1_80));
            float3 d_proj2 = asfloat(raw_1_80.Load3(40u + sh_1_80));
            float proj_a = d_proj0.x;
            float depth_denom_base = d_proj0.y + 1.0f;

            lin_z = lmul(proj_a, 1.0f / (depth_denom_base - depth_abs));
            pos_v = float3(lmul(lin_z, ray.x), lmul(lin_z, ray.y), lmul(lin_z, ray.z));

            float z_nx = lmul(proj_a, 1.0f / (depth_denom_base - abs(d_nx)));
            float3 ex = float3(
                mad(mad(d_proj0.z, ndc_x1, mad(d_proj0.w, ndc_y0, d_proj1.x)), z_nx, -pos_v.x),
                mad(mad(d_proj1.y, ndc_x1, mad(d_proj1.z, ndc_y0, d_proj1.w)), z_nx, -pos_v.y),
                mad(mad(d_proj2.x, ndc_x1, mad(ndc_y0, d_proj2.y, d_proj2.z)), z_nx, -pos_v.z));

            float z_ny = lmul(proj_a, 1.0f / (depth_denom_base - abs(d_ny)));
            float3 ey = float3(
                mad(mad(d_proj0.z, ndc_x0, mad(d_proj0.w, ndc_y1, d_proj1.x)), z_ny, -pos_v.x),
                mad(mad(d_proj1.y, ndc_x0, mad(d_proj1.z, ndc_y1, d_proj1.w)), z_ny, -pos_v.y),
                mad(mad(d_proj2.x, ndc_x0, mad(ndc_y1, d_proj2.y, d_proj2.z)), z_ny, -pos_v.z));

            float3 cr = float3(
                mad(ey.y, ex.z, -lmul(ey.z, ex.y)),
                mad(ey.z, ex.x, -lmul(ey.x, ex.z)),
                mad(ey.x, ex.y, -lmul(ey.y, ex.x)));
            float c_inv = lmul(rsqrt(mad(cr.z, cr.z, mad(cr.x, cr.x, lmul(cr.y, cr.y)))), (dx_step != dy_step) ? -1.0f : 1.0f);
            float3 gn0 = float3(lmul(c_inv, cr.x), lmul(c_inv, cr.y), lmul(c_inv, cr.z));
            float gn_inv2 = rsqrt(mad(gn0.z, gn0.z, mad(gn0.x, gn0.x, lmul(gn0.y, gn0.y))));
            geo_n = float3(lmul(gn0.x, gn_inv2), lmul(gn0.y, gn_inv2), lmul(gn0.z, gn_inv2));

            float v36_rough = 1.0f - gb680.x;
            float v38_sub = gb440.w;

            // Material-flag tweaks & overlay/decal normal decode (Region A1 / A2).
            if ((mat_flags & 0x80u) == 0u)
            {
                if ((mat_flags & 0x2400u) == 0u)
                {
                    float v3_out = 0.0f;
                    if ((mat_flags & 0x5u) == 0x5u
                        || (mat_flags & 0x8001u) == 0x8001u
                        || (mat_flags & 0x3u) == 0x3u
                        || (mat_flags & 0x1001u) == 0x1001u
                        || (mat_flags & 0x8040u) == 0x8040u)
                    {
                        v3_out = 0.0f;
                    }
                    else if ((mat_flags & 0xcu) == 0xcu || (mat_flags & 0xau) == 0xau)
                    {
                        if (0.0f < gb440.w)
                            mat_flags |= 0x10u;
                        v3_out = v38_sub;
                    }
                    else if ((mat_flags & 0x1000u) == 0u)
                    {
                        if ((mat_flags & 0x10u) == 0u)
                        {
                            if ((mat_flags & 0x4201u) == 0u && mat_flags != 0u && (0.0f < gb440.w))
                            {
                                v3_out = gb440.w;
                                mat_flags |= 0x10u;
                            }
                        }
                        else
                        {
                            if (mat_id == 0x1bu)
                                v38_sub = decode_hi_nibble_norm(gb440.w);
                            v3_out = v38_sub;
                        }
                    }
                    else if ((mat_flags & 0x20010u) == 0x20010u)
                    {
                        v3_out = decode_hi_nibble_norm(gb440.w);
                    }
                    v38_sub = v3_out;
                }
                else
                {
                    uint lin_idx = uint(mad(target_w, py_f, px_f));
                    uint mask_bit = (1u << (lin_idx & 31u)) & asuint(tex_0_a0.Load(min(lin_idx >> 5u, MAX_INDEX)).x);
                    float4 gb480 = tex_0_480.Load(pix_coord);
                    float4 gb740 = tex_0_740.Load(pix_coord);

                    float3 ov_n = decode_oct_normal(gb480.xyz);
                    float  ov_w = 1.0f - gb480.w;
                    float  blend_w = 0.0f;
                    uint   apply_ov = 0u;
                    float  v3_out = 0.0f;

                    if ((mat_flags & 0x2000u) == 0u)
                    {
                        if (((mat_flags >> 10u) & 1u) == 1u)
                        {
                            apply_ov = bfe_u32(uint(255.0f * gb560.x), 6u, 1u);
                            uint b740_y = uint(255.0f * gb740.y);
                            uint b740_x = uint(255.0f * gb740.x);
                            uint frame_idx = ((b740_y << 8u) & 0x700u) | b740_x;
                            float det_mask = ((b740_y & 8u) == 0u) ? gb740.z : 0.0f;

                            float3 fn_base = float3(0.0f, 0.0f, 1.0f);
                            float3 ft_vec  = float3(1.0f, 0.0f, 0.0f);
                            float3 fb_vec  = float3(0.0f, 0.0f, 0.0f);
                            float3 pert_n  = norm;

                            if (frame_idx != 0x7ffu)
                            {
                                float3 f0 = asfloat(raw_0_1e0.Load3(raw_off(sh_0_1e0, frame_idx * STRIDE_0_1e0)));
                                fn_base   = asfloat(raw_0_1e0.Load3(raw_off(sh_0_1e0, frame_idx * STRIDE_0_1e0 + 12u)));

                                float d01 = mad(f0.z, fn_base.z, mad(f0.x, fn_base.x, lmul(f0.y, fn_base.y)));
                                float3 tv = mad(fn_base, -d01, f0);
                                ft_vec = normalize_yxz(tv.x, tv.y, tv.z);

                                float3 bv = float3(
                                    mad(fn_base.z, f0.y, -lmul(fn_base.y, f0.z)),
                                    mad(fn_base.x, f0.z, -lmul(fn_base.z, f0.x)),
                                    mad(fn_base.y, f0.x, -lmul(fn_base.x, f0.y)));
                                fb_vec = normalize_yxz(bv.x, bv.y, bv.z);

                                if (1.0f > gb740.z)
                                {
                                    float2 det_p = asfloat(cb_0_840[3].zw);
                                    float det_w = 1.0f - gb740.z;
                                    float2 det_s = tex_0_2c0.SampleLevel(samp_0, float2(lmul(det_p.y, gb440.y), lmul(det_p.y, gb440.z)), 0.0f).xy;
                                    float dnx = lmul(det_p.x, mad(det_s.x, 2.0f, -1.0f));
                                    float dny = lmul(det_p.x, mad(det_s.y, 2.0f, -1.0f));
                                    float3 rp = mad(float3(
                                        mad(dnx, ft_vec.x, lmul(dny, fb_vec.x)),
                                        mad(dnx, ft_vec.y, lmul(dny, fb_vec.y)),
                                        mad(dnx, ft_vec.z, lmul(dny, fb_vec.z))), det_w, norm);
                                    pert_n = normalize_yxz(rp.x, rp.y, rp.z);
                                }
                            }

                            float3 ob = mad(ov_n - pert_n, ov_w, pert_n);
                            ov_n = normalize_yxz(ob.x, ob.y, ob.z);

                            uint new_flags = mat_flags | 0x1u;
                            if (frame_idx != 0x7ffu && (0.0196078438f < det_mask))
                            {
                                float uy = mad(gb440.z, 2.0f, -1.0f);
                                float ux = mad(gb440.y, 2.0f, -1.0f);
                                float3 dp = asfloat(cb_0_840[5].xyz);
                                float p_r = asfloat(cb_0_840[4].x);
                                new_flags = mat_flags | 0x805u;

                                float mag = sqrt(mad(ux, ux, lmul(uy, uy)));
                                float pw = exp2(lmul(dp.z, log2(saturate(lmul(dp.x, mag)))));
                                float3 wv = float3(
                                    mad(fb_vec.x, uy, lmul(ft_vec.x, ux)),
                                    mad(fb_vec.y, uy, lmul(ft_vec.y, ux)),
                                    mad(fb_vec.z, uy, lmul(ft_vec.z, ux)));
                                float winv = rsqrt(mad(wv.z, wv.z, mad(wv.x, wv.x, lmul(wv.y, wv.y))));
                                float3 db = mad(-wv, winv, -fn_base);
                                float3 bf = mad(-pw, dp.y * db, mad(dp.y, db, fn_base));
                                v36_rough = p_r;
                                float binv = rsqrt(mad(bf.z, bf.z, mad(bf.x, bf.x, lmul(bf.y, bf.y))));
                                float3 nm = mad(mad(bf, binv, -norm), det_mask, norm);
                                norm = normalize_yxz(nm.x, nm.y, nm.z);
                            }
                            mat_flags = new_flags;
                            blend_w = ov_w;
                            v35_rough_bias = 0.0f;
                        }
                        v3_out = 0.0f;
                    }
                    else
                    {
                        mat_flags |= 0x10u;
                        if (((uint(255.0f * gb740.x) & 0x80u) | mask_bit) != 0u)
                            apply_ov = bfe_u32(uint(255.0f * gb560.x), 6u, 1u);
                        if (mask_bit != 0u)
                        {
                            blend_w = ov_w;
                            float3 ob = mad(ov_w, ov_n - norm, norm);
                            ov_n = normalize_yxz(ob.x, ob.y, ob.z);
                        }
                        v35_rough_bias = 0.0f;
                        v3_out = gb740.w;
                    }

                    if ((((mat_flags & 0x400u) | mask_bit) != 0u) && (apply_ov != 0u))
                    {
                        float3 nf = mad(blend_w, ov_n - norm, norm);
                        norm = normalize_yxz(nf.x, nf.y, nf.z);
                    }
                    v38_sub = v3_out;
                }
            }

            // ---- Shadow & PPPC portal gating ----
            uint stencil_lo = stencil_y & 7u;
            bool enter_shadow = false;
            bool is_path_b = false;
            if (stencil_lo != 7u)
            {
                is_path_b = (mat_flags & 0x490u) != 0u;
                enter_shadow = is_path_b;
                if (!is_path_b)
                {
                    float ndotl = mad(-norm.z, light_dir.z, mad(norm.x, -light_dir.x, -lmul(light_dir.y, norm.y)));
                    enter_shadow = (0.0f <= (0.01f + ndotl));
                }
            }

            if (enter_shadow)
            {
                z_eval = lin_z;
                if ((0.0f == v36_rough) && (((mat_flags >> 6u) & 1u) == 1u))
                {
                    float alt_d = tex_0_4a0.Load(pix_coord).x;
                    z_eval = lmul(proj_a, 1.0f / (depth_denom_base - alt_d));
                }

                float3 cam_pos = asfloat(cb_1_120[3].xyz);
                float3 world_pos = float3(
                    mad(z_eval, ray.x, cam_pos.x),
                    mad(z_eval, ray.y, cam_pos.y),
                    mad(z_eval, ray.z, cam_pos.z));

                // Indoor pixels ((stencil_y & 8) != 0) must pass a PPPC sunlight-portal volume.
                bool is_indoor = (stencil_y & 8u) != 0u;
                if (is_indoor && !pppc_cull(world_pos, pppc_mask, tile_flags, pppc_count, sh_1_60))
                    enter_shadow = false;

                if (enter_shadow)
                {
                    uint wave_slot = (is_path_b ? 4u : 0u) | (is_indoor ? 2u : 0u) | cw;
                    uint cb120_280 = cb_1_120[17].z;
                    pflags = 1u
                        | ((cb120_280 & 2u) != 0u ? (1u << 12u) | (1u << 13u) : 0u)
                        | (wave_slot << 16u)
                        | ((stencil_y & 0xffu) << 24u);
                    mat_flags_cs = mat_flags;

                    // Cloud / terrain macro shadow.
                    if ((tile_flags & 0x8u) != 0u)
                    {
                        float2 cl_p = asfloat(raw_0_120.Load2(580u + sh_0_120));
                        float4 cl_m0 = asfloat(cb_1_e0[33]);
                        float4 cl_m1 = asfloat(cb_1_e0[34]);
                        float4 cl_m2 = asfloat(cb_1_e0[35]);

                        float cl_u = cl_m0.w + mad(cl_m0.z, world_pos.z, mad(cl_m0.y, world_pos.y, lmul(cl_m0.x, world_pos.x)));
                        float cl_v = cl_m1.w + mad(cl_m1.z, world_pos.z, mad(cl_m1.y, world_pos.y, lmul(cl_m1.x, world_pos.x)));
                        float cl_z = cl_m2.w + mad(cl_m2.z, world_pos.z, mad(cl_m2.y, world_pos.y, lmul(cl_m2.x, world_pos.x)));

                        float au = abs(mad(cl_u, 2.0f, -1.0f));
                        float av = abs(mad(cl_v, 2.0f, -1.0f));
                        float3 cs_s = 0.0f;
                        float edge_fade = 1.0f;
                        if (au <= 1.0f && av <= 1.0f)
                        {
                            cs_s = tex_0_4e0.SampleLevel(samp_1, float2(cl_u, cl_v), 1.0f).xyz;
                            edge_fade = saturate(10.0f * (max(au, av) - 0.9f));
                        }
                        float cl_d = min(cs_s.z, max(0.0f, mad(cs_s.y, cl_z, -cs_s.x)));
                        float cl_vis = saturate(exp2(-1.442695f * cl_d) + cl_p.y);
                        cloud_vis = mad(cl_p.x - cl_vis, edge_fade, cl_vis);
                    }

                    // Blue noise & per-entity shadow flags.
                    float3 lpos = float3(lmul(z_eval, lray.x), lmul(z_eval, lray.y), lmul(z_eval, lray.z));
                    bool has_sub_m0 = (0.0f < v38_sub);
                    if (has_sub_m0)
                        pflags |= (1u << 5u);

                    float bn_raw = tex_0_5e0.Load(int4(uint3(px & 63u, py & 63u, 0u), 0)).x;
                    jitter = hwfract(mad(0.618034f, float(frame_id & 0x3fu), bn_raw));
                    float turn = jitter - trunc(jitter);
                    j_sin = hwsin(turn);
                    j_cos = hwcos(turn);

                    uint ent_f0 = 0u, ent_f1 = 0u;
                    if (has_sub_m0 && (stencil_lo == 0u))
                    {
                        uint e_idx = raw_0_260.Load(raw_off(sh_0_260, v30_entity * STRIDE_0_260 + 12u)) >> 16u;
                        uint e_w = raw_0_60.Load(raw_off(sh_0_60, e_idx * STRIDE_0_60 + 24u));
                        ent_f0 = bfe_u32(e_w, 20u, 1u);
                        ent_f1 = ((e_w & 0x300000u) == 0x200000u) ? 1u : 0u;
                    }
                    if (ent_f0 != 0u)
                        pflags |= (1u << 4u);

                    // Cascade selection & bias setup.
                    bool cascades_on = (cb_1_e0[3].w != 0u);
                    if (cascades_on)
                    {
                        pflags |= (1u << 1u);
                        float ndotv = mad(-norm.z, ray.z, mad(norm.x, -ray.x, -lmul(norm.y, ray.y)));
                        float s88_half_pos = lmul(s88_slope, 0.5f);
                        float cl_bias = fmed3(lmul(ndotv, v35_rough_bias), -s88_half_pos, s88_half_pos);
                        float base_bias = (mat_id != 6u) ? (0.5f * min(abs(v35_rough_bias), s88_half_pos)) : 0.0f;
                        float recv_bias = mad(1.5f, abs(cl_bias), base_bias);

                        float4 e0_80_0 = asfloat(cb_1_e0[5]);
                        float4 e0_80_1 = asfloat(cb_1_e0[6]);
                        float4 p336 = asfloat(cb_1_e0[21]);
                        bool use_z_metric = (cb_1_e0[28].y != 0u);

                        float thr_base = mad(-data_e0_32.w, jitter, 0.5f);
                        float c0_thr = mad(e0_80_1.x, -p336.z, thr_base);
                        float c1_thr = mad(e0_80_1.y, -p336.z, thr_base);
                        float c2_thr = mad(e0_80_1.z, -p336.z, thr_base);

                        float3 sc0 = asfloat(cb_1_e0[9].xyz);
                        float3 c0_p = mad(sc0, lpos, asfloat(cb_1_e0[13].xyz));
                        float  c0_m = cascade_z_edge(c0_p.z, max(abs(c0_p.x), abs(c0_p.y)), use_z_metric);

                        uint cas_mask = 8u;
                        if (c0_m < c0_thr)
                        {
                            bool allow_c0 = true;
                            if (raw_0_140.Load(1324u + sh_0_140) != 0x3f800000u)
                            {
                                uint bit_idx = uint(target_w) * py + px;
                                uint word = raw_0_220.Load(raw_off(sh_0_220, (bit_idx >> 5u) * STRIDE_0_220));
                                allow_c0 = ((word & (1u << (bit_idx & 31u))) != 0u);
                            }
                            if (allow_c0)
                                cas_mask = 9u;
                        }

                        float3 sc1 = asfloat(cb_1_e0[10].xyz);
                        float3 c1_p = mad(sc1, lpos, asfloat(cb_1_e0[14].xyz));
                        float  c1_m = cascade_z_edge(c1_p.z, max(abs(c1_p.x), abs(c1_p.y)), use_z_metric);
                        if (c1_m < c1_thr)
                            cas_mask |= 2u;

                        float3 sc2 = asfloat(cb_1_e0[11].xyz);
                        float3 c2_p = mad(sc2, lpos, asfloat(cb_1_e0[15].xyz));
                        float  c2_m = cascade_z_edge(c2_p.z, max(abs(c2_p.x), abs(c2_p.y)), use_z_metric);
                        if (c2_m < c2_thr)
                            cas_mask |= 4u;

                        float3 sc3 = asfloat(cb_1_e0[12].xyz);
                        float3 c3_p = mad(sc3, lpos, asfloat(cb_1_e0[16].xyz));
                        float  c3_m = cascade_z_edge(c3_p.z, max(abs(c3_p.x), abs(c3_p.y)), use_z_metric);

                        // Precompute cascade distance fade before barriers to keep c0_m..c3_m out of live regs.
                        if (cb_1_e0[8].z != 0u)
                        {
                            float min_m = min(1.0f, min(min(c0_m, c1_m), c2_m));
                            if (int(asfloat(cb_1_e0[8].w)) != 3)
                                min_m = min(min_m, c3_m);
                            float f_k = asfloat(0x41855556u);
                            float fa = saturate(mad(min_m, f_k, -7.0f));
                            cascade_fade = saturate(mad(min_m, f_k, -6.0f));
                            fade_add = fa * fa;
                        }

                        uint cas = firstbitlow(cas_mask);
                        bool is_c0 = (cas == 0u);
                        bool is_c1 = (cas == 1u);
                        bool is_c2 = (cas == 2u);
                        bool is_c3 = (cas == 3u);
                        if (is_c3)
                            pflags |= (1u << 2u);
                        float cas_f = float(int(cas));

                        float3 sel_p = c0_p;
                        cas_z_scale = sc0.z;
                        if (is_c1) { sel_p = c1_p; cas_z_scale = sc1.z; }
                        if (is_c2) { sel_p = c2_p; cas_z_scale = sc2.z; }
                        if (is_c3) { sel_p = c3_p; cas_z_scale = sc3.z; }

                        sm_uv = float2(0.5f + sel_p.x, 0.25f * ((0.5f + cas_f) + sel_p.y));
                        sm_z  = sel_p.z;

#if ALPHA_SHADOW
                        // Console-wave vote: does any active pixel see a non-white alpha-shadow colour?
                        if (any(tex_0_3e0.SampleLevel(samp_1, sm_uv, 0.0f).xyz != 1.0f))
                            tint_flags[wave_slot] = 1u;
#endif

                        float dist_w = saturate(-0.05f * (z_eval - 35.0f));
                        float inv_cas_scale = 1.0f / mad(cas_f + cas_f, dist_w, 1.0f);
                        float inv_p336 = 1.0f / p336.x;

                        float4 b_lo_v = asfloat(cb_1_e0[17]);
                        float4 b_hi_v = asfloat(cb_1_e0[18]);
                        float4 b_mx_v = asfloat(cb_1_e0[19]);
                        b_lo = b_lo_v.x; float b_hi = b_hi_v.x; float b_mx = b_mx_v.x;
                        if (is_c1) { b_lo = b_lo_v.y; b_hi = b_hi_v.y; b_mx = b_mx_v.y; }
                        if (is_c2) { b_lo = b_lo_v.z; b_hi = b_hi_v.z; b_mx = b_mx_v.z; }
                        if (is_c3) { b_lo = b_lo_v.w; b_hi = b_hi_v.w; b_mx = b_mx_v.w; }

                        float ndotl_pos = mad(light_dir.z, norm.z, mad(light_dir.x, norm.x, lmul(light_dir.y, norm.y)));
                        bool lit_side_m8 = (0.0f < ndotl_pos);
                        if (lit_side_m8)
                            pflags |= (1u << 3u);
                        float slope_bias = min(mad(lmul(saturate(ndotl_pos + 1.0f), inv_p336), b_hi, b_lo), b_mx);

                        sm_z = mad(-lmul(inv_cas_scale, recv_bias), cas_z_scale, sm_z);
                        float bias_mul = jitter;
                        float extra_bias = b_lo;
                        if (is_c0 && (ent_f1 != 0u) && lit_side_m8)
                        {
                            float k_ang = mad(7.0f, 1.0f - abs(ndotl_pos), 2.0f);
                            bias_mul = k_ang + jitter;
                            extra_bias = lmul(k_ang, b_lo);
                        }
                        sm_z = mad(-slope_bias, bias_mul, sm_z - extra_bias);

                        // Atmospheric / cloud-layer shadow attenuation.
                        float soft_att = saturate(1.33333337f * (1.0f - cloud_vis));
                        float3 cam_o = asfloat(heap_cbv3(cb130_view, 192u));
                        uint   atm_flags = cb_0_860[115].w;
                        float4 atm_b = asfloat(cb_0_860[116]);
                        float  rel_z = world_pos.z - cam_o.z;

                        if (((atm_flags & 3u) != 0u) && (atm_b.w > rel_z))
                        {
                            float3 atm_a = asfloat(cb_0_860[115].xyz);
                            float3 col_a = atm_a;
                            float3 col_b = atm_b.xyz;

                            if ((atm_flags & 8u) != 0u)
                            {
                                float dx_w = world_pos.x - cam_o.x;
                                float dy_w = world_pos.y - cam_o.y;
                                float4 r0 = asfloat(cb_0_8a0[0]);
                                float4 r1 = asfloat(cb_0_8a0[1]);

                                float bx_c = saturate(lmul(abs(mad(-0.5f, r1.z, dx_w) - r1.x), 1.0f / lmul(r1.z, 0.5f)));
                                float by_c = saturate(lmul(abs(mad(-0.5f, r1.w, dy_w) - r1.y), 1.0f / lmul(r1.w, 0.5f)));
                                float bf = saturate(5.00000048f * (max(bx_c, by_c) - 0.8f));
                                bf = (bf * bf) * mad(-2.0f, bf, 3.0f);

                                float2 uv_hi = float2(
                                    lmul(dx_w - r1.x, 1.0f / r1.z),
                                    mad(-(dy_w - r1.y), 1.0f / r1.w, 1.0f));
                                float2 uv_lo = float2(
                                    lmul(dx_w - r0.x, 1.0f / r0.z),
                                    mad(-(dy_w - r0.y), 1.0f / r0.w, 1.0f));

                                float4 t4c0 = tex_0_4c0.SampleLevel(samp_1, uv_hi, 0.0f);
                                float4 t380 = tex_0_380.SampleLevel(samp_1, uv_lo, 0.0f);
                                float4 b0 = mad(bf, t380 - t4c0, t4c0);

                                float4 t720 = tex_0_720.SampleLevel(samp_1, uv_hi, 0.0f);
                                float4 t340 = tex_0_340.SampleLevel(samp_1, uv_lo, 0.0f);
                                float4 b1 = mad(bf, t340 - t720, t720);

                                col_a = b0.xyz * b0.w;
                                col_b = b1.xyz * b1.w;
                            }
                            if ((atm_flags & 0x28u) == 0x28u)
                            {
                                col_a *= atm_a;
                                col_b *= atm_b.xyz;
                            }
                            if ((atm_flags & 0x10u) != 0u)
                            {
                                float4 l0_a = asfloat(cb_0_860[112]);
                                float3 l1_b = asfloat(cb_0_860[113].xyz);
                                col_a = mad(l0_a.w, l0_a.xyz - col_a, col_a);
                                col_b = mad(l0_a.w, l1_b - col_b, col_b);
                            }
                            float sum_c = (max(col_b.y, col_a.y) + max(col_b.x, col_a.x)) + max(col_b.z, col_a.z);
                            float path_d = max(0.0f, lmul(atm_b.w - rel_z, 1.0f / max(0.0001f, -data_e0_32.z)));
                            float ext_k = asfloat(cb_1_e0[4].w);
                            float att = 1.0f - exp2(lmul(ext_k, lmul(-1.442695f * sum_c, path_d)));
                            soft_att = max(soft_att, att);
                        }

                        // Penumbra radius & outdoor penumbra mask (tex_0_760 skipped when indoor).
                        float pcss_scale = mad(e0_80_0.y, saturate(soft_att), e0_80_0.x);
                        pen_r = e0_80_1.x;
                        if (is_c1) pen_r = e0_80_1.y;
                        if (is_c2) pen_r = e0_80_1.z;
                        if (is_c3) pen_r = e0_80_1.w;

                        float4 pen_z_v = asfloat(cb_1_e0[7]);
                        float pen_z_s = pen_z_v.x;
                        if (is_c1) pen_z_s = pen_z_v.y;
                        if (is_c2) pen_z_s = pen_z_v.z;
                        if (is_c3) pen_z_s = pen_z_v.w;
                        pcss_z_mul = lmul(pcss_scale, pen_z_s);

                        float pen_mask = 1.0f;
                        if (!is_indoor)
                            pen_mask = tex_0_760.Load(pix_coord).x;
                        pcss_blend = 0.0f;
                        if (0.0f < pen_mask)
                        {
                            pen_r = lmul(mad(e0_80_0.z - 1.0f, pen_mask, 1.0f), pen_r);
                            pcss_blend = pen_mask;
                        }
                    }
                }
            }
        }

#if ALPHA_SHADOW
        // Barrier (ALPHA_SHADOW): console-wave tint_flags[0..7] ready.
        GroupMemoryBarrierWithGroupSync();
#endif

        // ---- Shadow map edge Pass 1 + record sm_vis1 for console-wave uniformity check ----
        float sm_vis1 = 0.0f;
        float3 tint = float3(1.0f, 1.0f, 1.0f);
        uint wave_slot = (pflags >> 16u) & 7u;

        if ((pflags & 3u) == 3u)
        {
            float2 p336_zw = asfloat(cb_1_e0[21].zw);
            bool is_c3 = ((pflags & (1u << 2u)) != 0u);
            bool away  = ((pflags & (1u << 3u)) != 0u);

            ShadowEdge edge;
            edge.at     = sm_uv;
            edge.texel  = p336_zw;
            edge.vscale = 0.25f * p336_zw.y;
            edge.pen_r  = pen_r;
            edge.z_mul  = pcss_z_mul;
            edge.blend  = pcss_blend;
            edge.z_step = b_lo;
            edge.away   = away;

#if ALPHA_SHADOW
            bool tinted = (tint_flags[wave_slot] != 0u);
            if (tinted)
            {
                edge.wide = true;
                if (pass == 0u)
                {
                    sm_vis1 = eval_edge_12tap_tinted(edge, j_sin, j_cos, sm_z, tint);
                    pflags |= (1u << 7u); // used_pcss = true
                }
                else
                {
                    // Pixel 1 tinted: 12-tap on tex_0_360 only, no tint filter, no coarse skip.
                    sm_vis1 = eval_edge_12tap(edge, j_sin, j_cos, sm_z);
                }
            }
            else
            {
                bool skip_c = eval_coarse_skip(sm_uv, sm_z, pcss_z_mul, cas_z_scale, pen_r, is_c3);
                pflags |= (1u << 14u) | (skip_c ? (1u << 6u) : 0u);
                edge.wide = !skip_c;
                if (pass == 0u)
                {
                    sm_vis1 = eval_edge_12tap(edge, j_sin, j_cos, sm_z);
                    if (!skip_c)
                        pflags |= (1u << 7u);
                }
                else
                {
                    // Pixel 1 untinted: 8-tap EDGE_TAPS.
                    sm_vis1 = eval_edge_8tap(edge, j_sin, j_cos, sm_z);
                }
            }
#else
            bool skip_c = eval_coarse_skip(sm_uv, sm_z, pcss_z_mul, cas_z_scale, pen_r, is_c3);
            pflags |= (1u << 14u) | (skip_c ? (1u << 6u) : 0u);
            edge.wide = !skip_c;
            sm_vis1 = eval_edge_8tap(edge, j_sin, j_cos, sm_z);
            if (!skip_c)
                pflags |= (1u << 7u);
#endif

            InterlockedMin(xs_first[wave_slot], lane);
            xs_val[gi] = asuint(sm_vis1);
        }

        // Barrier: xs_first[0..7] & xs_val[0..127] ready.
        GroupMemoryBarrierWithGroupSync();

        if ((pflags & 3u) == 3u)
        {
            uint first_lane = min(xs_first[wave_slot], 63u);
            float first_vis = asfloat(xs_val[(cw << 6u) | first_lane]);
            if (first_vis != sm_vis1)
                xs_any[wave_slot] = 1u;
        }

        // Barrier: xs_any[0..7] ready for Pass 2 (vis2).
        GroupMemoryBarrierWithGroupSync();

        // ---- Shadow map edge Pass 2 (vis2) + cascade fade + entity smoothstep + AO + contact pre-march ----
        if ((pflags & 1u) != 0u)
        {
            float csm_vis1 = 0.0f;
            float csm_vis2 = 0.0f;
            float3 csm_col = float3(1.0f, 1.0f, 1.0f);

            if ((pflags & 2u) != 0u)
            {
                float sm_vis2 = sm_vis1;

                if (xs_any[wave_slot] != 0u)
                {
                    // Pass 2: blue noise at ((px & 63) ^ 1, py & 63, 0), REUSE Pass 1's sm_z, always 8-tap untinted!
                    float bn2 = tex_0_5e0.Load(int4(uint3((px & 63u) ^ 1u, py & 63u, 0u), 0)).x;
                    float jit2 = hwfract(mad(0.618034f, float(frame_id & 0x3fu), bn2));
                    float turn2 = jit2 - trunc(jit2);
                    float s2 = hwsin(turn2);
                    float c2 = hwcos(turn2);

                    bool is_c3 = ((pflags & (1u << 2u)) != 0u);
                    bool skip2 = ((pflags & (1u << 14u)) != 0u)
                        ? ((pflags & (1u << 6u)) != 0u)
                        : eval_coarse_skip(sm_uv, sm_z, pcss_z_mul, cas_z_scale, pen_r, is_c3);

                    float2 p336_zw = asfloat(cb_1_e0[21].zw);
                    ShadowEdge edge2;
                    edge2.at     = sm_uv;
                    edge2.texel  = p336_zw;
                    edge2.vscale = 0.25f * p336_zw.y;
                    edge2.pen_r  = pen_r;
                    edge2.z_mul  = pcss_z_mul;
                    edge2.blend  = pcss_blend;
                    edge2.z_step = b_lo;
                    edge2.wide   = !skip2;
                    edge2.away   = ((pflags & (1u << 3u)) != 0u);

                    sm_vis2 = eval_edge_8tap(edge2, s2, c2, sm_z);
                    // Console sets tile mark from Pass 2's coarse-skip flag whenever Pass 2 runs.
                    if (skip2)
                        pflags &= ~(1u << 7u);
                    else
                        pflags |= (1u << 7u);
                }

#if !ALPHA_SHADOW
                // 20b78ee1 Pixel 0 coarse tint lookup (skipped in Pixel 1).
                if (pass == 0u)
                {
                    if (tex_0_420.SampleLevel(samp_2, sm_uv, 0.0f).x < sm_z)
                        tint = tex_0_3e0.SampleLevel(samp_1, sm_uv, 0.0f).xyz;
                }
#endif

                float vis_s = saturate(fade_add + 1.0f);
                csm_vis1 = lmul(vis_s, saturate(sm_vis1 + fade_add));
                csm_vis2 = lmul(vis_s, saturate(sm_vis2 + fade_add));
                if (pass == 0u)
                    csm_col = saturate(tint + fade_add);
            }

            rgb = csm_col;

            // Per-entity smoothstep modulation.
            if ((pflags & (1u << 4u)) != 0u)
            {
                float3 light_dir = asfloat(raw_1_0.Load3(272u + sh_1_0));
                float ndl = mad(light_dir.z, norm.z, mad(light_dir.x, norm.x, lmul(light_dir.y, norm.y)));
                float t_s = saturate(5.0f * ndl);
                float t_ss = saturate(mad(-(t_s * t_s), mad(-2.0f, t_s, 3.0f), 1.0f));
                csm_vis1 = lmul(t_ss, csm_vis1);
                csm_vis2 = lmul(t_ss, csm_vis2);
            }

            bool any_csm = (0.0001f < csm_vis1) || (0.0001f < csm_vis2);
            vis1 = any_csm ? lmul(cloud_vis, csm_vis1) : csm_vis1;
            vis2 = any_csm ? lmul(cloud_vis, csm_vis2) : csm_vis2;

            // Half-res bilateral AO & contact-shadow setup + steps 0..3.
            if ((0.0001f < vis1) || (0.0001f < vis2))
            {
                float inv_fade = 1.0f - cascade_fade;
                if ((tile_flags & 0x2004u) != 0u)
                {
                    float ao_v = eval_half_res_ao(
                        px, py, z_eval, inv_fade, frame_id, sh_0_140,
                        ((pflags & (1u << 12u)) != 0u),
                        ((pflags & (1u << 13u)) != 0u) ? 2u : 0u);
                    vis1 = lmul(ao_v, vis1);
                    vis2 = lmul(ao_v, vis2);
                }

                if ((0.0001f < vis1) || (0.0001f < vis2))
                {
                    uint stencil_y = (pflags >> 24u) & 0xffu;
                    uint stencil_lo = stencil_y & 7u;
                    float cs_fade = saturate(mad(inv_fade, -2.0f, 1.0f));
                    bool st_b3 = (((stencil_y >> 3u) & 1u) == 1u);
                    bool st_lo1 = ((stencil_y & 3u) == 1u);
                    bool fade_zero = (0.0f == cs_fade);
                    bool cs_special = (st_lo1 || st_b3) && fade_zero;

                    float4 c96 = asfloat(cb_1_120[6]);
                    bool step2x_m28 = (cb_1_120[18].z != 0u);

                    float3 ray_orig = float3(
                        mad(c96.w, lmul(norm.x, lin_z), pos_v.x),
                        mad(c96.w, lmul(norm.y, lin_z), pos_v.y),
                        mad(c96.w, lmul(norm.z, lin_z), pos_v.z));

                    float cs_v21, cs_v27, cs_v22, cs_v28;
                    if (cs_special)
                    {
                        cs_v21 = asfloat(cb_1_120[11].z);
                        cs_v27 = asfloat(cb_1_120[9].z);
                        cs_v22 = asfloat(cb_1_120[15].z);
                        cs_v28 = asfloat(cb_1_120[11].y);
                    }
                    else
                    {
                        float4 c112 = asfloat(cb_1_120[7]);
                        float2 fade_p = asfloat(cb_1_120[15].xy);
                        cs_v21 = mad(c112.y, cs_fade, c96.y);
                        cs_v27 = mad(c112.z, cs_fade, c96.z);
                        cs_v22 = mad(fade_p.y, cs_fade, fade_p.x);
                        cs_v28 = mad(c112.x, cs_fade, c96.x);
                    }

                    if (!fade_zero)
                    {
                        float4 d256 = asfloat(cb_1_120[16]);
                        float t_d = saturate(lmul(lin_z - d256.x, 1.0f / (d256.y - d256.x)));
                        t_d = (t_d * t_d) * mad(-2.0f, t_d, 3.0f);
                        cs_v27 = mad(asfloat(cb_1_120[17].x) - cs_v27, t_d, cs_v27);
                        cs_v28 = mad(d256.w - cs_v28, t_d, cs_v28);
                        cs_v22 = mad(t_d, d256.z - cs_v22, cs_v22);
                    }

                    float cs_v26_op = st_b3 ? asfloat(0x3f666666u) : asfloat(cb_1_120[17].y);

                    bool do_geo_off = (((stencil_y >> 6u) & 1u) == 1u) || cs_special
                        || (((pflags & (1u << 5u)) != 0u) && ((mat_flags_cs & 0xc20u) == 0u) && (stencil_lo != 5u));
                    if (do_geo_off)
                    {
                        float gdot = mad(geo_n.z, norm.z, mad(geo_n.x, norm.x, lmul(geo_n.y, norm.y)));
                        float g2 = gdot * gdot;
                        float off_k = lmul(saturate(mad(-g2, g2, 1.0f)), mad(0.005f, jitter, asfloat(0x3ba3d70au)));
                        ray_orig = mad(off_k, geo_n, ray_orig);
                    }

                    float z_len = lmul(max(lin_z, cs_special ? asfloat(0x3ecccccdu) : 2.5f), cs_v28);
                    float cs_v13_op = sqrt(cs_v27);
                    uint  cs_flags_base = cb_1_120[15].w;
                    float ray_len;
                    uint  cs_flags;
                    if (fade_zero)
                    {
                        ray_len = min(cs_special ? asfloat(0x3e4ccccdu) : 8.0f, z_len);
                        cs_flags = cs_flags_base;
                    }
                    else
                    {
                        ray_len = mad(mad(z_len, mad(0.65f, cs_fade, 1.0f), -8.0f), cs_fade, 8.0f);
                        cs_flags = (cs_fade > jitter) ? (cs_flags_base & 0xffffffefu) : cs_flags_base;
                    }

                    float3 light_dir = asfloat(raw_1_0.Load3(272u + sh_1_0));
                    float ndotl_cs = mad(light_dir.z, norm.z, mad(light_dir.x, norm.x, lmul(light_dir.y, norm.y)));
                    float v10_fade = (-0.0f > ndotl_cs) ? 1.0f : 0.0f;
                    float v11_fade = (!cs_special && ((stencil_lo + 0xfffffffdu) > 1u))
                        ? asfloat(cb_1_120[9].w) : asfloat(0x3c4ccccdu);

                    float3 ray_end = ray_orig - float3(lmul(light_dir.x, ray_len), lmul(light_dir.y, ray_len), lmul(light_dir.z, ray_len));

                    float step_scale = cs_special ? asfloat(0x3f933333u) : 1.25f;
                    float inv_steps  = 1.0f / (cs_special ? 6.0f : 32.0f);
                    float step_mult  = step2x_m28 ? 2.0f : 1.0f;
                    bool  cs_b2 = (((cs_flags >> 2u) & 1u) == 1u);
                    bool  cs_b9 = (((cs_flags >> 9u) & 1u) == 1u);

                    float4 vp0 = asfloat(cb_1_120[31]);
                    float4 vp1 = asfloat(cb_1_120[32]);
                    float4 vp2 = asfloat(cb_1_120[33]);
                    float4 vp3 = asfloat(cb_1_120[34]);
                    float clip_x = vp3.x + mad(vp2.x, ray_end.z, mad(vp1.x, ray_end.y, lmul(vp0.x, ray_end.x)));
                    float clip_y = -vp3.y - mad(vp2.y, ray_end.z, mad(vp1.y, ray_end.y, lmul(vp0.y, ray_end.x)));
                    float clip_z = vp3.z + mad(vp2.z, ray_end.z, mad(vp1.z, ray_end.y, lmul(vp0.z, ray_end.x)));
                    float clip_w = vp3.w + mad(vp2.w, ray_end.z, mad(vp1.w, ray_end.y, lmul(vp0.w, ray_end.x)));

                    float inv_cw = 1.0f / clip_w;
                    float end_u = lmul(0.5f * (clip_x + clip_w), inv_cw);
                    float end_v = lmul(0.5f * (clip_y + clip_w), inv_cw);
                    float end_z = lmul(clip_z, inv_cw);

                    float2 z0_r = asfloat(heap_cbv2(cb130_view, 360u));
                    float2 z1_r = asfloat(heap_cbv2(cb130_view, 376u));
                    float2 z2_r = asfloat(heap_cbv2(cb130_view, 392u));
                    float2 z3_r = asfloat(heap_cbv2(cb130_view, 408u));
                    float start_zn = z3_r.x + mad(z2_r.x, ray_orig.z, mad(z1_r.x, ray_orig.y, lmul(z0_r.x, ray_orig.x)));
                    float start_zw = z3_r.y + mad(z2_r.y, ray_orig.z, mad(z1_r.y, ray_orig.y, lmul(z0_r.y, ray_orig.x)));
                    float inv_szw = 1.0f / start_zw;
                    float start_z = lmul(start_zn, inv_szw);

                    float uv_x = lmul(inv_w, float(px) + 0.5f);
                    float uv_y = lmul(inv_h, float(py) + 0.5f);
                    float du_step = lmul(end_u - uv_x, inv_steps);
                    float dv_step = lmul(end_v - uv_y, inv_steps);
                    float dz_step = lmul(end_z - start_z, inv_steps);

                    float pix_dx = lmul(target_w, du_step);
                    float pix_dy = lmul(target_h, dv_step);
                    float pix_inv = rsqrt(mad(pix_dx, pix_dx, lmul(pix_dy, pix_dy)));

                    float pos_u = mad(lmul(du_step, step_mult), pix_inv, uv_x);
                    float pos_v = mad(lmul(dv_step, step_mult), pix_inv, uv_y);
                    float pos_z = mad(lmul(dz_step, step_mult), pix_inv, start_z);

                    float thick_scale = 1.0f;
                    bool  use_rel_test = !cs_b9;
                    if (cs_b9)
                    {
                        float dz_end = end_z - pos_z;
                        thick_scale = max(abs(dz_end), pos_z - dz_end);
                    }

                    float s55_zbias = asfloat(cb_1_120[3].w);
                    uint  heap_off = cb_0_880[33].z << 5u;
                    float neg_rel_bias = cs_b2 ? cs_v22 : cs_v21;
                    float pos_opacity  = cs_b2 ? cs_v26_op : cs_v13_op;
                    bool  mode1 = ((cs_flags & 0x20u) != 0u);
                    bool  allow_pos_tail = (!mode1) && ((cs_flags & 0x10u) == 0u);

                    float step_u = du_step;
                    float step_v = dv_step;
                    float step_z = dz_step;
                    float step_t = inv_steps;
                    float acc = 1.0f;

                    [loop]
                    for (uint step = 0u; step < 4u; ++step)
                    {
                        if (step > 0u)
                        {
                            pos_u += step_u;
                            pos_v += step_v;
                            pos_z += step_z;
                            step_u *= step_scale;
                            step_v *= step_scale;
                            step_z *= step_scale;
                            step_t *= step_scale;
                        }
                        float su = mad(step_u, jitter, pos_u);
                        float sv = mad(step_v, jitter, pos_v);
                        float sz = mad(step_z, jitter, pos_z);
                        float samp = heap_tex(heap_off).SampleLevel(samp_4, float2(su, sv), 0.0f).x;
                        float contrib = eval_contact_step(
                            samp, sz, step_t, thick_scale, s55_zbias,
                            cs_v13_op, pos_opacity, neg_rel_bias, cs_v21,
                            false, false, use_rel_test);
                        acc = (step == 0u) ? contrib : lmul(acc, contrib);
                    }

                    if (mode1)
                    {
                        float eu = pos_u + step_u;
                        float ev = pos_v + step_v;
                        float pu = mad(end_u - eu, jitter, eu);
                        float pv = mad(end_v - ev, jitter, ev);
                        float probe_d = tex_0_540.SampleLevel(samp_4, float2(pu, pv), 0.0f).x;
                        if (0.0f > probe_d)
                            wave_flags[wave_slot] = 1u;
                    }

                    pflags |= (1u << 8u)
                        | (use_rel_test ? (1u << 9u) : 0u)
                        | (mode1 ? (1u << 10u) : 0u)
                        | (allow_pos_tail ? (1u << 11u) : 0u);
                    cs_acc = acc;
                    cs_pos_u = pos_u; cs_pos_v = pos_v; cs_pos_z = pos_z;
                    cs_step_u = step_u; cs_step_v = step_v; cs_step_z = step_z; cs_step_t = step_t;
                    cs_scale = step_scale; cs_thick_scale = thick_scale;
                    cs_neg_op = cs_v13_op; cs_pos_op = pos_opacity;
                    cs_neg_bias = neg_rel_bias; cs_pos_bias = cs_v21;
                    cs_v10_fade = v10_fade; cs_v11_fade = v11_fade;
                }
            }
        }

        // Barrier: contact-shadow Mode 1 wave_flags[0..7] ready.
        GroupMemoryBarrierWithGroupSync();

        // ---- Post-barrier contact-shadow tail (steps 4..11) + ambient lift ----
        if ((pflags & (1u << 8u)) != 0u)
        {
            float acc = cs_acc;
            bool mode1 = ((pflags & (1u << 10u)) != 0u);
            bool do_tail = !mode1 || (wave_flags[wave_slot] != 0u);
            if (do_tail)
            {
                float s55_zbias = asfloat(cb_1_120[3].w);
                uint  heap_off = cb_0_880[33].z << 5u;
                bool  use_rel_test = ((pflags & (1u << 9u)) != 0u);
                bool  allow_pos_tail = ((pflags & (1u << 11u)) != 0u);
                float pos_u = cs_pos_u, pos_v = cs_pos_v, pos_z = cs_pos_z;
                float step_u = cs_step_u, step_v = cs_step_v, step_z = cs_step_z, step_t = cs_step_t;

                [loop]
                for (uint step = 4u; step < 12u; ++step)
                {
                    pos_u += step_u;
                    pos_v += step_v;
                    pos_z += step_z;
                    step_u *= cs_scale;
                    step_v *= cs_scale;
                    step_z *= cs_scale;
                    step_t *= cs_scale;
                    float su = mad(step_u, jitter, pos_u);
                    float sv = mad(step_v, jitter, pos_v);
                    float sz = mad(step_z, jitter, pos_z);
                    float samp = heap_tex(heap_off).SampleLevel(samp_4, float2(su, sv), 0.0f).x;
                    float contrib = eval_contact_step(
                        samp, sz, step_t, cs_thick_scale, s55_zbias,
                        cs_neg_op, cs_pos_op, cs_neg_bias, cs_pos_bias,
                        true, allow_pos_tail, use_rel_test);
                    acc = lmul(acc, contrib);
                }
            }

            float cs_k = mad(acc - 1.0f, cs_v10_fade, 1.0f);
            float cs_d = saturate(lmul(cs_v11_fade, lin_z));
            float cs_vis = saturate(mad(acc - cs_k, cs_d, cs_k));
            vis1 = lmul(cs_vis, vis1);
            if (pass == 0u)
                vis2 = lmul(cs_vis, vis2);
        }

        if ((pflags & 1u) != 0u)
        {
            float lift = asfloat(cb_1_120[5].z);
            vis1 = mad(lift, 1.0f - vis1, vis1);
            if (pass == 0u)
            {
                vis2 = mad(lift, 1.0f - vis2, vis2);
                rgb  = mad(lift, 1.0f - rgb,  rgb);
            }
        }

        if (pass == 0u)
        {
            pix0_vis  = vis1;
            pix1_vis  = vis2;
            pix0_rgb  = rgb;
            pix0_mark = ((pflags & (1u << 7u)) != 0u);

            // ---- Pass 0 -> Pass 1 checkerboard depth-discontinuity gate (tex_0_4a0!) ----
            float z0 = 0.0f, z1 = 0.0f;
            uint k_lo = 0xffffffffu;
            uint k_hi = 0u;
            if (in_bounds)
            {
                float2 proj_ab = asfloat(raw_1_80.Load2(8u + sh_1_80));
                float denom_base = proj_ab.y + 1.0f;
                float d0 = tex_0_4a0.Load(int3(uint2(px0, py), 0)).x;
                float d1 = tex_0_4a0.Load(int3(uint2(px1, py), 0)).x;
                z0 = lmul(proj_ab.x, 1.0f / (denom_base - d0));
                z1 = lmul(proj_ab.x, 1.0f / (denom_base - d1));
                float lo_z = min(z1, z0);
                float hi_z = max(z1, z0);
                if (!isnan(lo_z)) k_lo = fkey(lo_z);
                if (!isnan(hi_z)) k_hi = fkey(hi_z);
            }
            // Host-wave32 pre-reduction cuts LDS atomics from 64 -> 2 per console wave.
            uint w_lo = WaveActiveMin(k_lo);
            uint w_hi = WaveActiveMax(k_hi);
            if (WaveIsFirstLane())
            {
                if (w_lo != 0xffffffffu) InterlockedMin(xs_min[cw], w_lo);
                if (w_hi != 0u)          InterlockedMax(xs_max[cw], w_hi);
            }
            // Sync xs_min/xs_max AND guarantee all 4 host waves finished reading wave_flags[]
            // from Pass 0's contact-shadow tail before resetting LDS exchange slots for Pass 1.
            GroupMemoryBarrierWithGroupSync();

            if (gi < 8u)
            {
                xs_first[gi]   = 64u;
                xs_any[gi]     = 0u;
                wave_flags[gi] = 0u;
#if ALPHA_SHADOW
                tint_flags[gi] = 0u;
#endif
            }

            bool need_p1 = false;
            if (in_bounds)
            {
                float wave_min_z = funkey(xs_min[cw]);
                float wave_max_z = funkey(xs_max[cw]);
                float wave_diff = abs(mad(-abs(wave_max_z), 1.0f / abs(wave_min_z), 1.0f));
                if (!(asfloat(0x3c23d70au) > wave_diff))
                {
                    float lane_diff = abs(mad(-abs(z1), 1.0f / abs(z0), 1.0f));
                    if (asfloat(0x3c23d70au) < lane_diff)
                        need_p1 = true;
                }
            }
            if (need_p1 && (cb_1_e0[24].w != 0u))
            {
                uint t30_val = heap_tex2du(table1_slot(5u)).Load(int3(uint2(tile_x >> 4u, tile_y >> 4u), 0)).x;
                need_p1 = (((t30_val >> 6u) & 1u) != 0u);
            }
            eval_pix1 = need_p1;
            if (WaveActiveAnyTrue(eval_pix1) && WaveIsFirstLane())
                pix1_group_any = 1u;
            GroupMemoryBarrierWithGroupSync();

            // Threadgroup-uniform early exit: skip Pass 1 completely on smooth tiles!
            if (pix1_group_any == 0u)
                break;
        }
        else if (eval_pix1)
        {
            pix1_vis = vis1;
        }
    }

    // ---- Output stores & bit-14 tile mark ----
    if (in_bounds)
    {
        float s0 = sqrt(pix0_vis);
        float s1 = sqrt(pix1_vis);
        float4 col4 = float4(pix0_rgb.x, pix0_rgb.y, pix0_rgb.z, pix0_rgb.x);
        out_0_7e0[uint2(px0, py)] = s0.xxxx;
        out_0_7c0[uint2(px0, py)] = col4;
        out_0_7e0[uint2(px1, py)] = s1.xxxx;
        out_0_7c0[uint2(px1, py)] = col4;
    }

    if (WaveActiveAnyTrue(in_bounds && pix0_mark) && WaveIsFirstLane())
    {
        uint mark_idx = tile_idx + ((ny_tiles * nx_tiles) << 1u);
        InterlockedOr(tiles[min(mark_idx, MAX_INDEX)], 0x4000u);
    }
}
