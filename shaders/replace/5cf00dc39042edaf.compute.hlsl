// SPDX-License-Identifier: GPL-3.0-or-later
// 5cf00dc39042edaf, compute: CS_GenerateShadowMasks_Checkerboard_NoHair.
// Structured Pascal-optimized replacement (SM 6.6, -HV 2021, -O3).
//
// Each 32-lane wave covers one 8x8 checkerboard tile (4x8 active half-res pixels). For every active
// local light in the tile's cluster list, the shader evaluates light attenuation/clipping, optional
// override + primary local shadow maps (cubemap or spot: 2-tap PCF, 6-tap PCF, and 8-tap PCSS
// blocker search + penumbra ring integration), 2x6-tap screen-space contact shadows, wave-level
// occluder AABB culling, tile variance classification, and 8-neighbor depth-guided checkerboard
// reconstruction.
//
// Key Pascal (sm_61) optimizations vs the raw GFX10->DXIL translation (~8,885 insts, ~179 live data):
// - Unifies the 2x duplicated override/primary shadow map evaluators into a single 1-or-2-pass
//   [loop] and merges both duplicated 8-tap cubemap PCSS paths (4x duplication -> 1x).
// - Uses branchless select() in cubemap_dir_to_uv_slice() and rolls 6-tap/8-tap PCF/PCSS loops
//   with pure-ALU tap generation (zero dynamic LDC constant-table indexing).
// - Re-rolls the unrolled 2x6-tap screen-space contact shadow raymarch into a 6-step [loop] using
//   the exact 1.3x geometric recurrence (zero LDC) to slash live VGPR pressure.
// - Tightens cross-loop register lifetimes: collapses N_geo (3 VGPRs) to 1 scalar extraScale,
//   avoids holding pre-scaled contactNormalBiasVec (3 VGPRs), pixCenter/startUV/noiseCoord (6 VGPRs),
//   cb128/cb130 scalars, and ud[1].w bit-shifts live across the shadow map evaluator.
// - Collapses the 27-way material-flag branch cascade into static const MAT_FLAGS[32].
// - Re-rolls the 8-neighbor checkerboard reconstruction into a pure-ALU nested loop with exact
//   edge clamping, and uses native integer div/mod for tile coordinates.
// - Preserves all promoted CBV/SRV/UAV sidecar bindings, static samplers s0..s3, wave-level
//   tileWord broadcast (zero LDS, zero barriers, ITS-safe on sm_70+), wave ops, and exact
//   zero-times-Inf semantics.

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
cbuffer Cb128 : register(b128, space1) { uint4 cb128[34]; };
cbuffer Cb129 : register(b129, space1) { uint4 cb129[26]; };
cbuffer Cb130 : register(b130, space1) { uint4 cb130[27]; };
cbuffer Cb131 : register(b131, space1) { uint4 cb131[6]; };

ByteAddressBuffer t128 : register(t128, space1);
ByteAddressBuffer t129 : register(t129, space1);
ByteAddressBuffer t130 : register(t130, space1);
ByteAddressBuffer table_lists : register(t252, space1);

ByteAddressBuffer t0_shadows   : register(t0, space2);
ByteAddressBuffer t1_lights    : register(t1, space2);
ByteAddressBuffer t2_occluders : register(t2, space2);
ByteAddressBuffer t3_subobj    : register(t3, space2);
ByteAddressBuffer t4_obj       : register(t4, space2);
ByteAddressBuffer t5_tile_off  : register(t5, space2);
ByteAddressBuffer t6_mat_basis : register(t6, space2);

Texture2DArray<float4> t7_noise      : register(t7, space2);
Texture3D<uint4>       t8_clusters   : register(t8, space2);
Texture2D<float4>      t9_depth      : register(t9, space2);
Buffer<float4>         t10_bitmask   : register(t10, space2);
Texture2D<float4>      t11_detail    : register(t11, space2);
Texture2D<uint4>       t12_stencil   : register(t12, space2);
Texture2D<float4>      t13_gbuf0     : register(t13, space2);
Texture2D<float4>      t14_gbuf1     : register(t14, space2);
Texture2D<float4>      t15_gbuf2     : register(t15, space2);
Texture2D<float4>      t16_depth_alt : register(t16, space2);
Texture2D<float4>      t17_gbuf3     : register(t17, space2);
Texture2D<float4>      t18_gbuf4     : register(t18, space2);
Texture2D<float4>      t19_gbuf5     : register(t19, space2);
Texture2D<uint4>       t20_tile_flg  : register(t20, space2);

RWByteAddressBuffer u0_pcss_list : register(u0, space2);
RWByteAddressBuffer u1_tile_list : register(u1, space2);
RWTexture2D<float4> u2_mask_a    : register(u2, space2);
RWTexture2D<float4> u3_mask_b    : register(u3, space2);
RWTexture2D<float4> u4_tile_map  : register(u4, space2);

SamplerState           s0 : register(s0, space0);
SamplerComparisonState s1 : register(s1, space0);
SamplerState           s2 : register(s2, space0);
SamplerState           s3 : register(s3, space0);

static const uint MAX_BYTE = 2147483584u;
static const uint MAX_HEAP = 134217727u; // 0x7ffffff

// 27-way material-flag LUT (exact match to original cascade & 191ecaed).
static const uint MAT_FLAGS[32] = {
    0x0u,     0x1u,     0x4u,     0x2u,     0x40u,    0x10u,    0x80u,    0x8u,
    0x1000u,  0x200u,   0x4000u,  0x8000u,  0x18000u, 0x5u,     0x8001u,  0x18001u,
    0x3u,     0x1001u,  0xcu,     0x2cu,    0xau,     0x422u,   0x622u,   0x240u,
    0x8040u,  0x8200u,  0x21000u, 0x21010u, 0x40000u, 0x2020u,  0x0u,     0x0u,
};

// Zero-safe multiply matching GCN v_mul_legacy_f32 (0 * Inf = 0), branchless.
float mulz(float a, float b) { return select(a == 0.0f, 0.0f, a * b); }

// Clamped frac matching translation (< 1.0f), branchless.
float frac_clamped(float x) {
    float f = frac(x);
    return select(f >= 1.0f, 0.99999994f, f);
}

// Clamped raw buffer byte address helpers.
uint clamp_off(uint off, uint sh) { return min(off, MAX_BYTE - sh) + sh; }
uint clamp_add(uint off, uint sh) { return min(off + sh, MAX_BYTE); }

// Octahedral normal decode (safe rsqrt with FLT_MIN clamp, branchless).
float3 decode_oct_safe(float2 e) {
    float ez = 1.0f - abs(e.x) - abs(e.y);
    float t = saturate(-ez);
    e.x += select(e.x >= 0.0f, -t, t);
    e.y += select(e.y >= 0.0f, -t, t);
    float3 v = float3(e.x, e.y, ez);
    return v * rsqrt(max(dot(v, v), 1.17549435e-38f));
}

// Octahedral normal decode (raw rsqrt + zero-safe mul, matching %625..%657, branchless).
float3 decode_oct_mulz(float2 e) {
    float ez = 1.0f - abs(e.x) - abs(e.y);
    float t = saturate(-ez);
    e.x += select(e.x >= 0.0f, -t, t);
    e.y += select(e.y >= 0.0f, -t, t);
    float3 v = float3(e.x, e.y, ez);
    float invL = rsqrt(dot(v, v));
    return float3(mulz(v.x, invL), mulz(v.y, invL), mulz(v.z, invL));
}

// Branchless GFX10 cubemap face projection (dir -> (u, v, float(face >> shiftBit))).
float3 cubemap_dir_to_uv_slice(float3 d, uint shiftBit) {
    float3 a = abs(d);
    bool zMaj = (a.z >= a.x) && (a.z >= a.y);
    bool yMaj = (a.y >= a.x);
    uint faceZ = select(d.z < 0.0f, 5u, 4u);
    uint faceY = select(d.y < 0.0f, 3u, 2u);
    uint faceX = select(d.x < 0.0f, 1u, 0u);
    uint face = select(zMaj, faceZ, select(yMaj, faceY, faceX));
    float ma = select(zMaj, d.z, select(yMaj, d.y, d.x));
    float sc = select(zMaj, select(d.z < 0.0f, -d.x, d.x),
                      select(yMaj, d.x, select(d.x < 0.0f, d.z, -d.z)));
    float tc = select(zMaj, -d.y,
                      select(yMaj, select(d.y < 0.0f, -d.z, d.z), -d.y));
    float inv2ma = 1.0f / abs(ma * 2.0f);
    return float3(sc * inv2ma + 0.5f, tc * inv2ma + 0.5f, float(face >> shiftBit));
}

// Branchless cube face tangent vector perpendicular to direction `dir`.
float3 cube_major_axis_tangent(float3 dir) {
    float3 a = abs(dir);
    bool notZ = (a.z < a.x) || (a.z < a.y);
    bool notY = (a.y < a.x) || (a.y < a.z);
    float sx = select(dir.x != 0.0f, select(dir.x < 0.0f, -1.0f, 1.0f), 0.0f);
    float sy = select(dir.y != 0.0f, select(dir.y < 0.0f, -1.0f, 1.0f), 0.0f);
    float sz = select(dir.z != 0.0f, select(dir.z < 0.0f, -1.0f, 1.0f), 0.0f);
    float tx = select(notZ, select(notY, 0.0f, -sy), -sz);
    float tz = select(notZ && notY, -sx, 0.0f);
    return float3(tx, 0.0f, tz);
}

// Shared branchless PCSS penumbra ring integration for 8-tap blocker search (zero LDC).
float integrate_pcss8_rings(float penumbra, float maxPen, float s6_sumA, uint blockedBits) {
    float p = max(0.03125f, saturate(mulz(penumbra, 1.0f / maxPen)));
    float p2 = p * p;
    float acc = 0.000325520843f * s6_sumA;
    acc += select((blockedBits &   1u) == 0u, saturate(min(0.00123596191f, p2) - 0.0009765625f), 0.0f);
    acc += select((blockedBits &   2u) == 0u, saturate(min(0.00953674316f, p2) - 0.00123596191f), 0.0f);
    acc += select((blockedBits &   4u) == 0u, saturate(min(0.0366363525f,  p2) - 0.00953674316f), 0.0f);
    acc += select((blockedBits &   8u) == 0u, saturate(min(0.100112915f,   p2) - 0.0366363525f),  0.0f);
    acc += select((blockedBits &  16u) == 0u, saturate(min(0.223403931f,   p2) - 0.100112915f),   0.0f);
    acc += select((blockedBits &  32u) == 0u, saturate(min(0.435806274f,   p2) - 0.223403931f),   0.0f);
    acc += select((blockedBits &  64u) == 0u, saturate(min(0.772476196f,   p2) - 0.435806274f),   0.0f);
    acc += select((blockedBits & 128u) == 0u, saturate(min(1.27442932f,    p2) - 0.772476196f),   0.0f);
    return acc / p2;
}

// Pure-ALU 8-tap rotated spiral vector for index i in 0..7 (zero LDC, bit-exact).
float2 pcss8_rot_offset(uint i, float cosA, float sinA, float scAxis, float scDiag, float r) {
    bool isDiag = (i >= 4u);
    float2 vAxis = select(i < 2u, float2(cosA, sinA), float2(-sinA, cosA));
    float2 vDiag = select(i < 6u, float2(cosA - sinA, cosA + sinA), float2(-(cosA + sinA), cosA - sinA));
    float2 base = select(isDiag, vDiag, vAxis);
    float sgn = select((i & 1u) != 0u, -1.0f, 1.0f);
    float sc = select(isDiag, scDiag, scAxis) * (r * sgn);
    return base * sc;
}

// Unified local shadow map evaluator (emitted ONCE via 1-or-2-pass loop in main).
// Returns (shadowA, shadowB, pcssUsedFlag_as_float).
float3 eval_local_shadow_map(
    int    smIdx,
    float3 basePos,
    float3 N,
    float  NdotL,
    float3 camOriginOffset,
    float  objNormalBias,
    float  normalBiasScale,
    float  t129_308,
    bool   facingFront,
    uint   pixBits,
    uint2  lightDirPacked,
    float  sinA,
    float  cosA,
    float  noiseJitter
) {
    uint sh0 = (ud[1].w >> 28u) & 12u;
    uint smBase = uint(smIdx) * 136u;
    uint smFlags = t0_shadows.Load(clamp_off(smBase, sh0));

    bool hasMatFlag1171 = (pixBits &  1u) != 0u;
    bool isMatFlag1214  = (pixBits &  4u) != 0u;
    bool isMatFlag1174  = (pixBits &  8u) != 0u;
    bool isStencilBit0  = (pixBits & 16u) != 0u;
    bool isStencilBit12 = (pixBits & 32u) != 0u;
    bool isSpecialMat   = (pixBits & 64u) != 0u;

    float NdotL_sat = saturate(NdotL);
    float posBias = objNormalBias + select(isSpecialMat, 0.155000001f, 0.0f);
    float3 pPos = basePos + posBias * N;

    float depthBiasExtra = 0.0f;
    if ((NdotL_sat > 0.0f) && (normalBiasScale < -0.00100000005f) && (facingFront || hasMatFlag1171)) {
        float3 pDir = pPos * rsqrt(max(dot(pPos, pPos), 1.17549435e-38f));
        float VdotN = dot(N, -pDir);
        float halfK = t129_308 * 0.5f;
        float clamped = max(min(VdotN * normalBiasScale, -halfK), min(max(VdotN * normalBiasScale, -halfK), halfK));
        depthBiasExtra = abs(clamped) / max(0.03125f, NdotL_sat);
    }

    bool backSideFlag = (NdotL <= 0.0f) && isMatFlag1174
        && select(facingFront, !(isStencilBit12 || isStencilBit0), (!isStencilBit12 && !isStencilBit0 && hasMatFlag1171));
    depthBiasExtra = select(backSideFlag, depthBiasExtra + 0.075000003f, depthBiasExtra);
    depthBiasExtra = select(isMatFlag1214, 0.0f, depthBiasExtra);

    float absNdotL = select(isMatFlag1214, 1.0f, saturate(abs(NdotL)));
    float biasSlope = absNdotL - 1.0f;
    float filterRad2 = asfloat(t0_shadows.Load(clamp_off(smBase + 96u, sh0)));
    float filterRad6 = asfloat(t0_shadows.Load(clamp_off(smBase + 112u, sh0)) & 0x7fffffffu);

    bool isFast2Tap = ((smFlags >> 5u) & 1u) != 0u;
    uint smType = select(smIdx >= 0, smFlags & 3u, 0u);

    // Load 3x3 shadow matrix + shadow origin offset (smBase + 16 .. +64) in 3 coherent Load4s.
    float4 m0 = asfloat(t0_shadows.Load4(clamp_off(smBase + 16u, sh0)));
    float4 m1 = asfloat(t0_shadows.Load4(clamp_off(smBase + 32u, sh0)));
    float4 m2 = asfloat(t0_shadows.Load4(clamp_off(smBase + 48u, sh0)));
    float3 row0 = float3(m0.x, m0.y, m0.z);
    float3 row1 = float3(m0.w, m1.x, m1.y);
    float3 row2 = float3(m1.z, m1.w, m2.x);
    float3 smOff = float3(m2.y, m2.z, m2.w);

    float3 rel = (pPos + smOff) + camOriginOffset;
    float3 lp = float3(dot(row0, rel), dot(row1, rel), dot(row2, rel));

    float depthScale = asfloat(t0_shadows.Load(clamp_off(smBase + 92u, sh0)));
    float depthConst = asfloat(t0_shadows.Load(clamp_off(smBase + 100u, sh0)));
    uint texIdx = t0_shadows.Load(clamp_off(smBase + 4u, sh0)) & MAX_HEAP;

    if (smType == 3u) {
        // ---- SPOT / 2D SHADOW MAP ----
        Texture2D<float4> smTex = ResourceDescriptorHeap[texIdx];
        float resX = float(((smFlags >> 8u) & 255u) << 7u);
        float resY = float(((smFlags >> 16u) & 255u) << 7u);
        float invResX = 1.0f / resX;
        float aspect = mulz(resX, 1.0f / resY);

        float invZ = 1.0f / lp.z;
        float2 uv0 = float2(mulz(lp.x, invZ) * -0.5f + 0.5f, mulz(lp.y, invZ) * 0.5f + 0.5f);
        float cmpBase = (length(rel) - depthBiasExtra) * depthScale - depthConst;

        if (isFast2Tap) {
            float2 uvA = uv0 + float2(filterRad2 * sinA, filterRad2 * aspect * cosA);
            float2 uvB = uv0 + float2(-filterRad2 * cosA, -filterRad2 * aspect * sinA);
            float sA = smTex.SampleCmpLevelZero(s1, uvA, cmpBase);
            float sB = smTex.SampleCmpLevelZero(s1, uvB, cmpBase);
            return float3(sA, sB, 0.0f);
        }

        // 6-tap PCF (3 taps for A, 3 negated taps for B).
        float rX = filterRad6;
        float rY = filterRad6 * aspect;
        float2 o0 = float2(rX * sinA, rY * cosA);
        float2 o1 = float2(-0.5f * rX * cosA, 0.5f * rY * sinA);
        float2 o2 = float2(0.25f * rX * cosA, -0.25f * rY * sinA);
        float c0 = length(o0) * biasSlope + cmpBase;
        float c1 = length(o1) * biasSlope + cmpBase;
        float c2 = length(o2) * biasSlope + cmpBase;

        float sumA = (smTex.SampleCmpLevelZero(s1, uv0 + o0, c0) +
                      smTex.SampleCmpLevelZero(s1, uv0 + o1, c1)) +
                      smTex.SampleCmpLevelZero(s1, uv0 + o2, c2);
        float sumB = (smTex.SampleCmpLevelZero(s1, uv0 - o0, c0) +
                      smTex.SampleCmpLevelZero(s1, uv0 - o1, c1)) +
                      smTex.SampleCmpLevelZero(s1, uv0 - o2, c2);
        float avgA = sumA * 0.333333343f;
        float avgB = sumB * 0.333333343f;

        float penR = asfloat(t0_shadows.Load(clamp_off(smBase + 76u, sh0)));
        if (penR <= 0.0f || penR < rX || NdotL <= 0.0f) {
            return float3(avgA, avgB, 0.0f);
        }

        // 8-tap PCSS blocker search for spot map (rolled pure-ALU loop, zero LDC).
        float cb130_26y_abs = abs(asfloat(cb130[26].y));
        float biasTerm = min(0.0199999996f, cb130_26y_abs * absNdotL + depthConst) * noiseJitter + penR * depthConst;
        float blockerSum = 0.0f;
        float weightSum = 0.0f;
        uint blockedBits = 0u;
        [loop]
        for (uint i = 0u; i < 8u; ++i) {
            float rf = 0.125f * float(i) + 0.1875f;
            float r = rf * rf;
            float2 rot = pcss8_rot_offset(i, cosA, sinA, 1.0f, 0.707000017f, r);
            float2 suv = uv0 + float2(penR * rot.x, penR * aspect * rot.y);
            float zSample = smTex.SampleLevel(s2, suv, 0.0f).x;
            float zCmp = cmpBase - r * biasTerm;
            bool blk = (zCmp > zSample);
            float w = select(blk, 1.0f - r, 0.0f);
            weightSum += w;
            blockerSum += w * zSample;
            blockedBits |= select(blk, 1u << i, 0u);
        }

        // Check bitmask encoding matching %4429..%4483:
        // bit 0 is SET when tap 0 IS blocked; bits 1..7 are SET when taps 1..7 are NOT blocked!
        // Thus mask == 1 iff ALL 8 taps are blocked (blockedBits == 0xffu).
        // `blockedBits == 0xffu` <=> `anyUnblocked = WaveActiveAnyTrue(blockedBits != 0xffu)`.
        // ALSO check: in %4493/%4069, taps 0..4 use `!blocked`, taps 5..7 use bit5/6/7 (also `!blocked`),
        // which is IDENTICAL to `((blockedBits >> i) & 1u) == 0u` for all i in 0..7!
        float avgBlocker = blockerSum / max(9.99999975e-06f, weightSum);
        float penumbra = select(weightSum != 0.0f, penR * (cmpBase - avgBlocker), 0.0f) / max(9.99999975e-05f, avgBlocker);
        bool anyUnblocked = WaveActiveAnyTrue(blockedBits != 0xffu);
        if (!anyUnblocked || penumbra <= 2.0f * invResX) {
            return float3(avgA, avgA, 0.0f);
        }
        float pcssVal = integrate_pcss8_rings(penumbra, penR, sumA, blockedBits);
        return float3(pcssVal, pcssVal, 1.0f);
    } else {
        // ---- CUBEMAP / 2D-ARRAY SHADOW MAP ----
        Texture2DArray<float4> smArr = ResourceDescriptorHeap[texIdx];
        uint shiftBit = (smFlags >> 6u) & 1u;
        float lenSq = dot(lp, lp);
        float dist = sqrt(lenSq);
        float invDist = rsqrt(max(lenSq, 1.17549435e-38f));
        float3 dir = -lp * invDist;
        float cmpBase = (dist - depthBiasExtra) * depthScale - depthConst;

        if (isFast2Tap) {
            float3 axis = cube_major_axis_tangent(dir);
            float3 T_raw = float3(axis.z * dir.y, axis.x * dir.z - axis.z * dir.x, -axis.x * dir.y);
            float3 T = T_raw * rsqrt(max(dot(T_raw, T_raw), 1.17549435e-38f));
            float3 B = cross(T, dir);
            float rad = 1.60000002f * abs(filterRad2);
            float2 rc = float2(rad * cosA, rad * sinA);
            float3 off = rc.x * T + rc.y * B;
            float cmp2 = 0.5f * (length(rc) * biasSlope) + cmpBase;
            float sA = smArr.SampleCmpLevelZero(s1, cubemap_dir_to_uv_slice(dir + off, shiftBit), cmp2);
            float sB = smArr.SampleCmpLevelZero(s1, cubemap_dir_to_uv_slice(dir - off, shiftBit), cmp2);
            return float3(sA, sB, 0.0f);
        }

        // Build tangent basis (T, B_unit) for 6-tap & 8-tap cubemap.
        uint areaType = lightDirPacked.y >> 30u;
        float3 T;
        if (areaType != 0u) {
            float3 smAxis = asfloat(t0_shadows.Load3(clamp_off(smBase + 64u, sh0)));
            float3 ortho = smAxis - dot(smAxis, dir) * dir;
            T = ortho * rsqrt(max(dot(ortho, ortho), 1.17549435e-38f));
        } else {
            T = cube_major_axis_tangent(dir);
        }
        float3 B_raw = cross(dir, T);
        float invBLen = rsqrt(dot(B_raw, B_raw));
        float3 B_unit = float3(mulz(B_raw.x, invBLen), mulz(B_raw.y, invBLen), mulz(B_raw.z, invBLen));

        // 6-tap PCF on cubemap (3-iteration [loop] x 2 symmetric taps).
        float r2 = filterRad6 + filterRad6;
        float3 vA = (r2 * sinA) * T;
        float3 vB = (r2 * cosA) * B_unit;
        float3 pPlus = vA + vB;
        float3 pMinus = vA - vB;

        float sumA = 0.0f;
        float sumB = 0.0f;
        [loop]
        for (uint k = 0u; k < 3u; ++k) {
            float3 dOff = select(k == 0u, pPlus, select(k == 1u, 0.5f * pMinus, -0.25f * pMinus));
            float cmpK = length(dOff) * biasSlope + cmpBase;
            sumA += smArr.SampleCmpLevelZero(s1, cubemap_dir_to_uv_slice(dir + dOff, shiftBit), cmpK);
            sumB += smArr.SampleCmpLevelZero(s1, cubemap_dir_to_uv_slice(dir - dOff, shiftBit), cmpK);
        }
        float avgA = sumA * 0.333333343f;
        float avgB = sumB * 0.333333343f;

        float2 pen01 = asfloat(t0_shadows.Load2(clamp_off(smBase + 76u, sh0)));
        float pen0 = pen01.x;
        float pen1 = pen01.y;
        float maxPen01 = max(pen0, pen1);
        if (maxPen01 <= 0.0f || filterRad6 > maxPen01 || NdotL <= 0.0f) {
            return float3(avgA, avgB, 0.0f);
        }

        float penY = select((areaType & 2u) == 0u, pen0, pen1);
        float maxPen = max(penY, pen0);
        float cb130_26y_abs = abs(asfloat(cb130[26].y));
        float biasJitter = min(0.0199999996f, cb130_26y_abs * absNdotL + depthConst) * noiseJitter;

        // Optional 1-tap wave uniformity early-out when flag bit 4 is set.
        if (((smFlags >> 4u) & 1u) != 0u) {
            float3 off1 = maxPen * (sinA * T + cosA * B_unit);
            float cmp1 = length(off1) * biasSlope + (cmpBase - biasJitter * length(float2(cosA, sinA)));
            float tap1 = smArr.SampleCmpLevelZero(s1, cubemap_dir_to_uv_slice(dir + off1, shiftBit), cmp1);
            float firstTap = WaveReadLaneFirst(tap1);
            if (!WaveActiveAnyTrue(tap1 != firstTap)) {
                return float3(avgA, avgA, 0.0f);
            }
        }

        // For capsule lights (areaType == 2), align secondary axis to light's rotated direction vector.
        float3 B8 = B_unit;
        if (areaType == 2u) {
            float3 lAxis = float3(
                f16tof32(lightDirPacked.x & 0xffffu),
                f16tof32(lightDirPacked.x >> 16u),
                f16tof32(lightDirPacked.y & 0xffffu)
            );
            lAxis *= rsqrt(max(dot(lAxis, lAxis), 1.17549435e-38f));
            float3 lRot = float3(dot(row0, lAxis), dot(row1, lAxis), dot(row2, lAxis));
            float3 lOrtho = lRot - dot(lRot, T) * T;
            B8 = lOrtho * rsqrt(max(dot(lOrtho, lOrtho), 1.17549435e-38f));
        }

        // 8-tap cubemap PCSS blocker search (rolled pure-ALU loop, 1 cubemap projection).
        float res = float(((smFlags >> 8u) & 255u) << 7u);
        float invRes = 1.0f / res;
        bool isRectArea = (areaType == 3u);
        float scAxis = select(isRectArea, 0.966215074f, 1.0f);
        float scDiag = select(isRectArea, 0.835924804f, 0.707000017f);
        float biasTerm = depthConst * maxPen + biasJitter;

        float blockerSum = 0.0f;
        float weightSum = 0.0f;
        uint blockedBits = 0u;
        [loop]
        for (uint i = 0u; i < 8u; ++i) {
            float rf = 0.125f * float(i) + 0.1875f;
            float r = rf * rf;
            float2 rot = pcss8_rot_offset(i, cosA, sinA, scAxis, scDiag, r);
            float3 sDir = dir + (pen0 * rot.x) * T + (penY * rot.y) * B8;
            float zSample = smArr.SampleLevel(s2, cubemap_dir_to_uv_slice(sDir, shiftBit), 0.0f).x;
            float zCmp = cmpBase - r * biasTerm;
            bool blk = (zCmp > zSample);
            float w = select(blk, 1.0f - r, 0.0f);
            weightSum += w;
            blockerSum += w * zSample;
            blockedBits |= select(blk, 1u << i, 0u);
        }

        float avgBlocker = blockerSum / max(9.99999975e-06f, weightSum);
        float penumbra = select(weightSum != 0.0f, maxPen01 * (cmpBase - avgBlocker), 0.0f) / max(9.99999975e-05f, avgBlocker);
        bool anyUnblocked = WaveActiveAnyTrue(blockedBits != 0xffu);
        if (!anyUnblocked || penumbra <= 2.0f * invRes) {
            return float3(avgA, avgA, 0.0f);
        }
        float pcssVal = integrate_pcss8_rings(penumbra, maxPen, sumA, blockedBits);
        return float3(pcssVal, pcssVal, 1.0f);
    }
}

[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gti : SV_GroupIndex) {
    uint lane = WaveGetLaneIndex();
    uint tid = (WaveReadLaneFirst(gti) & ~31u) + lane;
    uint localX = lane & 3u;
    uint localY = (tid >> 2u) & 7u;

    uint halfX = (gid.x << 2u) + localX;
    uint pixY = (gid.y << 3u) + localY;

    // Early tile reject (%0 -> %62).
    uint tileFlags = t20_tile_flg.Load(int3(halfX >> 3u, pixY >> 4u, 0)).x;
    uint sh128 = (ud[1].w & 3u) << 2u;
    uint sh129 = ud[1].w & 12u;
    uint frameIdx = t129.Load(1520u + sh129);

    if ((tileFlags & 64u) != 0u) {
        return;
    }

    // Light cluster range (%63 -> %8873).
    uint clX = WaveReadLaneFirst(halfX >> 2u);
    uint clY = WaveReadLaneFirst(pixY >> 3u);
    uint clRange = WaveReadLaneFirst(t8_clusters.Load(int4(clX, clY, 0, 0)).x);
    if (clRange == 0xffffffffu) {
        return;
    }

    // Checkerboard pixel coordinate & screen bounds check (%74 -> %8872).
    uint checker = (frameIdx + pixY) & 1u;
    uint pixX = (halfX << 1u) | checker;
    float4 screenDims = asfloat(t128.Load4(68u + sh128)); // (w, h, invW, invH)
    if (float(pixX) >= screenDims.x || float(pixY) >= screenDims.y) {
        return;
    }

    // Reconstruct view-space ray & linear depth (%95).
    float2 pixCenter = float2(float(pixX) + 0.5f, float(pixY) + 0.5f);
    float2 ndc = float2(pixCenter.x * 2.0f * screenDims.z - 1.0f, -pixCenter.y * 2.0f * screenDims.w + 1.0f);

    float4 cam0 = asfloat(t128.Load4(8u + sh128));
    float4 cam1 = asfloat(t128.Load4(24u + sh128));
    float3 cam2 = asfloat(t128.Load3(40u + sh128));
    float3 rayDir = float3(
        cam0.z * ndc.x + (cam0.w * ndc.y + cam1.x),
        cam1.y * ndc.x + (cam1.z * ndc.y + cam1.w),
        cam2.x * ndc.x + (cam2.y * ndc.y + cam2.z)
    );

    int3 pCoord = int3(pixX, pixY, 0);
    float rawDepth = t9_depth.Load(pCoord).x;
    uint stencilVal = t12_stencil.Load(pCoord).y;
    float g0w = t13_gbuf0.Load(pCoord).w;
    float4 g4 = t18_gbuf4.Load(pCoord);
    float4 g1 = t14_gbuf1.Load(pCoord);
    float4 g3 = t17_gbuf3.Load(pCoord);
    float4 g5 = t19_gbuf5.Load(pCoord);

    uint g0Byte = uint(g0w * 255.0f);
    uint matId = g0Byte & 31u;
    bool g0Bit7 = ((g0Byte >> 7u) & 1u) != 0u;

    uint nPack = uint(g4.y * 255.0f) | (uint(g4.z * 255.0f) << 8u) | (uint(g4.w * 255.0f) << 16u);
    float2 nOct = float2(nPack & 4095u, (nPack >> 12u) & 4095u) * 0.000488400517f - 1.0f;
    float3 N_base = decode_oct_safe(nOct);

    float t129_308 = asfloat(t129.Load(308u + sh129));
    float normalBiasBase = t129_308 * ((g3.x * 5.75904179f - 2.87952089f) * abs(g3.x * 2.0f - 1.0f));
    uint objId = (uint(g3.w * 255.0f) << 8u) | uint(g3.z * 255.0f);

    uint matFlags = MAT_FLAGS[matId];

    // Linear depth & world-relative position + geometric normal (%322..%457).
    float linearZ = mulz(cam0.x, 1.0f / ((cam0.y + 1.0f) - abs(rawDepth)));
    float3 basePos = linearZ * rayDir;

    int maxX = int(screenDims.x - 1.0f);
    int maxY = int(screenDims.y - 1.0f);
    int stepX = select(float(int(pixX)) == (screenDims.x - 1.0f), -1, 1);
    int stepY = select(float(int(pixY)) == (screenDims.y - 1.0f), -1, 1);
    int clampedX = clamp(int(pixX), 0, maxX);
    int clampedY = clamp(int(pixY), 0, maxY);
    int clampedNY = clamp(int(pixY) + stepY, 0, maxY);
    int clampedNX = clamp(int(pixX) + stepX, 0, maxX);

    float dY_raw = t9_depth.Load(int3(clampedX, clampedNY, 0)).x;
    float zY = mulz(cam0.x, 1.0f / ((cam0.y + 1.0f) - abs(dY_raw)));
    float zX = 0.0f;
    if (cam0.x != 0.0f) {
        float dX_raw = t9_depth.Load(int3(clampedNX, clampedY, 0)).x;
        zX = cam0.x / ((cam0.y + 1.0f) - abs(dX_raw));
    }

    float ndcX_step = (float(stepX) * 2.0f) * screenDims.z + ndc.x;
    float ndcY_step = (float(stepY) * -2.0f) * screenDims.w + ndc.y;
    float3 rayX = float3(
        cam0.z * ndcX_step + (cam0.w * ndc.y + cam1.x),
        cam1.y * ndcX_step + (cam1.z * ndc.y + cam1.w),
        cam2.x * ndcX_step + (cam2.y * ndc.y + cam2.z)
    );
    float3 rayY = float3(
        cam0.z * ndc.x + (cam0.w * ndcY_step + cam1.x),
        cam1.y * ndc.x + (cam1.z * ndcY_step + cam1.w),
        cam2.x * ndc.x + (cam2.y * ndcY_step + cam2.z)
    );

    float3 dPosX = rayX * zX - basePos;
    float3 dPosY = rayY * zY - basePos;
    float3 cr = cross(dPosY, dPosX);
    float3 nGeoTmp = cr * (rsqrt(dot(cr, cr)) * select(stepX != stepY, -1.0f, 1.0f));
    float invNGeo = rsqrt(dot(nGeoTmp, nGeoTmp));
    float3 N_geo = float3(mulz(nGeoTmp.x, invNGeo), mulz(nGeoTmp.y, invNGeo), mulz(nGeoTmp.z, invNGeo));
    bool isStencil4 = (stencilVal & 7u) == 4u;

    // Material / clear-coat / decal normal decode (%457..%1074).
    float normalBiasScale = normalBiasBase;
    float3 N_main = N_base;
    float3 N_alt = float3(0.0f, 0.0f, 1.0f);
    float oneMinusG3y = 1.0f - g3.y;
    uint sssPacked = asuint(g1.w);
    uint matFlagsOut = matFlags;

    if ((matFlags & 128u) != 0u) {
        N_alt = decode_oct_safe(g5.zw * 2.0f - 1.0f);
    } else {
        uint sh6 = (ud[1].w >> 16u) & 12u;
        if ((matFlags & 9216u) == 0u) {
            if ((matFlags & 5u) == 5u || (matFlags & 32769u) == 32769u ||
                (matFlags & 3u) == 3u || (matFlags & 4097u) == 4097u) {
                sssPacked = 0u;
            } else if ((matFlags & 12u) == 12u || (matFlags & 10u) == 10u) {
                if (g1.w > 0.0f) matFlagsOut |= 16u;
                sssPacked = asuint(g1.w);
            } else if ((matFlags & 32832u) == 32832u) {
                sssPacked = 0u;
            } else if ((matFlags & 4096u) != 0u) {
                if ((matFlags & 131072u) == 0u || (matFlags & 16u) == 0u) {
                    sssPacked = 0u;
                } else {
                    uint nib = (uint(g1.w * 255.0f) >> 4u) & 15u;
                    sssPacked = asuint(float(nib) * 0.0666666701f);
                }
            } else if ((matFlags & 16u) != 0u) {
                if (matId == 27u) {
                    uint nib = (uint(g1.w * 255.0f) >> 4u) & 15u;
                    sssPacked = asuint(float(nib) * 0.0666666701f);
                } else {
                    sssPacked = asuint(g1.w);
                }
            } else if ((matFlags & 16896u) != 0u) {
                sssPacked = 0u;
            } else {
                if (matFlags != 0u && (matFlags & 1u) == 0u && g1.w > 0.0f) {
                    matFlagsOut |= 16u;
                    sssPacked = asuint(g1.w);
                } else {
                    sssPacked = 0u;
                }
            }
        } else {
            uint linPix = uint(screenDims.x * float(pixY) + float(pixX));
            uint bitWord = asuint(t10_bitmask[linPix >> 5u].x);
            uint pixBit = bitWord & (1u << (linPix & 31u));

            float4 g2 = t15_gbuf2.Load(pCoord);
            uint n2Pack = uint(g2.x * 255.0f) | (uint(g2.y * 255.0f) << 8u) | (uint(g2.z * 255.0f) << 16u);
            float2 n2Oct = float2(n2Pack & 4095u, (n2Pack >> 12u) & 4095u) * 0.000488400517f - 1.0f;
            float3 N_coat = decode_oct_mulz(n2Oct);
            float coatWeight = 1.0f - g2.w;

            float3 N_blendA = N_coat;
            float3 N_blendB = N_base;
            uint blendFlag = 0u;
            float blendAlpha = 0.0f;

            if ((matFlags & 8192u) != 0u) {
                uint g5xByte = uint(g5.x * 255.0f);
                bool hasFlag = ((g5xByte & 128u) | pixBit) != 0u;
                blendFlag = select(hasFlag, (uint(g3.x * 255.0f) >> 6u) & 1u, 0u);
                if (pixBit != 0u) {
                    float3 m = lerp(N_base, N_coat, coatWeight);
                    N_blendA = m * rsqrt(max(dot(m, m), 1.17549435e-38f));
                    blendAlpha = coatWeight;
                } else {
                    N_blendA = N_coat;
                    blendAlpha = 0.0f;
                }
                N_blendB = N_base;
                matFlagsOut = matFlags | 16u;
                oneMinusG3y = 1.0f - g1.w;
                normalBiasScale = 0.0f;
                sssPacked = asuint(g5.w);
            } else if (((matFlags >> 10u) & 1u) != 0u) {
                uint g5x = uint(g5.x * 255.0f);
                uint g5y = uint(g5.y * 255.0f);
                uint basisId = ((g5y << 8u) & 1792u) | g5x;

                float3 bT = float3(1.0f, 0.0f, 0.0f);
                float3 bB = float3(0.0f, 1.0f, 0.0f);
                float3 bN = float3(0.0f, 0.0f, 1.0f);
                float3 N_det = N_base;

                if (basisId != 2047u) {
                    uint bOff = basisId << 5u;
                    float3 rawT = asfloat(t6_mat_basis.Load3(clamp_add(bOff, sh6)));
                    float3 rawN = asfloat(t6_mat_basis.Load3(clamp_add(bOff + 12u, sh6)));
                    bN = rawN;
                    float3 orthoT = rawT - dot(rawT, rawN) * rawN;
                    bT = orthoT * rsqrt(max(dot(orthoT, orthoT), 1.17549435e-38f));
                    float3 crB = cross(rawN, rawT);
                    bB = crB * rsqrt(max(dot(crB, crB), 1.17549435e-38f));

                    if (g5.z < 1.0f) {
                        float detScale = asfloat(cb131[3].z);
                        float detUvScale = asfloat(cb131[3].w);
                        float2 detTap = t11_detail.SampleLevel(s0, float2(g1.y, g1.z) * detUvScale, 0.0f).xy * 2.0f - 1.0f;
                        float3 perturb = (detTap.x * detScale) * bT + (detTap.y * detScale) * bB;
                        float3 dN = N_base + perturb * (1.0f - g5.z);
                        N_det = dN * rsqrt(max(dot(dN, dN), 1.17549435e-38f));
                    }
                }

                float3 mixedA = lerp(N_det, N_coat, coatWeight);
                N_blendA = mixedA * rsqrt(max(dot(mixedA, mixedA), 1.17549435e-38f));
                float waterMask = select((g5y & 8u) == 0u, g5.z, 0.0f);

                if (basisId != 2047u && waterMask > 0.0196078438f) {
                    float2 domeUv = float2(g1.y, g1.z) * 2.0f - 1.0f;
                    float3 dVec = domeUv.x * bT + domeUv.y * bB;
                    float dRad = length(domeUv);
                    float pScale = asfloat(cb131[5].x);
                    float pBlend = asfloat(cb131[5].y);
                    float pExp   = asfloat(cb131[5].z);
                    float domePow = exp2(mulz(pExp, log2(saturate(pScale * dRad))));
                    float3 dDir = -dVec * rsqrt(dot(dVec, dVec));
                    float3 wN = bN + (dDir - bN) * pBlend * (1.0f - domePow);
                    wN *= rsqrt(dot(wN, wN));
                    float3 fN = lerp(N_base, wN, waterMask);
                    float invFN = rsqrt(dot(fN, fN));
                    N_blendB = float3(mulz(fN.x, invFN), mulz(fN.y, invFN), mulz(fN.z, invFN));
                    matFlagsOut = matFlags | 2053u;
                } else {
                    N_blendB = N_base;
                    matFlagsOut = matFlags | 1u;
                }
                oneMinusG3y = 1.0f - g1.w;
                normalBiasScale = 0.0f;
                blendFlag = (uint(g3.x * 255.0f) >> 6u) & 1u;
                blendAlpha = coatWeight;
                sssPacked = 0u;
            } else {
                sssPacked = 0u;
            }

            if (((matFlagsOut & 1024u) | pixBit) != 0u) {
                if ((matFlagsOut & 1024u) != 0u) {
                    oneMinusG3y = 1.0f - g1.w;
                }
                if (blendFlag != 0u) {
                    float3 m = lerp(N_blendB, N_blendA, blendAlpha);
                    N_main = m * rsqrt(max(dot(m, m), 1.17549435e-38f));
                } else {
                    N_main = N_blendB;
                }
            } else {
                N_main = N_blendB;
            }
        }
    }

    // Quad depth exchange for non-packed checkerboard reconstruction (%1078..%1084).
    float zAcrossX = asfloat(QuadReadAcrossX(asuint(linearZ)));
    float zAcrossY = asfloat(QuadReadAcrossY(asuint(linearZ)));
    float zAcrossD = asfloat(QuadReadAcrossDiagonal(asuint(linearZ)));

    uint clStart = clRange & 65535u;
    uint clEnd = clRange >> 16u;
    if (clStart > clEnd) {
        return;
    }

    // Pre-loop derived pixel state — minimized & packed for Pascal VGPR budget!
    uint h1_7 = table_lists.Load(((ud[1].y >> 5u) << 2u) + 28u);

    uint stencilLow3 = stencilVal & 7u;
    bool useMainN = ((matFlagsOut & 128u) == 0u) || (stencilLow3 == 5u);
    float3 N = select(useMainN, N_main, N_alt);

    uint matFlagsEff = select((((matFlagsOut >> 10u) & 1u) != 0u) && (oneMinusG3y < 1.0f),
        matFlagsOut & 522239u, matFlagsOut);

    uint sssFinalBits = select((matFlagsOut & 160u) != 0u,
        sssPacked,
        select(((matFlagsOut >> 4u) & 1u) != 0u, asuint(saturate(oneMinusG3y * asfloat(sssPacked))), 0u));
    bool hasSss = asfloat(sssFinalBits) > 0.0f;

    bool hasMatFlag1171 = ((((matFlagsEff >> 4u) | (matFlagsEff >> 7u) | (matFlagsEff >> 10u)) & 1u) != 0u) || (matFlagsEff == 512u);
    bool isMatFlag1163  = ((matFlagsEff >> 10u) & 1u) != 0u;
    bool isMatFlag1214  = ((matFlagsEff >> 7u) & 1u) != 0u;
    bool isMatFlag1174  = ((matFlagsEff >> 4u) & 1u) != 0u;
    bool isStencilBit0  = (stencilVal & 3u) == 1u;
    bool isStencilBit12 = (stencilVal & 6u) == 2u;
    bool isSpecialMat   = select(linearZ > 75.0f, isStencil4, isStencil4 && g0Bit7);
    bool contactExtraN  = isStencilBit0 || (hasSss && (stencilLow3 != 5u) && ((matFlagsEff & 3104u) == 0u));
    bool contactFullN   = (stencilLow3 == 2u) || ((stencilVal & 3u) == 0u);

    // Collapse N_geo (3 VGPRs) into 1 scalar weight for contact shadows!
    float gn = dot(N_geo, N);
    float contactExtraScale = select(contactExtraN, saturate(1.0f - (gn * gn) * (gn * gn)), 0.0f);

    // Companion checkerboard pixel linear depth (%1178..%1216).
    float otherZ = 0.0f;
    if (cam0.x != 0.0f) {
        uint otherX = pixX + 1u - (checker << 1u);
        float rawOther = t16_depth_alt.Load(int3(otherX, pixY, 0)).x;
        otherZ = cam0.x / ((cam0.y + 1.0f) - rawOther);
    }
    float errX = abs(1.0f - otherZ / zAcrossX);
    float errY = abs(1.0f - otherZ / zAcrossY);
    float errD = abs(1.0f - otherZ / zAcrossD);
    float errSelf = abs(1.0f - otherZ / linearZ);
    float minQuadErr = min(min(errX, errY), errD);
    bool quadUseY = (minQuadErr == errY);
    bool quadUseD = (minQuadErr == errD);
    bool useQuadRecon = (errSelf > 0.0250000004f) && (errSelf > minQuadErr);

    // Pack all per-pixel booleans + objId into a single uint (1 VGPR instead of 13!).
    uint pixBits =
          (uint(hasMatFlag1171) << 0u)
        | (uint(isMatFlag1163)  << 1u)
        | (uint(isMatFlag1214)  << 2u)
        | (uint(isMatFlag1174)  << 3u)
        | (uint(isStencilBit0)  << 4u)
        | (uint(isStencilBit12) << 5u)
        | (uint(isSpecialMat)   << 6u)
        | (uint(contactFullN)   << 7u)
        | (uint(quadUseY)       << 8u)
        | (uint(quadUseD)       << 9u)
        | (uint(useQuadRecon)   << 10u)
        | (checker              << 11u)
        | (objId                << 16u);

    float3 camOriginOffset = asfloat(t130.Load3(220u + ((ud[1].w >> 2u) & 12u)));

    // Outer loop over light cluster words (%1232..%8868).
    uint clWordIdx = clStart;
    [loop]
    for (uint outerIter = 0u; outerIter < 4096u; ++outerIter) {
        uint wordNext = clWordIdx + 1u;
        uint lightMask = WaveReadLaneFirst(t8_clusters.Load(int4(clX, clY, wordNext, 0)).x);

        // Inner loop over set bits in lightMask (%1243..%8859).
        [loop]
        for (uint innerIter = 0u; innerIter < 4096u && lightMask != 0u; ++innerIter) {
            uint bit = firstbitlow(lightMask);
            lightMask ^= (1u << bit);
            uint lightIdx = (clWordIdx << 5u) + bit;
            uint lBase = lightIdx << 9u;
            uint sh1 = (ud[1].w >> 26u) & 12u;

            uint w84 = t1_lights.Load(clamp_off(lBase | 84u, sh1));
            uint tileSlot = w84 & 511u;
            if (tileSlot == 511u) {
                continue;
            }

            // Light position, direction, clip planes & attenuation (%1264..%1687).
            float4 lPosW = asfloat(t1_lights.Load4(clamp_add(lBase, sh1)));
            float3 lPos = lPosW.xyz;
            uint lPosW_bits = asuint(lPosW.w);
            uint4 lDirW = t1_lights.Load4(clamp_add(lBase + 16u, sh1));
            uint l44 = t1_lights.Load(clamp_add(lBase + 44u, sh1));
            uint2 l56 = t1_lights.Load2(clamp_add(lBase + 56u, sh1));

            float3 toLight = lPos - basePos;
            float3 lAxis = float3(f16tof32(lDirW.y & 0xffffu), f16tof32(lDirW.y >> 16u), f16tof32(lDirW.z & 0xffffu));
            lAxis *= rsqrt(max(dot(lAxis, lAxis), 1.17549435e-38f));
            float tubeLen = f16tof32(l44 >> 16u);
            float tubeLenUni = asfloat(WaveReadLaneFirst(asuint(tubeLen)));
            float alongAxis = dot(-toLight, lAxis);

            uint planeCount = l56.y >> 24u;
            float clipSpatial = 1.0f;
            if (planeCount != 0u) {
                [loop]
                for (uint pi = 0u; pi < planeCount; ++pi) {
                    float4 pl = asfloat(t1_lights.Load4(clamp_off(lBase + 160u + (pi << 5u), sh1)));
                    float d = saturate(dot(pl.xyz, -toLight) + pl.w);
                    clipSpatial *= (d * d);
                }
            }
            bool invertClip = ((lDirW.z >> 27u) & 1u) != 0u;
            float clipWeight = select(invertClip, 1.0f - clipSpatial, clipSpatial);

            uint2 l136 = t1_lights.Load2(clamp_add(lBase + 136u, sh1));
            float clipNormal = 1.0f;
            if (planeCount != 0u && clipWeight < 1.0f && (((l136.y >> 2u) & 1u) != 0u)) {
                float clipFadeLo = asfloat(cb128[7].z);
                float clipFadeHi = asfloat(cb128[7].w);
                float invFadeSpan = 1.0f / (clipFadeHi - clipFadeLo);
                bool allowClipNormalFade = (cb128[8].z & 8u) == 0u;
                [loop]
                for (uint pi = 0u; pi < planeCount; ++pi) {
                    float4 pl = asfloat(t1_lights.Load4(clamp_off(lBase + 144u + (pi << 5u), sh1)));
                    if (allowClipNormalFade || (dot(-lPos, pl.xyz) + pl.w < 0.0f)) {
                        float3 pn = pl.xyz * rsqrt(max(dot(pl.xyz, pl.xyz), 1.17549435e-38f));
                        float s = saturate(mulz(dot(-pn, N) - clipFadeLo, invFadeSpan));
                        clipNormal *= (s * s) * (3.0f - 2.0f * s);
                    }
                }
            }

            float distSq = dot(toLight, toLight);
            float invDistL = rsqrt(max(distSq, 1.17549435e-38f));
            float3 L_dir = toLight * invDistL;
            float lightRadius = f16tof32(l44 & 0xffffu);
            float falloffScale = f16tof32(l56.y & 0xffffu);
            float falloffBias = asfloat(l56.x);
            uint lightType = lDirW.z >> 30u;
            float occMaxDist = f16tof32(l136.x >> 16u);
            bool inOccRange = distSq < (occMaxDist * occMaxDist);

            float atten = 0.0f;
            float effRadius = lightRadius;
            float invRangeSq = f16tof32(lPosW_bits & 0xffffu);
            if (lightType == 1u) {
                float3 perp = -toLight - alongAxis * lAxis;
                float cosAngle = saturate(dot(-L_dir, lAxis));
                uint l92 = t1_lights.Load(clamp_add(lBase + 92u, sh1));
                uint l68 = t1_lights.Load(clamp_add(lBase + 68u, sh1));
                float spotStart = f16tof32(l92 >> 16u);
                float spotInvFade = f16tof32(l92 & 0xffffu);
                float spotRadA = f16tof32(l68 & 0xffffu);
                float spotRadB = f16tof32(l68 >> 16u);
                float coneScale = f16tof32(lDirW.w & 0xffffu);
                float coneBias = f16tof32(lDirW.w >> 16u);

                float rangeAtt = saturate(1.0f - (invRangeSq * distSq) * (invRangeSq * distSq));
                float distFade = saturate(distSq * falloffScale + falloffBias);
                float cone = saturate(cosAngle * coneScale + coneBias);
                float cone2 = cone * cone;
                float conePoly = (cone2 * cone2) * (3.0f - 2.0f * cone * cone) + (cone - cone * cone);
                float axial = saturate(max(0.0f, alongAxis - spotStart) * spotInvFade);
                float axialSmooth = (axial * axial) * (3.0f - 2.0f * axial);
                float perpRadius = spotRadB + axialSmooth * (spotRadA - spotRadB);
                float perpNorm = saturate(length(perp) * perpRadius);
                float perpAtt = 1.0f - (perpNorm * perpNorm) * (3.0f - 2.0f * perpNorm);
                atten = (((rangeAtt * rangeAtt) * clipWeight) * distFade) * cone * conePoly * perpAtt;
            } else if (lightType == 2u) {
                float3 seg = tubeLen * lAxis;
                float3 segStart = lPos - (0.5f * tubeLenUni) * lAxis;
                float tProj = saturate(mulz(dot(basePos - segStart, seg), 1.0f / dot(seg, seg)));
                float3 closest = segStart - basePos + tProj * seg;
                float cDistSq = dot(closest, closest);
                float rAtt = saturate(1.0f - (invRangeSq * cDistSq) * (invRangeSq * cDistSq));
                atten = (rAtt * rAtt) * clipWeight * saturate(cDistSq * falloffScale + falloffBias);
                effRadius = 0.5f * tubeLenUni + lightRadius;
            } else {
                float rAtt = saturate(1.0f - (invRangeSq * distSq) * (invRangeSq * distSq));
                atten = (rAtt * rAtt) * clipWeight * saturate(distSq * falloffScale + falloffBias);
                effRadius = select(lightType == 0u, lightRadius, sqrt(lightRadius * lightRadius + tubeLenUni * tubeLenUni));
            }

            bool hasF1171 = (pixBits & 1u) != 0u;
            bool lit = (atten * clipNormal) > 0.0f;
            float NdotToLight = dot(N, toLight);
            bool facingFront = NdotToLight > -effRadius;
            bool activePixel = lit && (facingFront || hasF1171);

            float shadowFade = 0.0f;
            float shadowA = 0.0f;
            float shadowB = 0.0f;
            uint pcssUsed = 0u;

            if (activePixel) {
                uint sh0 = (ud[1].w >> 28u) & 12u;
                uint primarySmIdx = (lDirW.x >> 9u) & 511u;
                bool hasNoSm = (primarySmIdx == 511u);
                bool isSpot = (lightType == 1u);
                bool skipDistFade = select(hasNoSm, facingFront || hasF1171,
                                           select(facingFront, !isSpot, !isSpot && hasF1171));
                if (!skipDistFade) {
                    float2 fadeP = asfloat(t0_shadows.Load2((primarySmIdx * 136u + 128u) + sh0));
                    shadowFade = saturate(sqrt(distSq) * fadeP.x + fadeP.y);
                }

                if (shadowFade < 1.0f && (facingFront || hasF1171)) {
                    uint curObjId = pixBits >> 16u;
                    float objBias = 0.0f;
                    if (curObjId != 65535u) {
                        uint sh4 = (ud[1].w >> 20u) & 12u;
                        uint sh3 = (ud[1].w >> 22u) & 12u;
                        uint objW = t4_obj.Load(clamp_off(curObjId * 48u + 12u, sh4));
                        uint subW = t3_subobj.Load(((objW >> 16u) << 5u) + 24u + sh3);
                        objBias = float(subW >> 24u) * 0.00392156886f;
                    }

                    shadowA = 1.0f;
                    shadowB = 1.0f;
                    bool shadowDark = false;

                    if (!hasNoSm) {
                        // Recompute 6-bit noise coords on demand (saves 6 VGPRs across the light loop).
                        uint chk = (pixBits >> 11u) & 1u;
                        uint curPixX = (((gid.x << 2u) + localX) << 1u) | chk;
                        uint curPixY = (gid.y << 3u) + localY;
                        uint2 nCoord = uint2(uint((float(curPixX) + 0.5f) * 0.5f) & 63u, curPixY & 63u);
                        float fMod64 = float(frameIdx & 63u);
                        float n0 = t7_noise.Load(int4(nCoord, 0, 0)).x;
                        float n1 = t7_noise.Load(int4(nCoord, 1, 0)).x;
                        float j0 = frac_clamped(0.618034005f * fMod64 + n0);
                        float j1 = frac_clamped(0.618034005f * fMod64 + n1);
                        float j0Frac = j0 - trunc(j0);
                        float sinA, cosA;
                        sincos((j0Frac - round(j0Frac)) * 6.28318548f, sinA, cosA);

                        // Check override shadow map slots cb128[9..10] (%1726..%1877).
                        bool hasOvr = false;
                        uint ovrIdx = 0u;
                        float ovrBlend = 0.0f;
                        if (cb128[9].x == primarySmIdx) {
                            hasOvr = true;
                            ovrIdx = cb128[9].y;
                            ovrBlend = asfloat(cb128[9].z);
                        } else if (cb128[10].x == primarySmIdx) {
                            hasOvr = true;
                            ovrIdx = cb128[10].y;
                            ovrBlend = asfloat(cb128[10].z);
                        }

                        uint evalPrimaryIdx = primarySmIdx;
                        bool doOvrPass = false;
                        float ovrWeight = 0.0f;

                        if (hasOvr) {
                            uint ovrBase = ovrIdx * 136u;
                            float4 om0 = asfloat(t0_shadows.Load4(clamp_off(ovrBase + 16u, sh0)));
                            float4 om1 = asfloat(t0_shadows.Load4(clamp_off(ovrBase + 32u, sh0)));
                            float4 om2 = asfloat(t0_shadows.Load4(clamp_off(ovrBase + 48u, sh0)));
                            float3 oRel = (basePos + float3(om2.y, om2.z, om2.w)) + camOriginOffset;
                            float oZ = dot(float3(om1.z, om1.w, om2.x), oRel);
                            float edgeFade = 1.0f;
                            if (oZ < 0.0f) {
                                float invNegZ = 1.0f / (-oZ);
                                float oX = dot(float3(om0.x, om0.y, om0.z), oRel);
                                float oY = dot(float3(om0.w, om1.x, om1.y), oRel);
                                float eParam = asfloat(t0_shadows.Load(clamp_off(ovrBase + 116u, sh0)));
                                float2 eDist = asfloat(t0_shadows.Load2(clamp_off(ovrBase + 120u, sh0)));
                                float df = saturate(eDist.x * linearZ + eDist.y);
                                float lim = eParam - 0.925000012f;
                                float span = 0.0749999881f - df * lim;
                                float edge = max(mulz(abs(oX), abs(invNegZ)), mulz(abs(oY), abs(invNegZ)));
                                edgeFade = saturate(mulz(edge + (-0.925000012f - df * lim), 1.0f / span));
                            }
                            float blend = (edgeFade - 1.0f) * ovrBlend + 1.0f;
                            if (WaveActiveAnyTrue(blend < 1.0f)) {
                                if (WaveActiveAnyTrue(blend >= 0.00999999978f)) {
                                    doOvrPass = true;
                                    ovrWeight = -(ovrBlend * (edgeFade - 1.0f));
                                } else {
                                    evalPrimaryIdx = ovrIdx;
                                }
                            }
                            evalPrimaryIdx = WaveReadLaneFirst(evalPrimaryIdx);
                        }

                        // Pass scalar NdotL instead of L_dir (3 VGPRs -> 1 VGPR)!
                        float NdotL = NdotToLight * invDistL;
                        float ovrShadowA = 0.0f;
                        float ovrShadowB = 1.0f;
                        float priShadowA = 1.0f;
                        float priShadowB = 1.0f;
                        uint passCount = select(doOvrPass, 2u, 1u);
                        [loop]
                        for (uint smPass = 0u; smPass < passCount; ++smPass) {
                            bool isOvrIter = doOvrPass && (smPass == 0u);
                            int curSmIdx = select(isOvrIter, int(ovrIdx), int(evalPrimaryIdx));
                            float3 smRes = eval_local_shadow_map(
                                curSmIdx, basePos, N, NdotL, camOriginOffset,
                                objBias, normalBiasScale, t129_308, facingFront, pixBits,
                                uint2(lDirW.y, lDirW.z), sinA, cosA, j1
                            );
                            if (isOvrIter) {
                                ovrShadowA = smRes.x;
                                ovrShadowB = smRes.y;
                            } else {
                                priShadowA = smRes.x;
                                priShadowB = smRes.y;
                                pcssUsed = select(smRes.z > 0.5f, 1u, 0u);
                            }
                        }

                        shadowA = priShadowA + (ovrShadowA - priShadowA) * ovrWeight;
                        shadowB = priShadowB + (ovrShadowB - priShadowB) * ovrWeight;
                        shadowDark = (shadowA < 0.03125f);
                    }

                    // Screen-space contact shadow raymarch (%7441..%8069).
                    if (!shadowDark && ((lDirW.z & 65536u) != 0u)) {
                        uint chk = (pixBits >> 11u) & 1u;
                        uint curPixX = (((gid.x << 2u) + localX) << 1u) | chk;
                        uint curPixY = (gid.y << 3u) + localY;
                        float2 curPixC = float2(float(curPixX) + 0.5f, float(curPixY) + 0.5f);
                        float cNoise0 = t7_noise.Load(int4(curPixX & 63u, curPixY & 63u, 0, 0)).x;
                        float cJit0 = frac_clamped(0.618034005f * float(frameIdx & 63u) + cNoise0);
                        uint l96 = t1_lights.Load(clamp_add(lBase + 96u, sh1));
                        float contactScale = 1.0f - float(l96 >> 24u) * 0.00392156886f;

                        // Recompute toLight from lPos - basePos (frees 3 VGPRs across shadow map evaluator!).
                        float3 cVec = lPos - basePos;
                        float3 cDir;
                        if ((lDirW.z & 0xc0000000u) == 0x80000000u) {
                            float halfLen = tubeLenUni * 0.5f;
                            float proj = dot(basePos - lPos, lAxis);
                            float clampedProj = max(min(proj, -halfLen), min(max(proj, -halfLen), halfLen));
                            cVec = cVec + clampedProj * lAxis;
                            cDir = cVec * rsqrt(max(dot(cVec, cVec), 1.17549435e-38f));
                        } else {
                            cDir = cVec * invDistL;
                        }

                        float cNormalScale = asfloat(t128.Load(260u + sh128)) * (cJit0 * 0.5f + 0.5f);
                        float cBiasAmt = select((pixBits & 128u) != 0u, 1.0f, 0.25f) * linearZ * cNormalScale
                                       + contactExtraScale * (0.00499999989f * cJit0 + 0.00499999989f)
                                       + objBias;
                        float3 cPos = basePos + cBiasAmt * N;

                        float cDistSq = dot(cVec, cVec);
                        float cDist = sqrt(cDistSq);
                        float cStartOff = f16tof32(w84 >> 17u);
                        float maxDist = max(0.0f, cDist - cStartOff);

                        float cLenParam = asfloat(t128.Load(240u + sh128));
                        float2 cThickParam = asfloat(t128.Load2(276u + sh128));
                        bool anySpecialMat = WaveActiveAnyTrue((pixBits & 64u) != 0u);
                        float thickMult = select((pixBits & 2u) != 0u, 20.0f, 1.0f);
                        float thickFactor = (cThickParam.x - cThickParam.y * thickMult) * contactScale + cThickParam.y * thickMult;

                        float rayMaxLen;
                        if ((lDirW.x & 261632u) == 261632u) {
                            float cCap = asfloat(t128.Load(244u + sh128));
                            float v = cLenParam * linearZ;
                            rayMaxLen = max(min(v, 0.0f), min(max(v, 0.0f), cCap));
                        } else {
                            float distRamp = saturate((linearZ - 10.0f) * 0.0500000007f);
                            rayMaxLen = cLenParam + ((1.5f - cLenParam) + 4.5f * distRamp) * contactScale;
                        }

                        if (maxDist > 0.0f) {
                            float rayLen = min(rayMaxLen, maxDist);
                            float3 rayEnd = cPos + (cVec * rsqrt(max(cDistSq, 1.17549435e-38f))) * rayLen;

                            float4 vp0 = asfloat(cb129[22]);
                            float4 vp1 = asfloat(cb129[23]);
                            float4 vp2 = asfloat(cb129[24]);
                            float4 vp3 = asfloat(cb129[25]);

                            float4 endClip = rayEnd.x * vp0 + rayEnd.y * vp1 + rayEnd.z * vp2 + vp3;
                            float startClipZ = cPos.x * vp0.z + cPos.y * vp1.z + cPos.z * vp2.z + vp3.z;
                            float startClipW = cPos.x * vp0.w + cPos.y * vp1.w + cPos.z * vp2.w + vp3.w;

                            float invEndW = 1.0f / endClip.w;
                            float invStartW = 1.0f / startClipW;
                            float2 startUV = curPixC * screenDims.zw;
                            float2 endUV = float2((endClip.x + endClip.w) * 0.5f, (-endClip.y + endClip.w) * 0.5f) * invEndW;
                            float startZ = mulz(startClipZ, invStartW);
                            float endZ = mulz(endClip.z, invEndW);

                            float2 dUV = endUV - startUV;
                            float dZ = endZ - startZ;

                            float2 step0UV = 0.03125f * dUV;
                            float2 step0Px = step0UV * screenDims.xy;
                            float invStep0Px = rsqrt(dot(step0Px, step0Px));

                            float2 curUV = startUV + step0UV * invStep0Px;
                            float curZ = startZ + (0.03125f * dZ) * invStep0Px;
                            float remZ = endZ - curZ;
                            float thickScaleZ = max(abs(remZ), (curZ - remZ) * thickFactor);

                            float fNext = float((frameIdx + 1u) & 63u);
                            float2 ignP = curPixC + 5.58823776f * fNext;
                            float jA = frac_clamped(52.9829178f * frac_clamped(0.0671105608f * ignP.x + 0.00583714992f * ignP.y));
                            float jB = frac_clamped(jA + 0.618034005f);

                            float cPosPen = asfloat(t128.Load(272u + sh128));
                            float2 cNegAndFade = asfloat(t128.Load2(252u + sh128));
                            float cNegPen = cNegAndFade.x;
                            float cDistFadeScale = cNegAndFade.y;

                            uint depthTexIdx = WaveReadLaneFirst(select(anySpecialMat, cb128[33].w, cb128[33].z)) & MAX_HEAP;
                            Texture2D<float4> cDepthTex = ResourceDescriptorHeap[depthTexIdx];

                            // Note: original %8060/%8061 maps visA (jA) -> shadowA (%8073), visB (jB) -> shadowB (%8074).
                            float visA = 1.0f;
                            float visB = 1.0f;
                            float st = 0.03125f;
                            [loop]
                            for (uint step = 0u; step < 6u; ++step) {
                                float2 sUV = st * dUV;
                                float sZ = st * dZ;
                                float thr = st * thickScaleZ;

                                float dSampleA = cDepthTex.SampleLevel(s3, curUV + jA * sUV, 0.0f).x;
                                float dSampleB = cDepthTex.SampleLevel(s3, curUV + jB * sUV, 0.0f).x;

                                float zTestA = (curZ + jA * sZ) + thr;
                                float zTestB = (curZ + jB * sZ) + thr;

                                visA *= select(abs(zTestA - abs(dSampleA)) < thr,
                                               1.0f - select(dSampleA < 0.0f, cNegPen, cPosPen), 1.0f);
                                visB *= select(abs(zTestB - abs(dSampleB)) < thr,
                                               1.0f - select(dSampleB < 0.0f, cNegPen, cPosPen), 1.0f);
                                curUV += sUV;
                                curZ += sZ;
                                st *= 1.3f;
                            }

                            float ndlFade = saturate(20.0f * max(0.0f, dot(N, cDir)));
                            float distFade = saturate(cDistFadeScale * linearZ);
                            float endFade = saturate(13.333333f * maxDist);

                            float mA = 1.0f + (visA - 1.0f) * ndlFade;
                            float mB = 1.0f + (visB - 1.0f) * ndlFade;
                            float fA = 1.0f + (saturate(mA + (visA - mA) * distFade) - 1.0f) * endFade;
                            float fB = 1.0f + (saturate(mB + (visB - mB) * distFade) - 1.0f) * endFade;

                            shadowA *= fA;
                            shadowB *= fB;
                        }
                    }
                } else {
                    shadowA = 1.0f;
                    shadowB = 1.0f;
                }
            }

            // Wave-level occluder AABB ray-box test (%8077..%8309).
            bool isPacked4Bit = (cb128[8].z & 1u) == 1u;
            float sA_clipped = shadowA * clipNormal;
            float quantScale = select(isPacked4Bit, 15.0f, 255.0f);
            uint sA_testQ = uint(sA_clipped * quantScale + 0.5f);
            bool occSkip = true;

            if (WaveActiveAnyTrue((sA_testQ != 0u) && inOccRange)) {
                if ((l136.y & 1u) == 0u) {
                    occSkip = false;
                } else if ((lDirW.z & 268435456u) != 0u) {
                    float3 camPos = asfloat(cb129[12].xyz);
                    float3 relCam = basePos - camPos;
                    bool occAct = (sA_testQ != 0u) && activePixel;
                    float3 bMin = float3(
                        WaveActiveMin(select(occAct, relCam.x, 1.00000002e+30f)),
                        WaveActiveMin(select(occAct, relCam.y, 1.00000002e+30f)),
                        WaveActiveMin(select(occAct, relCam.z, 1.00000002e+30f))
                    );
                    float3 bMax = float3(
                        WaveActiveMax(select(occAct, relCam.x, -1.00000002e+30f)),
                        WaveActiveMax(select(occAct, relCam.y, -1.00000002e+30f)),
                        WaveActiveMax(select(occAct, relCam.z, -1.00000002e+30f))
                    );
                    uint maxOccluders = min(cb128[6].x, 256u);
                    uint occLimit = (maxOccluders + 31u) & ~31u;
                    if (lane < occLimit) {
                        uint sh2 = (ud[1].w >> 24u) & 12u;
                        float3 bExt = (bMax - bMin) * 0.5f;
                        float3 lRel = lPos - camPos;
                        float3 invRay = 1.0f / ((bMax + bMin) * 0.5f - lRel);
                        uint selfOcc = t1_lights.Load(clamp_off(lBase + 508u, sh1)) - 2u;

                        [loop]
                        for (uint occIdx = lane; occIdx < occLimit; occIdx += 32u) {
                            bool hit = false;
                            if (occIdx < maxOccluders && occIdx != selfOcc) {
                                uint oOff = occIdx * 24u;
                                float3 oMin = asfloat(t2_occluders.Load3(clamp_off(oOff, sh2))) - bExt;
                                float3 oMax = asfloat(t2_occluders.Load3(clamp_off(oOff + 12u, sh2))) + bExt;
                                if (all(lRel > oMin) && all(lRel < oMax)) {
                                    hit = true;
                                } else {
                                    float3 t0 = float3(
                                        mulz(oMin.x - lRel.x, invRay.x),
                                        mulz(oMin.y - lRel.y, invRay.y),
                                        mulz(oMin.z - lRel.z, invRay.z)
                                    );
                                    float3 t1 = float3(
                                        mulz(oMax.x - lRel.x, invRay.x),
                                        mulz(oMax.y - lRel.y, invRay.y),
                                        mulz(oMax.z - lRel.z, invRay.z)
                                    );
                                    float3 tLo = min(t0, t1);
                                    float3 tHi = max(t0, t1);
                                    float tNear = max(max(tLo.x, tLo.y), tLo.z);
                                    float tFar = min(min(tHi.x, tHi.y), tHi.z);
                                    hit = (tNear < 1.0f) && (tNear < tFar) && (tFar > 0.0f);
                                }
                            }
                            if (WaveActiveAnyTrue(hit)) {
                                occSkip = false;
                                break;
                            }
                        }
                    }
                }
            }

            // Tile variance classification & allocation (%8309..%8527).
            float sA_sat = saturate(shadowFade + sA_clipped);
            float sB_sat = saturate(shadowFade + shadowB);
            uint sA_q = uint(sA_sat * quantScale + 0.5f);

            bool waveConst = false;
            if (!WaveActiveAnyTrue(sA_q != WaveReadLaneFirst(sA_q))) {
                if (!WaveActiveAnyTrue(sB_sat != WaveReadLaneFirst(sB_sat))) {
                    uint sB_q = uint(sB_sat * quantScale + 0.5f);
                    waveConst = (WaveReadLaneFirst(sA_q) == WaveReadLaneFirst(sB_q));
                }
            }

            float sumS = WaveActiveSum(sA_sat);
            float sumS2 = WaveActiveSum(sA_sat * sA_sat);
            uint activeCnt = WaveActiveCountBits(true);
            uint pcssCnt = WaveActiveCountBits(pcssUsed != 0u);

            uint tileWord = 0u;
            if (localX == 0u && localY == 0u) {
                uint h1_7_idx = h1_7 & 0x0fffffffu;
                uint h1_7_shift = select(int(h1_7) < 0, h1_7 << 4u, (h1_7 >> 26u) & 12u);
                uint sh5 = (ud[1].w >> 18u) & 12u;

                RWBuffer<float4> metaBuf = ResourceDescriptorHeap[h1_7_idx];
                float varThresh = metaBuf[3].x;
                int2 tileBaseOff = asint(t5_tile_off.Load2((tileSlot << 3u) + sh5));
                int2 tileCoord = int2(tileBaseOff.x / 8, tileBaseOff.y / 8) + int2(gid.xy);

                float invCnt = 1.0f / float(activeCnt & 255u);
                float meanS = mulz(sumS, invCnt);
                float varS = mulz(sumS2, invCnt) - meanS * meanS;

                int allocIdx = -1;
                uint pcssFlagBit = 0u;
                if (!waveConst && varS > varThresh) {
                    RWByteAddressBuffer metaRaw = ResourceDescriptorHeap[h1_7_idx];
                    uint idx;
                    metaRaw.InterlockedAdd(h1_7_shift, 1u, idx);
                    if (idx < cb128[5].y) {
                        allocIdx = int(idx);
                        metaRaw.InterlockedMax(h1_7_shift + 4u, idx);
                        if (pcssCnt >= cb128[5].z) {
                            uint pIdx;
                            metaRaw.InterlockedAdd(h1_7_shift + 16u, 1u, pIdx);
                            uint shU0 = (ud[1].w >> 14u) & 12u;
                            uint packedTile = (uint(tileCoord.x) & 16383u) | ((uint(tileCoord.y) << 14u) & 16760832u) | 33554432u;
                            u0_pcss_list.Store3(clamp_off(pIdx * 12u, shU0), uint3(packedTile, (gid.y << 16u) | gid.x, 0u));
                            pcssFlagBit = 0x80000000u;
                        }
                    }
                }

                tileWord = select(allocIdx == -1, uint(meanS * quantScale + 0.5f), uint(256 + allocIdx));
                float tileWordF = asfloat(tileWord);
                u4_tile_map[tileCoord] = tileWordF.xxxx;

                if (!occSkip) {
                    RWByteAddressBuffer metaRaw = ResourceDescriptorHeap[h1_7_idx];
                    uint listIdx;
                    metaRaw.InterlockedAdd(h1_7_shift + 20u, 1u, listIdx);
                    uint shU1 = (ud[1].w >> 12u) & 12u;
                    uint packedLight = ((gid.y << 11u) | gid.x) | (lightIdx << 22u) | pcssFlagBit;
                    u1_tile_list.Store2(clamp_off(listIdx << 3u, shU1), uint2(tileWord, packedLight));
                }
            }

            // Broadcast lane 0's tileWord via WaveReadLaneFirst (SHFL.SYNC on sm_70+, zero LDS/barriers).
            // Safe across Volta/Turing/Ampere/Ada/Blackwell ITS, Pascal, and RDNA (wave32, [numthreads(4,8,1)]).
            uint tileWordRead = WaveReadLaneFirst(tileWord);
            if (tileWordRead >= 256u) {
                uint tileGridW = cb128[5].x;
                uint tileStrideX = (((~(cb128[8].z << 2u)) & 4u) + 4u);
                uint tileSlotIdx = tileWordRead - 256u;
                uint tileY = tileSlotIdx / tileGridW;
                uint tileX = tileSlotIdx - tileY * tileGridW;
                uint dstBaseX = tileX * tileStrideX;
                uint dstBaseY = tileY << 3u;
                uint chk = (pixBits >> 11u) & 1u;

                if (!isPacked4Bit) {
                    uint sB_q8 = uint(sB_sat * 255.0f + 0.5f);
                    uint qX = QuadReadAcrossX(sA_q);
                    uint qY = QuadReadAcrossY(sA_q);
                    uint qD = QuadReadAcrossDiagonal(sA_q);
                    uint qBest = select((pixBits & 512u) != 0u, qD, select((pixBits & 256u) != 0u, qY, qX));
                    uint sOther = select((pixBits & 1024u) != 0u, qBest, sB_q8);

                    uint outX0 = (dstBaseX + (localX << 1u)) | chk;
                    uint outX1 = outX0 ^ 1u;
                    uint outY = dstBaseY + localY;
                    float w0 = asfloat(select(chk == 0u, sA_q, sOther));
                    float w1 = asfloat(select(chk == 0u, sOther, sA_q));
                    u2_mask_a[uint2(outX0, outY)] = w0.xxxx;
                    u3_mask_b[uint2(outX0, outY)] = w0.xxxx;
                    u2_mask_a[uint2(outX1, outY)] = w1.xxxx;
                    u3_mask_b[uint2(outX1, outY)] = w1.xxxx;
                } else {
                    uint bestShadow = uint(sB_sat * 15.0f + 0.5f);
                    float absOtherZ = abs(otherZ);
                    float bestErr = abs(1.0f - absOtherZ / abs(linearZ));
                    uint activeMask = WaveActiveBallot(true).x;

                    [loop]
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = clamp(int(localX) + dx, 0, 3);
                        [loop]
                        for (int dy = -1; dy <= 1; ++dy) {
                            if (dx == 0 && dy == 0) continue;
                            int ny = clamp(int(localY) + dy, 0, 7);
                            uint nLane = uint((ny << 2) + nx);
                            // Keep WaveReadLaneAt outside the per-lane activeMask branch so all
                            // surviving lanes execute the shuffle uniformly (ITS / sm_70+ safe).
                            float nZ = asfloat(WaveReadLaneAt(asuint(linearZ), nLane));
                            uint nS = WaveReadLaneAt(sA_q, nLane);
                            if ((activeMask & (1u << nLane)) != 0u) {
                                float nErr = abs(1.0f - absOtherZ / abs(nZ));
                                bool better = (nErr < bestErr);
                                bestErr = min(nErr, bestErr);
                                bestShadow = select(better, nS, bestShadow);
                            }
                        }
                    }

                    uint packed = select(chk == 0u, (bestShadow << 4u) | sA_q, (sA_q << 4u) | bestShadow);
                    float packedF = asfloat(packed);
                    uint2 dstPos = uint2(dstBaseX + localX, dstBaseY + localY);
                    u2_mask_a[dstPos] = packedF.xxxx;
                    u3_mask_b[dstPos] = packedF.xxxx;
                }
            }
        }

        if (clWordIdx == clEnd) {
            break;
        }
        clWordIdx = wordNext;
    }
}
