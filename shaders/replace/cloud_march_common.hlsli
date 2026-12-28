// Shared volumetric cloud / atmosphere ray-march kernel for 8bbcbda6008eaa37 (class 2) and
// 776d835da5ffa646 (class 18).
//
// Each entry point defines its exact root-signature bindings (b0 UserData size, raw SRV shift
// dword, t28..t30 and u8..u9 accessors, and tile class stride) before including this header so
// existing .cbvs/.srvs/.tsrvs/.tuavs sidecars stay bit-for-bit compatible with warm manifests.
//
// Pascal (sm_61) design (v3, verified against live GTX 1070 profiler):
// - Zero in-loop ByteAddressBuffer LDG loads (all uniform sky/light/scene/exposure reads hoisted
//   before the march, matching original 8bbcbda6's LSU-free hot loop).
// - Zero dynamic-index LDC constant loads: 4 cloud layers and 4 shadow cascades use static CBV
//   indices with early-exit branches (inline c[bank][imm] operands, no indexed LDC stall).
// - Zero loop-body `precise` qualifiers (keeping `precise` only on the 4 pre-loop phase fits).
// - Low-VGPR execution order (primary density -> light march -> shadow -> atmosphere/fog/lighting)
//   with all five atmosphere Texture3D fetches (t20/t12/t19/t18/t22) issued back-to-back to hide
//   3D texture latency, incremental radiance accumulation, clear-sky skips of t21/t7/HG phase,
//   skip of shadowTint (t5/t3) when fully shadowed, skip of t10/t13 on loop exit, single-scalar
//   wind accumulation, hg_inv_pow15 (rsqrt), sqrt(sqrt), and finite_f/finite_rgb store guards.

#include "view_heap_layout.hlsli"

cbuffer Constants128 : register(b128, space1) { float4 medium[214]; };
cbuffer Constants129 : register(b129, space1) { float4 shadow[36]; };
cbuffer Constants130 : register(b130, space1) { float4 atmosphere[15]; };
cbuffer Constants131 : register(b131, space1) { float4 camera[30]; };
cbuffer Constants132 : register(b132, space1) { float4 frame[1]; };

ByteAddressBuffer sceneData    : register(t128, space1);
ByteAddressBuffer skyData      : register(t129, space1);
ByteAddressBuffer exposureData : register(t130, space1);
ByteAddressBuffer lightData    : register(t131, space1);
ByteAddressBuffer cameraData   : register(t132, space1);
ByteAddressBuffer shadowData   : register(t133, space1);
ByteAddressBuffer t_tables     : register(t252, space1);

Texture3D<float4>      noiseVolume : register(t0,  space2);
Texture2D<float4>      shadowMap   : register(t1,  space2);
Texture3D<float4>      layers      : register(t2,  space2);
Texture2D<float4>      t3          : register(t3,  space2);
Texture3D<float4>      t4          : register(t4,  space2);
Texture2D<float4>      t5          : register(t5,  space2);
Texture2D<float4>      depthPair   : register(t6,  space2);
Texture2D<float4>      t7          : register(t7,  space2);
Texture2D<float4>      t8          : register(t8,  space2);
Texture2DArray<float4> t9          : register(t9,  space2);
Texture3D<float4>      t10         : register(t10, space2);
Texture2DArray<float4> t11         : register(t11, space2);
Texture3D<float4>      t12         : register(t12, space2);
Texture3D<float4>      t13         : register(t13, space2);
Texture2D<float4>      t14         : register(t14, space2);
Texture2D<float4>      t15         : register(t15, space2);
Texture2D<float4>      t16         : register(t16, space2);
Texture3D<float4>      t17         : register(t17, space2);
Texture3D<float4>      t18         : register(t18, space2);
Texture3D<float4>      t19         : register(t19, space2);
Texture3D<float4>      t20         : register(t20, space2);
Texture1D<float4>      t21         : register(t21, space2);
Texture3D<float4>      t22         : register(t22, space2);
Texture3D<float4>      t23         : register(t23, space2);
Texture2D<float4>      t24         : register(t24, space2);
Texture2D<uint4>       t25         : register(t25, space2);
Texture2DArray<float4> t26         : register(t26, space2);
Buffer<float4>         tiles       : register(t27, space2);

RWTexture3D<float4> transSlices   : register(u0, space2);
RWTexture3D<float4> scatterSlices : register(u1, space2);
RWTexture2D<float4> transTarget   : register(u2, space2);
RWTexture2D<float4> scatterTarget : register(u3, space2);
RWTexture2D<float4> u4            : register(u4, space2);
RWTexture2D<float4> u5            : register(u5, space2);
RWTexture2D<float4> u6            : register(u6, space2);
RWTexture2D<float4> u7            : register(u7, space2);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);
SamplerState s2 : register(s2, space0);
SamplerState s3 : register(s3, space0);
SamplerState s4 : register(s4, space0);
SamplerState s5 : register(s5, space0);
SamplerState s6 : register(s6, space0);
SamplerComparisonState s7 : register(s7, space0);

// Console PC-relative dword table (entries 32..69 are identical padding).
static const uint g_code[33] =
{
    0x00000000u, 0x00000002u, 0x00000001u, 0x00000003u, 0x00000000u, 0x00000000u, 0x00000000u, 0x3f000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x3f000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x3f000000u,
    0x3f000000u, 0x3f000000u, 0x00000000u, 0x3f000000u, 0x00000000u, 0x3f000000u, 0x00000000u, 0x3f000000u,
    0x3f000000u, 0x3f000000u, 0x3f000000u, 0x3f000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0xbf810000u,
    0xbf9f0000u
};

float finite_f(float v)
{
    return (asuint(v) & 0x7fffffffu) < 0x7f800000u ? v : 0.0f;
}

float3 finite_rgb(float3 v)
{
    return select((asuint(v) & 0x7fffffffu) < 0x7f800000u, v, 0.0f);
}

// Clamped Henyey-Greenstein d^(-1.5) via rsqrt, guarding cos(theta)=1 against NaN/Inf.
float hg_inv_pow15(float d)
{
    float r = rsqrt(max(1.0e-6f, d));
    return (r * r) * r;
}

float codeOffset(uint word)
{
    return asfloat(g_code[min(word & 0x3fffffffu, 32u)]);
}

// Static-CBV single layer evaluator (compile-time row -> zero indexed LDC instructions).
float evalOneLayer(uint row, float w, float altitude, float3 a, float3 b, bool lightRay, float4 curve)
{
    float4 n0 = medium[row + 3u];
    float4 n1 = medium[row + 4u];
    float3 noise = mad(n1.xyz, b, n0.xyz * a);
    float bias = mad(n1.w - n0.w, w, n0.w);
    float4 falloff = medium[row + 2u];
    float t = saturate(mad(altitude, falloff.w, falloff.z));
    float gain = saturate(falloff.x * w);
    float4 lo = medium[row];
    float4 hi = medium[row + 1u];
    float4 coeff = mad(hi - lo, t, lo);
    float signal = lightRay
        ? mad(noise.x, coeff.x, mad(noise.y, coeff.y, bias))
        : (bias + mad(noise.z, coeff.z, mad(noise.x, coeff.x, noise.y * coeff.y)));
    float value = max(0.0f, (coeff.w * gain) * signal);
    float delta;
    if (lightRay)
    {
        float scale = medium[row + 6u].x;
        delta = mad(-value, scale, w);
        value = scale * value;
    }
    else
    {
        delta = w - value;
    }
    float blend = saturate(mad(abs(delta), curve.y, curve.x));
    return mad(curve.w, blend, curve.z) * value;
}

float layerDensity(float4 weights, float altitude, float3 a, float3 b, bool lightRay, float4 curve)
{
    float density = 0.0f;
    if (weights.x > 0.0f)
    {
        density = max(density, evalOneLayer(186u, weights.x, altitude, a, b, lightRay, curve));
        if (density >= 1.0f) return density;
    }
    if (weights.y > 0.0f)
    {
        density = max(density, evalOneLayer(193u, weights.y, altitude, a, b, lightRay, curve));
        if (density >= 1.0f) return density;
    }
    if (weights.z > 0.0f)
    {
        density = max(density, evalOneLayer(200u, weights.z, altitude, a, b, lightRay, curve));
        if (density >= 1.0f) return density;
    }
    if (weights.w > 0.0f)
    {
        density = max(density, evalOneLayer(207u, weights.w, altitude, a, b, lightRay, curve));
    }
    return density;
}

struct Projection
{
    float3 p;
    float extent;
    uint cascade;
};

float cascadeExtent(float3 p, bool checkDepth)
{
    float extent = max(abs(p.x), abs(p.y));
    return checkDepth ? max(5.00000048f * max(0.0f, -0.4f + abs(-0.5f + p.z)), extent) : extent;
}

// Static-CBV early-exit cascade projection: inline c[][] operands (zero indexed LDC) AND
// skips outer cascades whenever an inner cascade passes.
Projection projectShadow(float3 position, float limit, bool checkDepth, bool allowCascade0)
{
    Projection r;
    if (allowCascade0)
    {
        r.p = mad(shadow[9u].xyz, position, shadow[13u].xyz);
        r.extent = cascadeExtent(r.p, checkDepth);
        r.cascade = 0u;
        if (limit > r.extent) return r;
    }
    r.p = mad(shadow[10u].xyz, position, shadow[14u].xyz);
    r.extent = cascadeExtent(r.p, checkDepth);
    r.cascade = 1u;
    if (limit > r.extent) return r;
    r.p = mad(shadow[11u].xyz, position, shadow[15u].xyz);
    r.extent = cascadeExtent(r.p, checkDepth);
    r.cascade = 2u;
    if (limit > r.extent) return r;
    r.p = mad(shadow[12u].xyz, position, shadow[16u].xyz);
    r.extent = cascadeExtent(r.p, checkDepth);
    r.cascade = 3u;
    return r;
}

float3 shadowSpace(float3 position)
{
    return mad(shadow[2u].xyz, position.z, mad(shadow[1u].xyz, position.y, shadow[0u].xyz * position.x));
}

float atlasY(Projection q)
{
    return (0.5f + float(q.cascade)) + q.p.y;
}

float2 atlasUV(Projection q)
{
    return float2(0.5f + q.p.x, 0.25f * atlasY(q));
}

bool validShadow(Projection q)
{
    return !(q.p.z < 0.0f || q.p.z > 1.0f) && abs(q.extent) <= 0.5f;
}

float3 shadowTint(float2 uv, float z)
{
    if (t5.SampleLevel(s6, uv, 0.0f).x < z)
        return t3.SampleLevel(s0, uv, 0.0f).xyz;
    return 1.0f;
}

float cloudChannel(float light, float illumination, float baseLight, float directional,
                   float indirect, float weight, float direct, float anisotropy,
                   float ramp, float cloudLight)
{
    float delta = -0.01f + light;
    float transmission = saturate(1.010101f * delta);
    float scattered = mad(0.5f, saturate(mad(delta, -1.010101f, 1.0f)), transmission);
    float incident = (illumination * transmission) * (baseLight + directional);
    float combined = mad(incident, weight * direct, scattered * indirect);
    float phase = mad(anisotropy, mad(weight, direct, -1.0f), 1.0f);
    float factor = mad(0.75f, mad(-phase, transmission, 1.0f), phase * transmission);
    return mad(ramp * cloudLight, factor, combined);
}

int sliceIndex(float distance, float invRange, float scale, float bias)
{
    float normalized = (distance == 0.0f) ? 0.0f : (distance * invRange);
    float slice = (scale == 0.0f) ? 0.0f : (scale * log2(mad(saturate(normalized), bias, 1.0f)));
    return int(slice);
}

[numthreads(8, 4, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint biasBits = CLOUD_BIAS_BITS;
    uint sceneBias = (biasBits & 3u) << 2u;
    uint skyBias = biasBits & 12u;
    uint expBias = (biasBits >> 2u) & 12u;
    uint lightBias = (biasBits >> 4u) & 12u;
    uint cameraBias = (biasBits >> 6u) & 12u;

    float4 camera8 = cameraData.Load<float4>(8u + cameraBias);
    float4 camera24 = cameraData.Load<float4>(24u + cameraBias);
    float3 camDirZ = cameraData.Load<float3>(40u + cameraBias);
    float2 maskScale = cameraData.Load<float2>(68u + cameraBias);
    float camera56 = cameraData.Load<float>(56u + cameraBias);
    float3 exposure = exposureData.Load<float3>(expBias);
    uint2 maskMax = sceneData.Load2(900u + sceneBias);
    float3 camDirX = float3(camera8.zw, camera24.x);
    float3 camDirY = camera24.yzw;

    uint4 tileDims = asuint(medium[151u]);
    uint tileIndex = tileDims.x * tileDims.y * CLOUD_TILE_CLASS_STRIDE + group.x + ud[1].w;
    uint tile = asuint(tiles[min(tileIndex, 0x7ffffffu)].x);
    uint pixelY = (((tile >> 8u) & 255u) << 2u) + lane.y;
    uint pixelX = ((tile << 3u) & 2040u) + lane.x;

    float4 dp = depthPair.Load(int3(pixelX, pixelY, 0u));
    float pixelDepth = dp.y;
    uint cellX = pixelX / 3u;
    uint cellY = pixelY / 3u;
    uint cellBaseX = cellX * 3u;
    uint cellBaseY = cellY * 3u;
    float m0 = max(max(0.0f, depthPair.Load(int3(cellBaseX,      cellBaseY,      0u)).y),
                             depthPair.Load(int3(cellBaseX + 1u, cellBaseY,      0u)).y);
    float m1 = max(max(m0,   depthPair.Load(int3(cellBaseX + 2u, cellBaseY,      0u)).y),
                             depthPair.Load(int3(cellBaseX,      cellBaseY + 1u, 0u)).y);
    float m2 = max(max(m1,   depthPair.Load(int3(cellBaseX + 1u, cellBaseY + 1u, 0u)).y),
                             depthPair.Load(int3(cellBaseX + 2u, cellBaseY + 1u, 0u)).y);
    float m3 = max(max(m2,   depthPair.Load(int3(cellBaseX,      cellBaseY + 2u, 0u)).y),
                             depthPair.Load(int3(cellBaseX + 1u, cellBaseY + 2u, 0u)).y);
    bool writeSlices = pixelDepth == max(m3, depthPair.Load(int3(cellBaseX + 2u, cellBaseY + 2u, 0u)).y);

    uint dpClass = uint(dp.x);
    uint fullX = (pixelX << 1u) | uint(dpClass - 1u < 2u);
    uint fullY = (pixelY << 1u) | uint(dpClass - 2u < 2u);
    float uvX = medium[27u].x * (0.5f + float(fullX));
    float uvY = medium[27u].y * (0.5f + float(fullY));
    uint maskY = uint(maskScale.y * uvY);
    uint4 maskWord = t25.Load(int3(min(maskMax.x + 0xffffffffu, uint(maskScale.x * uvX)),
                                   min(maskMax.y + 0xffffffffu, maskY >> 4u), 0u));

    float ndcX = mad(uvX, 2.0f, -1.0f);
    float ndcY = mad(uvY, -2.0f, 1.0f);
    float3 rayDir = float3(
        mad(camDirX.x, ndcX, mad(ndcY, camDirX.y, camDirX.z)),
        mad(camDirY.x, ndcX, mad(ndcY, camDirY.y, camDirY.z)),
        mad(camDirZ.x, ndcX, mad(ndcY, camDirZ.y, camDirZ.z)));

    float rayStart = 0.0f;
    if ((maskWord.x & (1u << (15u & maskY))) != 0u)
    {
        float4 g = CLOUD_T28.GatherRed(s0, float2(uvX, uvY));
        float gmin = min(min(min(g.x, g.y), g.z), g.w);
        if (0.0f < gmin)
        {
            float d = (camera8.x == 0.0f) ? 0.0f : (camera8.x * (1.0f / ((camera8.y + 1.0f) - gmin)));
            rayStart = max(0.0f, d);
        }
    }

    // Ray-shell intersections against cloud outer sphere and atmosphere sphere.
    float rayLenSq = dot(rayDir, rayDir);
    float fourA = 4.0f * rayLenSq;
    bool zeroRay = (0.0f == rayLenSq);
    float invTwoA = 1.0f / (rayLenSq + rayLenSq);

    float4 sky592 = skyData.Load<float4>(592u + skyBias);
    float invSliceRange = writeSlices ? (1.0f / skyData.Load<float>(576u + skyBias)) : 0.0f;
    float sliceScale = 68.0f * sky592.x;

    float3 camPos = camera[12u].xyz;
    float planetR = medium[145u].z;
    float3 cloudOrg = float3(-camPos.x - sky592.z, -camPos.y - sky592.w, planetR - camPos.z);
    float cloudOuterR = medium[62u].y + planetR;
    float bCloud = dot(cloudOrg, rayDir) * 2.0f;
    float discCloud = mad(bCloud, bCloud, -((dot(cloudOrg, cloudOrg) - cloudOuterR * cloudOuterR) * fourA));
    bool missCloud = (0.0f > discCloud) || zeroRay;
    float sqCloud = sqrt(discCloud);
    float rc0 = -bCloud - sqCloud;
    float rc1 = sqCloud - bCloud;
    float hitCloud0 = missCloud ? -1.0f : ((rc0 == 0.0f) ? 0.0f : (rc0 * invTwoA));
    float hitCloud1 = missCloud ? -1.0f : ((rc1 == 0.0f) ? 0.0f : (rc1 * invTwoA));

    float4 atmo2 = atmosphere[2u];
    float3 atmoOrg = float3(-0.001f * camPos.x - atmo2.y, -0.001f * camPos.y - atmo2.z, atmo2.x + (-0.001f * camPos.z - atmo2.w));
    float bAtmo = dot(atmoOrg, rayDir) * 2.0f;
    float discAtmo = mad(bAtmo, bAtmo, -((dot(atmoOrg, atmoOrg) - atmo2.x * atmo2.x) * fourA));
    bool missAtmo = (0.0f > discAtmo) || zeroRay;
    float sqAtmo = sqrt(discAtmo);
    float ra0 = -bAtmo - sqAtmo;
    float ra1 = sqAtmo - bAtmo;
    float hitAtmo1 = missAtmo ? -1000.0f : (1000.0f * ((ra1 == 0.0f) ? 0.0f : (ra1 * invTwoA)));
    float hitAtmo0 = missAtmo ? -1000.0f : (1000.0f * ((ra0 == 0.0f) ? 0.0f : (ra0 * invTwoA)));

    float shellEnd = ((0.0f < hitCloud0) || (0.0f < hitCloud1)) ? min(pixelDepth, max(hitCloud0, hitCloud1)) : 0.0f;
    float rayEndUnclamped = ((0.0f < hitAtmo1) && (0.0f < hitAtmo0) && (camera56 < pixelDepth))
        ? min(min(pixelDepth, hitAtmo0), hitAtmo1)
        : shellEnd;
    float rayEnd = min(medium[128u].z, rayEndUnclamped);

    float blueNoise = t26.Load(int4(63u & fullX, 63u & fullY, 0u, 0u)).x;
    uint ditherIdx = asuint(int(medium[75u].x)) & 0x3fffffffu;
    float jitterRaw = frac(mad(0.25f, float(asint(g_code[min(ditherIdx, 32u)])), blueNoise));
    float jitter = (jitterRaw >= 1.0f) ? 0.99999994f : jitterRaw;

    float maxExtDepth = CLOUD_T29.Load(int3(uint(frame[0u].z * uvX), uint(frame[0u].w * uvY), 0u)).x;
    float crossingDepth = asfloat(0xffffffffu);
    if ((asuint(medium[150u].w) & 512u) != 0u)
        crossingDepth = CLOUD_T30.Load(int3(pixelX, pixelY, 0u)).x;

    float3 finalScatter = 0.0f;
    float3 finalTrans = 1.0f;
    float finalMaxScat = 0.0f;
    float finalWeightSum = 0.0f;
    float finalDistSum = 0.0f;
    float finalWindWeight = 0.0f;
    float finalWeightedDist = rayStart;
    bool finalCrossed = false;
    float3 finalCrossScatter = 0.0f;
    float3 finalCrossTrans = 1.0f;
    bool hitMedium = false;
    float finalDistance = rayStart;
    float finalSteps = 0.0f;
    int nextSlice = 0;

    float cutoff = medium[65u].z;
    if ((cutoff < 1.0f) && (rayStart <= rayEnd))
    {
        // Hoist ALL loop-invariant ByteAddressBuffer reads and constant reciprocals outside the
        // march so the hot loop issues zero global LDG loads (matching original 8bbcbda6).
        float sceneHeight = sceneData.Load<float>(1756u + sceneBias);
        float atmoClampMax = sceneData.Load<float>(1224u + sceneBias);
        bool allowCascade0 = (sceneData.Load(1324u + sceneBias) == 0x3f800000u);
        float2 skyLog = skyData.Load<float2>(1024u + skyBias);
        float3 skyProj = skyData.Load<float3>(1996u + skyBias);
        float invSkyL = 1.0f / float(skyData.Load(1012u + skyBias));
        float4 light144 = lightData.Load<float4>(144u + lightBias);
        float light240 = lightData.Load<float>(240u + lightBias);
        float invFalloff = 1.0f / (1.0e-7f + medium[167u].w);
        float invHeight15 = 1.0f / medium[138u].z;
        float invStepRange = 1.0f / medium[65u].w;
        float invRadFalloff = 1.0f / (1.0f - medium[141u].w);
        bool hasCloudExt = dot(medium[59u].xyz, medium[59u].xyz) > 0.0f;

        // Phase functions and directional terms (loop-invariant). Keep the four reciprocal-scaled
        // phase fits `precise` to preserve the verified -O3 rounding behavior.
        float invRayLen = rsqrt(max(rayLenSq, 1.17549435e-38f));
        float rayLen = rayLenSq * invRayLen;
        float3 normDir = invRayLen * rayDir;

        float cosTheta = clamp(dot(medium[73u].xyz, normDir), -1.0f, 1.0f);
        float absCos = abs(cosTheta);
        bool sunFront = (0.0f < cosTheta);
        float cosSq1 = mad(cosTheta, cosTheta, 1.0f);
        float negTwoCos = -(cosTheta + cosTheta);

        float acSqrt = sqrt(1.0f - absCos);
        float acPoly = mad(absCos, mad(absCos, mad(absCos, -0.0187293f, 0.074261f), -0.2121144f), 1.5707288f);
        float ac0 = acSqrt * acPoly;
        float ac1 = mad(-acSqrt, acPoly, 3.1415927f);
        float4 skyLutSample = t7.SampleLevel(s0, float2(sunFront ? 0.4375f : 0.5625f, saturate(2.864789f * ((absCos >= 0.0f) ? ac0 : ac1))), 0.0f);
        float skyLutScale = asfloat(sunFront ? asuint(medium[71u].x) : asuint(medium[71u].y));
        float3 skyLutColor = skyLutScale * skyLutSample.xyz;
        float lutV = saturate(1.9098593f * (-0.5235988f + ((-0.0f >= cosTheta) ? ac0 : ac1)));

        float phaseParam = medium[126u].w;
        precise float pFit0 = -0.1429086f * (1.0f / (-1.67154f + phaseParam));
        precise float pFit1 = 11.964097f * (1.0f / (5.52825f + phaseParam));
        precise float pFit2 = 0.8642969f * (1.0f / (-0.641583f + phaseParam));
        precise float pFit3 = 3.1837249f * (1.0f / (3.91029f + phaseParam));

        float g0 = exp2(pFit0);
        float g0Sq = g0 * g0;
        float g1 = exp2(-0.61882097f - pFit3);
        float g1Sq = g1 * g1;
        float w1 = exp2(5.229611f - pFit1);

        float hg0Num = 0.07957747f * (1.0f - g0Sq);
        float hg0 = (hg0Num == 0.0f) ? 0.0f : (hg0Num * hg_inv_pow15(mad(negTwoCos, g0, 1.0f + g0Sq)));
        float hg1Num = 0.07957747f * (1.0f - g1Sq);
        float hg1 = (hg1Num == 0.0f) ? 0.0f : (hg1Num * hg_inv_pow15(mad(negTwoCos, g1, 1.0f + g1Sq)));
        float hgBlend = mad(hg1 * mad(cosTheta * cosTheta, w1, 1.0f),
                            1.0f / mad(1.0f + (g1Sq + g1Sq), 0.33333334f * w1, 1.0f), -hg0);
        float cloudPhase = mad(exp2(-0.96067333f - pFit2), hgBlend, hg0);

        float rayleighPhase = 0.059683103f * cosSq1;
        float gAtmo = atmosphere[6u].w;
        float gAtmoSq = gAtmo * gAtmo;
        float mieNum = ((0.119366206f * (1.0f - gAtmoSq)) * (1.0f / (2.0f + gAtmoSq))) * cosSq1;
        float miePhase = (mieNum == 0.0f) ? 0.0f : (mieNum * hg_inv_pow15(mad(gAtmo, negTwoCos, 1.0f + gAtmoSq)));

        float gInd = medium[160u].x;
        float gIndSq = gInd * gInd;
        float indNum = 1.0f - gIndSq;
        float indirectPhase = medium[160u].y * (0.07957747f * ((indNum == 0.0f) ? 0.0f : (indNum * hg_inv_pow15(mad(gInd, negTwoCos, 1.0f + gIndSq)))));

        // Precompute shadow tap slope/intercept so normalized rayDir & shadowData stay out of the march.
        bool shadowsDisabled = (asuint(shadow[3u].w) == 0u);
        float shadowSlope = 0.0f;
        float shadowIntercept = 0.0f;
        if (!shadowsDisabled)
        {
            float3 sDir = shadowData.Load<float3>(272u + ((biasBits >> 8u) & 12u));
            float sDot = dot(normDir, -sDir);
            float sPoly = mad(mad(sDot * sDot, -0.698131f, -0.872664f), sDot, 1.5707964f);
            float sSpan = medium[178u].y - 2.0f;
            float sWeight = saturate(mad(-0.31830987f, sPoly, 1.0f));
            shadowSlope = mad(-sWeight, sSpan, -1.0f);
            shadowIntercept = mad(sWeight, sSpan, 2.0f);
        }

        // Loop-carried state (marchState packs step count in bits 0..15 and crossed flag in bit 16).
        uint marchState = 0u;
        float3 scatter = 0.0f;
        float3 trans = 1.0f;
        float rayDistance = rayStart;
        float maxScat = 0.0f;
        float weightSum = 0.0f;
        float distSum = 0.0f;
        float windWeight = 0.0f;
        float weightedDist = rayStart;
        float3 crossScatter = 0.0f;
        float3 crossTrans = 1.0f;
        float distanceState = medium[145u].y;
        float stepLimit = 0.1f;

        [loop]
        while (true)
        {
            float stepLength = min(stepLimit, max(0.01f, rayEnd - rayDistance));
            float sampleDistance = mad(stepLength, jitter, rayDistance);
            float clippedDistance = min(sampleDistance, rayEnd);
            float3 relPos = clippedDistance * rayDir;
            float3 samplePos = relPos - camera[12u].xyz;

            float planetRStep = medium[145u].z;
            float3 cloudVec = float3(samplePos.x - sky592.z, samplePos.y - sky592.w, planetRStep + samplePos.z);
            float cloudDist = length(cloudVec);
            float height = saturate(((cloudDist - planetRStep) - medium[62u].x) * medium[62u].z);
            float sampleRayLen = clippedDistance * rayLen;

            float4 curve = medium[149u];
            curve.w -= curve.z;

            // 1) Primary cloud density (static-CBV unrolled layers with early exit).
            bool inLayer = (medium[178u].x > height) && (0.0f < height);
            float cloudDensity = 0.0f;
            if (inLayer)
            {
                float layerScale = medium[63u].x;
                float4 cov = layers.SampleLevel(s2, float3(mad(layerScale, samplePos.x, 0.5f), mad(layerScale, samplePos.y, 0.5f), height), 0.0f);
                if (any(cov > 0.0f))
                {
                    float4 w = saturate(32.0f * height) * cov;
                    float warpAmt = saturate(mad(sampleRayLen, medium[164u].x, medium[164u].y));
                    float2 warp = 0.0f;
                    if (0.0f < warpAmt)
                    {
                        float3 wn = noiseVolume.SampleLevel(s3, mad(medium[164u].z, samplePos, medium[126u].xyz), 0.0f).xyz;
                        float wNum = dot(medium[163u], w);
                        float wGain = ((wNum == 0.0f) ? 0.0f : (wNum * (1.0f / ((w.x + w.y) + (w.z + w.w))))) * warpAmt;
                        warp = (wn.xy - 0.5f) * wGain;
                    }
                    float3 pNoise = float3(samplePos.x + warp.x, samplePos.y + warp.y, samplePos.z + warp.x);
                    float3 nFreq = medium[150u].xyz;
                    float2 n1 = noiseVolume.SampleLevel(s4, mad(nFreq.y, pNoise, medium[124u].xyz), 0.0f).xy;
                    float2 n0 = noiseVolume.SampleLevel(s4, mad(nFreq.x, pNoise, medium[123u].xyz), 0.0f).xy;
                    float2 n2 = (sampleRayLen < abs(medium[128u].y))
                        ? noiseVolume.SampleLevel(s4, mad(nFreq.z, pNoise, medium[125u].xyz), 0.0f).xy
                        : float2(0.5f, 0.5f);
                    float3 a = mad(float3(n0.x, n1.x, n2.x), 2.0f, -1.0f);
                    float3 b = mad(float3(n0.y, n1.y, n2.y), 2.0f, -1.0f);
                    cloudDensity = saturate(layerDensity(w, height, a, b, false, curve));
                }
            }

            // 2) Light march toward the sun while only primary cloud density is live.
            bool hasDensity = (0.0f < cloudDensity);
            float3 lightTrans = 1.0f;
            if (hasDensity)
            {
                int lightSteps = int(max(4.0f, (8.0f * saturate(mad(-0.0002f, sampleDistance, 1.0f))) * sqrt(max(max(trans.x, trans.y), trans.z))));
                if (lightSteps > 0)
                {
                    float invLightSteps = 1.0f / float(lightSteps);
                    uint lightStep = 0u;
                    float prevDist = 0.0f;
                    [loop]
                    while (true)
                    {
                        float fracStep = (0.5f + float(int(lightStep))) * invLightSteps;
                        float lmDist = 500.0f * (fracStep * fracStep);
                        float3 lmPos = mad(medium[74u].xyz, lmDist, samplePos);
                        float3 lmVec = float3(lmPos.x - sky592.z, lmPos.y - sky592.w, planetRStep + lmPos.z);
                        float lmH = saturate(((length(lmVec) - planetRStep) - medium[62u].x) * medium[62u].z);
                        if ((1.0f > lmH) && (0.0f < lmH))
                        {
                            float layerScale = medium[63u].x;
                            float4 lmCov = layers.SampleLevel(s2, float3(mad(layerScale, lmPos.x, 0.5f), mad(layerScale, lmPos.y, 0.5f), lmH), 0.0f);
                            if (any(lmCov > 0.0f))
                            {
                                float2 lmN0 = noiseVolume.SampleLevel(s4, mad(medium[150u].x, lmPos, medium[123u].xyz), 2.0f).xy;
                                float2 lmN1 = noiseVolume.SampleLevel(s4, mad(medium[150u].y, lmPos, medium[124u].xyz), 2.0f).xy;
                                float4 lmW = saturate(32.0f * lmH) * lmCov;
                                float3 lmA = float3(mad(lmN0.x, 2.0f, -1.0f), mad(lmN1.x, 2.0f, -1.0f), 0.0f);
                                float3 lmB = float3(mad(lmN0.y, 2.0f, -1.0f), mad(lmN1.y, 2.0f, -1.0f), 0.0f);
                                float lmDen = saturate(layerDensity(lmW, lmH, lmA, lmB, true, curve));
                                if (0.0f < lmDen)
                                {
                                    float k = -1.442695f * (lmDist - prevDist);
                                    lightTrans *= exp2((k * lmDen) * medium[59u].xyz);
                                    if (any(lightTrans == 0.0f)) break;
                                }
                            }
                        }
                        uint nextLightStep = lightStep + 1u;
                        if (int(nextLightStep) >= lightSteps) break;
                        if (nextLightStep >= 4096u) return;
                        lightStep = nextLightStep;
                        prevDist = lmDist;
                    }
                }
            }

            // 3) Cascaded shadow projection (static-CBV early-exit cascades, 0 indexed LDC).
            bool inShadowRange = !shadowsDisabled && (medium[160u].z > sampleDistance);
            bool haveShadow = false;
            float3 visibility = 1.0f;
            if (inShadowRange)
            {
                float taps = max(1.0f, round(mad(shadowSlope, saturate(0.071428575f * (-16.0f + rayDistance)), shadowIntercept)));
                float limit = 0.5f - (shadow[23u].z + shadow[23u].z);
                bool checkDepth = (asuint(shadow[28u].y) != 0u);
                if (1.0f < taps)
                {
                    float invTaps = 1.0f / taps;
                    float3 startPos = shadowSpace(rayDistance * rayDir);
                    float3 endPos = shadowSpace((stepLength + rayDistance) * rayDir);
                    float3 delta = endPos - startPos;
                    float3 firstTap = mad(jitter * invTaps, delta, startPos);
                    Projection first = projectShadow(firstTap, limit, checkDepth, allowCascade0);
                    if (validShadow(first))
                    {
                        haveShadow = true;
                        float last = (-1.0f + jitter) + taps;
                        float3 lastTap = mad(last * invTaps, delta, startPos);
                        Projection finalTap = projectShadow(lastTap, limit, checkDepth, allowCascade0);
                        float2 uv0 = atlasUV(first);
                        float2 uv1 = atlasUV(finalTap);
                        float span = -1.0f + taps;
                        float sum = shadowMap.SampleCmpLevelZero(s7, uv0, first.p.z);
                        if (1.0f < span)
                        {
                            float invSpan = 1.0f / span;
                            bool sameCascade = (first.cascade == finalTap.cascade);
                            float3 baseTap = sameCascade ? float3(uv0, first.p.z) : firstTap;
                            float3 tapDelta = sameCascade
                                ? float3(uv1.x - uv0.x, 0.25f * (atlasY(finalTap) - atlasY(first)), finalTap.p.z - first.p.z)
                                : delta * ((last - jitter) * invTaps);
                            float idx = 1.0f;
                            [loop]
                            while (true)
                            {
                                float t = idx * invSpan;
                                float3 tapPos = mad(t, tapDelta, baseTap);
                                float2 uv = tapPos.xy;
                                float z = tapPos.z;
                                if (!sameCascade)
                                {
                                    Projection tap = projectShadow(tapPos, limit, checkDepth, allowCascade0);
                                    uv = atlasUV(tap);
                                    z = tap.p.z;
                                }
                                sum += shadowMap.SampleCmpLevelZero(s7, uv, z);
                                idx += 1.0f;
                                if (idx >= span) break;
                                if (idx == 4097.0f) return;
                            }
                        }
                        sum += shadowMap.SampleCmpLevelZero(s7, uv1, finalTap.p.z);
                        if (sum > 0.0f)
                        {
                            Projection center = projectShadow(shadowSpace(relPos), limit, checkDepth, allowCascade0);
                            visibility = (sum * invTaps) * shadowTint(atlasUV(center), center.p.z);
                        }
                        else
                        {
                            visibility = 0.0f;
                        }
                    }
                }
                else
                {
                    Projection center = projectShadow(shadowSpace(relPos), limit, checkDepth, allowCascade0);
                    if (validShadow(center))
                    {
                        haveShadow = true;
                        float2 centerUV = atlasUV(center);
                        float2 bounds = t16.SampleLevel(s6, centerUV, 0.0f).xy;
                        visibility = 0.0f;
                        if (center.p.z <= bounds.y)
                        {
                            float cmp = (center.p.z >= bounds.x) ? shadowMap.SampleCmpLevelZero(s7, centerUV, center.p.z) : 1.0f;
                            if (cmp > 0.0f)
                                visibility = cmp * shadowTint(centerUV, center.p.z);
                        }
                    }
                }
            }

            // 4) Cloud shadow map (t14) & shadow visibility blend.
            float3 csPos = float3(
                shadow[33u].w + dot(shadow[33u].xyz, relPos),
                shadow[34u].w + dot(shadow[34u].xyz, relPos),
                shadow[35u].w + dot(shadow[35u].xyz, relPos));
            float2 csNdc = mad(csPos.xy, 2.0f, -1.0f);
            float csEdge = 1.0f;
            float3 csSample = 0.0f;
            if ((abs(csNdc.x) <= 1.0f) && (abs(csNdc.y) <= 1.0f))
            {
                csSample = t14.SampleLevel(s0, csPos.xy, 1.0f).xyz;
                csEdge = saturate(10.0f * (-0.9f + max(abs(csNdc.x), abs(csNdc.y))));
            }
            float csExp = medium[68u].y + exp2(-1.442695f * min(csSample.z, max(0.0f, mad(csSample.y, csPos.z, -csSample.x))));
            float csSat = saturate(csExp);
            float csRem = saturate(1.0f - csExp) * csEdge;
            float csBlend = mad(medium[68u].z - csSat, csEdge, csSat);

            float distShadowFallback = saturate(mad(rayDistance, medium[185u].z, medium[185u].w));
            float3 filtered = haveShadow ? visibility : (shadowsDisabled ? float3(distShadowFallback, distShadowFallback, distShadowFallback) : float3(1.0f, 1.0f, 1.0f));
            float3 shadowRgb = mad(medium[160u].w, filtered - distShadowFallback, distShadowFallback);

            // 5) Atmosphere volumes: issue all 5 Texture3D fetches back-to-back to overlap latency!
            float volZ = sqrt(medium[128u].w * clippedDistance);
            float3 volUV = float3(uvX, uvY, volZ);
            float3 s20 = t20.SampleLevel(s1, volUV, 0.0f).xyz;
            float3 s12 = t12.SampleLevel(s1, volUV, 0.0f).xyz;
            float3 s18 = t18.SampleLevel(s1, volUV, 0.0f).xyz;
            float3 s22 = t22.SampleLevel(s1, volUV, 0.0f).xyz;
            float3 s19 = t19.SampleLevel(s1, volUV, 0.0f).xyz;

            float atmoR = atmosphere[2u].x;
            float3 atmoPos = float3(0.001f * samplePos.x, 0.001f * samplePos.y, mad(0.001f, samplePos.z, atmoR));
            float atmoLen = length(atmoPos);
            float3 atmoClamped = atmoPos;
            if ((0.05f + atmoR) >= atmoLen)
            {
                float hAtmo = atmoLen - atmoR;
                float invAL = 1.0f / atmoLen;
                float rClamped = atmoR + max(min(hAtmo, 0.05f), min(max(hAtmo, 0.05f), atmosphere[5u].x - atmoR));
                atmoClamped = rClamped * select(atmoPos == 0.0f, 0.0f, atmoPos * invAL);
            }
            float sunDotAtmo = dot(medium[73u].xyz, atmoClamped);
            float3 perpAtmo = mad(-sunDotAtmo, medium[73u].xyz, atmoClamped);
            float sunHorizon = max((0.0f < sunDotAtmo) ? 1.0f : 0.0f, saturate((1.0f - atmoR) + length(perpAtmo)));

            float4 a11 = atmosphere[11u];
            float4 a12 = atmosphere[12u];
            float4 a14 = atmosphere[14u];
            float atmoT = saturate(a14.x * clippedDistance);
            float atmoShift = a11.w * (a11.z - atmoT);
            float atmoNum = a11.z * atmoT;
            float atmoCurve = (a11.z > atmoT)
                ? ((atmoNum == 0.0f) ? 0.0f : (atmoNum * (1.0f / (atmoShift + atmoT))))
                : mad((1.0f - a11.z) * (atmoT - 1.0f), 1.0f / ((1.000001f - atmoT) - atmoShift), 1.0f);
            float atmoWeight = (0.0001f * mad(a11.y - 1.0f, saturate(atmoCurve), 1.0f))
                             * mad(a12.y - a12.x, saturate(mad(cloudDist, a14.y, a14.z)), a12.x);

            float3 volumeRGB = (medium[162u].xyz * mad(mad(s12, miePhase, s20 * rayleighPhase), sunHorizon, s19)) * atmoWeight;
            float atmoShadow = saturate(1.3333334f * (-0.25f + csBlend));
            float3 stepScatter = clamp(volumeRGB * shadowRgb * atmoShadow, 0.0f, atmoClampMax);

            float3 atmoScat = atmoWeight * s18;
            float3 ext = atmoWeight * s22;
            float atmoMax = max(max(atmoScat.x, atmoScat.y), atmoScat.z);

            float extMaxSum = atmoMax;
            float3 lutMix = 0.0f;
            bool windPos = false;
            if (inLayer)
            {
                float3 cs = medium[53u].xyz * cloudDensity;
                float cMax = max(max(cs.x, cs.y), cs.z);
                ext = mad(medium[59u].xyz, cloudDensity, ext);
                windPos = (cMax != 0.0f) && hasCloudExt;
                extMaxSum += cMax;
                lutMix = medium[41u].xyz * cMax;
            }

            // 6) Height fog (t8 + optional noise warp) & 3D fog modulation (t4).
            bool exitMedium = false;
            float fogMask = 1.0f;
            float3 fogScat = 0.0f;
            float fogMax = 0.0f;
            float2 modParams = 0.0f;
            if (sceneHeight > samplePos.z)
            {
                float fWarpAmt = medium[123u].w * saturate(mad(clippedDistance, medium[164u].x, medium[164u].y));
                float2 fWarp = 0.0f;
                if (0.0f < fWarpAmt)
                {
                    float2 fn = noiseVolume.SampleLevel(s3, mad(medium[165u].z, samplePos, medium[127u].xyz), 0.0f).xy;
                    fWarp = (fn - 0.5f) * fWarpAmt;
                }
                float fz = samplePos.z + fWarp.x;
                float2 fUV = float2(mad(medium[33u].x, samplePos.x + fWarp.x, medium[34u].x),
                                    mad(samplePos.y + fWarp.y, -medium[33u].y, 1.0f - medium[34u].y));
                float3 s8 = t8.SampleLevel(s5, fUV, 0.0f).xyz;
                float fDelta = s8.x - fz;
                fogMask = (samplePos.z < (s8.y - medium[179u].x)) ? 0.0f : 1.0f;
                float fDen = saturate((fDelta == 0.0f) ? 0.0f : (fDelta * invFalloff)) * s8.z;
                exitMedium = (camera56 < rayDistance) && (fz < s8.y) && (0.0f < s8.y);
                if (0.0f < fDen)
                {
                    fogScat = medium[51u].xyz * fDen;
                    fogMax = max(max(fogScat.x, fogScat.y), fogScat.z);
                    ext = mad(medium[57u].xyz, fDen, ext);
                    modParams = medium[45u].xy * fogMax;
                    lutMix = mad(medium[39u].xyz, fogMax, lutMix);
                }
            }
            stepScatter *= fogMask;

            float totalExtMax = fogMax + extMaxSum;
            float invTotalExt = (0.0f < totalExtMax) ? (1.0f / totalExtMax) : 1.0f;
            float gAnisoNum = mad(medium[72u].y, fogMax, medium[72u].x * atmoMax);
            float gAniso = (gAnisoNum == 0.0f) ? 0.0f : (invTotalExt * gAnisoNum);
            float modThresh = (modParams.x == 0.0f) ? 0.0f : (invTotalExt * modParams.x);
            float modWidth = (modParams.y == 0.0f) ? 0.0f : (invTotalExt * modParams.y);
            float3 lutWeights = select(lutMix == 0.0f, 0.0f, invTotalExt * lutMix);

            float modDistFade = saturate(mad(medium[31u].x, rayDistance, medium[31u].y));
            if ((1.0f > modDistFade) && (modWidth != 0.0f) && (modThresh != 0.0f))
            {
                float modScaleNum = medium[32u].w * fogMax;
                float modScale = (modScaleNum == 0.0f) ? 0.0f : (invTotalExt * modScaleNum);
                float4 m30 = medium[30u];
                float4 m31 = medium[31u];
                float3 mBase = float3(m30.z * samplePos.x, m30.z * samplePos.y, m30.w * samplePos.z) * 4.0f;
                float3 mVel = medium[32u].xyz * modScale;
                uint mIdx = asuint(m31.z) * 3u;
                float mFrac = m31.w;
                float3 uvA = mad(float3(codeOffset(mIdx + 4u), codeOffset(mIdx + 5u), codeOffset(mIdx + 6u)), modScale, mBase - mFrac * mVel);
                float3 uvB = mad(float3(codeOffset(mIdx + 7u), codeOffset(mIdx + 8u), codeOffset(mIdx + 9u)), modScale, mBase - (mFrac - 1.0f) * mVel);
                float s4A = t4.SampleLevel(s4, uvA, 0.0f).x;
                float s4B = t4.SampleLevel(s4, uvB, 0.0f).x;
                float md = mad(mFrac, s4B - s4A, s4A - modThresh);
                float mt = saturate((md == 0.0f) ? 0.0f : (md * (1.0f / modWidth)));
                float mSmooth = (mt * mt) * mad(-2.0f, mt, 3.0f);
                float modFactor = mad(1.0f - mSmooth, modDistFade, mSmooth);
                ext *= modFactor;
                fogScat *= modFactor;
            }

            // 7) Incremental radiance accumulation: [B] Ambient irradiance (t9/t11 + near-camera t17).
            float2 ambUV = mad(skyProj.z, relPos.xy, skyProj.xy);
            float3 s9 = t9.SampleLevel(s0, float3(ambUV, 0.0f), 0.0f).xyz;
            float3 s11 = t11.SampleLevel(s0, float3(ambUV, 0.0f), 0.0f).xyz;
            float ambH = saturate(medium[134u].w * samplePos.z);
            float3 shAmb = (0.88622755f * exposure.z) * mad(s9 - s11, ambH, s11);

            float ambSlice = (skyLog.x == 0.0f) ? 0.0f : (skyLog.x * log2(mad(skyLog.y, sampleDistance, 1.0f)));
            float3 amb = shAmb;
            if (1.0f > ambSlice)
            {
                float3 s17 = max(0.0f, 0.88622755f * t17.SampleLevel(s0, float3(uvX, uvY, max(0.0f, ambSlice - invSkyL)), 0.0f).xyz);
                float blend17 = saturate(19.999996f * (-0.95f + ambSlice));
                amb = mad(mad(-exposure.x, s17, shAmb), blend17, exposure.x * s17);
            }
            float3 ambScaled = (medium[161u].z * fogMask) * amb;
            stepScatter += ambScaled * mad(medium[162u].w, atmoScat, fogScat);

            // Fold atmoScat into atmoPlusFog now so atmoScat dies before [C]/[D]/[E].
            float3 atmoPlusFog = atmoScat + fogScat;
            float3 totalScatVec = mad(medium[53u].xyz, cloudDensity, atmoPlusFog);
            float stepMaxScat = max(max(totalScatVec.x, totalScatVec.y), totalScatVec.z);

            // [C] Cloud & [D] Height-fog direct/indirect lighting — skipped on clear-sky steps!
            bool hasFog = any(fogScat != 0.0f);
            if (hasDensity || hasFog)
            {
                float3 skyLut = (0.0f < lutWeights.x)
                    ? (t7.SampleLevel(s0, float2(0.3125f * lutWeights.y, lutV), 0.0f).xyz * lutWeights.x)
                    : 0.0f;
                if (0.0f < lutWeights.z)
                    skyLut = mad(skyLutColor * lutWeights.z, saturate(1.25f * height), skyLut);
                float csDirect = saturate((csBlend - 0.5f) * 2.0f);

                float3 sunTrans = medium[69u].xyz * t21.SampleLevel(s0, sqrt(sqrt(max(0.0f, 0.000125f * samplePos.z))), 0.0f).xyz;
                float3 indirectLight = light144.xyz * (((fogMask * indirectPhase) * shadowRgb) * length(shAmb));

                if (hasDensity)
                {
                    float3 cloudScat = medium[53u].xyz * cloudDensity;
                    float csWeight = saturate(1.1111112f * ((-0.1f + csSat) + csRem));
                    float cMaxS = max(max(cloudScat.x, cloudScat.y), cloudScat.z);
                    float3 ramp = saturate(mad(cMaxS, medium[130u].xyz, medium[131u].xyz));
                    float baseLight = mad(0.31830987f, ramp.y, ramp.x * cloudPhase);
                    float layerScale = medium[63u].x;
                    float3 cloudLight = exposure.z * t23.SampleLevel(s2, float3(mad(layerScale, samplePos.x, 0.5f), mad(layerScale, samplePos.y, 0.5f), height), 0.0f).xyz;
                    float3 directVis = inShadowRange ? filtered : float3(1.0f, 1.0f, 1.0f);
                    float anisoAbs = abs(medium[69u].w);
                    float3 dirLut = csDirect * skyLut;
                    float3 cloudIllum = light144.w * sunTrans;
                    float3 cLit;
                    cLit.x = cloudChannel(lightTrans.x, cloudIllum.x, baseLight, dirLut.x, indirectLight.x, csWeight, directVis.x, anisoAbs, ramp.z, cloudLight.x);
                    cLit.y = cloudChannel(lightTrans.y, cloudIllum.y, baseLight, dirLut.y, indirectLight.y, csWeight, directVis.y, anisoAbs, ramp.z, cloudLight.y);
                    cLit.z = cloudChannel(lightTrans.z, cloudIllum.z, baseLight, dirLut.z, indirectLight.z, csWeight, directVis.z, anisoAbs, ramp.z, cloudLight.z);
                    stepScatter += cLit * cloudScat;
                }

                if (hasFog)
                {
                    float fogG = saturate(mad(medium[148u].z, max(max(fogScat.x, fogScat.y), fogScat.z), -1.0f) * -2.0f) * gAniso;
                    float fogGNum = mad(-fogG, fogG, 1.0f);
                    float fogPhase = 0.07957747f * ((fogGNum == 0.0f) ? 0.0f : (fogGNum * hg_inv_pow15(mad(negTwoCos, fogG, mad(fogG, fogG, 1.0f)))));
                    float3 sunFog = (light240 * ((shadowRgb * csBlend) * sunTrans)) * mad(csDirect, skyLut, fogPhase);
                    float indWeight = mad(0.5f, 1.0f - csBlend, csBlend);
                    stepScatter += mad(sunFog, fogMask, indirectLight * indWeight) * fogScat;
                }
            }

            // [E] Ground fog emission / albedo (t15).
            float mip15 = max(0.0f, medium[148u].w + (1.0f + log2((samplePos.z == 0.0f) ? 0.0f : (samplePos.z * invHeight15))));
            float3 s15 = t15.SampleLevel(s5, mad(medium[139u].zw, samplePos.xy, medium[139u].xy), mip15).xyz;
            float hPowExp = medium[137u].w;
            float hDecay = exp2((hPowExp == 0.0f) ? 0.0f : (hPowExp * log2(saturate(1.0f - mad(medium[137u].z, samplePos.z, medium[137u].y)))));
            float dGain = mad(medium[140u].w - medium[140u].z, saturate(mad(sampleRayLen, medium[140u].x, medium[140u].y)), medium[140u].z);
            float3 fBase = mad(medium[136u].xyz, s15, medium[180u].yzw);
            float3 fEmit = select(fBase == 0.0f, 0.0f, hDecay * fBase) * dGain;
            float fRad = 1.0f;
            float4 m141 = medium[141u];
            if (m141.z != -1.0f)
            {
                float2 dxy = samplePos.xy - m141.xy;
                float rd = mad(m141.z, length(dxy), -m141.w);
                float rt = saturate((rd == 0.0f) ? 0.0f : (rd * invRadFalloff));
                fRad = mad(rt * rt, mad(-2.0f, rt, 3.0f), 0.0001f);
            }
            stepScatter += ((fEmit * fRad) * fogMask) * atmoPlusFog;

            // 8) Step integration, crossing-depth split, and froxel slice writes.
            float nextDistance = stepLength + rayDistance;
            float3 scatOverExt = stepScatter * (1.0f / max(1.0e-6f, ext));

            if ((crossingDepth < nextDistance) && (rayDistance < crossingDepth))
            {
                float3 crossExp = exp2((-1.442695f * (crossingDepth - rayDistance)) * ext);
                marchState |= 0x10000u;
                crossScatter = mad((1.0f - crossExp) * scatOverExt, trans, scatter);
                crossTrans = select(trans == 0.0f, 0.0f, crossExp * trans);
            }

            float3 stepExp = exp2((-1.442695f * stepLength) * ext);
            float3 stepInScat = (1.0f - stepExp) * scatOverExt;
            float3 nextScatter = mad(stepInScat, trans, scatter);
            float3 nextTrans = select(trans == 0.0f, 0.0f, stepExp * trans);

            float stepW = max(1.0e-12f, max(max(stepInScat.x, stepInScat.y), stepInScat.z));
            float nextWeightSum = stepW + weightSum;
            float nextDistSum = mad(stepW, rayDistance, distSum);
            float nextWindWeight = windWeight + (windPos ? stepW : 0.0f);
            float trSq = nextTrans.x * nextTrans.x;
            float nextWeightedDist = mad(trSq * trSq, rayDistance - weightedDist, weightedDist);

            if (writeSlices)
            {
                int firstSlice = nextSlice;
                nextSlice = sliceIndex(nextDistance, invSliceRange, sliceScale, sky592.y);
                if (firstSlice < nextSlice)
                {
                    float4 fScat = float4(finite_rgb(nextScatter), 0.0f);
                    float4 fTran = float4(finite_rgb(nextTrans), 1.0f);
                    uint sliceZ = asuint(firstSlice);
                    uint sliceStop = sliceZ + 4096u;
                    [loop]
                    while (true)
                    {
                        scatterSlices[uint3(cellX, cellY, sliceZ)] = fScat;
                        transSlices[uint3(cellX, cellY, sliceZ)] = fTran;
                        uint nextZ = sliceZ + 1u;
                        if (nextZ == asuint(nextSlice)) break;
                        if (nextZ == sliceStop) return;
                        sliceZ = nextZ;
                    }
                }
            }

            uint stepCount = (marchState & 0xffffu) + 1u;
            float nextMaxScat = (nextDistance > maxExtDepth) ? maxScat : max(maxScat, stepMaxScat);
            bool done = exitMedium || (nextDistance > rayEnd) || all(cutoff >= nextTrans);
            if (done)
            {
                finalScatter = nextScatter;
                finalTrans = nextTrans;
                finalMaxScat = nextMaxScat;
                finalWeightSum = nextWeightSum;
                finalDistSum = nextDistSum;
                finalWindWeight = nextWindWeight;
                finalWeightedDist = nextWeightedDist;
                finalCrossed = ((marchState & 0x10000u) != 0u);
                finalCrossScatter = crossScatter;
                finalCrossTrans = crossTrans;
                hitMedium = exitMedium;
                finalDistance = nextDistance;
                finalSteps = float(stepCount);
                break;
            }
            if (stepCount >= 4096u) return;

            // 9) Next step limit (only for continuing rays).
            float stepFrac = saturate((nextDistance == 0.0f) ? 0.0f : (nextDistance * invStepRange));
            float nextLimit = stepLength;
            if (1.0f > stepFrac)
            {
                float4 m154 = medium[154u];
                uint4 m155 = asuint(medium[155u]);
                float2 dimXY = float2(m155.xy);
                int2 coordXY = int2(min(dimXY - 1.0f, floor(dimXY * float2(uvX, uvY))));
                float dimZ = float(m155.z);
                float logD = (m154.w == 0.0f) ? 0.0f : (m154.w * log2(mad(m154.z, nextDistance, 1.0f)));
                float s10 = t10.SampleLevel(s0, float3(uvX, uvY, logD), 0.0f).x;
                int coordZ = int(min(dimZ - 1.0f, floor(dimZ * logD)));
                float s13 = t13.Load(int4(coordXY, coordZ, 0)).x;
                float dFade = saturate(m154.y * (-1.0f + exp2(m154.x * nextDistance)));
                float cellStart = mad(-1.0f + exp2(asfloat(m155.w) * (medium[156u].z * float(coordZ))), -medium[157u].x, nextDistance);
                float dSub = saturate(mad(-saturate(1.0f - distanceState), stepFrac, s10));
                float3 m153 = medium[153u].xyz;
                float limA = mad(m153.z - 1.0f, dSub, 1.0f) * mad(dFade, mad(mad(stepFrac, m153.y - 1.0f, 1.0f), m153.x, -0.1f), 0.1f);
                float limB = mad(0.1f, 1.0f - max(max(nextTrans.x, nextTrans.y), nextTrans.z), 1.0f) * (s13 - max(0.0f, cellStart));
                distanceState = max(0.0f, distanceState - dSub);
                nextLimit = min(limA, limB);
            }

            marchState = (marchState & 0x10000u) | stepCount;
            scatter = nextScatter;
            trans = nextTrans;
            rayDistance = nextDistance;
            maxScat = nextMaxScat;
            weightSum = nextWeightSum;
            distSum = nextDistSum;
            windWeight = nextWindWeight;
            weightedDist = nextWeightedDist;
            stepLimit = max(0.1f, nextLimit);
        }
    }
    else if (writeSlices)
    {
        nextSlice = sliceIndex(rayStart, invSliceRange, sliceScale, sky592.y);
    }

    // Fill remaining froxel slices up to slice 68.
    if (writeSlices && (nextSlice < 68))
    {
        int endSlice = sliceIndex(rayEnd, invSliceRange, sliceScale, sky592.y);
        float4 fScat = float4(finite_rgb(finalScatter), 0.0f);
        float3 fTranRgb = finite_rgb(finalTrans);
        uint tailZ = asuint(nextSlice);
        uint tailStop = tailZ + 4096u;
        [loop]
        while (true)
        {
            scatterSlices[uint3(cellX, cellY, tailZ)] = fScat;
            transSlices[uint3(cellX, cellY, tailZ)] = float4(fTranRgb, (int(tailZ) > endSlice) ? 0.0f : 1.0f);
            uint nextZ = tailZ + 1u;
            if (nextZ == 68u) break;
            if (nextZ == tailStop) return;
            tailZ = nextZ;
        }
    }

    // Resolve per-pixel outputs.
    float invCutoffRaw = 1.0f / (1.0f - cutoff);
    uint invCutoffBits = asuint(invCutoffRaw);
    float invCutoff = asfloat(isinf(invCutoffRaw) ? (invCutoffBits & 0x7fffffffu) : invCutoffBits);

    float3 transDiff = finalTrans - cutoff;
    float3 resTrans = saturate(select(transDiff == 0.0f, 0.0f, invCutoff * transDiff));
    float3 crossDiff = finalCrossTrans - cutoff;
    float3 resCrossTrans = saturate(select(crossDiff == 0.0f, 0.0f, invCutoff * crossDiff));

    float3 outScatter = finalScatter;
    float3 outTrans = resTrans;
    float outWeightSum = finalWeightSum;
    float outDistSum = finalDistSum;
    float outWeightedDist = finalWeightedDist;

    float4 m161 = medium[161u];
    if ((camera56 < finalDistance) && hitMedium)
    {
        float2 sOff = sceneData.Load<float2>(1772u + sceneBias);
        float2 sScl = sceneData.Load<float2>(1760u + sceneBias);
        float2 pEnd = mad(finalDistance, rayDir.xy, -camera[12u].xy);
        float3 s24 = t24.SampleLevel(s0, mad(sScl, pEnd, sOff), 0.0f).xyz;
        float endFade = max(0.05f, saturate(mad(finalDistance, m161.x, m161.y)));
        float3 hitLit = exposure.z * s24;
        float hitMax = max(max(hitLit.x, hitLit.y), hitLit.z);
        outScatter = mad(hitLit * resTrans, endFade, finalScatter);
        outTrans = 0.0f;
        outWeightSum = hitMax + finalWeightSum;
        outDistSum = mad(hitMax, finalDistance, finalDistSum);
        outWeightedDist = finalDistance;
    }

    bool useCross = finalCrossed || (asuint(crossingDepth) == 0xffffffffu);
    float3 u6Scatter = useCross ? finalCrossScatter : outScatter;
    float3 u4Trans = useCross ? resCrossTrans : outTrans;
    float clampDist = (outWeightedDist > rayStart) ? min(outWeightedDist, pixelDepth) : pixelDepth;

    float3 u5Trans = outTrans;
    if ((medium[145u].w + medium[145u].w) > pixelDepth)
        u5Trans *= max(0.05f, saturate(mad(pixelDepth, m161.x, m161.y)));

    bool hasWeight = (0.0f < outWeightSum);
    float windScale = ((0.0f < finalWeightSum) && (finalWindWeight != 0.0f)) ? (finalWindWeight * (1.0f / finalWeightSum)) : 0.0f;
    float meanDist = finite_f(hasWeight ? ((outDistSum == 0.0f) ? 0.0f : (outDistSum * (1.0f / outWeightSum))) : outDistSum);
    float mvDist = (hasWeight || (0.0f > outWeightSum)) ? meanDist : clampDist;

    float3 mvPos = mad(mvDist, rayDir, -medium[122u].xyz * windScale);
    float clipX = camera[29u].x + mad(camera[28u].x, mvPos.z, mad(camera[27u].x, mvPos.y, camera[26u].x * mvPos.x));
    float clipY = camera[29u].y + mad(camera[28u].y, mvPos.z, mad(camera[27u].y, mvPos.y, camera[26u].y * mvPos.x));
    float clipW = camera[29u].w + mad(camera[28u].w, mvPos.z, mad(camera[27u].w, mvPos.y, camera[26u].w * mvPos.x));
    float invClipW = (clipW != 0.0f) ? (1.0f / clipW) : 0.0f;

    float crossFade = max(0.05f, saturate(mad(crossingDepth, m161.x, m161.y)));
    float3 radRgb = finite_rgb(exposure.y * outScatter);
    float3 u5Rgb = finite_rgb(u5Trans);

    uint2 px = uint2(pixelX, pixelY);
    CLOUD_WRITE_RADIANCE(px, float4(radRgb, 0.0f));
    u6[px] = float4(finite_rgb(exposure.y * u6Scatter), 0.0f);
    u5[px] = float4(u5Rgb, 0.0f);
    u4[px] = float4(finite_rgb(crossFade * u4Trans), 0.0f);
    u7[px] = float4(
        finite_rgb(float3(
            mad(0.5f, (clipX == 0.0f) ? 0.0f : (clipX * invClipW), 0.5f - uvX),
            mad(-0.5f, (clipY == 0.0f) ? 0.0f : (clipY * invClipW), 0.5f - uvY),
            meanDist)),
        finite_f(outWeightSum * (1.0f / max(1.0f, finalSteps))));

    float4 prevU3 = scatterTarget[px];
    scatterTarget[px] = float4(max(1.0e-6f, finite_f(finalMaxScat)), prevU3.y, prevU3.z, prevU3.w);
    float4 prevU2 = transTarget[px];
    float luma = mad(0.0721f, radRgb.z, mad(0.2125f, radRgb.x, 0.7154f * radRgb.y));
    transTarget[px] = float4(finite_f(mad(prevU2.x, max(max(u5Rgb.x, u5Rgb.y), u5Rgb.z), luma)), prevU2.y, prevU2.z, prevU2.w);
    CLOUD_WRITE_CLEAR(px, float4(0.0f, 0.0f, 0.0f, 0.0f));
}
