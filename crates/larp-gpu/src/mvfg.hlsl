// mvfg.hlsl - larp's own frame generation from the title's motion vectors and depth (crate::mvfg). Ported from the
// PS5 frame generator of the same title (ps5-mvfg fork, native/m3b3/mvfg.comp); the rules and their numbers were tuned
// there against real frames. One source, compiled once per pass with PASS defined.
//
// Convention: motion vectors in render pixels after the title's scale, pointing from frame B (the newer, t = 1) to
// frame A (the older, t = 0): A(p + m(p)) = B(p). Depth is kept as rz, 1 at the near plane and 0 at the far one
// (the title's own depth where it is inverted, else 1 - depth), so "farther" is "smaller" in every comparison.
//
// passes: 1 prep (B's motion dilated by nearest depth), 0 clear (keys and level 0, before each generated frame),
// 2 scatter keys (B's texels to time t, 2x2 footprint, the nearest wins), 3 scatter motion (the winners),
// 4 pyramid down (farthest valid child), 5 pyramid up (holes take the parent), 6 resolve at the picture's size;
// 7 the title's interface put back over a frame generated from pictures without it (crate::mvfg::interface).

cbuffer Constants : register(b0)
{
    uint2 rsz;      // the size of B's motion and depth in use (render pixels)
    uint2 rszA;     // A's
    uint2 osz;      // the picture's size
    float2 vscale;  // B's motion vectors to render pixels
    float2 vscaleA; // A's
    float t;        // this generated frame's time, 0 (A) to 1 (B)
    uint level;     // passes 4 and 5: the finer level of the two
    uint flags;
    float nearp;    // the near and far plane distances
    float farp;
    uint pad0;
};

// flags
#define F_DEPTH_INVERTED 1u
#define F_HDR 2u       // the picture is linear scRGB (half float), not display-encoded
#define F_SHOW_B 4u    // no history (first frame, reset): the generated frame is B
#define F_NOGAP 8u
#define F_NOEDGE 16u
#define F_NOSHADE 32u
#define F_NOCORE 64u
#define F_NOBOTH 128u
#define F_MVFLIP 256u  // the title's vectors point the other way
#define F_NOFRINGE 0x80000000u

Texture2D<float4> frameA : register(t0);
Texture2D<float4> frameB : register(t1);
Texture2D<float4> depthB : register(t2);
Texture2D<float4> mvB : register(t3);
Texture2D<float4> depthA : register(t4);
Texture2D<float4> mvA : register(t5);
RWTexture2D<float4> dil : register(u0);
RWBuffer<uint> keys : register(u1);
RWTexture2D<float4> lvl[7] : register(u2);
RWTexture2D<float4> outImg : register(u9);
SamplerState linearClamp : register(s0);

float rz_of(float d) { return (flags & F_DEPTH_INVERTED) != 0u ? d : 1.0 - d; }
float meters(float rz)
{
    const float n = min(nearp, farp), f = max(nearp, farp);
    const float far_inf = n / max(rz, 1e-9);
    const float finite = n * f / (n + max(rz, 0.0) * (f - n));
    return rz <= 0.0 ? 1e5 : ((f > 1e6 || f <= n) ? far_inf : finite);
}
#ifdef MVFG_FAST
float meters_hoisted(float rz, float n, float nf, float fn, bool is_inf)
{
    if (rz <= 0.0)
        return 1e5;
    return is_inf ? (n * rcp(max(rz, 1e-9))) : (nf * rcp(n + rz * fn));
}
#endif
float2 mv_of(Texture2D<float4> tex, int2 q, float2 s)
{
    const float2 m = tex.Load(int3(q, 0)).xy * s;
    return (flags & F_MVFLIP) != 0u ? -m : m;
}
float rzB(int2 q) { return rz_of(depthB.Load(int3(clamp(q, int2(0, 0), int2(rsz) - 1), 0)).x); }
float rzA(int2 q) { return rz_of(depthA.Load(int3(clamp(q, int2(0, 0), int2(rszA) - 1), 0)).x); }
float2 mB(int2 q) { return mv_of(mvB, clamp(q, int2(0, 0), int2(rsz) - 1), vscale); }
float2 mA(int2 q) { return mv_of(mvA, clamp(q, int2(0, 0), int2(rszA) - 1), vscaleA); }

#if PASS == 1 // ---------------- prep: dilate B's motion by nearest depth ----------------
// Cooperative 12x12 tile in LDS (1,728 B/CTA) covers the 8x8 CTA plus the 2-texel apron needed by
// both the 3x3 nearest-depth dilation and the 17-tap edge disambiguation: ~11x fewer global texture
// loads and no per-thread ms[17]/ds[17] local-memory arrays on GP104 Pascal.
groupshared float3 tile[12][12]; // xy = mB(q), z = rzB(q)

[numthreads(8, 8, 1)] void main(
    uint3 id : SV_DispatchThreadID,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uint gidx : SV_GroupIndex)
{
    const int2 base = int2(gid.xy) * 8 - int2(2, 2);
    {
        const uint i0 = gidx;
        const int2 l0 = int2(i0 % 12u, i0 / 12u);
        const int2 q0 = base + l0;
        tile[l0.y][l0.x] = float3(mB(q0), rzB(q0));

        const uint i1 = gidx + 64u;
        const int2 l1 = int2(i1 % 12u, i1 / 12u);
        const int2 q1 = base + l1;
        tile[l1.y][l1.x] = float3(mB(q1), rzB(q1));

        if (gidx < 16u)
        {
            const uint i2 = gidx + 128u;
            const int2 l2 = int2(i2 % 12u, i2 / 12u);
            const int2 q2 = base + l2;
            tile[l2.y][l2.x] = float3(mB(q2), rzB(q2));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const int2 o = int2(id.xy);
    if (o.x >= int(rsz.x) || o.y >= int(rsz.y))
        return;
    const int2 c = int2(gtid.xy) + int2(2, 2);
    float bd = -1.0;
    float2 bm = float2(0.0, 0.0);
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            const float3 s = tile[c.y + dy][c.x + dx];
            if (s.z > bd)
            {
                bd = s.z;
                bm = s.xy;
            }
        }
    // An object's edge texels carry a mix of its motion and the background's; they scattered half-way into the gap
    // beside it as a streak in the object's color. Where something clearly farther is within 2 texels, take, of the
    // texels about as near as the nearest, the one whose motion differs most from that farther thing's.
    if (bd > 0.0 && (flags & F_NOEDGE) == 0u)
    {
        const int2 OFF16[16] = {
            int2(1, 0), int2(1, 1), int2(0, 1), int2(-1, 1),
            int2(-1, 0), int2(-1, -1), int2(0, -1), int2(1, -1),
            int2(2, 0), int2(2, 2), int2(0, 2), int2(-2, 2),
            int2(-2, 0), int2(-2, -2), int2(0, -2), int2(2, -2)
        };
        float fd = 1e30;
        float2 fm = float2(0.0, 0.0);
        [unroll]
        for (int i = 0; i < 16; ++i)
        {
            const float3 s = tile[c.y + OFF16[i].y][c.x + OFF16[i].x];
            const float d0 = max(s.z, 0.0);
            if (d0 < fd)
            {
                fd = d0;
                fm = s.xy;
            }
        }
        // For any 0 < fd <= bd and 0 < n < f (finite or infinite), meters(fd)/meters(bd) <= bd/fd;
        // thus fd >= bd * (1/1.2) guarantees zf <= 1.2 * zn < 1.2 * zn + 0.1 without calling meters().
#ifdef MVFG_FAST
        if (fd <= 0.0 || fd < bd * 0.8333334)
        {
            const float n = min(nearp, farp), f = max(nearp, farp);
            const bool is_inf = (f > 1e6 || f <= n);
            const float nf = n * f, fn = f - n;
            const float zn = meters_hoisted(bd, n, nf, fn, is_inf);
            const float zf = meters_hoisted(fd, n, nf, fn, is_inf);
            if (zf > zn * 1.2 + 0.1)
            {
                const float dmin = bd * 0.9;
                float best = -1.0;
                const float3 s0 = tile[c.y][c.x];
                if (s0.z > dmin)
                {
                    const float2 dm = s0.xy - fm;
                    const float e = dot(dm, dm);
                    if (e > best)
                    {
                        best = e;
                        bm = s0.xy;
                    }
                }
                [unroll]
                for (int j = 0; j < 16; ++j)
                {
                    const float3 s = tile[c.y + OFF16[j].y][c.x + OFF16[j].x];
                    if (s.z > dmin)
                    {
                        const float2 dm = s.xy - fm;
                        const float e = dot(dm, dm);
                        if (e > best)
                        {
                            best = e;
                            bm = s.xy;
                        }
                    }
                }
            }
        }
#else
        const float zn = meters(bd), zf = meters(fd);
        if (zf > zn * 1.2 + 0.1)
        {
            const float dmin = bd * 0.9;
            float best = -1.0;
            const float3 s0 = tile[c.y][c.x];
            if (s0.z > dmin)
            {
                const float2 dm = s0.xy - fm;
                const float e = dot(dm, dm);
                if (e > best)
                {
                    best = e;
                    bm = s0.xy;
                }
            }
            [unroll]
            for (int j = 0; j < 16; ++j)
            {
                const float3 s = tile[c.y + OFF16[j].y][c.x + OFF16[j].x];
                if (s.z > dmin)
                {
                    const float2 dm = s.xy - fm;
                    const float e = dot(dm, dm);
                    if (e > best)
                    {
                        best = e;
                        bm = s.xy;
                    }
                }
            }
        }
#endif
    }
    dil[o] = float4(bm, max(bd, 0.0), 1.0);
}
#elif PASS == 0 // ---------------- clear: keys and level 0 ----------------
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 o = int2(id.xy);
    if (o.x >= int(rsz.x) || o.y >= int(rsz.y))
        return;
    keys[uint(o.y) * rsz.x + uint(o.x)] = 0u;
    lvl[0][o] = float4(0.0, 0.0, 0.0, 0.0);
}
#elif PASS == 2 || PASS == 3 // ---------------- scatter: B's texels to their place at time t ----------------
void splat(float2 pos, uint key, float4 v)
{
    const int2 f = int2(floor(pos));
    for (int j = 0; j < 4; ++j)
    {
        const int2 q = f + int2(j & 1, j >> 1);
        if (q.x < 0 || q.y < 0 || q.x >= int(rsz.x) || q.y >= int(rsz.y))
            continue;
        const uint i = uint(q.y) * rsz.x + uint(q.x);
#if PASS == 2
        uint was;
        InterlockedMax(keys[i], key, was);
#else
        if (keys[i] == key)
            lvl[0][q] = v;
#endif
    }
}
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 o = int2(id.xy);
    if (o.x >= int(rsz.x) || o.y >= int(rsz.y))
        return;
    const float4 v = dil[o];
    if (v.w < 0.5)
        return;
    // The nearest texel wins a place, but depth is B's, and the road just behind a car has come nearer since the time
    // being generated: depths within 20 % tie (log steps), and of those the slower texel wins - what stands still on
    // screen is what was in front.
    uint key = 1u; // the sky (depth 0) still counts
    if (v.z > 0.0)
    {
        const int q = max(int(floor((log2(v.z) + 40.0) * 3.8018)), 0); // 1 / log2(1.2)
        key = ((uint(q) << 8) | uint(255 - min(int(length(v.xy)), 255))) + 1u;
    }
    splat(float2(o) + (1.0 - t) * v.xy, key, float4(v.xy, v.z, 1.0));
}
#elif PASS == 4 // ---------------- pyramid down: each cell = its farthest valid child ----------------
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    uint sw, sh, dw, dh;
    lvl[level].GetDimensions(sw, sh);
    lvl[level + 1].GetDimensions(dw, dh);
    const int2 o = int2(id.xy);
    if (o.x >= int(dw) || o.y >= int(dh))
        return;
    float4 best = float4(0.0, 0.0, 0.0, 0.0);
    float bd = 1e30;
    for (int j = 0; j < 4; ++j)
    {
        const int2 q = o * 2 + int2(j & 1, j >> 1);
        if (q.x >= int(sw) || q.y >= int(sh))
            continue;
        const float4 v = lvl[level][q];
        if (v.w > 0.5 && v.z < bd)
        {
            bd = v.z;
            best = v;
        }
    }
    lvl[level + 1][o] = best;
}
#elif PASS == 5 // ---------------- pyramid up: a hole takes its parent ----------------
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    uint fw, fh, pw, ph;
    lvl[level].GetDimensions(fw, fh);
    lvl[level + 1].GetDimensions(pw, ph);
    const int2 o = int2(id.xy);
    if (o.x >= int(fw) || o.y >= int(fh))
        return;
    if (lvl[level][o].w > 0.5)
        return;
    const float4 p = lvl[level + 1][min(o / 2, int2(pw, ph) - 1)];
    if (p.w > 0.5)
        lvl[level][o] = float4(p.xyz, 1.0);
}
#elif PASS == 6 // ---------------- resolve: the generated frame at time t ----------------
// Colors are worked on in "8-bit units", 0..255 of a display encoding (as stored for the title's 8-bit pictures, PQ
// for a linear HDR one), so every threshold means what it meant on the PS5.
#if !defined(MVFG_FAST) || (defined(MVFG_HDR) && MVFG_HDR != 0)
float3 pq_encode(float3 lin)
{
    const float3 y = pow(max(lin * (80.0 / 10000.0), 0.0), 0.1593017578);
    return pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375);
}
float3 pq_decode(float3 e)
{
    const float3 p = pow(max(e, 0.0), 1.0 / 78.84375);
    return pow(max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578) * (10000.0 / 80.0);
}
#endif
#if defined(MVFG_FAST) && (!defined(MVFG_HDR) || MVFG_HDR == 0)
float4 enc(float4 c) { return c * 255.0; }
float4 out_of(float3 c, float a) { return float4(saturate(c * (1.0 / 255.0)), a * (1.0 / 255.0)); }
#elif defined(MVFG_FAST)
float4 enc(float4 c) { return float4(pq_encode(c.rgb) * 255.0, c.a); }
float4 out_of(float3 c, float a) { return float4(pq_decode(c * (1.0 / 255.0)), a); }
#else
float4 enc(float4 c) { return (flags & F_HDR) != 0u ? float4(pq_encode(c.rgb) * 255.0, c.a) : c * 255.0; }
float4 out_of(float3 c, float a)
{
    if ((flags & F_HDR) != 0u)
        return float4(pq_decode(c / 255.0), a);
    return float4(saturate(c / 255.0), a / 255.0);
}
#endif
float4 fetch(Texture2D<float4> s, int2 q) { return enc(s.Load(int3(clamp(q, int2(0, 0), int2(osz) - 1), 0))); }
#ifdef MVFG_FAST
float4 bilinear_fast(Texture2D<float4> s, float2 q, float2 inv_osz) { return enc(s.SampleLevel(linearClamp, q * inv_osz, 0.0)); }
bool near_edge_rz_fast(Texture2D<float4> tex, int2 q, float2 inv_dim, float rz_cut, out float center_rz)
{
    // Two GatherRed calls fetch all 4 cardinal neighbors (left/up in g0.xz, down/right in g1.xz)
    // plus center depth in g0.y with hardware CLAMP addressing.
    const float4 g0 = tex.GatherRed(linearClamp, float2(q) * inv_dim);
    const float4 g1 = tex.GatherRed(linearClamp, (float2(q) + 1.0) * inv_dim);
    if ((flags & F_DEPTH_INVERTED) != 0u)
    {
        center_rz = g0.y;
        return max(max(g0.x, g0.z), max(g1.x, g1.z)) > rz_cut;
    }
    center_rz = 1.0 - g0.y;
    return (1.0 - min(min(g0.x, g0.z), min(g1.x, g1.z))) > rz_cut;
}
#else
float4 bilinear(Texture2D<float4> s, float2 q) { return enc(s.SampleLevel(linearClamp, q / float2(osz), 0.0)); }
#endif
float3 lp5(Texture2D<float4> s, float2 q)
{
    const int2 c = int2(q);
    float3 a = float3(0.0, 0.0, 0.0);
    for (int k = 0; k < 5; ++k)
    {
        const int2 off = k == 0 ? int2(0, 0) : int2((k & 1) != 0 ? 8 : -8, k > 2 ? 8 : -8);
        a += fetch(s, c + off).rgb;
    }
    return a * 0.2;
}
// is a texel next to this one clearly nearer than zP? (a background sample taken right beside something nearer
// carries its color: soft edges)
bool near_edge_fallback(bool inA_, int2 q, float z_thresh)
{
    for (int k = 0; k < 4; ++k)
    {
        const int2 n = q + (k == 0 ? int2(1, 0) : k == 1 ? int2(-1, 0) : k == 2 ? int2(0, 1) : int2(0, -1));
        if (meters(inA_ ? rzA(n) : rzB(n)) < z_thresh)
            return true;
    }
    return false;
}
// For 0 < z_thresh <= 1e5, meters(rz) < z_thresh is strictly equivalent to rz > rz_cut
// (reverse-Z monotonic decreasing on rz > 0, and rz <= 0 maps to 1e5 >= z_thresh).
// Batching all 4 neighbor loads without per-tap branches lets GP104 overlap texture latency
// and avoids 8 meters() divisions per pixel at output resolution.
bool near_edge_rz(bool inA_, int2 q, float rz_cut)
{
    const float d0 = inA_ ? rzA(q + int2(1, 0)) : rzB(q + int2(1, 0));
    const float d1 = inA_ ? rzA(q + int2(-1, 0)) : rzB(q + int2(-1, 0));
    const float d2 = inA_ ? rzA(q + int2(0, 1)) : rzB(q + int2(0, 1));
    const float d3 = inA_ ? rzA(q + int2(0, -1)) : rzB(q + int2(0, -1));
    return max(max(d0, d1), max(d2, d3)) > rz_cut;
}
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 p = int2(id.xy);
    if (p.x >= int(osz.x) || p.y >= int(osz.y))
        return;
    if ((flags & F_SHOW_B) != 0u)
    {
        outImg[p] = frameB.Load(int3(p, 0));
        return;
    }
#ifdef MVFG_FAST
    const float2 inv_osz = rcp(float2(osz));
    const float2 inv_rsz = rcp(float2(rsz));
    const float2 inv_rszA = rcp(float2(rszA));
    const float2 sc = float2(osz) * inv_rsz;
    const float2 scA = float2(osz) * inv_rszA;
    const float2 inv_sc = float2(rsz) * inv_osz;
    const float2 inv_scA = float2(rszA) * inv_osz;
    const float plane_n = min(nearp, farp), plane_f = max(nearp, farp);
    const bool plane_inf = (plane_f > 1e6 || plane_f <= plane_n);
    const float plane_nf = plane_n * plane_f, plane_fn = plane_f - plane_n;
#else
    const float2 sc = float2(osz) / float2(rsz);
    const float2 scA = float2(osz) / float2(rszA);
#endif
    const int2 r = clamp(int2(float2(p) / sc), int2(0, 0), int2(rsz) - 1);
    float4 v = lvl[0][r];
    // no motion found at any pyramid level (a band wider than the coarsest cell where the scene enters the frame while
    // turning): B's own motion here
    if (v.w < 0.5)
        v = float4(mB(r), rzB(r), 1.0);
    const bool hole = keys[uint(r.y) * rsz.x + uint(r.x)] == 0u;
    // A gap because B's part has left the frame, not because something covers it (at speed: a line and a box along the
    // bottom and right): B's own motion continued past the frame edge, followed back to the last place inside the frame.
    bool offB = false;
    if (hole && (flags & F_NOCORE) == 0u)
    {
        float2 M = v.xy;
        const float2 pr = (float2(p) + 0.5) / sc, rlim = float2(rsz);
        for (int it = 0; it < 4 && !offB; ++it)
        {
            const float2 d = (1.0 - t) * M;
            float2 q = pr - d;
            const bool out_ = !(all(q >= float2(0.0, 0.0)) && all(q < rlim));
            if (out_)
            {
                float s = 1.0;
                if (q.x < 0.5)
                    s = min(s, (pr.x - 0.5) / max(d.x, 1e-3));
                if (q.x > rlim.x - 0.5)
                    s = min(s, (pr.x - (rlim.x - 0.5)) / min(d.x, -1e-3));
                if (q.y < 0.5)
                    s = min(s, (pr.y - 0.5) / max(d.y, 1e-3));
                if (q.y > rlim.y - 0.5)
                    s = min(s, (pr.y - (rlim.y - 0.5)) / min(d.y, -1e-3));
                q = pr - max(s, 0.0) * d;
            }
            const int2 iq = clamp(int2(q), int2(0, 0), int2(rsz) - 1);
            const float2 n = mB(iq);
            if (out_ && length(n - M) < 0.25 * length(M) + 2.0)
            {
                offB = true;
                v.xyz = float3(n, rzB(iq));
            }
            M = n;
        }
    }
    // A gap (nothing of B lands here: it was hidden in B, so it is background). The pyramid's fill often hands it the
    // motion of the object that left, a block-shaped ghost beside the character on camera turns. Candidates: that fill,
    // then A's own motion followed to this place; a candidate is valid when A, where it lands, moves the way it
    // assumes; of the valid ones the farthest wins.
    if (hole && !offB && (flags & F_NOGAP) == 0u)
    {
        float2 cm = v.xy;
        float3 best = v.xyz, near_ = v.xyz;
        float best_z = -1.0, near_r = 1e30;
        for (int it = 0; it < 5; ++it)
        {
            const float2 q = ((float2(p) + 0.5) / sc + t * cm) * (sc / scA);
            const bool in_ = all(q >= float2(0.0, 0.0)) && all(q < float2(rszA));
            const int2 iq = clamp(int2(q), int2(0, 0), int2(rszA) - 1);
            const float2 am = mA(iq);
            const float ad = rzA(iq);
            const float rr = length(am - cm);
            if (in_ && rr < near_r)
            {
                near_r = rr;
                near_ = float3(cm, ad);
            }
            if (in_ && rr < max(2.0, 0.25 * length(cm)) && meters(ad) > best_z)
            {
                best_z = meters(ad);
                best = float3(cm, ad);
            }
            cm = am;
        }
        v.xyz = best_z >= 0.0 ? best : near_;
    }
    const float2 m = v.xy * sc;
    const float2 c = float2(p) + 0.5;
    const float2 qA = c + t * m;
    const float2 qB = c - (1.0 - t) * m;
#ifdef MVFG_FAST
    const float4 cA = bilinear_fast(frameA, qA, inv_osz);
    const float4 cB = bilinear_fast(frameB, qB, inv_osz);
#else
    const float4 cA = bilinear(frameA, qA);
    const float4 cB = bilinear(frameB, qB);
#endif
    const float2 lim = float2(osz);
    const bool inA = all(qA >= float2(0.0, 0.0)) && all(qA < lim);
    const bool inB = all(qB >= float2(0.0, 0.0)) && all(qB < lim);
    bool visA = inA;
    float softA = 1.0; // A's share, lowered step by step as A's own motion disagrees (a hard switch showed as outlines)
    float2 mA_land = float2(1e4, 1e4); // A's own motion where the A sample lands (unknown: huge)
    float zP = 0.0;
    int2 ra = int2(0, 0);
#ifdef MVFG_FAST
    float dA_ra = 0.0;
    int2 qb_saved = int2(-1, -1);
    float dB_qb = 0.0;
#endif
    const bool visB0 = !hole && inB;
    if (visA)
    {
        // is the point hidden in A by something nearer, or did A show something much farther there?
#ifdef MVFG_FAST
        ra = clamp(int2(qA * inv_scA), int2(0, 0), int2(rszA) - 1);
        mA_land = mA(ra);
        dA_ra = rzA(ra);
        const float zA = meters_hoisted(dA_ra, plane_n, plane_nf, plane_fn, plane_inf);
        zP = meters_hoisted(v.z, plane_n, plane_nf, plane_fn, plane_inf);
#else
        ra = clamp(int2(qA / scA), int2(0, 0), int2(rszA) - 1);
        mA_land = mA(ra);
        const float zA = meters(rzA(ra));
        zP = meters(v.z);
#endif
        // the far limit grows with the motion: a road rushing at the camera is 2-3 m farther in A than in B
        const float far_k = (flags & F_NOCORE) == 0u ? length(m) * (1.0 / 150.0) : 0.0;
        visA = zA > zP * 0.97 - 0.05 && zA < zP * (1.3 + far_k) + 1.0;
        // a car's bumper and the road under it are almost equally far: compare A's own motion there too
        if (visA && visB0)
        {
            const float lim_m = max(4.0, 0.6 * length(v.xy));
            softA = 1.0 - saturate((length(mA_land - v.xy) - lim_m) / (0.5 * lim_m));
        }
    }
    bool visB = visB0;
    // the character's outline as a hairline in the sky on both sides on camera turns: one sample lands right beside
    // the character in its frame and carries the soft edge; the other frame has a clean sample: use that one alone
    if (visA && visB && (flags & F_NOFRINGE) == 0u)
    {
        const float z_thresh = zP * 0.8 - 0.1;
        if (z_thresh > 0.0)
        {
            bool eA, eB;
            if (z_thresh <= 1e5)
            {
#ifdef MVFG_FAST
                const float rz_cut = max(
                    plane_inf ? (plane_n * rcp(z_thresh)) : ((plane_nf * rcp(z_thresh) - plane_n) * rcp(plane_fn)),
                    0.0);
                const int2 qb = clamp(int2(qB * inv_sc), int2(0, 0), int2(rsz) - 1);
                float unused_a_rz;
                eA = near_edge_rz_fast(depthA, ra, inv_rszA, rz_cut, unused_a_rz);
                eB = near_edge_rz_fast(depthB, qb, inv_rsz, rz_cut, dB_qb);
                qb_saved = qb;
#else
                const float n = min(nearp, farp), f = max(nearp, farp);
                const float rz_cut = max(
                    (f > 1e6 || f <= n) ? (n / z_thresh) : ((n * f / z_thresh - n) / (f - n)),
                    0.0);
                eA = near_edge_rz(true, int2(qA / scA), rz_cut);
                eB = near_edge_rz(false, int2(qB / sc), rz_cut);
#endif
            }
            else
            {
                eA = near_edge_fallback(true, int2(qA / scA), z_thresh);
                eB = near_edge_fallback(false, int2(qB / sc), z_thresh);
            }
            if (eA && !eB)
                visA = false;
            else if (eB && !eA)
                visB = false;
        }
    }
    // near the edge of the frame a sample fades out, so the line where one frame stops having the scene does not show
    const float few = (flags & F_NOCORE) == 0u ? 200.0 : 48.0;
    const float fA = saturate(min(min(qA.x, lim.x - qA.x), min(qA.y, lim.y - qA.y)) / few);
    const float fB = saturate(min(min(qB.x, lim.x - qB.x), min(qB.y, lim.y - qB.y)) / few);
    const float shA = visA ? (1.0 - t) * softA * max(fA, 0.02) : 0.0;
    const float shB = visB ? t * max(fB, 0.02) : 0.0;
    // neither usable: if only one of the two samples is inside the frame, take that one
    const float wNone = inA != inB ? (inA ? 1.0 : 0.0) : 1.0 - t;
    const float wA = (shA + shB) > 0.0 ? shA / (shA + shB) : wNone;
    float4 o = cA * wA + cB * (1.0 - wA);
#ifdef MVFG_FAST
    const float4 a0 = enc(frameA.Load(int3(p, 0))), b0 = enc(frameB.Load(int3(p, 0)));
#else
    const float4 a0 = fetch(frameA, p), b0 = fetch(frameB, p);
#endif
    const float3 dd = abs(a0.rgb - b0.rgb);
    const float du = max(dd.r, max(dd.g, dd.b));
    // Shading that stays in place on screen while the ground under it moves (the car's shadow, its contact strip): the
    // title's motion is the ground's, so the warp carries lit road into the shadow and the dark strip down the road.
    // Where only one frame gives the sample, or the two disagree, and the same place is about equally bright in both
    // real frames, take that place itself.
    if ((flags & F_NOSHADE) == 0u)
    {
        bool want = false;
        float kdis = 1.0;
        if (visA && visB && wA > 0.05 && wA < 0.95 && (flags & (F_NOCORE | F_NOBOTH)) == 0u)
        {
            const float3 dw3 = abs(cA.rgb - cB.rgb);
            kdis = saturate((max(dw3.r, max(dw3.g, dw3.b)) - 10.0) / 10.0);
            if (min(fA, fB) < 1.0)
                kdis = max(kdis, saturate((abs(wA - 0.5) * 2.0 - 0.1) / 0.8));
            want = kdis > 0.0;
        }
        else if (wA <= 0.05 && !hole && inA && inB)
            want = length(mA_land) * sc.x < 16.0;
        else if (wA >= 0.95 && hole && inA)
        {
            want = !inB;
            if (inB)
            {
                const float2 mBq = mB(int2(qB / sc));
                want = length(mBq - v.xy) < 0.35 * length(v.xy) + 2.0;
                // B moves faster there than the guess: followed with B's own motion, this place is past the frame edge
                if (!want && (flags & F_NOCORE) == 0u)
                {
                    const float2 u = c - (1.0 - t) * mBq * sc;
                    want = !(all(u >= float2(0.0, 0.0)) && all(u < lim));
                }
            }
        }
        if (want)
        {
            const float3 A0 = lp5(frameA, float2(p)), B0 = lp5(frameB, float2(p));
            const float3 d0 = abs(A0 - B0);
            const float kst = kdis * (1.0 - saturate((max(d0.r, max(d0.g, d0.b)) - 6.0) / 6.0));
            if (kst > 0.0 && (flags & F_NOCORE) == 0u)
                o.rgb = lerp(o.rgb, a0.rgb * (1.0 - t) + b0.rgb * t, kst);
            else if (kst > 0.0)
            {
                const float3 Aw = lp5(frameA, qA), Bw = lp5(frameB, qB);
                o.rgb = clamp(o.rgb + kst * ((A0 * (1.0 - t) + B0 * t) - (Aw * wA + Bw * (1.0 - wA))), 0.0, 255.0);
            }
        }
    }
    // B's part is past the frame edge and A, where the sample lands, shows something that stands still on screen (the
    // car): neither frame has this place, so the same place in both
    if (offB && inA && length(mA_land) * sc.x < 24.0 && length(mA_land - v.xy) > 0.6 * length(v.xy))
        o = a0 * (1.0 - t) + b0 * t;
    // a thin near thing (a pole, a wire) passing between its places in A and B: both frames show the far background
    bool thin = false;
    if (visA && visB)
    {
#ifdef MVFG_FAST
        const int2 rA0 = clamp(int2(float2(p) * inv_scA), int2(0, 0), int2(rszA) - 1);
        const float dA0 = all(rA0 == ra) ? dA_ra : rzA(rA0);
        const float dB0 = all(qb_saved == r) ? dB_qb : rzB(r);
        const float dmax = max(dA0, dB0);
        const float z0 = meters_hoisted(dmax, plane_n, plane_nf, plane_fn, plane_inf);
#else
        const float dA0 = rzA(int2(float2(p) / scA));
        const float z0 = min(meters(dA0), meters(rzB(r)));
#endif
        thin = z0 > 15.0 && zP < z0 * 0.9;
    }
    // text that is not in the title's interface plane (subtitles): the place and at least three of its four neighbors
    // 2 px away unchanged between A and B
    bool text_here = false;
#ifdef MVFG_FAST
    if (du < 2.5 && dot(m, m) > 4.0 && !thin)
#else
    if (du < 2.5 && length(m) > 2.0 && !thin)
#endif
    {
        int ns = 0;
        for (int k = 0; k < 4; ++k)
        {
            const int2 n = p + (k == 0 ? int2(2, 0) : k == 1 ? int2(-2, 0) : k == 2 ? int2(0, 2) : int2(0, -2));
            const float3 dn = abs(fetch(frameA, n).rgb - fetch(frameB, n).rgb);
            ns += max(dn.r, max(dn.g, dn.b)) < 2.5 ? 1 : 0;
        }
        text_here = ns >= 3;
    }
    if (text_here)
        o = (a0 + b0) * 0.5;
    // overlays the vectors do not describe: both warped samples valid but clearly disagreeing while the same place
    // barely changed -> the same place
    else if (visA && visB && !thin)
    {
        const float3 dwv = abs(cA.rgb - cB.rgb);
        const float dw = max(dwv.r, max(dwv.g, dwv.b));
        if (du < 0.25 * dw && du < 24.0 && dw > 48.0)
            o = a0 * (1.0 - t) + b0 * t;
    }
    outImg[p] = float4(out_of(o.rgb, 255.0).rgb, 1.0);
}
#elif PASS == 7 // ---------------- interface: the title's interface over a generated frame ----------------
// (crate::mvfg::interface) frameA the title's picture, frameB the same without its interface (crate::hudless): the
// generated frame was made from pictures without it, so where the two differ the interface is put back from the
// picture, unmoved, in proportion to the difference (its edges and translucent parts partly).
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 p = int2(id.xy);
    if (p.x >= int(osz.x) || p.y >= int(osz.y))
        return;
    const float4 shown = frameA.Load(int3(p, 0));
    const float3 bare = frameB.Load(int3(p, 0)).rgb;
    const float3 d = abs(shown.rgb - bare);
    float w = max(d.r, max(d.g, d.b));
#if !defined(MVFG_FAST) || (defined(MVFG_HDR) && MVFG_HDR != 0)
    if ((flags & F_HDR) != 0u)
        w /= max(1.0, max(max(shown.r, max(shown.g, shown.b)), max(bare.r, max(bare.g, bare.b))));
#endif
    w = saturate(w * 64.0);
    if (w > 0.0)
        outImg[p] = float4(lerp(outImg[p].rgb, shown.rgb, w), 1.0);
}
#elif PASS == 8 // ---------------- fused 2-level pyramid down (level -> level+1 -> level+2) ----------------
groupshared float4 mid_down[8][8];

[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
{
    uint sw, sh, dw1, dh1, dw2, dh2;
    lvl[level].GetDimensions(sw, sh);
    lvl[level + 1].GetDimensions(dw1, dh1);
    lvl[level + 2].GetDimensions(dw2, dh2);
    const int2 o = int2(id.xy);
    float4 best = float4(0.0, 0.0, 0.0, 0.0);
    if (o.x < int(dw1) && o.y < int(dh1))
    {
        float bd = 1e30;
        [unroll]
        for (int j = 0; j < 4; ++j)
        {
            const int2 q = o * 2 + int2(j & 1, j >> 1);
            if (q.x >= int(sw) || q.y >= int(sh))
                continue;
            const float4 v = lvl[level][q];
            if (v.w > 0.5 && v.z < bd)
            {
                bd = v.z;
                best = v;
            }
        }
        lvl[level + 1][o] = best;
    }
    mid_down[gtid.y][gtid.x] = best;
    GroupMemoryBarrierWithGroupSync();
    if (((gtid.x | gtid.y) & 1u) == 0u)
    {
        const int2 o2 = o >> 1;
        if (o2.x < int(dw2) && o2.y < int(dh2))
        {
            float4 best2 = float4(0.0, 0.0, 0.0, 0.0);
            float bd2 = 1e30;
            [unroll]
            for (int j = 0; j < 4; ++j)
            {
                const float4 v = mid_down[gtid.y + (j >> 1)][gtid.x + (j & 1)];
                if (v.w > 0.5 && v.z < bd2)
                {
                    bd2 = v.z;
                    best2 = v;
                }
            }
            lvl[level + 2][o2] = best2;
        }
    }
}
#elif PASS == 9 // ---------------- fused 2-level pyramid up (level+2 -> level+1 in LDS -> level) ----------------
groupshared float4 mid_up[4][4];

[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint fw0, fh0, mw, mh, pw, ph;
    lvl[level].GetDimensions(fw0, fh0);
    lvl[level + 1].GetDimensions(mw, mh);
    lvl[level + 2].GetDimensions(pw, ph);
    if (gtid.x < 4u && gtid.y < 4u)
    {
        const int2 q1 = min(int2(gid.xy) * 4 + int2(gtid.xy), int2(mw, mh) - 1);
        float4 v1 = lvl[level + 1][q1];
        if (v1.w <= 0.5)
        {
            const float4 p2 = lvl[level + 2][min(q1 / 2, int2(pw, ph) - 1)];
            if (p2.w > 0.5)
                v1 = float4(p2.xyz, 1.0);
        }
        mid_up[gtid.y][gtid.x] = v1;
    }
    GroupMemoryBarrierWithGroupSync();
    const int2 o = int2(id.xy);
    if (o.x >= int(fw0) || o.y >= int(fh0))
        return;
    if (lvl[level][o].w > 0.5)
        return;
    const float4 p1 = mid_up[gtid.y >> 1][gtid.x >> 1];
    if (p1.w > 0.5)
        lvl[level][o] = float4(p1.xyz, 1.0);
}
#endif
