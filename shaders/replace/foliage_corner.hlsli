// The VS receives one mesh group per instance and three corners per primitive.
// Reject padding before the wind path. Match corner_vs.rs cull_exit, including
// a quiet NaN in every position component and zero for the other attributes.
#ifdef FOLIAGE_CORNER_VS
MeshVert culled_corner()
{
    MeshVert z = (MeshVert)0;
    z.pos = asfloat(0x7fc00000u).xxxx;
    return z;
}
#define EMIT_VERTEX(v) return v
#else
#define EMIT_VERTEX(v) { verts[tid] = v; return; }
#endif
