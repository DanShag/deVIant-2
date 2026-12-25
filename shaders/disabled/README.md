# Disabled replacements

All four foliage/PBR mesh shader replacements that were disabled in v0.4.9 due to issue #16
have been fixed, validated (`dxc.exe` SM 6.6 + `meshemu-conv.exe` `VS mode` / `corner VS`), and
moved back to `../replace/`:

- `foliage_mesh_common.hlsli`
- `89a622617919c92a.mesh.hlsl` (skinned prop foliage)
- `adc5c689b0552cc2.mesh.hlsl` (rigid prop foliage)
- `a6a6702e5c2a8ba9.mesh.hlsl` (ground cover)
- `b7a81f5b96f4ca93.mesh.hlsl` (PBR meshlet shader)

Fixes applied before restoration:
- Removed `gs_meshCounts` + `GroupMemoryBarrierWithGroupSync()` (group-uniform `packCount * packV` / `packCount * packP` computed directly before `SetMeshOutputCounts`, eliminating `meshemu` groupshared fallback).
- Resolved `mDescV` from `baseMeshlet + subV` for vertices (`localV < mVertCount`, else zeroed `MeshVert`) and `mDescP` from `baseMeshlet + subP` for triangles (`localP < pPrimCount` and bounds-checked against `pVertCount`, emitting `idx + subP * packV`, else `uint3(0, 0, 0)`).
- Guarded `totalPacked == 0u` underflow and executed `SetMeshOutputCounts` + `if (invalid) return;` before per-lane `subV`/`subP` lookups.
- Added `#2811` `WaveReadLaneFirst(groupId.x) >> 31u` dynamic CBV row indexing on `ud[2]`/`ud[3]`.
