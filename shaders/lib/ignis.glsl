// Ignis, the detailer of saved animations (src/render/ignis.cpp): what its kernels share.
// Layout of features: planes of 16 channels, half precision, [plane][y][x][16], with one row and at least one column more than the picture, which stay zero wherever a 3 x 3 convolution reads.
// A "run" is M pixels of a row that one subgroup computes together with cooperative matrices. Matrices of weights: 16 input channels (rows) x 16 output channels.
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(push_constant, scalar) uniform Push { uint64_t a[9]; uint u[10]; } pc;
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer H4 { f16vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer Fl { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer Ui { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer Fl4 { vec4 v[]; };
#define W pc.u[0]
#define H pc.u[1]
#define S pc.u[2] // from row to row
// first of the 4 vectors of a pixel
uint at(uint plane, uint x, uint y) { return ((plane * (H + 1u) + y) * S + x) * 4u; }
#ifndef IGNIS_NO_MATRICES
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint SGS = 32; // invocations of a subgroup
layout(constant_id = 2) const uint M = 16;   // pixels of a run
layout(constant_id = 3) const uint NSG = 4;  // subgroups of a workgroup
#define MatA coopmat<float16_t, gl_ScopeSubgroup, M, 16, gl_MatrixUseA>
#define MatW coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC coopmat<float16_t, gl_ScopeSubgroup, M, 16, gl_MatrixUseAccumulator>
#define SGBARRIER controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease | gl_SemanticsMakeAvailable | gl_SemanticsMakeVisible)
#define ROWS gl_CooperativeMatrixLayoutRowMajor
#define LOAD(m, p, i, step) coopMatLoad(m, H4(p).v, i, step, ROWS)
#define STORE(m, p, i, step) coopMatStore(m, H4(p).v, i, step, ROWS)
#define MULADD(A, p, i, C) { MatW w_; coopMatLoad(w_, H4(p).v, i, 4u, ROWS); C = coopMatMulAdd(A, w_, C); }
#define GATE(a, b) for (int i_ = 0; i_ < a.length(); i_++) a[i_] *= b[i_]
#define RUN_X ((gl_WorkGroupID.x * NSG + gl_SubgroupID) * M)
#endif
