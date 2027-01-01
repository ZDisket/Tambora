// Ignis: the input of Open Image Denoise 3 as film_oidn3.comp lays it out, and the curve in which the network sees light (the one of Open Image Denoise)
#define PW pc.u[4]
#define PH pc.u[5]
vec4 guide(uint plane, uint i) { return vec4(H4(pc.a[0]).v[plane * PW * PH + i]); } // 0 noisy picture, 1 diffuse colour, 2 reflection colour, 3 normal and roughness, 4 motion. In the fourth of 1, 2, 4: the fine texture, of 0: how far the correction goes
vec3 tint(uint i) { return vec3(guide(1u, i).a, guide(2u, i).a, guide(4u, i).a); }
float depthOf(uvec2 p) { const float z = Fl(pc.a[0] + 40ul * uint64_t(PW) * PH).v[p.y * PW + p.x]; return z > 0.0 && z < 3.4e38 ? z : 3.4028235e38; } // endless: the largest number
vec3 curve(vec3 y) { y = clamp(y, vec3(0), vec3(65504)); return mix(mix(1.92653254e-01 * log(y + 6.26026094e-03) + 9.98620152e-01, 1.64593172 * pow(max(y, vec3(1e-7)), vec3(4.31384981e-01)) - 2.94139609e-03, lessThanEqual(y, vec3(3.22087631e-02))), 1.41283765e+03 * y, lessThanEqual(y, vec3(1.57945760e-06))); }
vec3 light(vec3 x) { const float t1 = 1.41283765e+03 * 1.57945760e-06, t2 = 1.64593172 * pow(3.22087631e-02, 4.31384981e-01) - 2.94139609e-03; x = clamp(x, vec3(0), vec3(3.2)); return mix(mix(max(exp((x - 9.98620152e-01) / 1.92653254e-01) - 6.26026094e-03, vec3(0)), pow(max((x + 2.94139609e-03) / 1.64593172, vec3(0)), vec3(1.0 / 4.31384981e-01)), lessThanEqual(x, vec3(t2))), x / 1.41283765e+03, lessThanEqual(x, vec3(t1))); }
vec3 whole(vec3 c) { return mix(c, vec3(0), bvec3(isnan(c.x) || isinf(c.x), isnan(c.y) || isinf(c.y), isnan(c.z) || isinf(c.z))); }
