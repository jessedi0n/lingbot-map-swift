/// Compiled at runtime, so the package also builds with `swift build`.
let pointCloudShaders = """
#include <metal_stdlib>
using namespace metal;

struct CloudVertex {
    float4 position;
    float4 color;
};

struct CloudUniforms {
    float4x4 projection;
    float pointSize;
};

struct CloudRaster {
    float4 position [[position]];
    float4 color;
    float pointSize [[point_size]];
};

vertex CloudRaster cloud_vertex(
    const device CloudVertex *vertices [[buffer(0)]],
    constant CloudUniforms &uniforms [[buffer(1)]],
    uint index [[vertex_id]]
) {
    CloudVertex point = vertices[index];
    return {uniforms.projection * point.position, point.color, uniforms.pointSize};
}

struct MeshVertex {
    float4 position;
    float4 normal;
    float4 color;
};

struct MeshUniforms {
    float4x4 projection;
    float4x4 rotation;
};

struct MeshRaster {
    float4 position [[position]];
    float3 normal;
    float4 color;
};

vertex MeshRaster mesh_vertex(
    const device MeshVertex *vertices [[buffer(0)]],
    constant MeshUniforms &uniforms [[buffer(1)]],
    uint index [[vertex_id]]
) {
    MeshVertex vertex_in = vertices[index];
    return {uniforms.projection * vertex_in.position, (uniforms.rotation * vertex_in.normal).xyz, vertex_in.color};
}

static inline float headlight_diffuse(float3 normal) {
    // A soft headlight from above the viewer, lit from both sides.
    float3 light = normalize(float3(0.25, -0.45, -1.0));
    float normalLength = length(normal);
    float3 n = normalLength > 1e-5 ? normal / normalLength : float3(0.0, 0.0, -1.0);
    return abs(dot(n, light));
}

fragment half4 mesh_fragment(MeshRaster input [[stage_in]]) {
    float shade = 0.45 + 0.55 * headlight_diffuse(input.normal);
    return half4(half3(input.color.rgb * shade), 1.0h);
}

struct TexturedVertex {
    float4 position;
    float4 normal;
    float4 tangent; // xyz = unit tangent (+u), w = bitangent sign (+1/-1, 0 = flat)
    float2 uv;
    float2 pad;
};

struct TexturedRaster {
    float4 position [[position]];
    float3 normal;
    float4 tangent;
    float2 uv;
};

vertex TexturedRaster textured_vertex(
    const device TexturedVertex *vertices [[buffer(0)]],
    constant MeshUniforms &uniforms [[buffer(1)]],
    uint index [[vertex_id]]
) {
    TexturedVertex vertex_in = vertices[index];
    float3 n = (uniforms.rotation * vertex_in.normal).xyz;
    float3 t = (uniforms.rotation * float4(vertex_in.tangent.xyz, 0.0)).xyz;
    return {uniforms.projection * vertex_in.position, n, float4(t, vertex_in.tangent.w), vertex_in.uv};
}

fragment half4 textured_fragment(
    TexturedRaster input [[stage_in]],
    texture2d<half> atlas [[texture(0)]],
    texture2d<half> normalMap [[texture(1)]]
) {
    constexpr sampler texSampler(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    half3 albedo = atlas.sample(texSampler, input.uv).rgb;
    float normalLength = length(input.normal);
    float3 normal = normalLength > 1e-5 ? input.normal / normalLength : float3(0.0, 0.0, -1.0);
    if (abs(input.tangent.w) > 0.5) {
        float3 t = input.tangent.xyz - normal * dot(normal, input.tangent.xyz);
        float tLen = length(t);
        if (tLen > 1e-5) {
            t /= tLen;
            float3 b = cross(normal, t) * input.tangent.w;
            float3 ts = float3(normalMap.sample(texSampler, input.uv).rgb) * 2.0 - 1.0;
            float3 mapped = t * ts.x + b * ts.y + normal * max(ts.z, 0.1);
            float mLen = length(mapped);
            if (mLen > 1e-5) normal = mapped / mLen;
        }
    }
    half shade = half(0.55 + 0.45 * headlight_diffuse(normal));
    return half4(albedo * shade, 1.0h);
}

fragment half4 cloud_fragment(CloudRaster input [[stage_in]], float2 coordinate [[point_coord]]) {
    float distance = length(coordinate - 0.5);
    if (distance > 0.5) discard_fragment();
    float opacity = 1.0 - smoothstep(0.35, 0.5, distance);
    return half4(half3(input.color.rgb), half(opacity));
}

struct SplatVertex {
    float4 position;   // xyz in normalized scene units, w = opacity
    float4 color;      // linear RGB
    float4 covarianceA; // xx, xy, xz, yy
    float4 covarianceB; // yz, zz
};

struct SplatUniforms {
    float4x4 projection;
    float2 viewport;
};

struct SplatRaster {
    float4 position [[position]];
    float4 color;
    float2 offset;
};

// EWA splatting: the 3D covariance projects through the linear (orthographic) view onto a
// 2D screen ellipse, drawn as an instanced quad reaching three standard deviations.
vertex SplatRaster splat_vertex(
    const device SplatVertex *splats [[buffer(0)]],
    constant SplatUniforms &uniforms [[buffer(1)]],
    const device uint *order [[buffer(2)]],
    uint corner [[vertex_id]],
    uint instance [[instance_id]]
) {
    SplatVertex splat = splats[order[instance]];
    float4 center = uniforms.projection * float4(splat.position.xyz, 1.0);
    float3x3 sigma = float3x3(
        float3(splat.covarianceA.x, splat.covarianceA.y, splat.covarianceA.z),
        float3(splat.covarianceA.y, splat.covarianceA.w, splat.covarianceB.x),
        float3(splat.covarianceA.z, splat.covarianceB.x, splat.covarianceB.y)
    );
    // Rows of the view's linear part, in pixels.
    float2 half_viewport = 0.5 * uniforms.viewport;
    float3 row_x = float3(uniforms.projection[0].x, uniforms.projection[1].x, uniforms.projection[2].x) * half_viewport.x;
    float3 row_y = float3(uniforms.projection[0].y, uniforms.projection[1].y, uniforms.projection[2].y) * half_viewport.y;
    float3 sigma_x = sigma * row_x;
    float3 sigma_y = sigma * row_y;
    // A 0.3 px² low-pass keeps thin, edge-on discs from aliasing away.
    float a = dot(row_x, sigma_x) + 0.3;
    float b = dot(row_x, sigma_y);
    float c = dot(row_y, sigma_y) + 0.3;
    float mid = 0.5 * (a + c);
    float radius = sqrt(max(mid * mid - (a * c - b * b), 1e-8));
    float major = mid + radius;
    float minor = max(mid - radius, 0.1);
    float2 direction = abs(b) > 1e-6 ? normalize(float2(b, major - a)) : (a >= c ? float2(1, 0) : float2(0, 1));
    float2 axis_major = direction * min(sqrt(major), 1024.0);
    float2 axis_minor = float2(-direction.y, direction.x) * min(sqrt(minor), 1024.0);

    float2 unit = float2(corner & 1 ? 1.0 : -1.0, corner & 2 ? 1.0 : -1.0) * 3.0;
    float2 pixels = unit.x * axis_major + unit.y * axis_minor;
    SplatRaster out;
    out.position = center + float4(pixels / half_viewport * center.w, 0, 0);
    out.color = float4(splat.color.rgb, splat.position.w);
    out.offset = unit;
    return out;
}

fragment half4 splat_fragment(SplatRaster input [[stage_in]]) {
    float distance = dot(input.offset, input.offset);
    if (distance > 9.0) discard_fragment();
    float alpha = min(input.color.a * exp(-0.5 * distance), 0.99);
    if (alpha < 1.0 / 255.0) discard_fragment();
    // Premultiplied alpha.
    return half4(half3(input.color.rgb * alpha), half(alpha));
}
"""
