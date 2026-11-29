struct Matrix {
  vertex: mat4x4<f32>,
  normal: mat4x4<f32>,
}
@group(1) @binding(0) var<storage, read> matrix: array<Matrix>;

struct Global {
  projection: mat4x4<f32>,
  light_ambient: vec3<f32>,
  light_diffuse: vec3<f32>,
  light_specular: vec3<f32>,
  light_position: vec4<f32>,
  camera_position: vec4<f32>,
  shadow_matrix: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> global: Global;

struct Material {
  base_color: vec3<f32>,
  opacity: f32,
  specular_color: vec3<f32>,
  shininess: f32,
}
@group(2) @binding(0) var<uniform> material: Material;

@vertex
fn vs_main(
  @builtin(instance_index) instance_index: u32,
  @location(0) coord: vec3<f32>,
  @location(1) normal: vec3<f32>
) -> @builtin(position) vec4<f32> {
  let m = matrix[instance_index];
  let pos_world = m.vertex * vec4<f32>(coord, 1.0);
  let pos_shadow = global.shadow_matrix * pos_world;
  return global.projection * pos_shadow;
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
  // Cor escura semitransparente da sombra planar
  return vec4<f32>(0.02, 0.02, 0.04, 0.45);
}