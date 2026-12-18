# Vendored GPUI crates

`gpui_renderer_wgpu`, as published, with a small patch. Applications take it
through `[patch.crates-io]` (see the root `Cargo.toml` and the README).

| Crate | Why | Patch |
|---|---|---|
| `gpui_renderer_wgpu` | The headless renderer behind an `offscreen` feature, a constructor that takes the wgpu instance (iOS needs Metal), Android font fallback and external-sync Vulkan device, and, for gpui-media's video frames, external textures drawn in place of an image's atlas tile (`set_external_texture`), DMA-BUF import on Linux and `WgpuContext::window_context` | `gpui_renderer_wgpu.patch` |

gpui-media uses this copy on every system wgpu draws on (Android, iOS,
Linux), so one patched crate serves both `offscreen` and video; it vendors
`gpui_renderer_d3d11` itself.

## Moving to a new GPUI

When upstream gpui-kit and Ely move to a new GPUI version, bump the pins
in the root `Cargo.toml` and `example/Cargo.toml`, then:

```sh
vendor/update.sh <version>
```

It copies the crate from the cargo registry (fetching it there first: the
repository can't resolve before the crate is re-vendored, as `offscreen` is
missing from the published one), applies the patch and writes it again against
the new version. A hunk that no longer applies stops it: fix it
by hand in `vendor/gpui_renderer_wgpu`, then `vendor/update.sh <version> --repatch`.

Then check each system: `cargo test --lib`, `cargo ndk -t arm64-v8a check
--lib`, the mobile smoke workflow, and gpui-media on the new version (it takes
this crate by `rev`).
