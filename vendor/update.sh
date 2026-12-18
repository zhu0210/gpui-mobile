#!/bin/sh
# Re-vendors gpui_renderer_wgpu at GPUI version $1 from the
# cargo registry (downloaded there first if missing), applies its
# patch and writes the patch again against the new version.
# A hunk that no longer applies stops the script: fix it by hand in
# vendor/<crate>, then run `vendor/update.sh <version> --repatch`.
set -eu
version=$1
cd "$(dirname "$0")"
vendor=$PWD
for crate in gpui_renderer_wgpu; do
    if ! ls -d "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/"$crate-$version" > /dev/null 2>&1; then
        # The repository itself can't resolve until the crate is re-vendored, so fetch it alone.
        fetch=$(mktemp -d)
        mkdir "$fetch/src" && touch "$fetch/src/lib.rs"
        printf '[package]\nname = "fetch"\nversion = "0.0.0"\n[dependencies]\n%s = "=%s"\n' "$crate" "$version" > "$fetch/Cargo.toml"
        cargo fetch --manifest-path "$fetch/Cargo.toml" --target x86_64-pc-windows-msvc --target x86_64-unknown-linux-gnu
        rm -rf "$fetch"
    fi
    source=$(ls -d "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/"$crate-$version" | head -1)
    if [ "${2:-}" != --repatch ]; then
        rm -rf "$crate"
        cp -r "$source" "$crate"
        rm -f "$crate/Cargo.lock" "$crate/.cargo-ok"
        patch -p1 -d "$crate" < "$crate.patch"
    fi
    (cd "$(dirname "$source")" && diff -ruN -x Cargo.lock -x .cargo-ok -x '*.orig' -x '*.rej' "$crate-$version" "$vendor/$crate" || true) |
        sed "s|$vendor/$crate|$crate-patched|g; s|^\(--- [^	]*\)	.*|\1|; s|^\(+++ [^	]*\)	.*|\1|; s|^diff -ruN .* \($crate-$version\)|diff -ruN \1|" > "$crate.patch.new"
    mv "$crate.patch.new" "$crate.patch"
done
