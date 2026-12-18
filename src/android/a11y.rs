//! Bounds for the active window's Android accessibility tree.

use gpui::accesskit::{Rect, TreeUpdate};
use std::sync::Mutex;

/// The window's size in physical pixels, for [`with_root_bounds`].
static ROOT_SIZE: Mutex<Option<(f64, f64)>> = Mutex::new(None);

/// Records the window's size in physical pixels. Called when the adapter is
/// installed and with every tree update, so a rotation is picked up.
pub(crate) fn set_root_size(width: f64, height: f64) {
    *ROOT_SIZE.lock().expect("poisoned") = Some((width, height));
}

/// Gives the tree's root node the window's bounds when it has none.
///
/// GPUI's root node (`Role::Window`) carries no bounds, and `accesskit_android`
/// reports the host view with the root's bounds, so the host came out as
/// `[0,0][0,0]`. `uiautomator dump` does not mind, but Appium's UiAutomator2
/// server drops an element with an empty rectangle together with all of its
/// children, so its page source ended at `android:id/content` and no GPUI
/// node could be found. Node bounds are in physical pixels from the window's
/// origin (see `gpui`'s `element.rs`), so the root is `0,0` to the window size.
pub(crate) fn with_root_bounds(mut update: TreeUpdate) -> TreeUpdate {
    let Some((width, height)) = *ROOT_SIZE.lock().expect("poisoned") else {
        return update;
    };
    let Some(root) = update.tree.as_ref().map(|tree| tree.root) else {
        return update;
    };
    for (id, node) in &mut update.nodes {
        if *id == root && node.bounds().is_none() {
            node.set_bounds(Rect {
                x0: 0.0,
                y0: 0.0,
                x1: width,
                y1: height,
            });
        }
    }
    update
}
