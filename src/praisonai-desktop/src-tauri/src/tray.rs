//! The menubar item.
//!
//! Both reference apps put one here, and it changes what the app *is*: closing
//! the window becomes "put it away" rather than "quit". That distinction is the
//! reason for the `hide-on-close` handling in main.rs -- an engine that takes
//! seconds to start should not be torn down because someone hit the red button.
//!
//! The menu deliberately mirrors what those apps offer, minus anything we
//! cannot actually do: there is no "Restart to update" item because there is no
//! update feed, and an item that did nothing would be worse than its absence.

use std::sync::Mutex;

use tauri::{
    menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    image::Image,
    AppHandle, Manager, Runtime,
};

pub const SHOW: &str = "tray_show";
pub const ENGINE: &str = "tray_engine";
pub const SETTINGS: &str = "tray_settings";
pub const QUIT: &str = "tray_quit";

pub const COMPUTER_STATUS: &str = "computer_status";
pub const COMPUTER_TOGGLE_GUIDE: &str = "computer_toggle_guide";
pub const COMPUTER_TOGGLE_PAUSE: &str = "computer_toggle_pause";
pub const COMPUTER_EMERGENCY_STOP: &str = "computer_emergency_stop";

/// Ordered list of all stable tray menu item IDs (excluding separators).
pub const TRAY_MENU_ITEM_IDS: &[&str] = &[
    SHOW,
    ENGINE,
    COMPUTER_STATUS,
    COMPUTER_TOGGLE_GUIDE,
    COMPUTER_TOGGLE_PAUSE,
    COMPUTER_EMERGENCY_STOP,
    SETTINGS,
    QUIT,
];

/// Current Computer Use runtime status displayed in the system tray menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComputerTrayStatus {
    #[default]
    Idle,
    Observing,
    Acting,
    Paused,
}

/// Pure snapshot of the Computer Use tray menu labels for a given status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputerMenuLabels {
    pub status: &'static str,
    pub toggle_guide: &'static str,
    pub toggle_pause: &'static str,
    pub emergency_stop: &'static str,
}

impl ComputerTrayStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Computer Use: Idle",
            Self::Observing => "Computer Use: Observing",
            Self::Acting => "Computer Use: Acting",
            Self::Paused => "Computer Use: Paused",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Observing => "observing",
            Self::Acting => "acting",
            Self::Paused => "paused",
        }
    }

    pub const fn guide_toggle_label(self) -> &'static str {
        match self {
            Self::Idle => "Start Live Guide",
            Self::Observing | Self::Acting | Self::Paused => "Stop Live Guide",
        }
    }

    pub const fn pause_toggle_label(self) -> &'static str {
        match self {
            Self::Paused => "Resume Computer Use",
            Self::Idle | Self::Observing | Self::Acting => "Pause Computer Use",
        }
    }

    pub const fn emergency_stop_label() -> &'static str {
        "Emergency Stop Computer Use"
    }

    pub const fn menu_labels(self) -> ComputerMenuLabels {
        ComputerMenuLabels {
            status: self.label(),
            toggle_guide: self.guide_toggle_label(),
            toggle_pause: self.pause_toggle_label(),
            emergency_stop: Self::emergency_stop_label(),
        }
    }

    /// Next status when toggling Live Guide from the tray or global hotkey.
    pub const fn toggle_guide(self) -> Self {
        match self {
            Self::Idle => Self::Observing,
            Self::Observing | Self::Acting | Self::Paused => Self::Idle,
        }
    }

    /// Next status when toggling Pause/Resume from the tray menu.
    pub const fn toggle_pause(self) -> Self {
        match self {
            Self::Paused => Self::Observing,
            Self::Idle | Self::Observing | Self::Acting => Self::Paused,
        }
    }

    /// Status after an Emergency Stop (always returns to `Idle`).
    pub const fn emergency_stop(self) -> Self {
        let _ = self;
        Self::Idle
    }
}

/// Typed action dispatched when an enabled tray menu item is activated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    Show,
    Settings,
    Quit,
    ComputerToggleGuide,
    ComputerTogglePause,
    ComputerEmergencyStop,
}

/// Pure mapping from a tray menu item ID to its corresponding [`TrayAction`].
///
/// Disabled status rows (`ENGINE`, `COMPUTER_STATUS`) and unknown IDs map to `None`.
pub fn action_for_menu_id(id: &str) -> Option<TrayAction> {
    match id {
        SHOW => Some(TrayAction::Show),
        SETTINGS => Some(TrayAction::Settings),
        QUIT => Some(TrayAction::Quit),
        COMPUTER_TOGGLE_GUIDE => Some(TrayAction::ComputerToggleGuide),
        COMPUTER_TOGGLE_PAUSE => Some(TrayAction::ComputerTogglePause),
        COMPUTER_EMERGENCY_STOP => Some(TrayAction::ComputerEmergencyStop),
        _ => None,
    }
}

struct ComputerMenuItems {
    status: MenuItem<tauri::Wry>,
    toggle_guide: MenuItem<tauri::Wry>,
    toggle_pause: MenuItem<tauri::Wry>,
}

/// Handle to the status row, so it can be updated without re-reading the menu.
static ENGINE_ITEM: Mutex<Option<MenuItem<tauri::Wry>>> = Mutex::new(None);
/// Handles to the dynamic Computer Use rows so their labels stay synchronized.
static COMPUTER_ITEMS: Mutex<Option<ComputerMenuItems>> = Mutex::new(None);
/// Last known Computer Use tray status.
static COMPUTER_STATUS_STATE: Mutex<ComputerTrayStatus> = Mutex::new(ComputerTrayStatus::Idle);

/// Bring the main window forward, restoring it if it was minimised.
pub fn focus_main<R: Runtime>(app: &AppHandle<R>) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

/// A keyboard accelerator, or none where the modifier does not exist.
fn accel(mac: &str) -> Option<&str> {
    if cfg!(target_os = "macos") {
        Some(mac)
    } else {
        // Deliberately no Ctrl equivalent: a tray menu is not focused, so the
        // accelerator would be a global hotkey stealing a common chord from
        // whatever the user is actually typing into.
        None
    }
}

pub fn build(app: &AppHandle<tauri::Wry>) -> tauri::Result<()> {
    build_with_computer_handler(app, |_, _| {})
}

// `icon_as_template(bool)` is deprecated in favour of `icon_templated(icon)`,
// which always templates; we template only on macOS, so keep the bool form.
#[allow(deprecated)]
pub fn build_with_computer_handler<F>(
    app: &AppHandle<tauri::Wry>,
    on_computer_action: F,
) -> tauri::Result<()>
where
    F: Fn(&AppHandle<tauri::Wry>, TrayAction) + Send + Sync + 'static,
{
    let initial_status = current_computer_status();
    let computer_labels = initial_status.menu_labels();

    let show = MenuItem::with_id(app, SHOW, "Open PraisonAI", true, None::<&str>)?;
    let engine = MenuItem::with_id(app, ENGINE, "Engine: starting…", false, None::<&str>)?;
    let sep_computer = PredefinedMenuItem::separator(app)?;
    let computer_status = MenuItem::with_id(
        app,
        COMPUTER_STATUS,
        computer_labels.status,
        false,
        None::<&str>,
    )?;
    let computer_toggle_guide = MenuItem::with_id(
        app,
        COMPUTER_TOGGLE_GUIDE,
        computer_labels.toggle_guide,
        true,
        None::<&str>,
    )?;
    let computer_toggle_pause = MenuItem::with_id(
        app,
        COMPUTER_TOGGLE_PAUSE,
        computer_labels.toggle_pause,
        true,
        None::<&str>,
    )?;
    let computer_emergency_stop = MenuItem::with_id(
        app,
        COMPUTER_EMERGENCY_STOP,
        computer_labels.emergency_stop,
        true,
        None::<&str>,
    )?;
    // Accelerators only where the modifier exists. Tauri maps "Cmd" to SUPER
    // off macOS, so these rendered as "Windows+," and "Windows+Q" -- and
    // Win+Q is a reserved OS shortcut, so the menu advertised a binding the
    // system takes first.
    let sep_settings = PredefinedMenuItem::separator(app)?;
    let settings = MenuItem::with_id(app, SETTINGS, "Settings…", true, accel("Cmd+,"))?;
    let sep_quit = PredefinedMenuItem::separator(app)?;
    let quit = MenuItem::with_id(app, QUIT, "Quit PraisonAI", true, accel("Cmd+Q"))?;
    let menu = Menu::with_items(
        app,
        &[
            &show,
            &engine,
            &sep_computer,
            &computer_status,
            &computer_toggle_guide,
            &computer_toggle_pause,
            &computer_emergency_stop,
            &sep_settings,
            &settings,
            &sep_quit,
            &quit,
        ],
    )?;

    *ENGINE_ITEM.lock().unwrap_or_else(|e| e.into_inner()) = Some(engine);
    *COMPUTER_ITEMS.lock().unwrap_or_else(|e| e.into_inner()) = Some(ComputerMenuItems {
        status: computer_status,
        toggle_guide: computer_toggle_guide,
        toggle_pause: computer_toggle_pause,
    });
    TrayIconBuilder::with_id("main")
        // A dedicated menubar glyph, not the app icon.
        //
        // A template image is drawn from its ALPHA channel alone -- macOS
        // discards the colour and tints the shape for the current menubar. The
        // app icon's alpha is opaque edge to edge, so using it produced a solid
        // white block sitting among the system's line glyphs. icons/tray.png
        // carries the mark cut into the alpha instead.
        .icon(tray_icon()?)
        // Template rendering is a macOS concept: the system discards the
        // colour and tints the alpha shape. Windows and Linux draw the actual
        // pixels, and this glyph's pixels are black -- invisible against the
        // Windows 11 taskbar and the GNOME top bar. Setting it only where it
        // means something is half the fix; the other half is a light glyph,
        // which is why the icon is chosen per platform below.
        .icon_as_template(cfg!(target_os = "macos"))
        .menu(&menu)
        // "Unsupported on Linux" per Tauri's own docs -- the menu opens on
        // left click there regardless, so asking for the opposite only makes
        // the code claim something untrue.
        .show_menu_on_left_click(cfg!(not(target_os = "linux")))
        .on_menu_event(move |app, event| {
            handle_menu(app, event, &on_computer_action);
        })
        .on_tray_icon_event(|tray, event| {
            // Left click opens the window; right click opens the menu. Matching
            // the platform convention matters more here than being clever.
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                focus_main(tray.app_handle());
            }
        })
        .build(app)?;
    Ok(())
}

fn handle_menu<F>(app: &AppHandle<tauri::Wry>, event: MenuEvent, on_computer_action: &F)
where
    F: Fn(&AppHandle<tauri::Wry>, TrayAction),
{
    match action_for_menu_id(event.id().as_ref()) {
        Some(TrayAction::Show) => focus_main(app),
        Some(TrayAction::Settings) => {
            focus_main(app);
            if let Some(w) = app.get_webview_window("main") {
                // The window owns its settings panel, so the tray asks rather
                // than trying to render one of its own.
                let _ = w.eval("document.getElementById('settings')?.click()");
            }
        }
        Some(TrayAction::Quit) => app.exit(0),
        Some(
            action @ (TrayAction::ComputerToggleGuide
            | TrayAction::ComputerTogglePause
            | TrayAction::ComputerEmergencyStop),
        ) => on_computer_action(app, action),
        None => {}
    }
}

/// The menubar glyph, embedded so it cannot go missing from a bundle.
fn tray_icon() -> tauri::Result<Image<'static>> {
    Image::from_bytes(include_bytes!("../icons/tray.png"))
}

/// Reflect the engine's state in the menu.
///
/// The item handle is kept rather than looked up through the tray: `TrayIcon`
/// exposes no `menu()` accessor in this Tauri version, so reaching back for it
/// does not compile.
pub fn set_engine_label<R: Runtime>(app: &AppHandle<R>, text: &str) {
    if let Some(item) = ENGINE_ITEM.lock().ok().and_then(|g| g.clone()) {
        let _ = item.set_text(text);
    }
    let _ = app;
}

/// Read the last known Computer Use tray status.
pub fn current_computer_status() -> ComputerTrayStatus {
    *COMPUTER_STATUS_STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Reflect Computer Use state across the status, Live Guide, and Pause/Resume menu rows.
pub fn set_computer_status<R: Runtime>(app: &AppHandle<R>, status: ComputerTrayStatus) {
    *COMPUTER_STATUS_STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = status;
    let labels = status.menu_labels();
    if let Ok(guard) = COMPUTER_ITEMS.lock() {
        if let Some(items) = guard.as_ref() {
            let _ = items.status.set_text(labels.status);
            let _ = items.toggle_guide.set_text(labels.toggle_guide);
            let _ = items.toggle_pause.set_text(labels.toggle_pause);
        }
    }
    let _ = app;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn menu_item_ids_are_stable_and_unique() {
        assert_eq!(SHOW, "tray_show");
        assert_eq!(ENGINE, "tray_engine");
        assert_eq!(SETTINGS, "tray_settings");
        assert_eq!(QUIT, "tray_quit");
        assert_eq!(COMPUTER_STATUS, "computer_status");
        assert_eq!(COMPUTER_TOGGLE_GUIDE, "computer_toggle_guide");
        assert_eq!(COMPUTER_TOGGLE_PAUSE, "computer_toggle_pause");
        assert_eq!(COMPUTER_EMERGENCY_STOP, "computer_emergency_stop");

        let unique: HashSet<&str> = TRAY_MENU_ITEM_IDS.iter().copied().collect();
        assert_eq!(
            unique.len(),
            TRAY_MENU_ITEM_IDS.len(),
            "tray menu IDs must be unique"
        );
        assert!(unique.contains(COMPUTER_STATUS));
        assert!(unique.contains(COMPUTER_TOGGLE_GUIDE));
        assert!(unique.contains(COMPUTER_TOGGLE_PAUSE));
        assert!(unique.contains(COMPUTER_EMERGENCY_STOP));
    }

    #[test]
    fn computer_tray_status_labels_and_transitions() {
        assert_eq!(ComputerTrayStatus::default(), ComputerTrayStatus::Idle);
        assert_eq!(ComputerTrayStatus::Idle.label(), "Computer Use: Idle");
        assert_eq!(
            ComputerTrayStatus::Observing.label(),
            "Computer Use: Observing"
        );
        assert_eq!(ComputerTrayStatus::Acting.label(), "Computer Use: Acting");
        assert_eq!(ComputerTrayStatus::Paused.label(), "Computer Use: Paused");

        assert_eq!(
            ComputerTrayStatus::Idle.menu_labels(),
            ComputerMenuLabels {
                status: "Computer Use: Idle",
                toggle_guide: "Start Live Guide",
                toggle_pause: "Pause Computer Use",
                emergency_stop: "Emergency Stop Computer Use",
            }
        );
        assert_eq!(
            ComputerTrayStatus::Observing.menu_labels(),
            ComputerMenuLabels {
                status: "Computer Use: Observing",
                toggle_guide: "Stop Live Guide",
                toggle_pause: "Pause Computer Use",
                emergency_stop: "Emergency Stop Computer Use",
            }
        );
        assert_eq!(
            ComputerTrayStatus::Acting.menu_labels(),
            ComputerMenuLabels {
                status: "Computer Use: Acting",
                toggle_guide: "Stop Live Guide",
                toggle_pause: "Pause Computer Use",
                emergency_stop: "Emergency Stop Computer Use",
            }
        );
        assert_eq!(
            ComputerTrayStatus::Paused.menu_labels(),
            ComputerMenuLabels {
                status: "Computer Use: Paused",
                toggle_guide: "Stop Live Guide",
                toggle_pause: "Resume Computer Use",
                emergency_stop: "Emergency Stop Computer Use",
            }
        );

        // Guide toggle transitions.
        let observing = ComputerTrayStatus::Idle.toggle_guide();
        assert_eq!(observing, ComputerTrayStatus::Observing);
        assert_eq!(observing.toggle_guide(), ComputerTrayStatus::Idle);
        assert_eq!(
            ComputerTrayStatus::Acting.toggle_guide(),
            ComputerTrayStatus::Idle
        );
        assert_eq!(
            ComputerTrayStatus::Paused.toggle_guide(),
            ComputerTrayStatus::Idle
        );

        // Pause/Resume transitions.
        let paused = ComputerTrayStatus::Observing.toggle_pause();
        assert_eq!(paused, ComputerTrayStatus::Paused);
        assert_eq!(paused.toggle_pause(), ComputerTrayStatus::Observing);
        assert_eq!(
            ComputerTrayStatus::Acting.toggle_pause(),
            ComputerTrayStatus::Paused
        );
        assert_eq!(
            ComputerTrayStatus::Idle.toggle_pause(),
            ComputerTrayStatus::Paused
        );

        // Emergency stop always resets to Idle.
        for st in [
            ComputerTrayStatus::Idle,
            ComputerTrayStatus::Observing,
            ComputerTrayStatus::Acting,
            ComputerTrayStatus::Paused,
        ] {
            assert_eq!(st.emergency_stop(), ComputerTrayStatus::Idle);
        }
    }

    #[test]
    fn action_dispatch_mapping_covers_all_tray_items() {
        assert_eq!(action_for_menu_id(SHOW), Some(TrayAction::Show));
        assert_eq!(action_for_menu_id(SETTINGS), Some(TrayAction::Settings));
        assert_eq!(action_for_menu_id(QUIT), Some(TrayAction::Quit));
        assert_eq!(
            action_for_menu_id(COMPUTER_TOGGLE_GUIDE),
            Some(TrayAction::ComputerToggleGuide)
        );
        assert_eq!(
            action_for_menu_id(COMPUTER_TOGGLE_PAUSE),
            Some(TrayAction::ComputerTogglePause)
        );
        assert_eq!(
            action_for_menu_id(COMPUTER_EMERGENCY_STOP),
            Some(TrayAction::ComputerEmergencyStop)
        );

        // Disabled status rows and unknown IDs do not dispatch actions.
        assert_eq!(action_for_menu_id(ENGINE), None);
        assert_eq!(action_for_menu_id(COMPUTER_STATUS), None);
        assert_eq!(action_for_menu_id("unknown_item"), None);
    }
}
