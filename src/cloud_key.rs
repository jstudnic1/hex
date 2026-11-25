//! An API key the host app (Muesli) hands this process for a cloud service.
//! It lives in memory only: never in `settings.json`, the environment, a
//! command line, or a log, and a restarted app has none until it is handed
//! over again.

use std::sync::Mutex;

use color_eyre::eyre::{Result, bail};

/// A key longer than this is not an API key.
const MAX_KEY_CHARS: usize = 256;

pub struct CloudKey(Mutex<Option<String>>);

impl CloudKey {
    pub const fn new() -> Self {
        Self(Mutex::new(None))
    }

    fn stored(&self) -> std::sync::MutexGuard<'_, Option<String>> {
        self.0.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// Keeps `key` for this run, or forgets it when it is empty. `Ok(true)`
    /// when that changed anything.
    pub fn set(&self, key: &str) -> Result<bool> {
        let key = key.trim();
        // A header value: no spaces, line breaks, or control characters.
        if key.len() > MAX_KEY_CHARS || !key.chars().all(|c| c.is_ascii_graphic()) {
            bail!("that is not an API key");
        }
        let next = (!key.is_empty()).then(|| key.to_owned());
        let mut stored = self.stored();
        let changed = *stored != next;
        *stored = next;
        Ok(changed)
    }

    pub fn get(&self) -> Option<String> {
        self.stored().clone()
    }

    pub fn is_set(&self) -> bool {
        self.stored().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_is_kept_until_an_empty_one_forgets_it() {
        let key = CloudKey::new();
        assert!(!key.set("").unwrap());
        assert!(!key.is_set());

        assert!(key.set("  sk_test_0123456789abcdef\n").unwrap());
        assert_eq!(key.get().as_deref(), Some("sk_test_0123456789abcdef"));
        assert!(
            !key.set("sk_test_0123456789abcdef").unwrap(),
            "the same key changes nothing"
        );

        assert!(key.set("").unwrap());
        assert_eq!(key.get(), None);
    }

    #[test]
    fn what_could_not_be_a_header_value_is_refused_and_changes_nothing() {
        let key = CloudKey::new();
        key.set("sk_kept").unwrap();
        for refused in [
            "with space",
            "line\nbreak",
            "tab\there",
            "ключ",
            &"k".repeat(257),
        ] {
            assert!(key.set(refused).is_err(), "{refused:?}");
        }
        assert_eq!(key.get().as_deref(), Some("sk_kept"));
    }
}
