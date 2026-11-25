//! An API key the host app (Muesli) hands this process for a cloud service,
//! or the host app's own loopback address where it does a job on the account
//! it runs on. Either lives in memory only: never in `settings.json`, the
//! environment, a command line, or a log, and a restarted app has none until
//! it is handed over again.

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

/// `http://127.0.0.1:<port>/…`: plain HTTP to this computer's loopback, by
/// number. The only kind of address taken for the host app.
pub fn on_this_computer(address: &str) -> bool {
    url::Url::parse(address).is_ok_and(|url| {
        url.scheme() == "http"
            && url.host_str() == Some("127.0.0.1")
            && url.port().is_some()
            && url.username().is_empty()
            && url.password().is_none()
    })
}

/// The host app's own sentence for why it could not do what it was asked
/// (`{"error": …}`), cut to what fits a notice; none when it gave none.
pub fn host_sentence(answer: &serde_json::Value) -> Option<String> {
    let why: String = answer["error"]
        .as_str()
        .unwrap_or_default()
        .chars()
        .filter(|c| !c.is_control())
        .take(300)
        .collect();
    (!why.trim().is_empty()).then_some(why)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_address_on_this_computer_is_taken() {
        assert!(on_this_computer("http://127.0.0.1:53124/polish/abc123"));
        for refused in [
            "https://127.0.0.1:53124/polish/abc",
            "http://localhost:53124/polish/abc",
            "http://127.0.0.1/polish/abc",
            "http://example.com:80/polish/abc",
            "http://user:pass@127.0.0.1:53124/polish/abc",
            "http://127.0.0.1.example.com:53124/",
            "file:///etc/passwd",
            "not an address",
        ] {
            assert!(!on_this_computer(refused), "{refused}");
        }
    }

    #[test]
    fn the_host_apps_sentence_is_short_and_plain_or_there_is_none() {
        let sentence =
            |answer: &str| host_sentence(&serde_json::from_str(answer).unwrap_or_default());
        assert_eq!(
            sentence(r#"{"error":"Northwind is out of credit.\n"}"#).as_deref(),
            Some("Northwind is out of credit.")
        );
        let long = format!(r#"{{"error":"{}"}}"#, "y".repeat(900));
        assert_eq!(sentence(&long).map(|why| why.len()), Some(300));
        for none in ["{}", "<html>", r#"{"error":""}"#, r#"{"error":7}"#, ""] {
            assert_eq!(sentence(none), None, "{none}");
        }
    }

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
