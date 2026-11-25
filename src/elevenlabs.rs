//! ElevenLabs Scribe v3 as a dictation model, in the Muesli build: once a
//! recording ends its audio goes to ElevenLabs' speech-to-text API and the
//! text comes back.
//!
//! The API key is handed over by Muesli (`hex cloud-key elevenlabs`, read
//! from stdin) and lives in this process's memory only: never in
//! `settings.json`, the environment, a command line, or a log.

use std::time::Duration;

use color_eyre::eyre::{Result, bail, eyre};
use serde::Deserialize;

use crate::cloud_key::CloudKey;
use crate::transcription::models::{AUTO_LANGUAGE, TranscriptionModelId, TranscriptionSelection};
use crate::transcription::transcript::{Transcript, TranscriptSegment};

const URL: &str = "https://api.elevenlabs.io/v1/speech-to-text";
/// ElevenLabs' newest model for recorded audio (November 2026).
const MODEL: &str = "scribe_v3";
/// What a refusal says when no key was handed over.
pub const NEEDS_KEY: &str =
    "ElevenLabs needs your API key. Add it in Muesli's Settings, then choose the model again.";
/// Keyterms are under 50 characters and at most five words. The API takes up
/// to 1000, but bills every request with more than 100 as at least 20
/// seconds, which a dictation rarely is, so only the first 100 go along.
const MAX_KEYTERMS: usize = 100;
const MAX_KEYTERM_CHARS: usize = 49;
const MAX_KEYTERM_WORDS: usize = 5;
/// An answer is a short text; anything longer is not one.
const MAX_ANSWER_BYTES: u64 = 4 * 1024 * 1024;
/// Waiting for the answer: this long, plus the clip's own length.
const BASE_TIMEOUT: Duration = Duration::from_secs(20);
const SAMPLE_RATE: usize = 16_000;

static KEY: CloudKey = CloudKey::new();

/// Keeps `key` for this run, or forgets it when it is empty. `Ok(true)` when
/// that changed anything.
pub fn set_key(key: &str) -> Result<bool> {
    KEY.set(key)
}

pub fn has_key() -> bool {
    KEY.is_set()
}

/// Whether `selection` is this model before its key arrived: Muesli hands
/// the key over a moment after the app starts, and the model loads then.
pub fn waiting_for_key(selection: &TranscriptionSelection) -> bool {
    selection.model == TranscriptionModelId::ElevenLabsScribeV3 && !has_key()
}

pub struct ElevenLabs {
    selection: TranscriptionSelection,
}

impl ElevenLabs {
    pub fn load(selection: &TranscriptionSelection) -> Result<Self> {
        if !has_key() {
            bail!(NEEDS_KEY);
        }
        Ok(Self {
            selection: selection.clone(),
        })
    }

    pub fn matches_selection(&self, selection: &TranscriptionSelection) -> bool {
        &self.selection == selection
    }

    /// Sends the clip and waits for its text. One segment spans the clip:
    /// dictation uses only the text.
    pub fn transcribe(&mut self, samples: &[f32]) -> Result<Transcript> {
        let Some(key) = KEY.get() else {
            bail!(NEEDS_KEY);
        };
        let language = language_code(&self.selection.language);
        let pcm = pcm16(samples);
        let boundary = boundary_for(&pcm);
        let body = form(
            &boundary,
            language,
            &keyterms(&crate::dictation::vocabulary::terms()),
            // The filler-word switch, which Hex's own filter honours for
            // English only, also has ElevenLabs leave them out, in any language.
            crate::labs::filler_words(),
            &pcm,
        );
        let clip = Duration::from_millis((samples.len() * 1000 / SAMPLE_RATE) as u64);
        let agent = crate::net::agent(URL, |config| {
            config
                .https_only(true)
                .max_redirects(0)
                .http_status_as_error(false)
                .timeout_global(Some(BASE_TIMEOUT + clip))
        });
        let request = ureq::http::Request::builder()
            .method("POST")
            .uri(URL)
            .header("xi-api-key", key.as_str())
            .header(
                "Content-Type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
            .map_err(|_| eyre!("the ElevenLabs request could not be built"))?;
        let mut response = agent
            .run(request)
            .map_err(|error| eyre!("{}", crate::net::unreachable(URL, &error)))?;
        let status = response.status().as_u16();
        let answer = response
            .body_mut()
            .with_config()
            .limit(MAX_ANSWER_BYTES)
            .read_to_string()
            .map_err(|error| eyre!("ElevenLabs' answer could not be read: {error}"))?;
        if !(200..300).contains(&status) {
            bail!(failure(status, &answer));
        }
        let text = parse(&answer)?;
        let end_ms = clip.as_millis() as i64;
        Ok(Transcript {
            segments: if text.is_empty() {
                Vec::new()
            } else {
                vec![TranscriptSegment {
                    start_ms: 0,
                    end_ms,
                    text: text.clone(),
                }]
            },
            text,
            words: Vec::new(),
        })
    }
}

/// The language to name in the request: none for Auto, so ElevenLabs detects
/// it. Only a plain code may enter the form.
fn language_code(language: &str) -> Option<&str> {
    (language != AUTO_LANGUAGE
        && (2..=12).contains(&language.len())
        && language
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-'))
    .then_some(language)
}

/// 16 kHz mono samples as the 16-bit little-endian PCM `file_format=pcm_s16le_16` names.
fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|sample| ((sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16).to_le_bytes())
        .collect()
}

/// A multipart boundary that does not occur in the audio.
fn boundary_for(pcm: &[u8]) -> String {
    (0u32..)
        .map(|attempt| format!("hex-dictation-boundary-7f3a9c1e5d2b4860-{attempt}"))
        .find(|boundary| {
            !pcm.windows(boundary.len())
                .any(|window| window == boundary.as_bytes())
        })
        .expect("some boundary is not in the audio")
}

/// The vocabulary terms the API accepts as keyterms, first in list order.
/// A request with any costs a fifth more.
fn keyterms(terms: &[String]) -> Vec<String> {
    terms
        .iter()
        .map(|term| term.trim())
        .filter(|term| {
            !term.is_empty()
                && term.chars().count() <= MAX_KEYTERM_CHARS
                && term.split_whitespace().count() <= MAX_KEYTERM_WORDS
                && !term
                    .chars()
                    .any(|c| c.is_control() || "<>{}[]\\\"".contains(c))
        })
        .take(MAX_KEYTERMS)
        .map(str::to_owned)
        .collect()
}

/// The request body: what to transcribe and how.
fn form(
    boundary: &str,
    language: Option<&str>,
    keyterms: &[String],
    clean: bool,
    pcm: &[u8],
) -> Vec<u8> {
    let mut fields = vec![
        ("model_id", MODEL),
        ("file_format", "pcm_s16le_16"),
        // No "(laughter)" in what is typed.
        ("tag_audio_events", "false"),
    ];
    if clean {
        // Leaves out filler words, false starts, and stutters.
        fields.push(("no_verbatim", "true"));
    }
    if let Some(language) = language {
        fields.push(("language_code", language));
    }
    fields.extend(keyterms.iter().map(|term| ("keyterms", term.as_str())));
    let mut body = Vec::with_capacity(pcm.len() + 1024);
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
             filename=\"dictation.pcm\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(pcm);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

#[derive(Deserialize)]
struct Answer {
    text: String,
}

fn parse(answer: &str) -> Result<String> {
    serde_json::from_str::<Answer>(answer)
        .map(|answer| answer.text.trim().to_owned())
        .map_err(|_| eyre!("ElevenLabs answered without a transcript"))
}

/// Why ElevenLabs refused, for a person. The answer's own words are kept short.
fn failure(status: u16, answer: &str) -> String {
    // ElevenLabs answers 401 for used-up credits and missing permissions
    // too, and says which in `detail.status`.
    let reason = reason(answer);
    match status {
        _ if reason.contains("quota") => {
            "Your ElevenLabs credits are used up. Add credits or wait for your plan to renew."
                .to_owned()
        }
        _ if reason.contains("permission") => {
            "This ElevenLabs API key isn't allowed to transcribe. Give it Speech to Text access, \
             or use another key in Muesli's Settings."
                .to_owned()
        }
        401 | 403 => {
            "ElevenLabs didn't accept the API key. Check it in Muesli's Settings.".to_owned()
        }
        429 => {
            "ElevenLabs is busy or your plan's limit is reached. Try again in a moment.".to_owned()
        }
        _ => {
            let detail = detail(answer);
            if detail.is_empty() {
                format!("ElevenLabs couldn't transcribe this (HTTP {status}).")
            } else {
                format!("ElevenLabs couldn't transcribe this (HTTP {status}): {detail}")
            }
        }
    }
}

/// The machine-readable reason in an error answer (`detail.status`, such as
/// `quota_exceeded`), lower case; empty when it gives none.
fn reason(answer: &str) -> String {
    let value: serde_json::Value = serde_json::from_str(answer).unwrap_or_default();
    value["detail"]["status"]
        .as_str()
        .unwrap_or_default()
        .to_ascii_lowercase()
}

/// The message in an error answer: `detail` is a text, `{message}`, or a list of `{msg}`.
fn detail(answer: &str) -> String {
    let value: serde_json::Value = serde_json::from_str(answer).unwrap_or_default();
    let detail = &value["detail"];
    detail
        .as_str()
        .or_else(|| detail["message"].as_str())
        .or_else(|| detail[0]["msg"].as_str())
        .unwrap_or_default()
        .chars()
        .filter(|c| !c.is_control())
        .take(200)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_become_little_endian_16_bit_pcm_and_loud_ones_are_clamped() {
        assert_eq!(
            pcm16(&[0.0, 1.0, -1.0, 2.0, -3.0, 0.5]),
            [
                0, 0, 0xff, 0x7f, 0x01, 0x80, 0xff, 0x7f, 0x01, 0x80, 0xff, 0x3f
            ]
        );
    }

    #[test]
    fn the_form_names_the_model_the_format_and_the_language_and_carries_the_audio() {
        let pcm = [1u8, 2, 0, 13, 10, 255];
        let body = form("b0", Some("cs"), &["Northwind".into()], false, &pcm);
        let text = String::from_utf8_lossy(&body);

        for (name, value) in [
            ("model_id", "scribe_v3"),
            ("file_format", "pcm_s16le_16"),
            ("tag_audio_events", "false"),
            ("language_code", "cs"),
            ("keyterms", "Northwind"),
        ] {
            let field = format!(
                "--b0\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            );
            assert!(text.contains(&field), "{name} is missing");
        }
        let file = b"name=\"file\"; filename=\"dictation.pcm\"\r\nContent-Type: application/octet-stream\r\n\r\n\x01\x02\x00\x0d\x0a\xff\r\n--b0--\r\n";
        assert!(body.ends_with(file));
    }

    #[test]
    fn auto_language_sends_no_language_so_elevenlabs_detects_it() {
        let body = form("b0", None, &[], false, &[0, 0]);
        assert!(!String::from_utf8_lossy(&body).contains("language_code"));
        assert!(!String::from_utf8_lossy(&body).contains("keyterms"));
        assert!(!String::from_utf8_lossy(&body).contains("no_verbatim"));
    }

    #[test]
    fn only_a_plain_language_code_is_named_and_auto_names_none() {
        assert_eq!(language_code("cs"), Some("cs"));
        assert_eq!(language_code("zh-Hant"), Some("zh-Hant"));
        for refused in ["auto", "", "c", "cs\r\nX: y", "cs\"", "a-language-code"] {
            assert_eq!(language_code(refused), None, "{refused:?}");
        }
    }

    #[test]
    fn the_filler_word_switch_asks_elevenlabs_to_leave_them_out() {
        let body = form("b0", Some("cs"), &[], true, &[0, 0]);
        assert!(String::from_utf8_lossy(&body).contains(
            "--b0\r\nContent-Disposition: form-data; name=\"no_verbatim\"\r\n\r\ntrue\r\n"
        ));
    }

    #[test]
    fn the_boundary_never_occurs_in_the_audio() {
        let first = boundary_for(&[]);
        let mut pcm = vec![7u8; 10];
        pcm.extend_from_slice(first.as_bytes());

        let boundary = boundary_for(&pcm);

        assert_ne!(boundary, first);
        assert!(
            !pcm.windows(boundary.len())
                .any(|window| window == boundary.as_bytes())
        );
    }

    #[test]
    fn keyterms_are_the_vocabulary_terms_the_api_accepts() {
        let terms: Vec<String> = [
            " Northwind ",
            "",
            "one two three four five six",
            "has <angle>",
            "quo\"te",
            "line\nbreak",
            &"x".repeat(50),
            "Jiří Dvořák",
        ]
        .map(String::from)
        .into();

        assert_eq!(keyterms(&terms), ["Northwind", "Jiří Dvořák"]);
        assert_eq!(keyterms(&vec!["a".to_owned(); 120]).len(), 100);
    }

    #[test]
    fn the_answer_is_its_text() {
        assert_eq!(
            parse(r#"{"language_code":"ces","language_probability":0.98,"text":" Dobrý den. ","words":[]}"#)
                .unwrap(),
            "Dobrý den."
        );
        assert_eq!(parse(r#"{"text":""}"#).unwrap(), "");
        assert!(parse(r#"{"detail":"nope"}"#).is_err());
        assert!(parse("<html>").is_err());
    }

    #[test]
    fn a_refusal_says_what_to_do_and_never_more_than_a_short_detail() {
        assert!(
            failure(
                401,
                r#"{"detail":{"status":"invalid_api_key","message":"Invalid API key"}}"#
            )
            .contains("didn't accept the API key")
        );
        assert!(failure(429, "").contains("limit"));
        assert!(
            failure(
                401,
                r#"{"detail":{"status":"quota_exceeded","message":"This request exceeds your quota."}}"#
            )
            .starts_with("Your ElevenLabs credits are used up")
        );
        assert!(
            failure(
                401,
                r#"{"detail":{"status":"missing_permissions","message":"The API key is missing the permission speech_to_text"}}"#
            )
            .contains("isn't allowed to transcribe")
        );
        assert_eq!(
            failure(
                422,
                r#"{"detail":[{"loc":["body","language_code"],"msg":"Unsupported language","type":"value_error"}]}"#
            ),
            "ElevenLabs couldn't transcribe this (HTTP 422): Unsupported language"
        );
        assert_eq!(
            failure(400, r#"{"detail":{"message":"Bad audio"}}"#),
            "ElevenLabs couldn't transcribe this (HTTP 400): Bad audio"
        );
        assert_eq!(
            failure(500, r#"{"detail":"Server\nerror"}"#),
            "ElevenLabs couldn't transcribe this (HTTP 500): Servererror"
        );
        assert_eq!(
            failure(502, "<html>bad gateway</html>"),
            "ElevenLabs couldn't transcribe this (HTTP 502)."
        );
        assert!(failure(500, &format!(r#"{{"detail":"{}"}}"#, "y".repeat(900))).len() < 300);
    }

    // One test owns the process-wide key, so parallel tests never see each other's.
    #[test]
    fn the_key_is_kept_in_memory_until_cleared_and_the_model_refuses_without_it() {
        let selection = TranscriptionSelection::default();
        assert!(!set_key("").unwrap());
        assert!(!has_key());
        assert_eq!(
            ElevenLabs::load(&selection).err().unwrap().to_string(),
            NEEDS_KEY
        );

        assert!(set_key("with space").is_err());
        assert!(set_key("line\nbreak").is_err());
        assert!(set_key(&"k".repeat(257)).is_err());
        assert!(!has_key());

        assert!(set_key("  sk_test_0123456789abcdef\n").unwrap());
        assert!(has_key());
        assert!(!set_key("sk_test_0123456789abcdef").unwrap());
        let model = ElevenLabs::load(&selection).unwrap();
        assert!(model.matches_selection(&selection));

        assert!(!waiting_for_key(&TranscriptionSelection {
            model: TranscriptionModelId::ElevenLabsScribeV3,
            ..selection.clone()
        }));

        assert!(set_key("").unwrap());
        assert!(!has_key());
        assert!(waiting_for_key(&TranscriptionSelection {
            model: TranscriptionModelId::ElevenLabsScribeV3,
            ..selection.clone()
        }));
        // Another model never waits for it.
        assert!(!waiting_for_key(&TranscriptionSelection {
            model: TranscriptionModelId::ParakeetV3,
            ..selection
        }));
    }
}
