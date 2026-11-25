//! The two commands a host app (Muesli) gives the running app what it holds
//! with, both on standard input and kept there in memory only: a cloud
//! service's API key (`hex cloud-key`) and its own names (`hex vocabulary
//! host`).

use std::io::Read;

use super::{Output, fail, send};
use crate::control::{CloudProvider, ControlCommand, Secret};

/// The host app's names on standard input: inside a control request's 64 KiB.
const HOST_NAMES_READ_LIMIT: u64 = 48 * 1024;

pub(super) fn cloud_key(provider: CloudProvider, output: Output) -> u8 {
    // Standard input, so the key is in no command line or environment.
    let mut key = String::new();
    if let Err(error) = std::io::stdin().take(4096).read_to_string(&mut key) {
        return fail(&format!(
            "couldn't read the key from standard input: {error}"
        ));
    }
    send(
        ControlCommand::CloudKey {
            provider,
            key: Secret(key.trim().to_owned()),
        },
        output,
    )
}

pub(super) fn vocabulary_host(output: Output) -> u8 {
    // Standard input: names are other people's, and a list is long.
    let mut read = Vec::new();
    if let Err(error) = std::io::stdin()
        .take(HOST_NAMES_READ_LIMIT)
        .read_to_end(&mut read)
    {
        return fail(&format!(
            "couldn't read the names from standard input: {error}"
        ));
    }
    send(
        ControlCommand::VocabularyHost {
            names: host_names(&read, HOST_NAMES_READ_LIMIT as usize),
        },
        output,
    )
}

/// The names in what was read from standard input, one per line. A read that
/// filled `limit` was cut off mid-list, so its last line is left out: it may
/// be half a name, or end inside a character.
fn host_names(read: &[u8], limit: usize) -> Vec<String> {
    let whole = if read.len() >= limit {
        let end = read.iter().rposition(|byte| *byte == b'\n').unwrap_or(0);
        &read[..end]
    } else {
        read
    };
    String::from_utf8_lossy(whole)
        .lines()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_names_are_the_lines_read_and_a_cut_off_list_loses_its_last_line() {
        assert_eq!(
            host_names("Northwind\n  Jiří Dvořák \n\nContoso".as_bytes(), 1024),
            ["Northwind", "Jiří Dvořák", "Contoso"]
        );
        assert!(host_names(b"", 1024).is_empty());
        // The read filled its limit inside "š" (two bytes): that line is left out whole.
        let cut = "Northwind\nJiří".as_bytes();
        let limit = cut.len() - 1;
        assert_eq!(host_names(&cut[..limit], limit), ["Northwind"]);
        // A full read with no line break at all holds no whole name.
        assert!(host_names(b"Wisemus", 7).is_empty());
    }
}
