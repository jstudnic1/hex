//! Model files shipped inside the app (`Contents/Resources/models`): the
//! copy Muesli carries has the speech detector there, so a recording without
//! speech is kept from its online model from the start (`scripts/build-app.sh`,
//! `HEX_BUNDLED_MODELS_DIR`). At launch each one
//! missing from Hex's models folder is copied there, and from then on it is
//! an ordinary installed model: verified on first use, switchable, removable.
//!
//! The copy is an APFS clone when the app and the models folder share a
//! volume, so it takes no extra space, which is also why a model the user
//! removed comes back at the next launch: removing it frees nothing while the
//! app holds the same blocks. Across volumes it is a real copy made before
//! Hex starts listening, and it too comes back.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Copies the bundled models into the models folder. Best-effort: a failure
/// is logged and Hex offers the download as it would without them.
pub fn install() {
    let Some(bundled) = bundled_dir() else {
        return;
    };
    let models = match super::models::models_dir() {
        Ok(models) => models,
        Err(error) => {
            tracing::warn!(%error, "bundled speech models were not installed");
            return;
        }
    };
    match install_from(&bundled, &models) {
        Ok(0) => {}
        Ok(installed) => tracing::info!(installed, "installed bundled speech models"),
        Err(error) => {
            tracing::warn!(%error, from = %bundled.display(), "bundled speech models were not installed");
        }
    }
}

/// `Contents/Resources/models` of the app this executable runs from.
fn bundled_dir() -> Option<PathBuf> {
    let executable = fs::canonicalize(std::env::current_exe().ok()?).ok()?;
    let directory = executable
        .parent()?
        .parent()?
        .join("Resources")
        .join("models");
    directory.is_dir().then_some(directory)
}

/// Copies every `.gguf` in `bundled` that `models` lacks and returns how
/// many it copied. A file already there is left alone, whatever its content.
fn install_from(bundled: &Path, models: &Path) -> io::Result<usize> {
    let mut installed = 0;
    for entry in fs::read_dir(bundled)? {
        let source = entry?.path();
        if source
            .extension()
            .is_none_or(|extension| extension != "gguf")
            || !source.is_file()
        {
            continue;
        }
        let Some(name) = source.file_name() else {
            continue;
        };
        let destination = models.join(name);
        if destination.exists() {
            continue;
        }
        crate::app_paths::create_private_dir(models)?;
        // Copied under another name first, so an interrupted launch never
        // leaves half a model where a whole one is expected.
        let staged = models.join(format!(".{}.bundled", name.to_string_lossy()));
        // One left by an interrupted launch would make the clone a full copy.
        let _ = fs::remove_file(&staged);
        let copied = fs::copy(&source, &staged).and_then(|_| fs::rename(&staged, &destination));
        if let Err(error) = copied {
            let _ = fs::remove_file(&staged);
            return Err(error);
        }
        installed += 1;
    }
    Ok(installed)
}

#[cfg(test)]
mod tests {
    use super::install_from;
    use std::fs;

    fn scratch(name: &str) -> std::path::PathBuf {
        let directory =
            std::env::temp_dir().join(format!("hex-bundled-models-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        directory
    }

    #[test]
    fn copies_missing_models_once_and_leaves_installed_ones_alone() {
        let root = scratch("copy");
        let bundled = root.join("bundled");
        let models = root.join("support").join("models");
        fs::create_dir_all(&bundled).unwrap();
        fs::write(bundled.join("speech.gguf"), b"bundled speech").unwrap();
        fs::write(bundled.join("detector.gguf"), b"bundled detector").unwrap();
        fs::write(bundled.join("notes.txt"), b"not a model").unwrap();
        fs::create_dir_all(&models).unwrap();
        fs::write(models.join("detector.gguf"), b"the user's own").unwrap();

        assert_eq!(install_from(&bundled, &models).unwrap(), 1);
        assert_eq!(
            fs::read(models.join("speech.gguf")).unwrap(),
            b"bundled speech"
        );
        assert_eq!(
            fs::read(models.join("detector.gguf")).unwrap(),
            b"the user's own"
        );
        assert!(!models.join("notes.txt").exists());
        assert!(!models.join(".speech.gguf.bundled").exists());

        assert_eq!(install_from(&bundled, &models).unwrap(), 0);

        // A half-copied file from an interrupted launch is replaced, never used.
        fs::remove_file(models.join("speech.gguf")).unwrap();
        fs::write(models.join(".speech.gguf.bundled"), b"half").unwrap();
        assert_eq!(install_from(&bundled, &models).unwrap(), 1);
        assert_eq!(
            fs::read(models.join("speech.gguf")).unwrap(),
            b"bundled speech"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn creates_the_models_folder_when_it_is_missing() {
        let root = scratch("create");
        let bundled = root.join("bundled");
        let models = root.join("support").join("models");
        fs::create_dir_all(&bundled).unwrap();
        fs::write(bundled.join("speech.gguf"), b"bundled speech").unwrap();

        assert_eq!(install_from(&bundled, &models).unwrap(), 1);
        assert_eq!(
            fs::read(models.join("speech.gguf")).unwrap(),
            b"bundled speech"
        );
        fs::remove_dir_all(root).unwrap();
    }
}
