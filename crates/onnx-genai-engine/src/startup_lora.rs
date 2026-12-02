//! Explicit startup adapter sources. Paths are operator input, never target identities.
use anyhow::Context;
use std::path::PathBuf;

/// One ordered startup LoRA file and its finite signed scale.
#[derive(Debug, Clone, PartialEq)]
pub struct StartupLoraAdapter {
    pub path: PathBuf,
    pub scale: f32,
}

impl StartupLoraAdapter {
    /// Parse the upstream CSV row syntax; quoted commas and doubled quotes are literal.
    pub fn parse_list(value: &str, scaled: bool) -> anyhow::Result<Vec<Self>> {
        let flag = if scaled { "--lora-scaled" } else { "--lora" };
        let mut fields = Vec::new();
        let mut field = String::new();
        let mut quoted = false;
        let mut chars = value.chars().peekable();
        while let Some(ch) = chars.next() {
            match ch {
                '"' if quoted => {
                    if chars.peek() == Some(&'"') {
                        chars.next();
                        field.push('"');
                    } else {
                        quoted = false;
                    }
                }
                '"' if field.is_empty() => quoted = true,
                ',' if !quoted => fields.push(std::mem::take(&mut field)),
                ch => field.push(ch),
            }
        }
        anyhow::ensure!(
            !quoted,
            "{flag} has an unterminated quoted path; close its CSV quote"
        );
        fields.push(field);
        fields.into_iter().map(|field| {
            let (path, scale) = if scaled {
                // A drive prefix or a POSIX filename may itself contain colons.
                let (path, scale) = field.rsplit_once(':').ok_or_else(|| anyhow::anyhow!("--lora-scaled value {field:?} requires FNAME:SCALE; supply a finite signed scale"))?;
                let scale: f32 = scale.parse().with_context(|| format!("--lora-scaled value {field:?} has invalid scale; supply a finite signed number"))?;
                (path, scale)
            } else { (field.as_str(), 1.0) };
            anyhow::ensure!(!path.is_empty(), "{flag} contains an empty adapter path; supply a GGUF LoRA file");
            anyhow::ensure!(scale.is_finite(), "{flag} adapter {path:?} scale {scale} is not finite; supply a finite signed number");
            Ok(Self { path: PathBuf::from(path), scale })
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn startup_lora_csv_preserves_paths_and_signed_scales() {
        let plain = StartupLoraAdapter::parse_list("\"a,b.gguf\",c.gguf", false).unwrap();
        assert_eq!(plain[0].path, PathBuf::from("a,b.gguf"));
        assert_eq!(plain[1].scale, 1.0);
        let scaled = StartupLoraAdapter::parse_list("a.gguf:-0.5,b.gguf:0", true).unwrap();
        assert_eq!(scaled[0].scale, -0.5);
        assert_eq!(scaled[1].scale, 0.0);
        for (value, path, scale) in [
            (
                r"C:\models\adapter.gguf:0.5",
                r"C:\models\adapter.gguf",
                0.5,
            ),
            (
                r"\\server\share\adapter.gguf:-0.25",
                r"\\server\share\adapter.gguf",
                -0.25,
            ),
            ("a:b.gguf:-0.5", "a:b.gguf", -0.5),
            ("a:1:2", "a:1", 2.0),
            (
                r#""C:\models\a:b,c.gguf:-0.5""#,
                r"C:\models\a:b,c.gguf",
                -0.5,
            ),
            (
                r#""\\server\share\adapter,name.gguf:0.25""#,
                r"\\server\share\adapter,name.gguf",
                0.25,
            ),
            (r#""a:""b,c.gguf:-1""#, "a:\"b,c.gguf", -1.0),
        ] {
            let parsed = StartupLoraAdapter::parse_list(value, true).unwrap();
            assert_eq!(
                parsed,
                [StartupLoraAdapter {
                    path: path.into(),
                    scale
                }],
                "{value}"
            );
        }
        for value in ["a", "a:NaN", "a:inf", ":1", "a:1:bad", "a:no"] {
            assert!(
                StartupLoraAdapter::parse_list(value, true).is_err(),
                "{value}"
            );
        }
    }
}
