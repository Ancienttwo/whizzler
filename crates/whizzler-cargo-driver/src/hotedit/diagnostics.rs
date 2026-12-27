//! Buffer diagnostics until publication. A speculative compile can be retried
//! by Cargo, so forwarding warnings early would print them twice.
use crate::seams::DiagSink;

/// Collects the compile's diagnostics; non-error warnings, notes, and internal
/// `[whizzler*]` / `[wz-*]` trace lines never falsely abort a splice, while compiler
/// errors and unexpected malformed stderr still fail closed.
#[derive(Default)]
pub(super) struct DeltaSink {
    pub(super) messages: Vec<Vec<u8>>,
    pub(super) diagnostics: usize,
    pub(super) last_trace: Option<String>,
    pub(super) artifact_lines: Vec<Vec<u8>>,
    echo_trace: bool,
}

impl DeltaSink {
    pub(super) fn new(echo_trace: bool) -> Self {
        Self {
            echo_trace,
            ..Self::default()
        }
    }
}

impl DiagSink for DeltaSink {
    fn stderr_line(&mut self, line: &[u8]) {
        let text = String::from_utf8_lossy(line);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if trimmed.starts_with("[whizzler-delta]") {
            self.last_trace = Some(
                trimmed
                    .trim_start_matches("[whizzler-delta]")
                    .trim()
                    .to_string(),
            );
            if self.echo_trace {
                eprintln!("{trimmed}");
            }
            return;
        }
        if trimmed.starts_with("[whizzler") || trimmed.starts_with("[wz-") {
            if self.echo_trace {
                eprintln!("{trimmed}");
            }
            return;
        }
        if let Ok(serde_json::Value::Object(obj)) =
            serde_json::from_str::<serde_json::Value>(trimmed)
        {
            let msg_type = obj.get("$message_type").and_then(serde_json::Value::as_str);
            if msg_type == Some("artifact") {
                self.artifact_lines.push(line.to_vec());
                return;
            }
            if msg_type == Some("future_incompat") {
                return;
            }
            if matches!(msg_type, None | Some("unused_extern"))
                && obj
                    .get("unused_extern_names")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(Vec::is_empty)
            {
                return;
            }
            if msg_type == Some("diagnostic") {
                let non_error = matches!(
                    obj.get("level").and_then(serde_json::Value::as_str),
                    Some("warning" | "note" | "help" | "failure-note")
                );
                if non_error {
                    self.messages.push(line.to_vec());
                } else {
                    self.diagnostics += 1;
                }
                return;
            }
            self.diagnostics += 1;
            return;
        }
        let plain_non_error = trimmed.starts_with("warning:")
            || trimmed.starts_with("note:")
            || trimmed.starts_with("help:");
        if plain_non_error {
            self.messages.push(line.to_vec());
            return;
        }
        self.diagnostics += 1;
    }

    fn stdout_bytes(&mut self, _bytes: &[u8]) {}
}
