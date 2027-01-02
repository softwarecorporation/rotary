//! Session-scoped payload storage for context that is omitted from provider requests.

use crate::agent::{ToolContext, ToolFuture, ToolResult};
use crate::session::{ContextArtifact, ContextArtifactKind, Session};
use crate::tools::spill::char_boundary_at;
use parking_lot::RwLock;
use serde::Deserialize;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::sync::Arc;

pub const DEFAULT_RETRIEVAL_BYTES: usize = 8 * 1024;
pub const MAX_RETRIEVAL_BYTES: usize = 16 * 1024;
const MAX_ARTIFACT_SCAN_BYTES: u64 = 16 * 1024 * 1024;

/// Stores payload files beneath `.rx4/artifacts/<session-id>/` and records
/// their opaque references in the matching [`Session`].
pub struct ContextArtifactStore {
    workspace_root: PathBuf,
    session: Arc<RwLock<Session>>,
}

impl ContextArtifactStore {
    pub fn new(workspace_root: impl Into<PathBuf>, session: Arc<RwLock<Session>>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            session,
        }
    }

    pub fn store(
        &self,
        kind: ContextArtifactKind,
        content: &str,
    ) -> Result<ContextArtifact, String> {
        let session_id = self.session.read().id.clone();
        crate::tools::common::validate_identifier(&session_id)?;
        let dir = self.artifact_dir(&session_id)?;
        crate::tools::common::create_runtime_dir(
            &self.workspace_root,
            &dir,
            "ctxa-????????-????-????-????-????????????.txt",
        )
        .map_err(|error| format!("create artifact directory: {error}"))?;

        let reference = format!("ctxa-{}", uuid::Uuid::new_v4());
        let path = dir.join(format!("{reference}.txt"));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|error| format!("create artifact: {error}"))?;
        std::io::Write::write_all(&mut file, content.as_bytes())
            .map_err(|error| format!("write artifact: {error}"))?;

        let artifact = ContextArtifact {
            reference,
            kind,
            bytes: content.len(),
            lines: content.lines().count(),
        };
        self.session.write().record_artifact(artifact.clone());
        Ok(artifact)
    }

    fn artifact_for(&self, reference: &str) -> Result<(String, ContextArtifact), String> {
        let session = self.session.read();
        let Some(artifact) = session
            .artifacts
            .iter()
            .find(|artifact| artifact.reference == reference)
            .cloned()
        else {
            return Err("unknown artifact reference".to_string());
        };
        crate::tools::common::validate_identifier(&session.id)?;
        crate::tools::common::validate_identifier(&artifact.reference)?;
        Ok((session.id.clone(), artifact))
    }

    fn open(
        &self,
        reference: &str,
        ctx: &ToolContext,
    ) -> Result<(ContextArtifact, fs::File), String> {
        let (session_id, artifact) = self.artifact_for(reference)?;
        let dir = self.artifact_dir(&session_id)?;
        self.ensure_dir_within_workspace(&dir)?;
        let path = dir.join(format!("{}.txt", artifact.reference));
        let metadata = fs::symlink_metadata(&path).map_err(|_| "artifact payload unavailable")?;
        if !metadata.file_type().is_file() || metadata.file_type().is_symlink() {
            return Err("artifact payload unavailable".to_string());
        }
        if metadata.len() > MAX_ARTIFACT_SCAN_BYTES {
            return Err(format!(
                "artifact is too large to scan (max {MAX_ARTIFACT_SCAN_BYTES} bytes)"
            ));
        }
        if let Some(sandbox) = &ctx.sandbox {
            sandbox
                .validate_path(&path, false)
                .map_err(|_| "artifact payload unavailable")?;
        }
        let file = fs::File::open(&path).map_err(|_| "artifact payload unavailable")?;
        Ok((artifact, file))
    }

    fn artifact_dir(&self, session_id: &str) -> Result<PathBuf, String> {
        crate::tools::common::validate_identifier(session_id)?;
        Ok(self
            .workspace_root
            .join(".rx4")
            .join("artifacts")
            .join(session_id))
    }

    fn ensure_dir_within_workspace(&self, dir: &std::path::Path) -> Result<(), String> {
        let workspace = self
            .workspace_root
            .canonicalize()
            .map_err(|error| format!("resolve workspace: {error}"))?;
        let canonical_dir = dir
            .canonicalize()
            .map_err(|error| format!("resolve artifact directory: {error}"))?;
        if canonical_dir.starts_with(workspace) {
            Ok(())
        } else {
            Err("artifact directory escapes workspace".to_string())
        }
    }
}

#[derive(Deserialize)]
struct RetrieveArgs {
    reference: String,
    #[serde(default)]
    start_line: Option<usize>,
    #[serde(default)]
    end_line: Option<usize>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    max_bytes: Option<usize>,
}

pub(crate) fn retrieve_tool(ctx: Arc<ToolContext>, args: String) -> ToolFuture {
    Box::pin(async move {
        let args: RetrieveArgs = match serde_json::from_str(&args) {
            Ok(args) => args,
            Err(error) => {
                return ToolResult::err(
                    "retrieve_context_artifact",
                    format!("invalid json: {error}"),
                );
            }
        };
        let Some(store) = &ctx.context_artifacts else {
            return ToolResult::err(
                "retrieve_context_artifact",
                "context artifact retrieval is not configured",
            );
        };
        match retrieve(store, &ctx, args) {
            Ok(content) => ToolResult::ok("retrieve_context_artifact", content),
            Err(error) => ToolResult::err("retrieve_context_artifact", error),
        }
    })
}

fn retrieve(
    store: &ContextArtifactStore,
    ctx: &ToolContext,
    args: RetrieveArgs,
) -> Result<String, String> {
    if args.reference.is_empty() {
        return Err("reference required".to_string());
    }
    let start_line = args.start_line.unwrap_or(1);
    let end_line = args.end_line.unwrap_or(usize::MAX);
    if start_line == 0 || end_line == 0 || end_line < start_line {
        return Err("line range must use positive inclusive line numbers".to_string());
    }
    let max_bytes = args.max_bytes.unwrap_or(DEFAULT_RETRIEVAL_BYTES);
    if max_bytes == 0 || max_bytes > MAX_RETRIEVAL_BYTES {
        return Err(format!(
            "max_bytes must be between 1 and {MAX_RETRIEVAL_BYTES}"
        ));
    }
    let query = args.query.filter(|query| !query.is_empty());
    let (artifact, file) = store.open(&args.reference, ctx)?;
    let mut reader = BufReader::new(file.take(MAX_ARTIFACT_SCAN_BYTES));
    for _ in 1..start_line {
        if reader
            .skip_until(b'\n')
            .map_err(|_| "artifact payload unavailable")?
            == 0
        {
            break;
        }
    }
    // Line numbers more than offset CRLF normalization. One extra UTF-8
    // character guarantees a full page even if the read splits a code point.
    let limit = if query.is_some() {
        MAX_ARTIFACT_SCAN_BYTES as usize
    } else {
        max_bytes + 4
    };
    let mut bytes = Vec::with_capacity(limit.min(artifact.bytes));
    reader
        .take(limit as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| "artifact payload unavailable")?;
    let content = match std::str::from_utf8(&bytes) {
        Ok(text) => text,
        Err(err) if err.error_len().is_none() && bytes.len() == limit && query.is_none() => {
            std::str::from_utf8(&bytes[..err.valid_up_to()])
                .map_err(|_| "artifact payload unavailable")?
        }
        Err(_) => return Err("artifact payload unavailable".into()),
    };
    let mut output = String::new();
    append_bounded(
        &mut output,
        &format!(
            "artifact {} ({}, {} bytes, {} lines)\n",
            artifact.reference,
            artifact_kind_name(artifact.kind),
            artifact.bytes,
            artifact.lines,
        ),
        max_bytes,
    );
    let mut matched = false;
    let mut continuation = None;
    for (line_number, line) in (start_line..=end_line).zip(content.lines()) {
        if query.as_ref().is_some_and(|query| !line.contains(query)) {
            continue;
        }
        // Only offer a next page after at least one complete match fits.
        if matched {
            let hint = format!("…[output truncated; start_line {line_number}]");
            if output.len() + hint.len() <= max_bytes {
                continuation = Some((output.len(), hint));
            }
        }
        matched = true;
        if !append_bounded(&mut output, &format!("{line_number}: "), max_bytes)
            || !append_bounded(&mut output, line, max_bytes)
            || !append_bounded(&mut output, "\n", max_bytes)
        {
            const NOTICE: &str = "\n…[output truncated]";
            if let Some((end, hint)) = continuation {
                output.truncate(end);
                output.push_str(&hint);
            } else if let Some(keep) = max_bytes.checked_sub(NOTICE.len()) {
                output.truncate(char_boundary_at(&output, keep));
                output.push_str(NOTICE);
            }
            break;
        }
    }
    if !matched {
        append_bounded(&mut output, "no matching lines\n", max_bytes);
    }
    Ok(output)
}

fn append_bounded(output: &mut String, text: &str, max_bytes: usize) -> bool {
    let remaining = max_bytes.saturating_sub(output.len());
    output.push_str(&text[..char_boundary_at(text, remaining)]);
    text.len() <= remaining
}

fn artifact_kind_name(kind: ContextArtifactKind) -> &'static str {
    match kind {
        ContextArtifactKind::Spill => "spill",
        ContextArtifactKind::CompactedHistory => "compacted_history",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (
        tempfile::TempDir,
        Arc<RwLock<Session>>,
        ContextArtifactStore,
        ToolContext,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let session = Arc::new(RwLock::new(Session::new("session-a", "session-a")));
        let store = ContextArtifactStore::new(dir.path(), Arc::clone(&session));
        let mut ctx = ToolContext::new(dir.path());
        ctx.context_artifacts = Some(Arc::new(ContextArtifactStore::new(
            dir.path(),
            Arc::clone(&session),
        )));
        (dir, session, store, ctx)
    }

    #[test]
    fn spilled_context_stays_out_of_git_add() {
        let (dir, _session, store, _ctx) = fixture();
        let git = |args: &[&str]| {
            let output = std::process::Command::new("git")
                .current_dir(dir.path())
                .args(args)
                .output()
                .unwrap();
            assert!(output.status.success());
            output.stdout
        };
        git(&["init"]);
        let runtime = store.artifact_dir("session-a").unwrap();
        fs::create_dir_all(&runtime).unwrap();
        fs::write(runtime.join("README.md"), "").unwrap();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| store.store(ContextArtifactKind::Spill, "payload").unwrap());
            }
        });
        fs::write(dir.path().join("source.rs"), "").unwrap();
        git(&["add", "-A"]);
        assert_eq!(
            git(&["ls-files"]),
            b".rx4/artifacts/session-a/README.md\nsource.rs\n"
        );
    }

    #[test]
    fn spill_preserves_conflicting_project_ignore_rules() {
        let (_dir, _session, store, _ctx) = fixture();
        let runtime = store.artifact_dir("session-a").unwrap();
        fs::create_dir_all(&runtime).unwrap();
        for rules in ["", "*.log\n"] {
            fs::write(runtime.join(".gitignore"), rules).unwrap();
            assert!(store.store(ContextArtifactKind::Spill, "payload").is_err());
            assert_eq!(
                fs::read_to_string(runtime.join(".gitignore")).unwrap(),
                rules
            );
            assert_eq!(fs::read_dir(&runtime).unwrap().count(), 1);
        }
    }

    #[test]
    fn retrieves_only_requested_lines_and_honors_output_bound() {
        let (_dir, _session, store, ctx) = fixture();
        let artifact = store
            .store(
                ContextArtifactKind::Spill,
                &format!(
                    "one\r\ntwo needle\r\n{}\r\nfour needle\r\nfive needle\n",
                    "三".repeat(300)
                ),
            )
            .unwrap();
        let output = retrieve(
            &store,
            &ctx,
            RetrieveArgs {
                reference: artifact.reference,
                start_line: Some(2),
                end_line: Some(4),
                query: Some("needle".into()),
                max_bytes: Some(256),
            },
        )
        .unwrap();
        assert!(output.contains("2: two needle"));
        assert!(output.contains("4: four needle"));
        assert!(!output.contains("1: one"));
        assert!(!output.contains("five"));
        assert!(!output.contains('\r'));
        assert!(output.len() <= 256);
    }

    #[test]
    fn truncated_retrieval_keeps_a_notice_inside_the_byte_limit() {
        let (_dir, _session, store, ctx) = fixture();
        let artifact = store
            .store(ContextArtifactKind::Spill, &"資料🌍\n".repeat(100))
            .unwrap();
        for limit in [1, 191, 192, 193, 194] {
            let output = retrieve(
                &store,
                &ctx,
                RetrieveArgs {
                    reference: artifact.reference.clone(),
                    start_line: Some(12),
                    end_line: None,
                    query: None,
                    max_bytes: Some(limit),
                },
            )
            .unwrap();
            assert!(output.len() <= limit);
            if limit > 1 {
                assert!(output.contains("12: 資料🌍"));
                assert!(output.contains("truncated"), "{output}");
                let next = 12 + output.matches(": 資料🌍\n").count();
                assert!(output.contains(&format!("start_line {next}]")), "{output}");
            }
        }
    }

    #[test]
    fn filtered_retrieval_resumes_at_the_first_omitted_match_without_looping() {
        let (_dir, _session, store, ctx) = fixture();
        let content = format!("skip\nneedle\nskip\nskip\nneedle {}\n", "x".repeat(100));
        let artifact = store.store(ContextArtifactKind::Spill, &content).unwrap();
        let page = |start_line, max_bytes| {
            retrieve(
                &store,
                &ctx,
                RetrieveArgs {
                    reference: artifact.reference.clone(),
                    start_line: Some(start_line),
                    end_line: None,
                    query: Some("needle".into()),
                    max_bytes: Some(max_bytes),
                },
            )
            .unwrap()
        };
        let first = page(1, 145);
        assert!(first.contains("2: needle\n"));
        assert!(first.ends_with("start_line 5]"));
        let short = page(5, 145);
        assert!(short.contains("truncated"));
        assert!(!short.contains("start_line"));
        let last = page(5, 256);
        assert!(last.contains("5: needle "));
        assert!(!last.contains("truncated"));
        assert_eq!(page(5, last.len()), last);
    }

    #[test]
    fn rejects_unknown_references_and_invalid_ranges() {
        let (_dir, _session, store, ctx) = fixture();
        let unknown = retrieve(
            &store,
            &ctx,
            RetrieveArgs {
                reference: "../../etc/passwd".into(),
                start_line: None,
                end_line: None,
                query: None,
                max_bytes: None,
            },
        )
        .unwrap_err();
        assert_eq!(unknown, "unknown artifact reference");
        let range = retrieve(
            &store,
            &ctx,
            RetrieveArgs {
                reference: "unknown".into(),
                start_line: Some(3),
                end_line: Some(2),
                query: None,
                max_bytes: None,
            },
        )
        .unwrap_err();
        assert!(range.contains("line range"));
    }

    #[test]
    fn metadata_survives_session_persistence_and_resolves_payload() {
        let (dir, session, store, _ctx) = fixture();
        let artifact = store
            .store(ContextArtifactKind::CompactedHistory, "archived turn\n")
            .unwrap();
        let session_path = session.read().save_jsonl(dir.path()).unwrap();
        let restored = Arc::new(RwLock::new(Session::load_jsonl(&session_path).unwrap()));
        let restored_store = ContextArtifactStore::new(dir.path(), restored);
        let ctx = ToolContext::new(dir.path());
        let output = retrieve(
            &restored_store,
            &ctx,
            RetrieveArgs {
                reference: artifact.reference,
                start_line: None,
                end_line: None,
                query: None,
                max_bytes: None,
            },
        )
        .unwrap();
        assert!(output.contains("archived turn"));
    }

    #[cfg(unix)]
    #[test]
    fn rejects_a_replaced_payload_symlink() {
        let (dir, _session, store, ctx) = fixture();
        let artifact = store
            .store(ContextArtifactKind::Spill, "safe payload\n")
            .unwrap();
        let payload = dir
            .path()
            .join(".rx4")
            .join("artifacts")
            .join("session-a")
            .join(format!("{}.txt", artifact.reference));
        let outside = dir.path().join("outside.txt");
        fs::write(&outside, "outside payload\n").unwrap();
        fs::remove_file(&payload).unwrap();
        std::os::unix::fs::symlink(&outside, &payload).unwrap();

        let error = retrieve(
            &store,
            &ctx,
            RetrieveArgs {
                reference: artifact.reference,
                start_line: None,
                end_line: None,
                query: None,
                max_bytes: None,
            },
        )
        .unwrap_err();
        assert_eq!(error, "artifact payload unavailable");
    }
}
