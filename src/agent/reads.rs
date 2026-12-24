//! Per-context observations. Never cache file contents or infer a full read
//! from a collection of partial reads.
use crate::snapshot::digest_bytes;
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Default)]
pub(crate) struct ReadTracker(Mutex<BTreeMap<PathBuf, Observation>>);

#[derive(Default)]
struct Observation {
    digest: String,
    len: u64,
    full: bool,
    plain_ranges: HashSet<(usize, usize)>,
}

impl ReadTracker {
    pub fn clear(&self) {
        self.0.lock().clear();
    }

    pub fn forget(&self, path: &Path) {
        self.0.lock().remove(path);
    }

    pub fn observe(
        &self,
        path: &Path,
        content: &str,
        plain_range: Option<(usize, usize)>,
        full: bool,
        force: bool,
        output: &mut String,
    ) {
        let digest = digest_bytes(content.as_bytes());
        let mut files = self.0.lock();
        let file = files.entry(path.to_owned()).or_default();
        if file.digest != digest {
            if !file.digest.is_empty() {
                output.push_str(
                    "\nWarning: file changed since the previous read; earlier contents are stale.",
                );
            }
            *file = Observation {
                digest,
                len: content.len() as u64,
                ..Observation::default()
            };
        }
        // A preview does not put the entire requested range in context.
        if output.len() > crate::tools::spill::DEFAULT_PREVIEW_BYTES {
            return;
        }
        file.full |= full;
        if let Some(range) = plain_range {
            if !file.plain_ranges.insert(range) && !force {
                *output = "Unchanged since previous read of this range. Use force=true to show content again.".into();
            }
        }
    }

    /// Create exclusively or check and overwrite through the same handle so
    /// a path replacement cannot turn a new-file write into a blind overwrite.
    pub async fn write(&self, path: &Path, content: &str) -> std::io::Result<()> {
        use std::io::{Error, ErrorKind};
        use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};

        let expected = self
            .0
            .lock()
            .get(path)
            .filter(|f| f.full)
            .map(|f| (f.digest.clone(), f.len));
        let mut file = match tokio::fs::File::create_new(path).await {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                let Some((digest, len)) = expected else {
                    return Err(Error::other(
                        "Read the full file before overwriting it, or use a targeted edit.",
                    ));
                };
                let metadata = tokio::fs::symlink_metadata(path).await?;
                if !metadata.is_file() || metadata.len() != len {
                    return Err(Error::other(
                        "Stale read: file changed. Read the full file again before overwriting it.",
                    ));
                }
                let mut file = tokio::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(path)
                    .await?;
                let mut bytes = Vec::new();
                (&mut file).take(len + 1).read_to_end(&mut bytes).await?;
                if digest_bytes(&bytes) != digest {
                    return Err(Error::other(
                        "Stale read: file changed. Read the full file again before overwriting it.",
                    ));
                }
                file.rewind().await?;
                file.set_len(0).await?;
                file
            }
            Err(e) => return Err(e),
        };
        file.write_all(content.as_bytes()).await?;
        file.flush().await
    }

    /// Recheck before the next provider request, including after commands and
    /// between prompts. Never hold the observations lock across filesystem I/O.
    pub async fn stale_warning(&self) -> Option<String> {
        let snapshot: Vec<_> = self
            .0
            .lock()
            .iter()
            .map(|(p, f)| (p.clone(), f.len, f.digest.clone()))
            .collect();
        if snapshot.is_empty() {
            return None;
        }
        let stale = tokio::task::spawn_blocking(move || {
            snapshot
                .into_iter()
                .filter(|(path, len, digest)| {
                    !path.canonicalize().is_ok_and(|p| p == *path)
                        || !path
                            .metadata()
                            .is_ok_and(|m| m.is_file() && m.len() == *len)
                        || !std::fs::read(path).is_ok_and(|bytes| digest_bytes(&bytes) == *digest)
                })
                .collect::<Vec<_>>()
        })
        .await
        .ok()?;
        let mut files = self.0.lock();
        let mut paths = Vec::new();
        for (path, _, digest) in stale {
            if files.get(&path).is_some_and(|f| f.digest == digest) {
                files.remove(&path);
                paths.push(path);
            }
        }
        (!paths.is_empty()).then(|| format!("Warning: previously read files changed or became unavailable. Their contents are stale; read again before editing: {paths:?}"))
    }
}

#[cfg(test)]
mod tests {
    use crate::agent::{Agent, ToolCall, ToolRegistry, ToolResult};
    use crate::permissions::Policy;
    use std::sync::Arc;

    const READ: &str = r#"{"path":"a"}"#;
    const WRITE: &str = r#"{"path":"a","content":"replacement"}"#;

    fn fixture() -> (tempfile::TempDir, Agent) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a"), "one\ntwo\nthree\n").unwrap();
        let mut agent = Agent::new();
        agent.set_policy(Policy::full_access());
        agent.set_workspace_root(dir.path());
        let tools = ToolRegistry::new();
        crate::tools::register_builtin_tools(&tools);
        agent.set_tools(tools);
        (dir, agent)
    }

    async fn run(agent: &Agent, name: &str, args: &str) -> ToolResult {
        let call = ToolCall {
            id: "call".into(),
            name: name.into(),
            arguments: args.into(),
        };
        agent
            .execute_single_tool(&call, &Arc::new(agent.tool_context()))
            .await
            .1
    }

    #[tokio::test]
    async fn repeats_are_opt_in_range_specific_and_forceable() {
        let (_dir, mut agent) = fixture();
        for _ in 0..2 {
            assert!(run(&agent, "read", READ).await.content.contains("one"));
        }
        agent.set_read_tracking_enabled(true);
        let head = r#"{"path":"a","limit":1}"#;
        assert!(run(&agent, "read", head).await.content.contains("one"));
        assert!(run(&agent, "read", head)
            .await
            .content
            .contains("force=true"));
        assert!(run(&agent, "read", r#"{"path":"a","offset":1,"limit":1}"#)
            .await
            .content
            .contains("two"));
        assert!(run(&agent, "read", READ).await.content.contains("three"));
        assert!(run(&agent, "read_file", READ)
            .await
            .content
            .contains("force=true"));
        assert!(run(&agent, "read", r#"{"path":"a","force":true}"#)
            .await
            .content
            .contains("three"));
        agent.clear_messages();
        assert!(run(&agent, "write", WRITE).await.is_error);
        assert!(run(&agent, "read", READ).await.content.contains("one"));
    }

    #[tokio::test]
    async fn only_current_full_inline_read_allows_overwrite() {
        let (dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        assert!(
            !run(&agent, "write", r#"{"path":"new","content":"hi"}"#)
                .await
                .is_error
        );
        assert!(run(&agent, "write", WRITE).await.is_error);
        for args in [
            r#"{"path":"a","offset":1}"#,
            r#"{"path":"a","hashline":true,"limit":1}"#,
        ] {
            assert!(!run(&agent, "read", args).await.is_error);
            assert!(run(&agent, "write", WRITE).await.is_error);
        }
        for _ in 0..2 {
            assert!(run(&agent, "read", r#"{"path":"a","hashline":true}"#)
                .await
                .content
                .starts_with("[a#"));
        }
        assert!(!run(&agent, "write", WRITE).await.is_error);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("a")).unwrap(),
            "replacement"
        );
        assert!(agent
            .reads
            .as_ref()
            .unwrap()
            .stale_warning()
            .await
            .is_none());
        std::fs::write(dir.path().join("a"), "x".repeat(10000)).unwrap();
        assert!(run(&agent, "read", READ).await.spill.is_some());
        assert!(run(&agent, "write", WRITE).await.is_error);
        agent.set_read_tracking_enabled(false);
        assert!(!run(&agent, "write", WRITE).await.is_error);
    }

    #[cfg(feature = "builtin-tools")]
    #[tokio::test]
    async fn editor_and_command_changes_invalidate_reads() {
        let (dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        assert!(run(&agent, "read", READ).await.content.contains("one"));
        std::fs::write(dir.path().join("a"), "six\ntwo\nthree\n").unwrap();
        assert!(run(&agent, "write", WRITE).await.is_error);
        let changed = run(&agent, "read", READ).await;
        assert!(changed.content.contains("six") && changed.content.contains("stale"));
        let command = run(&agent, "bash", r#"{"command":"echo changed > a"}"#).await;
        assert!(!command.is_error, "{}", command.content);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("a"))
                .unwrap()
                .trim(),
            "changed",
            "{}",
            command.content
        );
        let reads = agent.reads.as_ref().unwrap();
        assert!(reads.stale_warning().await.unwrap().contains("/a"));
        assert!(reads.stale_warning().await.is_none());
        assert!(run(&agent, "write", WRITE).await.is_error);
        assert!(run(&agent, "read", READ).await.content.contains("changed"));
    }

    #[tokio::test]
    async fn compaction_forgets_full_reads() {
        let (_dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        agent.auto_compact_after = 50;
        for _ in 0..20 {
            agent.record_message(crate::agent::Message::user("old".repeat(80)));
        }
        assert!(run(&agent, "read", READ).await.content.contains("one"));
        agent.compact("test");
        assert!(run(&agent, "write", WRITE).await.is_error);
        assert!(run(&agent, "read", READ).await.content.contains("one"));
    }
}
