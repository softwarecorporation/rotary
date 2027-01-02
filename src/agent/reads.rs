//! Per-context observations. Only inline lines of the same file revision
//! contribute to overwrite coverage, independently of repeat suppression.
use crate::snapshot::{digest_bytes, digest_path};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// Scope each dispatch independently, including nested agents with tracking off.
tokio::task_local! {
    pub(super) static ACTIVE: Option<(Arc<ReadTracker>, String)>;
}

pub(crate) fn current() -> Option<Arc<ReadTracker>> {
    ACTIVE
        .try_with(|active| active.as_ref().map(|(tracker, _)| tracker.clone()))
        .ok()
        .flatten()
}

#[derive(Default)]
pub(crate) struct ReadTracker(
    Mutex<BTreeMap<PathBuf, Observation>>,
    // Ordinary reads can elide against delivered content, never sibling calls.
    Option<Arc<ReadTracker>>,
);

pub(super) type PipelineReads = HashMap<String, Arc<ReadTracker>>;

struct InlineRead {
    source: (String, String), // provider call ID and digest of the delivered body
    lines: Vec<usize>,
    suppress_next: bool,
}

#[derive(Default)]
struct Observation {
    digest: String,
    len: u64,
    line_count: usize,
    ranges: HashMap<ReadRange, InlineRead>,
}

impl Observation {
    fn complete(&self) -> bool {
        self.ranges
            .values()
            .flat_map(|read| &read.lines)
            .collect::<HashSet<_>>()
            .len()
            == self.line_count
    }
}

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub(crate) enum ReadRange {
    Plain { start: usize, end: usize },
    Tagged { offset: usize, limit: usize },
}

impl ReadTracker {
    pub(super) fn stage(self: &Arc<Self>) -> Arc<Self> {
        Arc::new(Self(Mutex::default(), Some(self.clone())))
    }

    pub fn clear(&self) {
        self.0.lock().clear();
    }

    pub fn forget(&self, path: &Path) {
        self.0.lock().remove(path);
    }

    pub(super) fn retain_visible(&self, messages: &[super::Message]) {
        if self.0.lock().is_empty() {
            return;
        }
        let visible: HashSet<_> = messages
            .iter()
            .filter_map(|m| {
                let id = match m.role {
                    super::Role::Tool => m.tool_call_id.clone()?,
                    super::Role::User if m.content.starts_with("<background_result ") => {
                        String::new()
                    }
                    _ => return None,
                };
                Some((id, digest_bytes(m.content.as_bytes())))
            })
            .collect();
        self.0.lock().retain(|_, file| {
            file.ranges.retain(|_, read| visible.contains(&read.source));
            !file.ranges.is_empty()
        });
    }

    pub(super) fn publish(&self, staged: &Self, id: &str, output: &str) {
        let mut files = self.0.lock();
        for (path, mut read) in std::mem::take(&mut *staged.0.lock()) {
            // History contains the enclosing result, including any wrapper.
            for range in read.ranges.values_mut() {
                range.source = (id.to_owned(), digest_bytes(output.as_bytes()));
            }
            let file = files.entry(path).or_default();
            if file.digest == read.digest {
                file.ranges.extend(read.ranges);
            } else {
                *file = read;
            }
        }
    }

    pub fn observe(
        &self,
        path: &Path,
        content: &str,
        range: ReadRange,
        visible: impl Iterator<Item = usize>,
        force: bool,
        output: &mut String,
    ) {
        let digest = digest_bytes(content.as_bytes());
        let mut files = self.1.as_deref().unwrap_or(self).0.lock();
        if files.get(path).is_some_and(|file| file.digest != digest) {
            files.remove(path);
            output.push_str(
                "\nWarning: file changed since the previous read; earlier contents are stale.",
            );
        }
        // Dispatch redacts before spilling. Even an inline replacement hides
        // file contents, and an expanded replacement can push later lines out.
        if output.len() > crate::tools::spill::DEFAULT_PREVIEW_BYTES
            || !crate::secrets::Redactor::new()
                .find_secrets(output)
                .is_empty()
        {
            return;
        }
        // Elision consumes suppression, not the earlier inline result's coverage.
        if !force
            && files
                .get_mut(path)
                .and_then(|file| file.ranges.get_mut(&range))
                .is_some_and(|read| std::mem::take(&mut read.suppress_next))
        {
            let header_len = match range {
                ReadRange::Plain { .. } => 0,
                ReadRange::Tagged { .. } => output.find('\n').map_or(0, |i| i + 1),
            };
            output.truncate(header_len);
            output.push_str("Unchanged since previous read of this range. Repeat or use force=true to show content again.");
            return;
        }
        if self.1.is_some() {
            drop(files);
            files = self.0.lock();
        }
        let file = files.entry(path.to_owned()).or_insert_with(|| Observation {
            digest,
            len: content.len() as u64,
            line_count: content.lines().count(),
            ..Observation::default()
        });
        let id = ACTIVE
            .with(|active| active.as_ref().map(|(_, id)| id.clone()))
            .unwrap_or_default();
        file.ranges.insert(
            range,
            InlineRead {
                source: (id, digest_bytes(output.as_bytes())),
                lines: visible.collect(),
                suppress_next: true,
            },
        );
    }

    pub(crate) fn check_overwrite(&self, path: &Path, bytes: &[u8]) -> std::io::Result<()> {
        let files = self.0.lock();
        let Some(file) = files.get(path).filter(|f| f.complete()) else {
            return Err(std::io::Error::other("Read the full file before overwriting it. Use smaller offset/limit ranges to cover every line without spilling, or use a targeted edit."));
        };
        if digest_bytes(bytes) != file.digest {
            return Err(std::io::Error::other(
                "Stale read: file changed. Read the full file again before overwriting it.",
            ));
        }
        Ok(())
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
            .filter(|f| f.complete())
            .map(|f| f.len);
        let mut file = match tokio::fs::File::create_new(path).await {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                let Some(len) = expected else {
                    return Err(Error::other(
                        "Read the full file before overwriting it. Use smaller offset/limit ranges to cover every line without spilling, or use a targeted edit.",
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
                self.check_overwrite(path, &bytes)?;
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
                        || !digest_path(path).is_ok_and(|current| current == *digest)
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
    use crate::agent::{Agent, Message, ToolCall, ToolRegistry, ToolResult};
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

    #[cfg(feature = "builtin-tools")]
    #[tokio::test]
    async fn repeated_queries_observe_external_workspace_changes() {
        let (dir, agent) = fixture();
        let queries = [
            ("read", READ, "updated"),
            ("grep", r#"{"path":"a","pattern":"updated"}"#, "updated"),
            ("ls", r#"{"path":"."}"#, "added.txt"),
            #[cfg(not(feature = "fff"))]
            ("find", r#"{"path":".","pattern":"added.txt"}"#, "added.txt"),
        ];
        for changed in [false, true] {
            if changed {
                std::fs::write(dir.path().join("a"), "updated").unwrap();
                std::fs::write(dir.path().join("added.txt"), "new").unwrap();
            }
            for (name, args, needle) in queries {
                let result = run(&agent, name, args).await;
                assert!(!result.is_error, "{}", result.content);
                assert_eq!(result.content.contains(needle), changed, "{name}");
            }
        }
    }

    #[cfg(all(unix, feature = "builtin-tools"))]
    #[tokio::test]
    async fn timeout_preserves_shell_output_and_changes_to_the_workspace() {
        let (dir, agent) = fixture();
        let list = r#"{"path":"."}"#;
        assert!(!run(&agent, "ls", list).await.content.contains("created"));
        let command = r#"{"command":"echo saved > created; echo progress; echo warning >&2; sleep 5","timeout":1}"#;
        let result = run(&agent, "bash", command).await;
        assert!(
            result.is_error && result.content.contains("timed out"),
            "{}",
            result.content
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join("created")).unwrap(),
            "saved\n"
        );
        assert!(run(&agent, "ls", list).await.content.contains("created"));
        assert!(result.content.contains("progress"), "{}", result.content);
        assert!(result.content.contains("warning"), "{}", result.content);
    }

    #[tokio::test]
    async fn redaction_spill_neither_authorizes_overwrite_nor_suppresses_retry() {
        let (dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        let body = "pwd=x\n".repeat(300) + "LAST-LINE\n";
        std::fs::write(dir.path().join("a"), &body).unwrap();
        for _ in 0..2 {
            let result = run(&agent, "read", READ).await;
            assert!(result.spill.is_some());
            assert!(!result.content.contains("LAST-LINE"));
            assert!(run(&agent, "write", WRITE).await.is_error);
        }
        assert_eq!(std::fs::read_to_string(dir.path().join("a")).unwrap(), body);
    }

    #[tokio::test]
    async fn selected_pipeline_read_with_redacted_body_does_not_authorize_overwrite() {
        let (dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        std::fs::write(dir.path().join("a"), "pwd=x\nLAST-LINE\n").unwrap();
        let plan = r#"{"steps":[{"id":"file","tool":"read","arguments":{"path":"a"}}],"output":{"select":[{"step":"file"}]}}"#;
        let result = run(&agent, "tool_pipeline", plan).await;
        assert!(result.content.contains("LAST-LINE"));
        assert!(!result.content.contains("pwd=x"));
        assert!(run(&agent, "write", WRITE).await.is_error);
    }

    #[tokio::test]
    async fn hidden_pipeline_reads_neither_authorize_writes_nor_suppress_reads() {
        for select in [r#"{"step":"other"}"#, r#"{"step":"file","max_bytes":10}"#] {
            let (dir, mut agent) = fixture();
            agent.set_read_tracking_enabled(true);
            let plan = format!(
                r#"{{"steps":[
                    {{"id":"file","tool":"read_file","arguments":{READ}}},
                    {{"id":"other","tool":"read","arguments":{{"path":"missing"}}}}
                ],"output":{{"select":[{select}]}}}}"#
            );
            let result = run(&agent, "tool_pipeline", &plan).await;
            assert!(!result.is_error, "{}", result.content);
            assert!(!result.content.contains("three"));
            assert!(run(&agent, "write", WRITE).await.is_error, "{select}");
            assert_eq!(
                std::fs::read_to_string(dir.path().join("a")).unwrap(),
                "one\ntwo\nthree\n"
            );
            assert!(run(&agent, "read", READ).await.content.contains("three"));
        }
    }

    #[tokio::test]
    async fn pipeline_read_only_authorizes_writes_after_delivery() {
        let (_dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        let plan = format!(
            r#"{{"steps":[
                {{"id":"file","tool":"read","arguments":{READ}}},
                {{"id":"overwrite","tool":"write","arguments":{WRITE}}}
            ],"output":{{"select":[{{"step":"file"}},{{"step":"overwrite"}}]}}}}"#
        );
        let calls = [
            ToolCall {
                id: "p".into(),
                name: "tool_pipeline".into(),
                arguments: plan,
            },
            ToolCall {
                id: "w".into(),
                name: "write".into(),
                arguments: WRITE.into(),
            },
        ];
        let mut background = crate::agent::BackgroundQueue::new();
        let results = agent
            .execute_tools(&calls, &Arc::new(agent.tool_context()), &mut background)
            .await;
        let result = &results[0];
        assert!(result.content.contains("three"), "{}", result.content);
        assert!(
            result.content.contains("Read the full file"),
            "{}",
            result.content
        );
        assert!(results[1].is_error && results[1].content.contains("Read the full file"));
        agent.deliver_tool_results(&results, &mut background);
        assert!(!run(&agent, "write", WRITE).await.is_error);
    }

    #[tokio::test]
    async fn same_response_read_cannot_authorize_overwrite() {
        let (dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        agent.async_tools.enabled = false;
        let ctx = Arc::new(crate::agent::ToolContext::new(dir.path()));
        let call = |name: &str, args: &str| ToolCall {
            id: name.into(),
            name: name.into(),
            arguments: args.into(),
        };
        let mut background = crate::agent::BackgroundQueue::new();
        let calls = [call("read", READ), call("write", WRITE)];
        let results = agent.execute_tools(&calls, &ctx, &mut background).await;
        assert!(results[0].content.contains("three"));
        assert!(results[1].is_error && results[1].content.contains("Read the full file"));
        let path = dir.path().join("a");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "one\ntwo\nthree\n");
        assert!(run(&agent, "write", WRITE).await.is_error);
        agent.deliver_tool_results(&results, &mut background);
        let next = agent.execute_tools(&calls, &ctx, &mut background).await;
        assert!(next[0].content.contains("Unchanged"));
        assert!(!next[1].is_error);
        assert_eq!(std::fs::read_to_string(path).unwrap(), "replacement");
    }

    #[tokio::test]
    async fn completed_background_read_requires_delivery_not_placeholder() {
        let (dir, mut agent) = fixture();
        std::fs::write(dir.path().join("a"), "[planning] three").unwrap();
        agent.set_read_tracking_enabled(true);
        agent.async_tools.sync_window = std::time::Duration::ZERO;
        let read = agent.tools.remove("read").unwrap();
        let release = Arc::new(tokio::sync::Notify::new());
        let gate = release.clone();
        agent
            .tools
            .register(crate::agent::ToolDefinition::new_boxed(
                "read",
                "delayed read",
                "{}",
                Box::new(move |ctx, args| {
                    let gate = gate.clone();
                    let result = read.execute.call(ctx, args);
                    Box::pin(async move {
                        let result = result.await;
                        gate.notified().await;
                        result
                    })
                }),
            ));
        let ctx = Arc::new(agent.tool_context());
        let mut background = crate::agent::BackgroundQueue::new();
        let call = ToolCall {
            id: "r".into(),
            name: "read_file".into(),
            arguments: READ.into(),
        };
        let results = agent.execute_tools(&[call], &ctx, &mut background).await;
        assert!(results[0].content.contains("[running in background]"));
        agent.deliver_tool_results(&results, &mut background);
        release.notify_one();
        let finished = background.drain_all().await.pop().unwrap();
        assert!(finished.1.content.contains("three"));
        assert!(run(&agent, "write", WRITE).await.is_error);
        agent.deliver_background_result(&ctx, finished);
        agent.wipe_recorded_planning_tokens();
        assert!(agent
            .request_messages()
            .iter()
            .any(|m| m.content.contains("[planning] three")));
        assert!(!run(&agent, "write", WRITE).await.is_error);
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
        assert!(run(&agent, "read", READ).await.content.contains("three"));
        assert!(run(&agent, "read", r#"{"path":"a","force":true}"#)
            .await
            .content
            .contains("three"));
        agent.clear_messages();
        assert!(run(&agent, "write", WRITE).await.is_error);
        assert!(run(&agent, "read", READ).await.content.contains("one"));
    }

    #[tokio::test]
    async fn tagged_repeats_refresh_sight_and_restore_the_body() {
        let (dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        let head = r#"{"path":"a","hashline":true,"limit":1}"#;
        let middle = r#"{"path":"a","hashline":true,"offset":1,"limit":1}"#;
        assert!(run(&agent, "read", r#"{"path":"a","limit":1}"#)
            .await
            .content
            .contains("one"));
        let first = run(&agent, "read", head).await.content;
        assert!(first.contains("1:one"));
        assert!(run(&agent, "read", middle).await.content.contains("2:two"));
        let repeat = run(&agent, "read", head).await.content;
        assert_eq!(repeat.lines().next(), first.lines().next());
        assert!(repeat.contains("Unchanged") && !repeat.contains("1:one"));
        let tag = crate::hashline::tag_for("one\ntwo\nthree\n");
        let visible = agent.hashline_sight.read().visible_for("a", &tag);
        assert!(visible.allows(1) && !visible.allows(2));
        assert_eq!(run(&agent, "read", head).await.content, first);
        std::fs::write(dir.path().join("a"), "six\ntwo\nthree\n").unwrap();
        let changed = run(&agent, "read", head).await.content;
        assert!(changed.contains("1:six") && changed.contains("stale"));
    }

    #[tokio::test]
    async fn large_file_requires_gap_free_inline_coverage_of_one_revision() {
        let (dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        let path = dir.path().join("a");
        let body = format!("{}\n", "x".repeat(1500)).repeat(6);
        std::fs::write(&path, &body).unwrap();
        let all = r#"{"path":"a","hashline":true}"#;
        for _ in 0..2 {
            assert!(run(&agent, "read", all).await.spill.is_some());
        }
        let edges = r#"{"path":"a","hashline":true,"limit":4}"#;
        let gap = r#"{"path":"a","hashline":true,"offset":3,"limit":2}"#;
        assert!(run(&agent, "read", edges)
            .await
            .content
            .contains("elided 4-5"));
        assert!(run(&agent, "write", WRITE).await.is_error);
        std::fs::write(&path, body.replacen('x', "y", 1)).unwrap();
        assert!(run(&agent, "read", gap).await.content.contains("4:x"));
        assert!(run(&agent, "write", WRITE).await.is_error);
        assert!(run(&agent, "read", edges).await.content.contains("1:y"));
        assert!(!run(&agent, "write", WRITE).await.is_error);
        assert_eq!(std::fs::read_to_string(path).unwrap(), "replacement");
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
            r#"{"path":"a","offset":2}"#,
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

    async fn record_inline(agent: &Agent, id: &str, name: &str, args: &str) {
        agent.record_message(Message::user("question".repeat(100)));
        let call = ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: args.into(),
        };
        agent.record_message(Message::assistant_with_tools("", vec![call.clone()]));
        let (_, result) = agent
            .execute_single_tool(&call, &Arc::new(agent.tool_context()))
            .await;
        assert!(!result.is_error && result.spill.is_none());
        agent.record_message(Message::tool(id, result.content));
    }

    #[tokio::test]
    async fn missing_read_below_compaction_threshold_requires_fresh_read() {
        let (_dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        record_inline(&agent, "read", "read", READ).await;
        agent
            .session
            .write()
            .replace_messages(&[Message::user("next")]);
        assert_eq!(agent.request_messages(), [Message::user("next")]);
        assert!(run(&agent, "write", WRITE).await.is_error);
        assert!(run(&agent, "read", READ).await.content.contains("three"));
    }

    #[tokio::test]
    async fn request_pruning_keeps_only_reads_still_in_the_request() {
        let (dir, mut agent) = fixture();
        std::fs::write(dir.path().join("b"), "old file").unwrap();
        agent.set_read_tracking_enabled(true);
        agent.auto_compact_after = 100;
        record_inline(&agent, "old", "read", r#"{"path":"b"}"#).await;
        record_inline(&agent, "latest", "read", READ).await;
        for _ in 0..2 {
            let request = agent.request_messages();
            assert!(!request.iter().any(|m| m.content.contains("old file")));
            assert!(request.last().unwrap().content.contains("three"));
        }
        assert!(!run(&agent, "write", WRITE).await.is_error);
        assert!(
            run(&agent, "write", r#"{"path":"b","content":"new"}"#)
                .await
                .is_error
        );
        assert!(run(&agent, "read", r#"{"path":"b"}"#)
            .await
            .content
            .contains("old file"));
    }

    #[tokio::test]
    async fn pruning_drops_old_lines_but_keeps_selected_pipeline_lines() {
        let (_dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        agent.auto_compact_after = 100;
        let head = r#"{"path":"a","limit":1}"#;
        let tail = r#"{"steps":[{"id":"tail","tool":"read","arguments":{"path":"a","offset":1}}],"output":{"select":[{"step":"tail"}]}}"#;
        record_inline(&agent, "call", "read", head).await;
        record_inline(&agent, "call", "tool_pipeline", tail).await;
        assert!(agent
            .request_messages()
            .last()
            .unwrap()
            .content
            .contains("three"));
        assert!(run(&agent, "write", WRITE).await.is_error);
        assert!(run(&agent, "read", head).await.content.contains("one"));
        assert!(!run(&agent, "write", WRITE).await.is_error);
    }

    #[tokio::test]
    async fn compaction_forgets_full_reads() {
        let (_dir, mut agent) = fixture();
        agent.set_read_tracking_enabled(true);
        agent.auto_compact_after = 50;
        for _ in 0..20 {
            agent.record_message(crate::agent::Message::user("old".repeat(80)));
            agent.record_message(crate::agent::Message::assistant("done"));
        }
        assert!(run(&agent, "read", READ).await.content.contains("one"));
        agent.compact("test");
        assert!(agent.request_messages().len() < 40);
        assert!(run(&agent, "write", WRITE).await.is_error);
        assert!(run(&agent, "read", READ).await.content.contains("one"));
    }
}
