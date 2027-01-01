//! Observe completed builtins, never run a checker or re-open a model-supplied path.
use super::{Agent, Event, ToolContext, ToolEffect, ToolResult};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

const MAX_FILES: usize = 4;
const MAX_BYTES: usize = 128 * 1024;
const MARKER: &str = "\n[verification] ";

pub(super) type CaptureSlot = Arc<Mutex<Option<Capture>>>;
tokio::task_local! {
    pub(super) static CAPTURE: CaptureSlot;
}

pub(super) enum Capture {
    Edit(PathBuf, Option<String>),
    #[cfg(feature = "builtin-tools")]
    Verification(Summary, [u8; 32]),
}

impl ToolContext {
    pub(crate) fn capture_edit(&self, path: &Path, text: &str) {
        let _ = CAPTURE.try_with(|slot| {
            let source = (text.len() <= MAX_BYTES && supported(path)).then(|| text.to_owned());
            *slot.lock() = Some(Capture::Edit(path.to_owned(), source));
        });
    }

    #[cfg(feature = "builtin-tools")]
    pub(crate) fn capture_verification(&self, command: &str, cwd: &Path, exit: i32, output: &str) {
        use sha2::{Digest, Sha256};
        let Ok(slot) = CAPTURE.try_with(Arc::clone) else {
            return;
        };
        let Some(kind) = classify(command, exit, output) else {
            return;
        };
        let key = Sha256::new()
            .chain_update(cwd.as_os_str().as_encoded_bytes())
            .chain_update([0])
            .chain_update(command)
            .finalize();
        *slot.lock() = Some(Capture::Verification(
            Summary::parse(kind, exit, output),
            key.into(),
        ));
    }
}

fn supported(path: &Path) -> bool {
    let extension = path.extension().and_then(|s| s.to_str());
    extension == Some("json") || (cfg!(feature = "builtin-tools") && extension == Some("rs"))
}

#[derive(Default)]
pub(super) struct Edits {
    pending: Vec<(usize, PathBuf, Option<String>)>,
}

impl Edits {
    pub(super) async fn finish(self, agent: &Agent, results: &mut [Option<ToolResult>]) {
        if self.pending.is_empty() {
            return;
        }
        let indices: Vec<_> = self.pending.iter().map(|e| e.0).collect();
        let budget = Duration::from_millis(200);
        let deadline = Instant::now() + budget;
        let work = tokio::task::spawn_blocking(move || {
            self.pending
                .into_iter()
                .take_while(|_| Instant::now() < deadline)
                .map(|(_, path, source)| match source {
                    None => json!({"status":"skipped", "reason":"size limit"}),
                    Some(text) => diagnose(&path, &text),
                })
                .collect::<Vec<_>>()
        });
        let notes = tokio::time::timeout(budget, work)
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default();
        let skipped = json!({"status":"skipped", "reason":"parser unavailable or time limit"});
        for (n, index) in indices.into_iter().enumerate() {
            if let Some(result) = &mut results[index] {
                let note = notes.get(n).unwrap_or(&skipped);
                result.content.push_str(&format!("\n[syntax] {note}"));
                agent.emit(Event::ToolExecutionEnd(result.clone()));
            }
        }
    }
}

fn diagnose(path: &Path, text: &str) -> serde_json::Value {
    if path.extension().is_some_and(|s| s == "json") {
        return match serde_json::from_str::<serde_json::Value>(text) {
            Ok(_) => json!({"language":"json", "status":"ok"}),
            Err(e) => {
                json!({"language":"json", "status":"error", "line":e.line(), "column":e.column(), "message":e.to_string()})
            }
        };
    }
    #[cfg(feature = "builtin-tools")]
    if let Some(note) = rust_diagnostic(text) {
        return note;
    }
    json!({"status":"skipped", "reason":"parser unavailable or time limit"})
}

#[cfg(feature = "builtin-tools")]
fn rust_diagnostic(text: &str) -> Option<serde_json::Value> {
    use std::ops::ControlFlow;
    let mut parser = tree_sitter::Parser::new();
    parser
        .set_language(&tree_sitter_rust::LANGUAGE.into())
        .ok()?;
    let deadline = Instant::now() + Duration::from_millis(40);
    let mut budget = |_: &tree_sitter::ParseState| {
        if Instant::now() >= deadline {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let tree = parser.parse_with_options(
        &mut |offset, _| &text.as_bytes()[offset..],
        None,
        Some(tree_sitter::ParseOptions::new().progress_callback(&mut budget)),
    )?;
    let mut node = tree.root_node();
    if !node.has_error() {
        return Some(json!({"language":"rust", "status":"ok"}));
    }
    while !node.is_missing() && !node.is_error() {
        if Instant::now() >= deadline {
            return None;
        }
        let mut cursor = node.walk();
        let child = node.children(&mut cursor).find(|n| n.has_error())?;
        node = child;
    }
    let pos = node.start_position();
    let message = if node.is_missing() {
        format!("missing {}", node.kind())
    } else {
        "syntax error".to_owned()
    };
    Some(
        json!({"language":"rust", "status":"error", "line":pos.row+1, "column":pos.column+1, "message":message}),
    )
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Build,
    Test,
}

#[cfg(feature = "builtin-tools")]
fn script_started(program: &str, script: &str, output: &str) -> bool {
    let runs_check = |cmd: &str| {
        matches!(
            (script, classify_command(cmd, Some(output), true)),
            ("test", Some(Kind::Test)) | ("build" | "typecheck", Some(Kind::Build))
        )
    };
    let prefix = &output.as_bytes()[..output.len().min(MAX_BYTES)];
    let prefix = String::from_utf8_lossy(prefix);
    let mut lines = prefix.lines().map(str::trim);
    if matches!(program, "yarn" | "bun") {
        return lines
            .find_map(|line| line.strip_prefix("$ "))
            .is_some_and(runs_check);
    }
    // npm and pnpm print the lifecycle name followed by the command they launch.
    while let Some(line) = lines.next() {
        if let Some(header) = line.strip_prefix("> ") {
            let mut fields = header.split_whitespace();
            let package_or_script = fields.next();
            if package_or_script == Some(script) || fields.next() == Some(script) {
                return lines
                    .next()
                    .and_then(|line| line.strip_prefix("> "))
                    .is_some_and(runs_check);
            }
        }
    }
    false
}

#[cfg(feature = "builtin-tools")]
fn classify(command: &str, exit: i32, output: &str) -> Option<Kind> {
    classify_command(command, (exit == 0).then_some(output), false)
}

#[cfg(feature = "builtin-tools")]
fn go_test_passed(output: &str) -> bool {
    // Go still prints PASS and an ok package line when every test skipped.
    let verbose_pass = |line: &str| line.trim().starts_with("--- PASS: ");
    output.lines().any(|line| {
        if !line.trim_start().starts_with('{') {
            return verbose_pass(line);
        }
        let Ok(event) = serde_json::from_str::<serde_json::Value>(line) else {
            return false;
        };
        match event["Action"].as_str() {
            Some("pass") => event["Test"]
                .as_str()
                .is_some_and(|name| !name.trim().is_empty()),
            // `go test -json` wraps each line in an output event.
            Some("output") => event["Output"].as_str().is_some_and(verbose_pass),
            _ => false,
        }
    })
}

#[cfg(feature = "builtin-tools")]
fn pytest_only_skips(output: &str) -> bool {
    // Bash appends stderr after stdout, including Bun's script announcement.
    let stdout = output
        .rsplit_once("\n--- stderr ---\n")
        .map_or(output, |(out, _)| out);
    // A skip in a progress line is not the final, timed pytest summary.
    let tail = &stdout.as_bytes()[stdout.len().saturating_sub(MAX_BYTES)..];
    let text = String::from_utf8_lossy(tail);
    let line = text.trim_end().lines().next_back().unwrap_or_default();
    let Some((counts, duration)) = line.split_once(" in ") else {
        return false;
    };
    let Some(seconds) = duration
        .split_whitespace()
        .next()
        .and_then(|s| s.strip_suffix('s'))
    else {
        return false;
    };
    if seconds.parse::<f64>().is_err() {
        return false;
    }
    let mut skipped = false;
    for part in counts.trim_start_matches('=').trim().split(", ") {
        let Some((n, status)) = part.split_once(' ') else {
            return false;
        };
        if !n.parse::<u32>().is_ok_and(|n| n > 0) {
            return false;
        }
        match status {
            "skipped" => skipped = true,
            "deselected" | "warning" | "warnings" => (),
            _ => return false,
        }
    }
    skipped
}

#[cfg(feature = "builtin-tools")]
fn jest_tests_skipped(output: &str) -> bool {
    let tail = &output.as_bytes()[output.len().saturating_sub(MAX_BYTES)..];
    for line in String::from_utf8_lossy(tail).lines().rev().map(str::trim) {
        if line == "No tests found, exiting with code 0" {
            return true;
        }
        if let Some(counts) = line.strip_prefix("Tests:").and_then(|s| s.strip_suffix(" total")) {
            return !counts.contains(" passed") && !counts.contains(" failed");
        }
    }
    false
}

#[cfg(feature = "builtin-tools")]
fn bun_tests_skipped(output: &str) -> bool {
    let tail = &output.as_bytes()[output.len().saturating_sub(MAX_BYTES)..];
    let text = String::from_utf8_lossy(tail);
    let mut lines = text.lines().rev().map(str::trim);
    while let Some(line) = lines.next() {
        // Bun includes skipped and todo cases in “Ran”. Prefer the final pass count to test logs.
        if line.starts_with("Ran ") && line.contains(" across ") {
            return lines.find_map(|s| s.strip_suffix(" pass")?.parse::<u32>().ok()) == Some(0);
        }
        if matches!(
            line,
            "No tests found!" | "The following filters did not match any test files:"
        ) || (line.starts_with("error: regex ") && line.contains(" matched 0 tests."))
        {
            return true;
        }
    }
    false
}

#[cfg(feature = "builtin-tools")]
fn classify_command(command: &str, success_output: Option<&str>, in_script: bool) -> Option<Kind> {
    // Do not mistake the exit status of a pipeline or a trailing command for a test result.
    if command.contains([';', '|', '&', '\n', '`', '$', '(', ')', '\\', '<', '>']) {
        return None;
    }
    let mut words = command.split_whitespace().skip_while(|s| {
        matches!(*s, "CI=true" | "CI=1")
            || s.starts_with("PATH=")
            || s.starts_with("npm_config_if_present=")
    });
    let program = words.next()?;
    // A successful compile, collection or dry run says nothing about test execution.
    if words.clone().any(|word| {
        let word = word.trim_matches(['\'', '"']);
        let flag = word.split_once('=').map_or(word, |(name, _)| name);
        matches!(
            flag,
            "--help"
                | "--version"
                | "-h"
                | "-V"
                | "--dry-run"
                | "--no-run"
                | "--list"
                | "--collect-only"
                | "--collectonly"
                | "--co"
                | "--fixtures"
                | "--fixtures-per-test"
                | "--funcargs"
                | "--markers"
                | "--setup-only"
                | "--setuponly"
                | "--setup-plan"
                | "--setupplan"
                | "--listTests"
                | "--list-tests"
                | "--showConfig"
                | "--show-config"
                | "--clearCache"
                | "--clear-cache"
        ) || matches!(
            (program, flag),
            ("npm" | "pnpm" | "yarn" | "bun", "--if-present")
                | ("vitest", "list" | "bench" | "init" | "--mergeReports")
                | ("go", "-c" | "-n" | "-list" | "-test.list" | "-help" | "-i")
                | ("jest" | "vitest", "-v")
        )
    }) {
        return None;
    }
    // Make targets are project-defined and inherited MAKEFLAGS can silently skip recipes.
    match (program, words.next(), words.next()) {
        ("tsc", None | Some("--noEmit"), None) if in_script => Some(Kind::Build),
        ("cargo" | "go", Some("build" | "check" | "clippy"), _) => Some(Kind::Build),
        ("npm" | "pnpm" | "yarn", Some(script @ "test"), _)
        | (
            "npm" | "pnpm" | "yarn" | "bun",
            Some("run"),
            Some(script @ ("build" | "typecheck" | "test")),
        ) => {
            // Inherited config can make a missing script exit zero without running anything.
            if in_script || success_output.is_some_and(|out| !script_started(program, script, out))
            {
                return None;
            }
            Some(if script == "test" {
                Kind::Test
            } else {
                Kind::Build
            })
        }
        ("go", Some("test"), _) => success_output
            .is_none_or(go_test_passed)
            .then_some(Kind::Test),
        ("jest", _, _) if success_output.is_some_and(jest_tests_skipped) => None,
        ("bun", Some("test"), _) if success_output.is_some_and(bun_tests_skipped) => None,
        ("pytest", _, _) | ("python" | "python3", Some("-m"), Some("pytest")) => {
            if success_output.is_some_and(pytest_only_skips) {
                return None;
            }
            Some(Kind::Test)
        }
        ("cargo" | "bun", Some("test"), _) | ("jest" | "vitest", _, _) => Some(Kind::Test),
        _ => None,
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Counts {
    errors: i64,
    warnings: i64,
    passed: i64,
    failed: i64,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Summary {
    kind: Kind,
    exit_code: i32,
    success: bool,
    partial: bool,
    counts: Counts,
    #[serde(skip_serializing_if = "Option::is_none")]
    delta: Option<Counts>,
}

impl Summary {
    #[cfg(feature = "builtin-tools")]
    fn parse(kind: Kind, exit_code: i32, output: &str) -> Self {
        let mut reported_tests = false;
        let mut counts = Counts::default();
        let tail = &output.as_bytes()[output.len().saturating_sub(MAX_BYTES)..];
        for line in String::from_utf8_lossy(tail).lines().map(str::trim) {
            if (line.starts_with("error[") || line.starts_with("error:"))
                && !line.starts_with("error: could not compile")
            {
                counts.errors += 1;
            }
            if line.starts_with("warning:") && !line.contains(" generated ") {
                counts.warnings += 1;
            }
            // Jest and Vitest also report suites, files and snapshots in the same format.
            let mut words = line.trim_start_matches('=').split_whitespace();
            let first = words.next();
            let pytest = first.is_some_and(|word| word.parse::<u32>().is_ok())
                && matches!(
                    words.next().map(|s| s.trim_end_matches(',')),
                    Some(
                        "passed"
                            | "failed"
                            | "skipped"
                            | "deselected"
                            | "xfailed"
                            | "xpassed"
                            | "error"
                            | "errors"
                            | "warning"
                            | "warnings"
                    )
                );
            if matches!(kind, Kind::Test)
                && (line.starts_with("test result:")
                    || matches!(first, Some("Tests:" | "Tests"))
                    || pytest)
            {
                let mut last = None;
                for word in line.split_whitespace() {
                    match (last, word.trim_end_matches([';', ','])) {
                        (Some(n), "passed") => {
                            counts.passed = counts.passed.saturating_add(n);
                            reported_tests = true;
                        }
                        (Some(n), "failed") => {
                            counts.failed = counts.failed.saturating_add(n);
                            reported_tests = true;
                        }
                        _ => (),
                    }
                    last = word.parse::<u32>().ok().map(i64::from);
                }
            }
        }
        Self {
            kind,
            exit_code,
            success: exit_code == 0,
            partial: output.len() > MAX_BYTES || (matches!(kind, Kind::Test) && !reported_tests),
            counts,
            delta: None,
        }
    }
}

/// Shared by a delegation tree only while its agents use the same checkout.
pub(crate) struct Workspace {
    roots: Arc<Mutex<HashMap<PathBuf, Weak<Self>>>>,
    changes: Mutex<Changes>,
}

impl Workspace {
    pub(super) fn for_root(root: &Path, previous: Option<&Arc<Self>>) -> Arc<Self> {
        let root = root.canonicalize().unwrap_or_else(|_| root.to_owned());
        // A worker may still be writing to a checkout the lead left and revisited.
        let roots = previous.map(|w| Arc::clone(&w.roots)).unwrap_or_default();
        let mut live = roots.lock();
        if let Some(shared) = live.get(&root).and_then(Weak::upgrade) {
            return shared;
        }
        live.retain(|_, workspace| workspace.strong_count() != 0);
        let workspace = Arc::new(Self {
            roots: Arc::clone(&roots),
            changes: Mutex::default(),
        });
        live.insert(root, Arc::downgrade(&workspace));
        workspace
    }

    pub(crate) fn begin(self: &Arc<Self>) -> Mutation {
        let mut changes = self.changes.lock();
        changes.generation += 1;
        changes.running += 1;
        Mutation {
            workspace: Arc::clone(self),
            // A check cannot certify an overlapping write, in either start order.
            started_at: (changes.running == 1).then_some(changes.generation),
        }
    }
}

#[derive(Default)]
struct Changes {
    generation: u64,
    running: usize,
}

pub(crate) struct Mutation {
    workspace: Arc<Workspace>,
    started_at: Option<u64>,
}

impl Drop for Mutation {
    fn drop(&mut self) {
        self.workspace.changes.lock().running -= 1;
    }
}

pub(super) struct Feedback {
    pub(super) workspace: Arc<Workspace>,
    pub(super) state: Mutex<State>,
}

impl Feedback {
    pub(super) fn new(root: &Path, parent: Option<&Arc<Workspace>>) -> Self {
        Self {
            workspace: Workspace::for_root(root, parent),
            state: Mutex::default(),
        }
    }

    pub(super) fn begin(&self, effect: ToolEffect) -> Option<Mutation> {
        let reason = match effect {
            ToolEffect::Process => "process",
            ToolEffect::Write => "edit",
            _ => return None,
        };
        let mut state = self.state.lock();
        state.stale = Some(reason);
        let mutation = self.workspace.begin();
        state.started_at = mutation.started_at;
        Some(mutation)
    }
}

#[derive(Default)]
pub(super) struct State {
    latest: Option<Arc<Summary>>,
    #[cfg(feature = "builtin-tools")]
    key: Option<[u8; 32]>,
    started_at: Option<u64>,
    stale: Option<&'static str>,
}

impl Agent {
    /// Opt into response countdowns, post-edit syntax checks and summaries of
    /// explicit bash checks for this agent and workers spawned with its authority.
    /// Disabled by default. No additional commands or filesystem reads are issued.
    pub fn set_feedback_enabled(&mut self, enabled: bool) {
        if enabled != self.feedback.is_some() {
            self.feedback = enabled.then(|| Feedback::new(&self.workspace_root, None));
        }
    }

    pub(super) fn invalidate_verification(&self, reason: &'static str) {
        if let Some(feedback) = &self.feedback {
            feedback.state.lock().stale = Some(reason);
        }
    }

    pub(super) fn verification_state(&self) -> Option<(Arc<Summary>, String)> {
        let feedback = self.feedback.as_ref()?;
        let summary = self.session.read().verification.clone()?;
        // Only the live allocation from our dispatch is eligible for freshness. Even an
        // identical summary deserialized into this same Agent is historical evidence.
        let state = feedback.state.lock();
        let reason = match &state.latest {
            Some(current) if Arc::ptr_eq(current, &summary) => state.stale.or_else(|| {
                (state.started_at != Some(feedback.workspace.changes.lock().generation))
                    .then_some("shared workspace activity")
            }),
            _ => Some("resume"),
        };
        let freshness = if reason.is_some() { "stale" } else { "fresh" };
        let overlay = json!({"freshness":freshness,"reason":reason,"last_verification":summary});
        Some((summary, format!("[verification state] {overlay}")))
    }

    /// Return true when the edit's end event is deferred until batch completion.
    pub(super) fn apply_feedback(
        &self,
        capture: Option<Capture>,
        edits: &mut Edits,
        index: usize,
        result: &mut ToolResult,
        results: &[Option<ToolResult>],
    ) -> bool {
        if result.is_error {
            return false;
        }
        match capture {
            Some(Capture::Edit(path, source)) => {
                self.invalidate_verification("edit");
                if !supported(&path) {
                    return false;
                }
                let replaced = edits
                    .pending
                    .iter()
                    .position(|e| e.1 == path)
                    .or_else(|| (edits.pending.len() == MAX_FILES).then_some(0));
                if let Some(i) = replaced {
                    let (prior, _, _) = edits.pending.remove(i);
                    if let Some(previous) = &results[prior] {
                        self.emit(Event::ToolExecutionEnd(previous.clone()));
                    }
                }
                edits.pending.push((index, path, source));
                return true;
            }
            #[cfg(feature = "builtin-tools")]
            Some(Capture::Verification(mut summary, key)) => {
                let Some(feedback) = &self.feedback else {
                    return false;
                };
                let mut session = self.session.write();
                let mut state = feedback.state.lock();
                if let Some(old) = state.latest.as_ref().filter(|s| {
                    session
                        .verification
                        .as_ref()
                        .is_some_and(|v| Arc::ptr_eq(v, s))
                        && state.key == Some(key)
                        && !s.partial
                        && !summary.partial
                }) {
                    let (a, b) = (&old.counts, &summary.counts);
                    summary.delta = Some(Counts {
                        errors: b.errors - a.errors,
                        warnings: b.warnings - a.warnings,
                        passed: b.passed - a.passed,
                        failed: b.failed - a.failed,
                    });
                }
                result
                    .content
                    .push_str(&format!("{MARKER}{}", json!(summary)));
                let summary = Arc::new(summary);
                session.verification = Some(summary.clone());
                state.latest = Some(summary);
                state.key = Some(key);
                state.stale = None;
            }
            None => (),
        }
        false
    }
}

#[cfg(all(test, feature = "builtin-tools"))]
mod tests {
    use super::*;
    use crate::agent::{ToolCall, ToolRegistry};
    use crate::provider::Message;

    fn agent(root: &Path) -> Agent {
        let mut agent = Agent::new();
        let tools = ToolRegistry::new();
        crate::tools::register_builtin_tools(&tools);
        agent.set_tools(tools);
        agent.set_policy(crate::permissions::Policy::full_access());
        agent.set_workspace_root(root);
        agent
    }

    fn call(id: &str, name: &str, args: serde_json::Value) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: args.to_string(),
        }
    }

    #[tokio::test]
    async fn only_last_successful_edit_is_diagnosed_and_emitted() {
        let root = tempfile::tempdir().unwrap();
        let mut agent = agent(root.path());
        std::fs::write(root.path().join("large.rs"), " ".repeat(MAX_BYTES) + "x").unwrap();
        let calls = [
            call(
                "1",
                "write",
                json!({"path":"a.json","content":"[left,right]"}),
            ),
            call(
                "first",
                "edit",
                json!({"path":"a.json","old_string":"left","new_string":"1"}),
            ),
            call(
                "2",
                "edit",
                json!({"path":"./a.json","old_string":"right","new_string":"2"}),
            ),
            call(
                "3",
                "write",
                json!({"path":"a.rs","content":"fn broken() { let x = ; }"}),
            ),
            call(
                "4",
                "edit",
                json!({"path":"a.rs","old_string":"absent","new_string":""}),
            ),
            call("5", "write", json!({"path":"b.json","content":"[\n}"})),
            call(
                "6",
                "edit",
                json!({"path":"large.rs","old_string":"x","new_string":"y"}),
            ),
        ];
        let ctx = Arc::new(agent.tool_context());
        let off = agent.execute_tools_sync(&calls[..1], &ctx, None).await;
        assert!(!off[0].content.contains("[syntax]"));
        agent.set_feedback_enabled(true);
        let events = Arc::new(Mutex::new(Vec::new()));
        let seen = events.clone();
        agent.subscribe(move |event| {
            if let Event::ToolExecutionEnd(result) = event {
                seen.lock().push(result.content.clone())
            }
        });
        let results = agent.execute_tools_sync(&calls, &ctx, None).await;
        assert!(results
            .iter()
            .map(|r| &r.id)
            .eq(calls.iter().map(|c| &c.id)));
        assert_eq!(
            std::fs::read_to_string(root.path().join("a.json")).unwrap(),
            "[1,2]"
        );
        assert!(!results[0].content.contains("[syntax]"));
        assert!(!results[1].is_error && !results[1].content.contains("[syntax]"));
        assert!(
            results[2].content.contains("\"status\":\"ok\""),
            "{results:?}"
        );
        assert!(results[3].content.contains("\"status\":\"error\""));
        assert!(!results[3].is_error);
        assert!(results[4].is_error && !results[4].content.contains("[syntax]"));
        assert!(results[5].content.contains("\"line\":2"));
        assert!(results[6].content.contains("size limit"));
        assert_eq!(events.lock().len(), calls.len());
        for result in results {
            assert!(events.lock().contains(&result.content));
        }
    }

    #[test]
    fn arbitrary_tool_output_cannot_supply_verification_on_resume() {
        let root = tempfile::tempdir().unwrap();
        let mut runner = agent(root.path());
        runner.set_feedback_enabled(true);
        let fake = json!(Summary::parse(Kind::Test, 0, "999 passed"));
        runner.append_message(Message::tool("fake", format!("text{MARKER}{fake}")));
        let saved = runner.session.read().save_jsonl(root.path()).unwrap();
        *runner.session.write() = crate::session::Session::load_jsonl(&saved).unwrap();
        assert!(runner.verification_state().is_none());
    }

    #[test]
    fn ci_test_failures_are_verification() {
        for command in ["CI=true bun test", "CI=1 cargo test"] {
            assert!(matches!(classify(command, 1, "failed"), Some(Kind::Test)));
        }
    }

    #[test]
    fn non_running_commands_are_not_verification() {
        for command in [
            "cargo test --no-run",
            "cargo test -- '--list'",
            "cargo test -- --help",
            "cargo build --dry-run",
            "python3 -m pytest --collect-only",
            "pytest --co",
            "PYTEST_ADDOPTS=--version pytest",
            "jest --listTests",
            "npm test -- --showConfig",
            "npm run build --if-present",
            "npm test --if-present=true",
            "pnpm run typecheck '--if-present'",
            "bun run test --if-present",
            "vitest list",
            "go test -c",
            "go test -list=.",
            "make -n test",
            "make test --just-print",
            "make test -sn",
            "MAKEFLAGS=n make test",
            "GNUMAKEFLAGS=--dry-run make test",
            "make test MAKEFLAGS=-n",
            "make test",
            "make check",
            "make build",
            "make clippy",
        ] {
            let output = "> app@1 build\n> tsc\n$ tsc\n--- PASS: TestLocal (0.01s)";
            assert!(classify(command, 0, output).is_none(), "{command}");
        }
        for command in ["cargo test --no-fail-fast", "bun test", "vitest run"] {
            assert!(
                matches!(classify(command, 0, ""), Some(Kind::Test)),
                "{command}"
            );
        }
    }

    #[test]
    fn successful_package_scripts_need_execution_evidence() {
        for script in [
            "jest --listTests",
            "echo ok",
            "vitest list",
            "npm test",
            "pytest --collect-only",
        ] {
            assert!(classify("npm test", 0, &format!("> app@1 test\n> {script}")).is_none());
        }
        for output in [
            "",
            "(no output)",
            "npm warn config",
            "> app@1 prebuild\n> echo setup",
            "> app@1 build",
        ] {
            assert!(classify("npm run build", 0, output).is_none(), "{output}");
        }
        for (command, output) in [
            ("npm run build", "\n> app@1 build\n> tsc\n"),
            ("npm_config_if_present=true npm run build", "> build\n> tsc"),
            (
                "pnpm run typecheck",
                "> app@1 typecheck /repo\n> tsc --noEmit",
            ),
            ("yarn run build", "yarn run v1.22.22\n$ tsc"),
            ("bun run build", "$ tsc"),
        ] {
            assert!(
                matches!(classify(command, 0, output), Some(Kind::Build)),
                "{command}"
            );
        }
        for command in ["npm test", "npm run test"] {
            assert!(matches!(
                classify(command, 0, "> test\n> jest"),
                Some(Kind::Test)
            ));
        }
        assert!(matches!(
            classify("npm run build", 1, ""),
            Some(Kind::Build)
        ));
    }

    #[test]
    fn jest_empty_runs_do_not_verify_a_fix() {
        for output in [
            "Tests:       1 skipped, 1 total\nSnapshots:   0 total",
            "Tests:       2 skipped, 2 total",
            "No tests found, exiting with code 0",
        ] {
            assert!(classify("jest", 0, output).is_none(), "{output}");
            let wrapped = format!("> test\n> jest\n--- stderr ---\n{output}");
            assert!(classify("npm test", 0, &wrapped).is_none());
            assert!(matches!(classify("jest", 1, output), Some(Kind::Test)));
        }
        let mixed = "Tests: 1 skipped, 1 total\nTests: 1 skipped, 1 passed, 2 total";
        assert!(matches!(classify("jest", 0, mixed), Some(Kind::Test)));
    }

    #[test]
    fn package_scripts_must_run_tests_to_verify_a_fix() {
        for (command, output) in [
            ("npm test", "> test\n> pytest -q\n1 skipped in 0.01s"),
            (
                "bun run test",
                "1 skipped in 0.01s\n\n--- stderr ---\n$ python3 -m pytest -q\n",
            ),
            (
                "pnpm test",
                "> app@1 test\n> go test ./...\n?   \tlib\t[no test files]",
            ),
            ("npm test", "> test\n> go test ./...\nok  \tlib\t0.071s"),
        ] {
            assert!(classify(command, 0, output).is_none(), "{command}");
            assert!(matches!(classify(command, 1, output), Some(Kind::Test)));
        }
        assert!(matches!(
            classify(
                "npm test",
                0,
                "> test\n> pytest -q\n1 passed, 1 skipped in 0.01s"
            ),
            Some(Kind::Test)
        ));
    }

    #[test]
    fn bun_must_run_a_test_to_verify_a_fix() {
        let command = "bun test --pass-with-no-tests";
        for output in [
            "No tests found!\n\nTests need a matching filename",
            "The following filters did not match any test files:\n missing",
            "error: regex \"absent\" matched 0 tests. Searched 1 file (skipping 4 tests) [9.00ms]",
            " 0 pass\n 0 fail\nRan 0 tests across 1 file. [9.00ms]",
            " 0 pass\n 1 skip\n 0 fail\nRan 1 test across 1 file. [9.00ms]",
            " 0 pass\n 1 todo\n 0 fail\nRan 1 test across 1 file. [9.00ms]",
        ] {
            assert!(classify(command, 0, output).is_none(), "{output}");
            assert!(classify("bun run test", 0, &format!("$ bun test\n{output}")).is_none());
            assert!(matches!(classify(command, 1, output), Some(Kind::Test)));
        }
        let mixed = "No tests found!\n 0 pass\n 1 pass\n 1 skip\n 0 fail\nRan 2 tests across 1 file. [9.00ms]";
        assert!(matches!(classify(command, 0, mixed), Some(Kind::Test)));
    }

    #[test]
    fn empty_go_test_runs_are_not_fresh_verification() {
        let empty = "?   \texample.org/lib\t[no test files]";
        let filtered = "ok  \texample.org/app\t(cached) [no tests to run]";
        let package = "ok  \texample.org/cli\t0.071s";
        // Without a package argument Go prints the warning followed by a plain `ok`.
        let warning = "testing: warning: no tests to run\nPASS";
        let output = |line: &str| json!({"Action":"output", "Output":format!("{line}\n")});
        let skip = "--- SKIP: TestOffline (0.00s)";
        let skipped = json!({"Action":"skip", "Test":"TestOffline"});
        let ok = json!({"Action":"pass", "Package":"example.org/cli"});
        let large = format!("{empty}\n").repeat(MAX_BYTES / empty.len() + 1);
        for (command, text) in [
            ("go test -count=1", String::new()),
            ("go test ./...", package.to_owned()),
            ("go test ./...", format!("{empty}\n{package}")),
            ("go test ./...", format!("{large}{package}")),
            ("go test ./...", format!("{warning}\n{filtered}\n{package}")),
            ("go test ./lib", empty.to_owned()),
            ("go test ./...", large.clone()),
            ("go test -run Missing ./...", format!("{filtered}\n{empty}")),
            ("go test -run Missing", format!("{warning}\n{package}")),
            ("go test -json ./lib", output(empty).to_string()),
            ("go test -v", format!("{skip}\nPASS\n{package}")),
            ("go test -json", ok.to_string()),
            (
                "go test -json",
                json!({"Action":"pass", "Test":""}).to_string(),
            ),
            (
                "go test -json",
                format!("{}\n{}", output(package), output(empty)),
            ),
            ("go test -json", format!("{}\n{ok}", output(skip))),
            ("go test -json", format!("{skipped}\n{ok}")),
        ] {
            assert!(classify(command, 0, &text).is_none(), "{command}");
            assert!(matches!(classify(command, 1, &text), Some(Kind::Test)));
        }
        let pass = "--- PASS: TestLocal (0.01s)";
        let passed = json!({"Action":"pass", "Test":"TestLocal"});
        for (command, text) in [
            (
                "go test -count=1 -v",
                format!("{skip}\n{pass}\nPASS\n{package}"),
            ),
            ("go test -v ./...", format!("{large}{pass}\n{package}")),
            ("go test -json", format!("{passed}\n{skipped}\n{ok}")),
            ("go test -json", output(pass).to_string()),
            (
                "bun run test",
                format!("{pass}\nPASS\n{package}\n--- stderr ---\n$ go test -v"),
            ),
        ] {
            assert!(
                matches!(classify(command, 0, &text), Some(Kind::Test)),
                "{command}"
            );
        }
    }

    #[test]
    fn pytest_skips_alone_do_not_verify_a_fix() {
        let noisy = format!(
            "1 skipped in 0.01s\n--- stderr ---\n{}",
            "x".repeat(MAX_BYTES + 1)
        );
        for command in ["pytest -q", "python3 -m pytest -k skip"] {
            for output in [
                "1 skipped in 0.01s",
                "=== 2 skipped, 3 deselected in 0.02s ===",
                "1 skipped, 2 warnings in 70.01s (0:01:10)",
                &noisy,
            ] {
                assert!(
                    classify(command, 0, output).is_none(),
                    "{command}: {output}"
                );
                assert!(matches!(classify(command, 1, output), Some(Kind::Test)));
            }
            for output in [
                "1 passed, 2 skipped in 0.01s",
                "2 skipped, 1 xfailed in 0.01s",
                "2 skipped in 0.01s\n1 passed in 0.02s",
                "1 passed in 0.02s\n1 skipped in teardown",
            ] {
                assert!(
                    matches!(classify(command, 0, output), Some(Kind::Test)),
                    "{output}"
                );
            }
        }
    }

    #[test]
    fn unreported_test_counts_are_partial_not_measured_zeros() {
        for output in [
            "--- PASS: TestLocal (0.01s)\nPASS\nok  \texample.org/app\t0.071s",
            "1 warning",
            "Tests: pending",
        ] {
            let summary = Summary::parse(Kind::Test, 0, output);
            assert!(summary.success && summary.partial, "{output}");
        }
        assert!(!Summary::parse(Kind::Test, 0, "test result: ok. 0 passed; 0 failed;").partial);
        assert!(!Summary::parse(Kind::Build, 0, "").partial);
    }

    #[test]
    fn test_counts_exclude_suites_snapshots_and_log_lines() {
        for (output, expected) in [
            ("Test Suites: 1 failed, 2 passed, 3 total\nTests: 2 failed, 10 passed, 12 total\nSnapshots: 3 passed, 3 total", (10, 2)),
            ("Test Files  1 failed | 2 passed (3)\nTests  2 failed | 10 passed (12)", (10, 2)),
            ("log: 50 passed\n4 suites: 2 passed\n=== 1 failed, 3 passed in 0.30s ===", (3, 1)),
            ("test result: ok. 2 passed; 0 failed;\ntest result: FAILED. 1 passed; 1 failed;", (3, 1)),
        ] {
            let counts = Summary::parse(Kind::Test, 1, output).counts;
            assert_eq!((counts.passed, counts.failed), expected, "{output}");
        }
        let build = Summary::parse(Kind::Build, 0, "2 passed, 1 failed");
        assert_eq!((build.counts.passed, build.counts.failed), (0, 0));
    }

    #[test]
    fn parser_is_bounded_and_does_not_treat_pipelines_as_checks() {
        assert!(classify("cargo test | tail", 0, "").is_none());
        assert!(classify("echo cargo test", 0, "").is_none());
        let text = format!(
            "{}\nwarning: unused\nerror[E0425]: name\nerror: could not compile crate",
            "€".repeat(MAX_BYTES)
        );
        let summary = Summary::parse(classify("cargo check", 101, &text).unwrap(), 101, &text);
        assert!(summary.partial);
        assert_eq!(summary.counts.errors, 1);
        assert_eq!(summary.counts.warnings, 1);
        assert_eq!(
            diagnose(Path::new("valid.rs"), "fn main() { let _ = r#\"{\"#; }")["status"],
            "ok"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shell_preview_shows_a_nonzero_exit_even_without_a_verification_summary() {
        let root = tempfile::tempdir().unwrap();
        let runner = agent(root.path());
        let ctx = Arc::new(runner.tool_context());
        let command = format!(
            "printf '%{}s' x; exit 23",
            crate::tools::spill::DEFAULT_PREVIEW_BYTES
        );
        let calls = [call("check", "bash", json!({"command":command}))];
        let results = runner.execute_tools_sync(&calls, &ctx, None).await;
        assert!(results[0].spill.is_some());
        assert!(results[0].content.contains("(exit code: 23)"));
    }

    #[cfg(unix)]
    fn check_unchanged(root: &Path) -> [ToolCall; 1] {
        use std::os::unix::fs::PermissionsExt;
        let cargo = root.join("cargo");
        std::fs::write(&cargo, "#!/bin/sh\ntest ! -f changed\n").unwrap();
        std::fs::set_permissions(&cargo, std::fs::Permissions::from_mode(0o755)).unwrap();
        [call("c", "bash", json!({"command":"PATH=. cargo check"}))]
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_cancelled_file_write_keeps_overlapping_checks_stale() {
        use tokio::io::AsyncReadExt;
        use tokio::net::unix::pipe::OpenOptions;

        let root = tempfile::tempdir().unwrap();
        let check = check_unchanged(root.path());
        let mut runner = agent(root.path());
        runner.set_feedback_enabled(true);
        let ctx = Arc::new(runner.tool_context());
        let path = root.path().join("pipe");
        assert!(std::process::Command::new("mkfifo")
            .arg(&path)
            .status()
            .unwrap()
            .success());
        let receiver = OpenOptions::new().open_receiver(&path).unwrap();
        let keep_open = OpenOptions::new().open_sender(&path).unwrap();
        // Use a blocking reader: kqueue can miss the first write to a named pipe.
        let mut reader = tokio::fs::File::from_std(receiver.into_blocking_fd().unwrap().into());
        // The first byte proves the blocking write started. The rest cannot fit in the pipe.
        let size = 2 * 1024 * 1024;
        let write = [call(
            "w",
            "write",
            json!({"path":"pipe","content":"x".repeat(size)}),
        )];
        tokio::time::timeout(Duration::from_secs(10), async {
            let pending = runner.execute_tools_sync(&write, &ctx, None);
            tokio::pin!(pending);
            tokio::select! {
                result = &mut pending => panic!("write did not block: {result:?}"),
                byte = reader.read_u8() => assert_eq!(byte.unwrap(), b'x'),
            }
            drop(keep_open);
            runner.cancel();
            assert!(pending.await[0].is_error);
            let next = Arc::new(runner.tool_context());
            runner.execute_tools_sync(&check, &next, None).await;
            let (summary, overlay) = runner.verification_state().unwrap();
            assert!(
                summary.success && overlay.contains("\"stale\""),
                "{overlay}"
            );
            assert_eq!(
                tokio::io::copy(&mut reader, &mut tokio::io::sink())
                    .await
                    .unwrap(),
                size as u64 - 1
            );
            while runner
                .feedback
                .as_ref()
                .unwrap()
                .workspace
                .changes
                .lock()
                .running
                != 0
            {
                tokio::task::yield_now().await;
            }
            assert!(runner.verification_state().unwrap().1.contains("\"stale\""));
            runner.execute_tools_sync(&check, &next, None).await;
            assert!(runner.verification_state().unwrap().1.contains("\"fresh\""));
        })
        .await
        .expect("cancellation should return without waiting for the pipe to drain");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shared_workers_invalidate_checks_without_sharing_results() {
        let root = tempfile::tempdir().unwrap();
        let isolated = root.path().join(".rx4/worktrees/worker");
        std::fs::create_dir_all(&isolated).unwrap();
        let check = check_unchanged(root.path());
        let mut lead = agent(root.path());
        lead.set_feedback_enabled(true);
        let worker = |path: &Path| {
            let mut child = agent(path);
            child.inherit_subagent_authority(
                &lead.subagent_authority(),
                crate::permissions::Policy::full_access(),
                None,
                10,
            );
            child
        };
        let mut shared = worker(&root.path().join(".rx4/.."));
        let alias = root.path().join(".rx4/checkout");
        std::os::unix::fs::symlink(root.path(), &alias).unwrap();
        shared.set_workspace_root(alias);
        let separate = worker(&isolated);
        // The original worker remains live while the host leaves and returns.
        lead.set_workspace_root(&isolated);
        lead.set_workspace_root(root.path());
        let write = [call("w", "write", json!({"path":"changed","content":"x"}))];
        let ctx = Arc::new(lead.tool_context());
        lead.execute_tools_sync(&check, &ctx, None).await;
        assert!(shared.verification_state().is_none());
        let result = separate
            .execute_tools_sync(&write, &Arc::new(separate.tool_context()), None)
            .await;
        assert!(isolated.join("changed").exists(), "{result:?}");
        assert!(lead.verification_state().unwrap().1.contains("\"fresh\""));

        shared
            .execute_tools_sync(&write, &Arc::new(shared.tool_context()), None)
            .await;
        assert!(root.path().join("changed").exists());
        let (previous, overlay) = lead.verification_state().unwrap();
        assert!(
            previous.success && overlay.contains("\"stale\""),
            "{overlay}"
        );
        lead.execute_tools_sync(&check, &ctx, None).await;
        let (rerun, overlay) = lead.verification_state().unwrap();
        assert!(!rerun.success && overlay.contains("\"fresh\""), "{overlay}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn managed_process_can_edit_after_a_check_returns() {
        let root = tempfile::tempdir().unwrap();
        let check = check_unchanged(root.path());
        let mut runner = agent(root.path());
        runner.set_feedback_enabled(true);
        let ctx = Arc::new(runner.tool_context());
        let spawn = [call(
            "start",
            "exec",
            json!({"action":"spawn","program":"/bin/sh","args":["-c","read go && : > changed"]}),
        )];
        let results = runner.execute_tools_sync(&spawn, &ctx, None).await;
        let process: crate::tools::exec::ExecProcess =
            serde_json::from_str(&results[0].content).unwrap();
        runner.execute_tools_sync(&check, &ctx, None).await;
        runner.write_stdin(&process.process_id, b"go\n").unwrap();
        assert_eq!(
            runner.wait_exec(&process.process_id).unwrap().exit_code,
            Some(0)
        );
        assert!(root.path().join("changed").exists());
        let (previous, overlay) = runner.verification_state().unwrap();
        assert!(
            previous.success && overlay.contains("\"stale\""),
            "{overlay}"
        );
        runner.execute_tools_sync(&check, &ctx, None).await;
        let (rerun, overlay) = runner.verification_state().unwrap();
        assert!(!rerun.success && overlay.contains("\"fresh\""), "{overlay}");

        let direct = runner.spawn_exec("rm", &["changed".into()]).unwrap();
        runner.wait_exec(&direct.process_id).unwrap();
        assert!(!root.path().join("changed").exists());
        assert!(runner.verification_state().unwrap().1.contains("\"stale\""));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bash_feedback_survives_spill_and_becomes_stale_on_edit_compaction_and_resume() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let mut runner = agent(root.path());
        runner.set_feedback_enabled(true);
        let ctx = Arc::new(runner.tool_context());
        let fixture = root.path().join("cargo");
        std::fs::write(&fixture, "#!/bin/sh\nprintf '%10000s\\n' x\necho 'test result: FAILED. 2 passed; 1 failed;'\nexit 101\n").unwrap();
        std::fs::set_permissions(&fixture, std::fs::Permissions::from_mode(0o755)).unwrap();
        let check = [call("test", "bash", json!({"command":"PATH=. cargo test"}))];
        let failed = runner.execute_tools_sync(&check, &ctx, None).await;
        assert!(failed[0].spill.is_some(), "{failed:?}");
        let summary = |r: &ToolResult| {
            serde_json::from_str::<serde_json::Value>(r.content.rsplit_once(MARKER).unwrap().1)
                .unwrap()
        };
        assert_eq!(summary(&failed[0])["exit_code"], 101);
        let overlay = |a: &Agent| {
            a.request_messages_with_overlays(&mut Default::default())
                .last()
                .unwrap()
                .content
                .clone()
        };
        assert!(overlay(&runner).contains("\"fresh\""));
        let go = root.path().join("go");
        std::fs::write(&go, "#!/bin/sh\nprintf 'ok  \\tlib\\t0.071s\\n'\n").unwrap();
        std::fs::set_permissions(go, std::fs::Permissions::from_mode(0o755)).unwrap();
        let npm = root.path().join("npm");
        std::fs::write(&npm, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(npm, std::fs::Permissions::from_mode(0o755)).unwrap();
        for command in [
            "PATH=. go test ./...",
            "PATH=. npm run build --if-present",
            "PATH=. npm_config_if_present=true npm run build",
            "PATH=. npm run build",
        ] {
            let skipped = runner
                .execute_tools_sync(
                    &[call("optional", "bash", json!({"command":command}))],
                    &ctx,
                    None,
                )
                .await;
            assert!(
                !skipped[0].is_error && !skipped[0].content.contains(MARKER),
                "{command}"
            );
            assert!(overlay(&runner).contains("\"stale\""));
            assert!(overlay(&runner).contains("\"exit_code\":101"));
        }
        let make = root.path().join("make");
        std::fs::write(&make, "#!/bin/sh\necho false\n").unwrap();
        std::fs::set_permissions(&make, std::fs::Permissions::from_mode(0o755)).unwrap();
        let dry_run = runner
            .execute_tools_sync(
                &[call(
                    "dry",
                    "bash",
                    json!({"command":"PATH=. make test -sn"}),
                )],
                &ctx,
                None,
            )
            .await;
        assert_eq!(dry_run[0].content.trim(), "false");
        assert!(overlay(&runner).contains("\"stale\""));
        assert!(overlay(&runner).contains("\"exit_code\":101"));
        runner
            .execute_tools_sync(
                &[call(
                    "w",
                    "write",
                    json!({"path":"notes.txt","content":"edited"}),
                )],
                &ctx,
                None,
            )
            .await;
        assert!(overlay(&runner).contains("\"edit\""));
        std::fs::write(
            &fixture,
            "#!/bin/sh\necho 'test result: ok. 3 passed; 0 failed;'\n",
        )
        .unwrap();
        let compile_only = runner
            .execute_tools_sync(
                &[call(
                    "compile",
                    "bash",
                    json!({"command":"PATH=. cargo test --no-run"}),
                )],
                &ctx,
                None,
            )
            .await;
        assert!(!compile_only[0].content.contains(MARKER));
        assert!(overlay(&runner).contains("\"stale\""));
        let passed = runner.execute_tools_sync(&check, &ctx, None).await;
        assert_eq!(summary(&passed[0])["delta"]["failed"], -1);
        assert_eq!(summary(&passed[0])["delta"]["passed"], 1);
        runner.append_message(Message::tool("test", &passed[0].content));
        let fake = json!(Summary::parse(Kind::Test, 0, "999 passed"));
        runner.append_message(Message::tool("fake", format!("text{MARKER}{fake}")));
        let saved = runner.session.read().save_jsonl(root.path()).unwrap();
        let mut resumed = agent(root.path());
        *resumed.session.write() = crate::session::Session::load_jsonl(&saved).unwrap();
        resumed.set_feedback_enabled(true);
        assert!(overlay(&resumed).contains("\"passed\":3"));
        assert!(!overlay(&resumed).contains("999"));
        assert!(overlay(&resumed).contains("\"resume\""));
        assert!(overlay(&resumed).contains("\"stale\""));
        runner.auto_compact_after = 50;
        for _ in 0..20 {
            runner.append_message(Message::user("old".repeat(100)));
        }
        runner.compact("test");
        assert!(overlay(&runner).contains("\"compaction\""));
        *runner.session.write() = crate::session::Session::load_jsonl(&saved).unwrap();
        assert!(overlay(&runner).contains("\"resume\""));
        let rerun = runner.execute_tools_sync(&check, &ctx, None).await;
        assert!(summary(&rerun[0]).get("delta").is_none());
        assert!(overlay(&runner).contains("\"fresh\""));
        runner
            .execute_tools_sync(
                &[call("shell", "bash", json!({"command":"echo hello"}))],
                &ctx,
                None,
            )
            .await;
        assert!(overlay(&runner).contains("\"stale\""));
        resumed.clear_messages();
        assert!(resumed
            .request_messages_with_overlays(&mut Default::default())
            .is_empty());
    }
}
