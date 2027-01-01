use crate::agent::feedback::{Mutation, Workspace};
use crate::agent::{ToolContext, ToolFuture, ToolResult};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use uuid::Uuid;

/// Default wait cap so `exec wait` cannot pin the agent loop for hours.
/// Matches bash's default tool timeout. Override per-call via `timeout`.
pub const DEFAULT_WAIT_TIMEOUT_SECS: u64 = 120;
pub const MAX_WAIT_TIMEOUT_SECS: u64 = 600;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecProcess {
    pub process_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecOutput {
    pub process_id: String,
    pub stdout: String,
    pub stderr: String,
    pub exit_code: Option<i32>,
}

#[derive(Debug, Clone)]
pub struct ProcessLifecycle {
    pub start: bool,
    pub process_id: String,
    pub program: Option<String>,
    pub exit_code: Option<i32>,
}

pub struct ExecSession {
    pub process_id: String,
    child: Child,
    group: OwnedProcessGroup,
    stdout: Arc<Mutex<Vec<u8>>>,
    stderr: Arc<Mutex<Vec<u8>>>,
    stdout_thread: Option<JoinHandle<()>>,
    stderr_thread: Option<JoinHandle<()>>,
    protocol_done: Option<Arc<std::sync::atomic::AtomicBool>>,
    // The program can still write after spawn returns, even during a cleanup retry.
    _mutation: Option<Mutation>,
}

#[derive(Default)]
pub struct ExecRegistry {
    sessions: Mutex<HashMap<String, ExecSession>>,
    settlement: Arc<ProcessSettlementControl>,
    closed: std::sync::atomic::AtomicBool,
    cleanup_operation: Mutex<()>,
    #[cfg(feature = "script")]
    scripts: Mutex<Vec<Arc<ScriptLease>>>,
}

#[cfg(feature = "script")]
#[derive(Default)]
pub(crate) struct ScriptLease {
    owner: Option<String>,
    pub started: std::sync::atomic::AtomicBool,
    pub cancel: std::sync::atomic::AtomicBool,
    pub done: std::sync::atomic::AtomicBool,
    pub changed: tokio::sync::Notify,
}
#[cfg(feature = "script")]
impl ScriptLease {
    pub fn cancel(&self) {
        self.cancel.store(true, std::sync::atomic::Ordering::SeqCst);
        self.changed.notify_waiters();
    }
    pub fn finish(&self) {
        self.done.store(true, std::sync::atomic::Ordering::SeqCst);
        self.changed.notify_waiters();
    }
    pub async fn cancelled(&self) {
        loop {
            let notice = self.changed.notified();
            if self.cancel.load(std::sync::atomic::Ordering::SeqCst) {
                return;
            }
            notice.await;
        }
    }
}
#[cfg(feature = "script")]
pub(crate) struct ScriptDispatchGuard(pub Arc<ScriptLease>);
#[cfg(feature = "script")]
impl Drop for ScriptDispatchGuard {
    fn drop(&mut self) {
        if !self.0.started.load(std::sync::atomic::Ordering::SeqCst) {
            self.0.finish();
        }
    }
}
#[cfg(feature = "script")]
pub(crate) struct ProtocolProcess {
    pub id: String,
    pub stdin: std::process::ChildStdin,
    pub stdout: std::process::ChildStdout,
    pub done: Arc<std::sync::atomic::AtomicBool>,
}

impl ExecRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_settlement_control(settlement: Arc<ProcessSettlementControl>) -> Self {
        Self {
            settlement,
            ..Self::default()
        }
    }

    pub fn spawn(self: &Arc<Self>, program: &str, args: &[String]) -> Result<ExecProcess, String> {
        self.spawn_in(program, args, None, None)
    }

    pub(crate) fn spawn_in(
        &self,
        program: &str,
        args: &[String],
        workspace: Option<&std::path::Path>,
        verification: Option<&Arc<Workspace>>,
    ) -> Result<ExecProcess, String> {
        let mut sessions = self.sessions.lock();
        if self.closed.load(std::sync::atomic::Ordering::SeqCst) {
            return Err("process registry is shutting down".into());
        }
        let mut cmd = Command::new(program);
        if let Some(root) = workspace {
            cmd.current_dir(root);
        }
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let mutation = verification.map(Workspace::begin);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn {program}: {e}"))?;
        let stdout_buf = Arc::new(Mutex::new(Vec::new()));
        let stderr_buf = Arc::new(Mutex::new(Vec::new()));
        let stdout_thread = child
            .stdout
            .take()
            .map(|pipe| drain_pipe(pipe, Arc::clone(&stdout_buf)));
        let stderr_thread = child
            .stderr
            .take()
            .map(|pipe| drain_pipe(pipe, Arc::clone(&stderr_buf)));
        let process_id = Uuid::new_v4().to_string();
        sessions.insert(
            process_id.clone(),
            ExecSession {
                process_id: process_id.clone(),
                group: OwnedProcessGroup::new(child.id()),
                child,
                stdout: stdout_buf,
                stderr: stderr_buf,
                stdout_thread,
                stderr_thread,
                protocol_done: None,
                _mutation: mutation,
            },
        );
        Ok(ExecProcess { process_id })
    }

    #[cfg(all(test, feature = "script"))]
    pub(crate) fn reserve_script(&self) -> Arc<ScriptLease> {
        self.reserve_script_for(None)
    }

    #[cfg(feature = "script")]
    pub(crate) fn reserve_script_for(&self, owner: Option<&str>) -> Arc<ScriptLease> {
        let lease = Arc::new(ScriptLease {
            owner: owner.map(str::to_owned),
            ..ScriptLease::default()
        });
        self.scripts.lock().push(lease.clone());
        lease
    }

    #[cfg(all(test, feature = "script"))]
    pub(crate) async fn wait_scripts(&self) {
        self.wait_scripts_for(None).await;
    }

    #[cfg(feature = "script")]
    pub(crate) async fn wait_scripts_for(&self, owner: Option<&str>) {
        let leases = self
            .scripts
            .lock()
            .iter()
            .filter(|lease| owner.is_none_or(|owner| lease.owner.as_deref() == Some(owner)))
            .cloned()
            .collect::<Vec<_>>();
        for lease in leases {
            loop {
                let notice = lease.changed.notified();
                if lease.done.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                notice.await;
            }
        }
        self.scripts
            .lock()
            .retain(|lease| !lease.done.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[cfg(feature = "script")]
    pub(crate) fn spawn_protocol(&self, mut cmd: Command) -> Result<ProtocolProcess, String> {
        #[cfg(not(unix))]
        return Err("isolated scripts require supported Unix process settlement".into());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            let mut sessions = self.sessions.lock();
            if self.closed.load(std::sync::atomic::Ordering::SeqCst) {
                return Err("process registry is shutting down".into());
            }
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .process_group(0);
            let mut child = cmd
                .spawn()
                .map_err(|e| format!("script helper spawn failed: {e}"))?;
            let stdin = child.stdin.take().expect("configured stdin");
            let stdout = child.stdout.take().expect("configured stdout");
            let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let id = Uuid::new_v4().to_string();
            sessions.insert(
                id.clone(),
                ExecSession {
                    process_id: id.clone(),
                    group: OwnedProcessGroup::new(child.id()),
                    child,
                    stdout: Arc::new(Mutex::new(Vec::new())),
                    stderr: Arc::new(Mutex::new(Vec::new())),
                    stdout_thread: None,
                    stderr_thread: None,
                    protocol_done: Some(done.clone()),
                    _mutation: None,
                },
            );
            Ok(ProtocolProcess {
                id,
                stdin,
                stdout,
                done,
            })
        }
    }

    #[cfg(feature = "script")]
    pub(crate) fn terminate_protocol(&self, id: &str) -> Result<(), String> {
        let _operation = self.cleanup_operation.lock();
        let mut sessions = self.sessions.lock();
        // Another registered cleanup owner may already have proved/reaped it.
        let Some(session) = sessions.get_mut(id) else {
            return Ok(());
        };
        session
            .group
            .try_settle(&self.settlement)
            .inspect_err(|error| self.settlement.record_exec_unknown(id, error))
    }

    #[cfg(feature = "script")]
    pub(crate) fn finish_protocol(&self, id: &str) -> Result<(), String> {
        self.kill_if_present(id).map(|_| ())
    }

    pub fn settlement_control(&self) -> Arc<ProcessSettlementControl> {
        Arc::clone(&self.settlement)
    }

    /// One bounded cleanup attempt. Unknown sessions stay owned for explicit retry.
    pub fn shutdown(&self) -> Result<(), String> {
        self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
        let _operation = self.cleanup_operation.lock();
        let sessions = std::mem::take(&mut *self.sessions.lock());
        let mut result = Ok(());
        for session in sessions.into_values() {
            if let Err(error) = self.stop_session(session) {
                result = Err(error);
            }
        }
        result
    }

    pub fn write_stdin(&self, process_id: &str, data: &[u8]) -> Result<usize, String> {
        let mut sessions = self.sessions.lock();
        let session = sessions
            .get_mut(process_id)
            .ok_or_else(|| format!("unknown process_id {process_id}"))?;
        let stdin = session
            .child
            .stdin
            .as_mut()
            .ok_or_else(|| "process stdin closed".to_string())?;
        stdin
            .write_all(data)
            .map_err(|e| format!("write_stdin failed: {e}"))?;
        stdin
            .flush()
            .map_err(|e| format!("flush stdin failed: {e}"))?;
        Ok(data.len())
    }

    pub fn wait(&self, process_id: &str) -> Result<ExecOutput, String> {
        self.wait_timeout(process_id, Duration::from_secs(DEFAULT_WAIT_TIMEOUT_SECS))
    }

    pub fn wait_timeout(&self, process_id: &str, timeout: Duration) -> Result<ExecOutput, String> {
        let start = Instant::now();
        self.wait_until(process_id, || {
            (start.elapsed() >= timeout).then(|| {
                format!(
                    "exec wait timed out after {}s; process group stopped",
                    timeout.as_secs()
                )
            })
        })
    }

    pub(crate) fn wait_until(
        &self,
        process_id: &str,
        stop_reason: impl Fn() -> Option<String>,
    ) -> Result<ExecOutput, String> {
        let _operation = self.cleanup_operation.lock();
        let mut session = self
            .sessions
            .lock()
            .remove(process_id)
            .ok_or_else(|| format!("unknown process_id {process_id}"))?;
        // Close stdin so readers like `cat`/`python` don't wait forever for EOF.
        drop(session.child.stdin.take());
        let result = finish_session_until(&mut session, stop_reason, &self.settlement);
        self.retain_if_unsettled(session, result)
    }

    pub fn kill(&self, process_id: &str) -> Result<ExecOutput, String> {
        self.kill_if_present(process_id)?
            .ok_or_else(|| format!("unknown process_id {process_id}"))
    }

    fn kill_if_present(&self, process_id: &str) -> Result<Option<ExecOutput>, String> {
        let _operation = self.cleanup_operation.lock();
        let Some(session) = self.sessions.lock().remove(process_id) else {
            return Ok(None);
        };
        self.stop_session(session).map(Some)
    }

    fn stop_session(&self, mut session: ExecSession) -> Result<ExecOutput, String> {
        drop(session.child.stdin.take());
        let result = session.group.try_settle(&self.settlement).and_then(|()| {
            #[cfg(not(unix))]
            let _ = session.child.kill();
            finish_session(&mut session)
        });
        self.retain_if_unsettled(session, result)
    }

    fn retain_if_unsettled(
        &self,
        session: ExecSession,
        result: Result<ExecOutput, String>,
    ) -> Result<ExecOutput, String> {
        if let Err(error) = &result {
            self.settlement
                .record_exec_unknown(&session.process_id, error);
            self.sessions
                .lock()
                .insert(session.process_id.clone(), session);
        } else {
            self.settlement
                .exec_errors
                .lock()
                .remove(&session.process_id);
        }
        result
    }
}

type SettlementUnknownCallback = Arc<dyn Fn(&str) + Send + Sync>;
pub(crate) type BashInspectionHandler = (Arc<[Duration]>, Arc<dyn Fn(String) + Send + Sync>);
#[cfg(test)]
type SettlementInspector = Arc<dyn Fn(u32) -> Result<bool, String> + Send + Sync>;

#[cfg(feature = "builtin-tools")]
struct BashFailure {
    pid: u32,
    error: String,
    retry: Option<Arc<tokio::sync::Notify>>,
}

/// Process cleanup observation shared by an Agent and its worker handle.
/// An error means settlement is unknown. Explicit retries never repeat a signal attempt.
#[derive(Default)]
pub struct ProcessSettlementControl {
    owner_error: Mutex<Option<String>>,
    exec_retry: tokio::sync::Notify,
    on_unknown: Mutex<Option<SettlementUnknownCallback>>,
    pub(crate) bash_inspection_handler: Mutex<Option<BashInspectionHandler>>,
    // A sibling finishing must not clear another command's explicit recovery gate.
    exec_errors: Mutex<HashMap<String, String>>,
    #[cfg(feature = "builtin-tools")]
    bash_errors: Mutex<Vec<BashFailure>>,
    #[cfg(test)]
    inspector: Mutex<Option<SettlementInspector>>,
    #[cfg(test)]
    signals: std::sync::atomic::AtomicUsize,
}

impl ProcessSettlementControl {
    /// Opt subsequent bash commands into one local inspection retry. If still
    /// uncertain, call the handler once with a redacted error and await `retry()`.
    /// Delegated workers inherit the handler, but each owns its cleanup and retry.
    /// The handler runs inline and should not block.
    pub fn set_bash_inspection_retry_handler(
        &self,
        callback: impl Fn(String) + Send + Sync + 'static,
    ) {
        self.set_bash_inspection_backoff(&[Duration::ZERO], callback);
    }

    /// Retry failed inspections of the same owned process group, never the command.
    /// Each bash command (including delegated ones) gets its own delay sequence.
    /// On exhaustion, report the redacted error once inline and wait for `retry()`.
    pub fn set_bash_inspection_backoff(
        &self,
        delays: &[Duration],
        callback: impl Fn(String) + Send + Sync + 'static,
    ) {
        *self.bash_inspection_handler.lock() = Some((delays.into(), Arc::new(callback)));
    }

    pub fn error(&self) -> Option<String> {
        if let Some(error) = self.owner_error.lock().clone() {
            return Some(error);
        }
        #[cfg(feature = "builtin-tools")]
        if let Some(failure) = self.bash_errors.lock().first() {
            return Some(failure.error.clone());
        }
        self.exec_errors.lock().values().next().cloned()
    }
    pub fn retry(&self) {
        // Keep the error visible during reinspection, but consume its wakeup once.
        #[cfg(feature = "builtin-tools")]
        if let Some(retry) = self
            .bash_errors
            .lock()
            .iter_mut()
            .find_map(|f| f.retry.take())
        {
            retry.notify_one();
            return;
        }
        if !self.exec_errors.lock().is_empty() {
            self.exec_retry.notify_one();
        }
    }
    fn prepare_error(&self, error: &str) -> String {
        // Publish uncertainty only after the worker is Stopping. A concurrent
        // snapshot may see Stopping without details, never Running with unknown cleanup.
        let error = crate::secrets::Redactor::new().redact(error);
        let callback = self.on_unknown.lock().clone();
        if let Some(callback) = callback {
            callback(&error);
        }
        error
    }
    pub(crate) fn record_unknown(&self, error: String) {
        let error = self.prepare_error(&error);
        *self.owner_error.lock() = Some(error);
    }
    fn record_exec_unknown(&self, id: &str, error: &str) {
        let error = self.prepare_error(error);
        self.exec_errors.lock().insert(id.to_owned(), error);
    }
    #[cfg(feature = "builtin-tools")]
    pub(super) fn record_bash_unknown(
        &self,
        pid: u32,
        error: &str,
    ) -> (String, tokio::sync::futures::OwnedNotified) {
        let error = self.prepare_error(error);
        let retry = Arc::new(tokio::sync::Notify::new());
        let mut failures = self.bash_errors.lock();
        failures.retain(|f| f.pid != pid);
        failures.push(BashFailure {
            pid,
            error: error.clone(),
            retry: Some(retry.clone()),
        });
        (error, retry.notified_owned())
    }
    #[cfg(feature = "builtin-tools")]
    pub(super) fn bash_reaped(&self, pid: u32) {
        self.bash_errors.lock().retain(|f| f.pid != pid);
    }
    pub(crate) fn on_unknown(&self, callback: impl Fn(&str) + Send + Sync + 'static) {
        *self.on_unknown.lock() = Some(Arc::new(callback));
    }
    pub(crate) fn retry_notice(&self) -> tokio::sync::futures::Notified<'_> {
        self.exec_retry.notified()
    }
    #[cfg(test)]
    pub(crate) fn set_inspector(
        &self,
        inspector: impl Fn(u32) -> Result<bool, String> + Send + Sync + 'static,
    ) {
        *self.inspector.lock() = Some(Arc::new(inspector));
    }
    #[cfg(test)]
    pub(crate) fn signal_count(&self) -> usize {
        self.signals.load(std::sync::atomic::Ordering::SeqCst)
    }
}

pub(crate) struct OwnedProcessGroup {
    pid: u32,
    signalled: bool,
    stopped: bool,
}
impl OwnedProcessGroup {
    pub(crate) fn new(pid: u32) -> Self {
        Self {
            pid,
            signalled: false,
            stopped: false,
        }
    }
    /// Observe without reaping or signalling. Retain the stopped observation
    /// with the unreaped Child so later pipe retries never signal a recycled ID.
    pub(crate) fn observe(
        &mut self,
        control: &ProcessSettlementControl,
        timeout: Duration,
    ) -> Result<bool, String> {
        if self.stopped {
            return Ok(true);
        }
        #[cfg(unix)]
        {
            // A live direct child rules out settlement even after both pipes
            // close. On exit or an inconclusive poll, still check descendants.
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            if let Some(pid) = i32::try_from(self.pid)
                .ok()
                .and_then(rustix::process::Pid::from_raw)
            {
                if child_exited(pid) == Ok(false) {
                    return Ok(false);
                }
            }
            #[cfg(test)]
            let injected = control.inspector.lock().clone();
            #[cfg(test)]
            let stopped = match injected {
                Some(inspector) => inspector(self.pid),
                None => inspect_process_group(self.pid, timeout),
            }?;
            #[cfg(not(test))]
            let stopped = {
                let _ = control;
                inspect_process_group(self.pid, timeout)
            }?;
            self.stopped = stopped;
            Ok(stopped)
        }
        #[cfg(not(unix))]
        {
            let _ = (control, timeout);
            Err("process-group observation is unavailable on this platform".into())
        }
    }

    /// One bounded attempt. Unknown/live states return without releasing ownership.
    pub(crate) fn try_settle(&mut self, control: &ProcessSettlementControl) -> Result<(), String> {
        if self.stopped {
            return Ok(());
        }
        #[cfg(unix)]
        {
            let deadline = Instant::now() + Duration::from_secs(1);
            if !self.signalled {
                #[cfg(target_os = "linux")]
                let group = owned_group(self.pid)?;
                // Ownership refusal above precedes any signal and permits retry.
                // Once signalling is attempted, even an uncertain result must
                // never cause a recycled PGID to be signalled later.
                self.signalled = true;
                #[cfg(test)]
                control
                    .signals
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                #[cfg(target_os = "linux")]
                rustix::process::kill_process_group(group, rustix::process::Signal::KILL)
                    .map_err(|e| format!("process group signal failed: {e}"))?;
                #[cfg(not(target_os = "linux"))]
                let _ = bounded_control_command(
                    "/bin/kill",
                    &["-KILL", "--", &format!("-{}", self.pid)],
                    Duration::from_millis(500),
                );
            }
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(
                        "process group still live or exiting; inspection deadline reached".into(),
                    );
                }
                if self.observe(control, remaining.min(Duration::from_millis(500)))? {
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(5).min(remaining));
            }
        }
        #[cfg(not(unix))]
        {
            let _ = control;
            Err("process-group settlement is unavailable on this platform".into())
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn child_exited(pid: rustix::process::Pid) -> rustix::io::Result<bool> {
    use rustix::process::{waitid, WaitId, WaitIdOptions};

    // NOWAIT keeps the PID reserved until we have checked the whole group.
    waitid(
        WaitId::Pid(pid),
        WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT,
    )
    .map(|status| status.is_some())
}

#[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
fn owned_group(pid: u32) -> Result<rustix::process::Pid, String> {
    use rustix::process::{self, Pid};

    // kill(-1, ...) is a broadcast. Never truncate, target our own group,
    // or release the direct child's PID while checking ownership.
    let group = i32::try_from(pid)
        .ok()
        .filter(|&n| n > 1)
        .and_then(Pid::from_raw)
        .ok_or("invalid process group id")?;
    if group == process::getpgrp() || process::getpgid(Some(group)) != Ok(group) {
        return Err("process group leader not confirmed".into());
    }
    child_exited(group).map_err(|e| format!("process group ownership not confirmed: {e}"))?;
    Ok(group)
}

#[cfg(unix)]
fn inspect_process_group(pid: u32, timeout: Duration) -> Result<bool, String> {
    let ps =
        |limit| bounded_control_command("/bin/ps", &["-e", "-o", "pgid=", "-o", "stat="], limit);
    #[cfg(target_os = "linux")]
    {
        let root = std::path::Path::new("/proc");
        if matches!(std::path::Path::new("/bin/ps").try_exists(), Ok(false)) {
            return inspect_proc_group(root, pid, timeout)
                .map_err(|e| format!("process group inspection via /proc failed: {e}"));
        }
        // Avoid spawning ps on small process tables. Leave the remaining budget
        // for ps and its independent retry if the quick scan is inconclusive.
        let start = Instant::now();
        let quick = (timeout / 4).min(Duration::from_millis(10));
        if let Ok(stopped) = inspect_proc_group(root, pid, quick) {
            return Ok(stopped);
        }
        let timeout = timeout.saturating_sub(start.elapsed());
        inspect_linux_group(root, pid, timeout / 2, ps(timeout / 2))
    }
    #[cfg(not(target_os = "linux"))]
    process_group_from_ps(pid, ps(timeout).map_err(|e| e.to_string())?)
}

#[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
fn inspect_linux_group(
    root: &std::path::Path,
    pid: u32,
    timeout: Duration,
    output: Result<Vec<u8>, InspectionError>,
) -> Result<bool, String> {
    match output {
        Ok(bytes) => process_group_from_ps(pid, bytes),
        Err(e @ (InspectionError::TimedOut | InspectionError::Failed(_))) => {
            inspect_proc_group(root, pid, timeout).map_err(|fallback| {
                format!("{e}; process group inspection via /proc failed: {fallback}")
            })
        }
        Err(InspectionError::Io(e)) => Err(e.to_string()),
    }
}

#[cfg(unix)]
fn process_group_from_ps(pid: u32, bytes: Vec<u8>) -> Result<bool, String> {
    let table = String::from_utf8(bytes)
        .map_err(|_| "process inspection returned invalid text".to_string())?;
    process_group_stopped(pid, &table)
}

#[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
fn inspect_proc_group(
    root: &std::path::Path,
    pid: u32,
    timeout: Duration,
) -> std::io::Result<bool> {
    use std::io::{Error, ErrorKind};

    let deadline = Instant::now() + timeout;
    // hidepid can silently omit descendants with different credentials.
    let mounts = std::fs::read_to_string(root.join("self/mounts"))?;
    let mut visible = false;
    for line in mounts.lines() {
        let mut fields = line.split_ascii_whitespace();
        if fields.nth(1) != Some("/proc") {
            continue;
        }
        if visible || fields.next() != Some("proc") {
            return Err(Error::other("ambiguous proc mount"));
        }
        let options = fields
            .next()
            .ok_or_else(|| Error::other("missing proc options"))?;
        for option in options.split(',') {
            if option.starts_with("hidepid=") && !matches!(option, "hidepid=0" | "hidepid=off") {
                return Err(Error::other("restricted proc mount"));
            }
        }
        visible = true;
    }
    if !visible
        || std::fs::read_link(root.join("self"))?
            != std::path::Path::new(&std::process::id().to_string())
    {
        return Err(Error::other("missing or mismatched proc namespace"));
    }

    // Recheck a quiet scan: a dying member may have forked behind the
    // directory cursor. A disappearance between readdir and stat resets it.
    let mut quiet = false;
    loop {
        let mut leader = false;
        let mut raced = false;
        for entry in std::fs::read_dir(root)? {
            if Instant::now() >= deadline {
                return Err(ErrorKind::TimedOut.into());
            }
            let entry = entry?;
            let name = entry.file_name();
            let Some(number) = name.to_str().and_then(|s| s.parse::<u32>().ok()) else {
                continue;
            };
            let stat = match std::fs::read(entry.path().join("stat")) {
                Err(e)
                    if number != pid
                        && (e.kind() == ErrorKind::NotFound
                            || e.raw_os_error()
                                == Some(rustix::io::Errno::SRCH.raw_os_error())) =>
                {
                    raced = true;
                    continue;
                }
                result => result?,
            };
            let (group, zombie) = proc_group_state(number, &stat)
                .ok_or_else(|| Error::new(ErrorKind::InvalidData, "invalid proc stat"))?;
            if group == pid {
                if !zombie {
                    return Ok(false);
                }
                leader |= number == pid;
            }
        }
        if !leader {
            return Err(Error::other("unreaped process group leader not visible"));
        }
        if Instant::now() >= deadline {
            return Err(ErrorKind::TimedOut.into());
        }
        if quiet && !raced {
            return Ok(true);
        }
        quiet = !raced;
    }
}

#[cfg(any(target_os = "linux", all(test, unix)))]
fn proc_group_state(number: u32, stat: &[u8]) -> Option<(u32, bool)> {
    // comm is arbitrary bytes, including spaces, newlines and ')'.
    let rest = stat.strip_prefix(format!("{number} (").as_bytes())?;
    let end = rest.iter().rposition(|&b| b == b')')?;
    let tail = std::str::from_utf8(&rest[end + 1..])
        .ok()?
        .strip_prefix(' ')?;
    let mut fields = tail.split_ascii_whitespace();
    let state = fields.next().filter(|s| s.len() == 1)?;
    let group = fields.nth(1)?.parse().ok()?; // field 5: pgrp

    // A zombie thread-group leader may still have live threads.
    let threads = fields.nth(14)?.parse::<u32>().ok()?; // field 20: num_threads
    Some((group, state == "Z" && threads == 1))
}

#[cfg(unix)]
fn process_group_stopped(pid: u32, table: &str) -> Result<bool, String> {
    for line in table.lines().filter(|line| !line.trim().is_empty()) {
        let mut fields = line.split_whitespace();
        let group = fields
            .next()
            .and_then(|group| group.parse::<u32>().ok())
            .ok_or("invalid process group observation")?;
        let state = fields.next().ok_or("missing process state observation")?;
        // procps marks multithreaded processes with `l`. A zombie leader
        // does not mean its remaining threads have exited.
        if group == pid && (!state.starts_with('Z') || state.contains('l')) {
            return Ok(false);
        }
    }
    // Zombies cannot execute or hold pipe descriptors. The direct child stays
    // owned and is reaped by wait() after this observation succeeds.
    Ok(true)
}

#[cfg(unix)]
#[derive(Debug, thiserror::Error)]
enum InspectionError {
    #[error("process inspection command timed out")]
    TimedOut,
    #[error("process inspection command failed: {0}")]
    Failed(std::process::ExitStatus),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

#[cfg(unix)]
fn bounded_control_command(
    program: &str,
    args: &[&str],
    timeout: Duration,
) -> Result<Vec<u8>, InspectionError> {
    use std::io::Error;
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| Error::other(format!("process inspection command unavailable: {e}")))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| Error::other("process inspection output unavailable"))?;
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stdout
            .take(1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .map(|_| bytes)
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(2)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(InspectionError::TimedOut);
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(Error::other(format!("process inspection wait failed: {e}")).into());
            }
        }
    };
    let bytes = reader
        .join()
        .map_err(|_| Error::other("process inspection reader failed"))?
        .map_err(|e| Error::other(format!("process inspection read failed: {e}")))?;
    if bytes.len() > 1024 * 1024 {
        return Err(Error::other("process inspection output exceeded limit").into());
    }
    let status = status?;
    if !status.success() {
        return Err(InspectionError::Failed(status));
    }
    Ok(bytes)
}

fn drain_pipe<R: Read + Send + 'static>(mut pipe: R, buf: Arc<Mutex<Vec<u8>>>) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut tmp = [0u8; 8192];
        loop {
            match pipe.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.lock().extend_from_slice(&tmp[..n]),
            }
        }
    })
}

fn readers_finished(session: &ExecSession) -> bool {
    session
        .protocol_done
        .as_ref()
        .is_none_or(|done| done.load(std::sync::atomic::Ordering::SeqCst))
        && session
            .stdout_thread
            .as_ref()
            .is_none_or(JoinHandle::is_finished)
        && session
            .stderr_thread
            .as_ref()
            .is_none_or(JoinHandle::is_finished)
}

/// Group termination is already proved by the caller. Keep the direct Child
/// unreaped until readers finish, so uncertainty retains its PID/PGID ownership.
fn finish_session(session: &mut ExecSession) -> Result<ExecOutput, String> {
    let deadline = Instant::now() + Duration::from_secs(1);
    while !readers_finished(session) {
        if Instant::now() >= deadline {
            return Err("process pipe readers have not settled before cleanup deadline".into());
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let status = session
        .child
        .wait()
        .map_err(|e| format!("direct child reaping unconfirmed: {e}"))?;
    collect_output(session, status.code())
}

fn finish_session_until(
    session: &mut ExecSession,
    stop_reason: impl Fn() -> Option<String>,
    control: &ProcessSettlementControl,
) -> Result<ExecOutput, String> {
    #[cfg(not(unix))]
    let _ = control;
    loop {
        if let Some(reason) = stop_reason() {
            #[cfg(unix)]
            session.group.try_settle(control)?;
            #[cfg(not(unix))]
            session.child.kill().map_err(|err| err.to_string())?;
            let mut output = finish_session(session)?;
            output.exit_code = None;
            if !output.stderr.is_empty() {
                output.stderr.push('\n');
            }
            output.stderr.push_str(&reason);
            return Ok(output);
        }
        #[cfg(unix)]
        let stopped = session.group.observe(control, Duration::from_millis(500))?;
        #[cfg(not(unix))]
        let stopped = session
            .child
            .try_wait()
            .map_err(|err| err.to_string())?
            .is_some();
        if stopped && readers_finished(session) {
            return finish_session(session);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn collect_output(session: &mut ExecSession, exit_code: Option<i32>) -> Result<ExecOutput, String> {
    if !readers_finished(session) {
        return Err("process pipe readers are still active".into());
    }
    if let Some(handle) = session.stdout_thread.take() {
        handle.join().map_err(|_| "process stdout reader failed")?;
    }
    if let Some(handle) = session.stderr_thread.take() {
        handle.join().map_err(|_| "process stderr reader failed")?;
    }
    Ok(ExecOutput {
        process_id: session.process_id.clone(),
        stdout: String::from_utf8_lossy(&session.stdout.lock()).into_owned(),
        stderr: String::from_utf8_lossy(&session.stderr.lock()).into_owned(),
        exit_code,
    })
}

fn push_lifecycle(ctx: &ToolContext, notice: ProcessLifecycle) {
    if let Some(queue) = &ctx.process_lifecycle {
        queue.lock().push(notice);
    }
}

pub(crate) fn exec_tool(ctx: Arc<ToolContext>, args: String) -> ToolFuture {
    Box::pin(async move {
        tokio::task::spawn_blocking(move || execute_exec(ctx, args))
            .await
            .unwrap_or_else(|e| ToolResult::err("exec", format!("exec task failed: {e}")))
    })
}

fn execute_exec(ctx: Arc<ToolContext>, args: String) -> ToolResult {
    let Some(registry) = ctx.exec.clone() else {
        return ToolResult::err("exec", "exec registry is not enabled");
    };
    let action = match crate::tools::common::parse_str_field(&args, "action") {
        Some(action) if !action.is_empty() => action,
        _ => return ToolResult::err("exec", "action required"),
    };
    match action.as_str() {
        "spawn" => {
            let Some(program) = crate::tools::common::parse_str_field(&args, "program") else {
                return ToolResult::err("exec", "program required");
            };
            let spawn_args = parse_args(&args);
            let verification = ctx
                .subagent_authority
                .as_ref()
                .and_then(|a| a.verification_workspace.as_ref());
            match registry.spawn_in(
                &program,
                &spawn_args,
                Some(&ctx.workspace_root),
                verification,
            ) {
                Ok(proc) => {
                    push_lifecycle(
                        &ctx,
                        ProcessLifecycle {
                            start: true,
                            process_id: proc.process_id.clone(),
                            program: Some(program),
                            exit_code: None,
                        },
                    );
                    ToolResult::ok(
                        "exec",
                        serde_json::json!({"process_id": proc.process_id}).to_string(),
                    )
                }
                Err(e) => ToolResult::err("exec", e),
            }
        }
        "stdin" => {
            let Some(process_id) = crate::tools::common::parse_str_field(&args, "process_id")
            else {
                return ToolResult::err("exec", "process_id required");
            };
            let data = crate::tools::common::parse_str_field(&args, "data").unwrap_or_default();
            match registry.write_stdin(&process_id, data.as_bytes()) {
                Ok(n) => ToolResult::ok("exec", serde_json::json!({"bytes": n}).to_string()),
                Err(e) => ToolResult::err("exec", e),
            }
        }
        "wait" | "kill" => {
            let Some(process_id) = crate::tools::common::parse_str_field(&args, "process_id")
            else {
                return ToolResult::err("exec", "process_id required");
            };
            let result = if action == "kill" {
                registry.kill(&process_id)
            } else {
                let secs = crate::tools::common::parse_num_field(&args, "timeout")
                    .unwrap_or(DEFAULT_WAIT_TIMEOUT_SECS)
                    .clamp(1, MAX_WAIT_TIMEOUT_SECS);
                registry.wait_timeout(&process_id, Duration::from_secs(secs))
            };
            match result {
                Ok(output) => {
                    push_lifecycle(
                        &ctx,
                        ProcessLifecycle {
                            start: false,
                            process_id: output.process_id.clone(),
                            program: None,
                            exit_code: output.exit_code,
                        },
                    );
                    ToolResult::ok(
                        "exec",
                        serde_json::to_string(&output).unwrap_or_else(|_| "{}".into()),
                    )
                }
                Err(e) => ToolResult::err("exec", e),
            }
        }
        other => ToolResult::err("exec", format!("unknown action {other}")),
    }
}

fn parse_args(args: &str) -> Vec<String> {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(args) else {
        return Vec::new();
    };
    value
        .get("args")
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn native_group_signal_terminates_owned_child_without_reaping_it() {
        use std::os::unix::process::{CommandExt, ExitStatusExt};
        let mut child = Command::new("sleep")
            .arg("3")
            .process_group(0)
            .spawn()
            .unwrap();
        let group = owned_group(child.id()).unwrap();
        rustix::process::kill_process_group(group, rustix::process::Signal::KILL).unwrap();
        assert_eq!(child.wait().unwrap().signal(), Some(9));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pre_signal_refusal_retains_ownership_and_explicit_retry_can_signal() {
        let registry = Arc::new(ExecRegistry::new());
        let process = registry.spawn("sleep", &["60".into()]).unwrap();
        let control = registry.settlement_control();
        {
            let mut sessions = registry.sessions.lock();
            let session = sessions.get_mut(&process.process_id).unwrap();
            session.group.pid = std::process::id();
        }
        for _ in 0..2 {
            assert!(registry.shutdown().is_err());
            assert!(control.error().is_some());
            assert_eq!(control.signal_count(), 0);
            let mut sessions = registry.sessions.lock();
            assert_eq!(sessions.len(), 1);
            let session = sessions.get_mut(&process.process_id).unwrap();
            assert!(!session.group.signalled);
            assert!(session.child.try_wait().unwrap().is_none());
        }
        {
            let mut sessions = registry.sessions.lock();
            let session = sessions.get_mut(&process.process_id).unwrap();
            session.group.pid = session.child.id();
        }
        registry.shutdown().unwrap();
        assert_eq!(control.signal_count(), 1);
        assert!(registry.sessions.lock().is_empty());
        assert!(control.error().is_none());
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn native_ownership_refuses_unowned_pid() {
        assert!(owned_group(std::process::id()).is_err());
    }

    #[cfg(target_os = "linux")]
    fn assert_process_stopped(pid: u32) {
        match std::fs::read(format!("/proc/{pid}/stat")) {
            Ok(stat) => assert!(
                proc_group_state(pid, &stat).unwrap().1,
                "process still live"
            ),
            Err(e) => assert_eq!(e.kind(), std::io::ErrorKind::NotFound),
        }
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    fn assert_process_stopped(pid: u32) {
        let observed = Command::new("/bin/ps")
            .args(["-p", &pid.to_string(), "-o", "stat="])
            .output()
            .unwrap();
        let state = String::from_utf8_lossy(&observed.stdout);
        assert!(
            state.trim().is_empty() || state.trim().starts_with('Z'),
            "process still executes: {state}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn proc_group_handles_arbitrary_comm_and_live_threads() {
        for (state, threads, stopped) in [("S", 1, false), ("Z", 2, false), ("Z", 1, true)] {
            let mut stat = b"7 (a) Z 1 22\n\xff) ".to_vec();
            stat.extend(format!("{state} 1 42 {}{threads} 0\n", "0 ".repeat(14)).bytes());
            assert_eq!(proc_group_state(7, &stat), Some((42, stopped)));
            assert_eq!(proc_group_state(8, &stat), None);
        }
        assert_eq!(proc_group_state(7, b"7 (truncated) Z 1 42"), None);
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn proc_group_requires_visible_leader_and_complete_scan() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let pid = std::process::id();
        let child = pid + 1;
        std::os::unix::fs::symlink(pid.to_string(), root.join("self")).unwrap();
        fs::create_dir(root.join(pid.to_string())).unwrap();
        let mounts = root.join("self/mounts");
        fs::write(&mounts, "proc /proc proc rw 0 0\n").unwrap();
        let from_ps = |output| inspect_linux_group(root, pid, Duration::from_millis(100), output);
        let inspect = || from_ps(Err(InspectionError::TimedOut));
        let record =
            |n, group, state| format!("{n} (sh) {state} 1 {group} {}1 0\n", "0 ".repeat(14));
        assert!(inspect().is_err());
        fs::write(root.join("self/stat"), record(pid, pid, 'Z')).unwrap();
        assert!(inspect().unwrap());
        // A visible zombie cannot override a live ps result or unrelated helper failure.
        assert!(!from_ps(Ok(format!("{pid} R\n").into_bytes())).unwrap());
        assert!(from_ps(Ok(b"malformed".to_vec())).is_err());
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        assert!(from_ps(Err(denied.into())).is_err());
        let inspector = |command| {
            from_ps(bounded_control_command(
                "/bin/sh",
                &["-c", command],
                Duration::from_secs(2),
            ))
        };
        assert!(inspector("exit 7").unwrap());
        assert!(inspector("kill -KILL $$").unwrap());
        let member = root.join(child.to_string());
        fs::create_dir(&member).unwrap();
        assert!(inspect_proc_group(root, pid, Duration::from_millis(5)).is_err());
        let stat = member.join("stat");
        fs::write(&stat, record(child, pid, 'S')).unwrap();
        assert!(!inspect().unwrap());
        assert!(!inspector("echo '1 Z'; exit 7").unwrap());
        fs::write(&stat, record(child, child, 'R')).unwrap();
        assert!(inspect().unwrap());
        fs::write(&stat, "malformed").unwrap();
        assert!(inspect().is_err());
        fs::write(&stat, record(child, pid, 'Z')).unwrap();
        assert!(inspect().unwrap());
        fs::write(&mounts, "proc /proc proc rw,hidepid=2 0 0\n").unwrap();
        assert!(inspect().is_err());
        assert!(inspector("exit 7").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn shell_exit_wait_settles_inherited_and_redirected_descendants() {
        for redirect in ["", ">/dev/null 2>&1"] {
            let registry = Arc::new(ExecRegistry::new());
            let command = format!("sleep 2 {redirect} & echo $!; exit 0");
            let process = registry.spawn("/bin/sh", &["-c".into(), command]).unwrap();
            let start = Instant::now();
            let output = registry
                .wait_timeout(&process.process_id, Duration::from_millis(20))
                .unwrap();
            let elapsed = start.elapsed();
            let pid = output.stdout.trim().parse::<u32>().unwrap();
            registry.shutdown().unwrap();
            assert_process_stopped(pid);
            assert!(
                elapsed < Duration::from_secs(1),
                "inherited pipe join exceeded wait/cleanup bounds: {elapsed:?}"
            );
            assert!(output.exit_code.is_none());
            assert!(registry.sessions.lock().is_empty());
        }
    }

    #[cfg(all(feature = "providers", any(target_os = "linux", target_os = "macos")))]
    #[tokio::test]
    async fn quality_gate_cleanup_survives_dropping_prompt_during_retry() {
        use crate::agent::{Agent, QualityGateConfig};
        use crate::cassette::{CassetteTurn, ReplayProvider};
        use crate::provider::Message;
        use std::sync::atomic::{AtomicBool, Ordering};

        let dir = tempfile::tempdir().unwrap();
        let mut agent = Agent::new();
        agent.set_workspace_root(dir.path());
        agent.set_provider(Arc::new(ReplayProvider::new(vec![CassetteTurn {
            messages: vec![Message::user("go")],
            response: "finished".into(),
            tool_calls: vec![],
        }])));
        agent.set_quality_gate(QualityGateConfig::new(
            "sleep 15 >/dev/null 2>&1 & echo $$ $! >> runs; exit 0",
        ));
        let control = agent.exec.settlement_control();
        let first = AtomicBool::new(true);
        control.set_inspector(move |_| {
            if first.swap(false, Ordering::SeqCst) {
                Err("gate inspection failed".into())
            } else {
                Err("gate cleanup pending".into())
            }
        });

        tokio::time::timeout(Duration::from_secs(5), async {
            let mut turn = Box::pin(agent.prompt("go"));
            tokio::select! {
                biased;
                result = &mut turn => panic!("gate abandoned cleanup: {result:?}"),
                _ = async {
                    while control.error().as_deref() != Some("gate cleanup pending") {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                } => {}
            }
            drop(turn);
            assert_eq!(
                agent.process_settlement_error().as_deref(),
                Some("gate cleanup pending")
            );
            *control.inspector.lock() = None;
            agent.retry_process_settlement();
            while agent.process_settlement_error().is_some() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("gate cleanup did not settle after dropping the prompt and retrying");

        assert_eq!(control.signal_count(), 1);
        let runs = std::fs::read_to_string(dir.path().join("runs")).unwrap();
        assert_eq!(runs.lines().count(), 1, "cleanup reran the gate");
        let (leader, descendant) = runs.trim().split_once(' ').unwrap();
        let leader = rustix::process::Pid::from_raw(leader.parse().unwrap()).unwrap();
        assert_eq!(child_exited(leader), Err(rustix::io::Errno::CHILD));
        assert_process_stopped(descendant.parse().unwrap());
    }

    #[cfg(all(unix, feature = "script"))]
    #[tokio::test(flavor = "current_thread")]
    async fn script_supervisor_unknown_cleanup_waits_for_explicit_retry() {
        let registry = Arc::new(ExecRegistry::new());
        let control = registry.settlement_control();
        let inspections = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = inspections.clone();
        *control.inspector.lock() = Some(Arc::new(move |_| {
            observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err("injected helper cleanup uncertainty".into())
        }));
        let root = tempfile::tempdir().unwrap();
        let mut ctx = ToolContext::new(root.path());
        // A trusted test executable that never sends hello exercises the real watchdog.
        ctx.script_worker = Some("/bin/sh".into());
        ctx.exec = Some(registry.clone());
        ctx.process_settlement = control.clone();
        let tools = crate::agent::ToolRegistry::new();
        crate::tools::register_builtin_tools(&tools);
        let task = tokio::spawn(async move {
            tools
                .execute(
                    "script",
                    &Arc::new(ctx),
                    r#"{"code":"return 42","timeout_ms":1000}"#,
                )
                .await
                .unwrap()
        });
        tokio::time::timeout(Duration::from_secs(3), async {
            while control.error().is_none() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert!(!task.is_finished());
        assert_eq!(registry.sessions.lock().len(), 1);
        let count = inspections.load(std::sync::atomic::Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(inspections.load(std::sync::atomic::Ordering::SeqCst), count);
        assert_eq!(control.signals.load(std::sync::atomic::Ordering::SeqCst), 1);
        *control.inspector.lock() = None;
        control.retry();
        let result = tokio::time::timeout(Duration::from_secs(3), task)
            .await
            .unwrap()
            .unwrap();
        assert!(
            result.is_error && result.content.contains("timed out"),
            "{}",
            result.content
        );
        assert_eq!(control.signals.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(registry.sessions.lock().is_empty());
    }

    #[cfg(feature = "script")]
    #[tokio::test]
    async fn script_run_drain_does_not_wait_for_another_owner() {
        let registry = ExecRegistry::new();
        let first = registry.reserve_script_for(Some("first"));
        let unrelated = registry.reserve_script_for(Some("other"));
        first.finish();
        tokio::time::timeout(
            Duration::from_millis(50),
            registry.wait_scripts_for(Some("first")),
        )
        .await
        .unwrap();
        assert!(!unrelated.done.load(std::sync::atomic::Ordering::SeqCst));
        unrelated.finish();
        registry.wait_scripts().await;
    }

    #[cfg(all(unix, feature = "script"))]
    #[tokio::test]
    async fn script_protocol_uncertainty_keeps_ownership_and_registry_reusable() {
        let registry = Arc::new(ExecRegistry::new());
        let lease = registry.reserve_script();
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "sleep 30"]);
        command.env_clear();
        let process = registry.spawn_protocol(command).unwrap();
        *registry.settlement.inspector.lock() = Some(Arc::new(|_| {
            Err("injected script inspection failure".into())
        }));
        assert!(registry.terminate_protocol(&process.id).is_err());
        assert_eq!(registry.sessions.lock().len(), 1);
        assert_eq!(
            registry
                .settlement
                .signals
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(10), registry.wait_scripts())
                .await
                .is_err()
        );
        drop(process.stdin);
        drop(process.stdout);
        process
            .done
            .store(true, std::sync::atomic::Ordering::SeqCst);
        *registry.settlement.inspector.lock() = None;
        registry.finish_protocol(&process.id).unwrap();
        assert_eq!(
            registry
                .settlement
                .signals
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        lease.finish();
        registry.wait_scripts().await;
        let ordinary = registry
            .spawn("/bin/sh", &["-c".into(), "exit 0".into()])
            .unwrap();
        registry
            .wait_timeout(&ordinary.process_id, Duration::from_secs(1))
            .unwrap();
        assert!(!registry.closed.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[cfg(unix)]
    #[test]
    fn pipe_cleanup_timeout_retains_unreaped_owner_until_reader_finishes() {
        let registry = Arc::new(ExecRegistry::new());
        let process = registry
            .spawn("/bin/sh", &["-c".into(), "exit 0".into()])
            .unwrap();
        let (release, blocked) = std::sync::mpsc::channel::<()>();
        {
            let mut sessions = registry.sessions.lock();
            let session = sessions.get_mut(&process.process_id).unwrap();
            session.stdout_thread.take().unwrap().join().unwrap();
            session.stdout_thread = Some(std::thread::spawn(move || {
                let _ = blocked.recv_timeout(Duration::from_secs(3));
            }));
        }
        let start = Instant::now();
        let result = registry.wait_timeout(&process.process_id, Duration::from_millis(20));
        let elapsed = start.elapsed();
        let retained = registry.sessions.lock().contains_key(&process.process_id);
        let signal_count = registry.settlement_control().signal_count();
        let _ = release.send(());
        registry.shutdown().unwrap();
        assert!(result.is_err());
        assert!(retained);
        assert!(elapsed < Duration::from_secs(2));
        assert_eq!(
            signal_count, 0,
            "a proved-stopped group must not be signalled while retaining pipe ownership"
        );
        assert!(registry.sessions.lock().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn inspection_commands_time_out_and_unavailable_commands_are_unknown() {
        let start = Instant::now();
        let error =
            bounded_control_command("/bin/sleep", &["10"], Duration::from_millis(20)).unwrap_err();
        assert!(matches!(error, InspectionError::TimedOut));
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(bounded_control_command(
            "/nonexistent-rx4-inspector",
            &[],
            Duration::from_millis(20)
        )
        .is_err());
    }

    #[cfg(unix)]
    #[test]
    fn live_and_kernel_exit_states_are_unsettled_and_zombies_do_not_execute() {
        for state in ["R", "S", "?E", "Zl", "Zsl+"] {
            assert!(!process_group_stopped(42, &format!("42 {state}\n")).unwrap());
        }
        assert!(process_group_stopped(42, "42 Z\n").unwrap());
        assert!(process_group_stopped(42, "43 R\n").unwrap());
        assert!(process_group_stopped(42, "malformed observation").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn uncertain_shutdown_retains_ownership_and_explicit_retry_never_resignals() {
        let registry = Arc::new(ExecRegistry::new());
        registry.spawn("sleep", &["60".into()]).unwrap();
        let control = registry.settlement_control();
        control.set_inspector(|_| Err("fixture ps failure".into()));
        let start = Instant::now();
        assert!(registry.shutdown().is_err());
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(control.error().is_some());
        assert_eq!(registry.sessions.lock().len(), 1);
        assert_eq!(control.signal_count(), 1);
        assert!(registry.spawn("sleep", &["60".into()]).is_err());
        assert!(registry.shutdown().is_err());
        assert_eq!(control.signal_count(), 1);
        control.set_inspector(|_| Ok(true));
        registry.shutdown().unwrap();
        assert!(registry.sessions.lock().is_empty());
        assert_eq!(control.signal_count(), 1);
        assert!(control.error().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn shutdown_terminates_process_descendants_and_joins_pipe_readers() {
        let workspace = tempfile::tempdir().unwrap();
        let marker = workspace.path().join("pids");
        let command = format!(
            "sleep 60 & child=$!; echo $$ $child > '{}'; wait $child",
            marker.display()
        );
        let registry = Arc::new(ExecRegistry::new());
        registry.spawn("bash", &["-c".into(), command]).unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        let pids = loop {
            if let Ok(text) = std::fs::read_to_string(&marker) {
                if let Ok(pids) = text
                    .split_whitespace()
                    .map(str::parse::<u32>)
                    .collect::<Result<Vec<_>, _>>()
                {
                    if pids.len() == 2 {
                        break pids;
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "fixture subprocess did not start"
            );
            std::thread::sleep(Duration::from_millis(5));
        };
        registry.shutdown().unwrap();
        assert!(registry.sessions.lock().is_empty());
        for pid in pids {
            assert_process_stopped(pid);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn exec_resolves_relative_paths_in_the_callers_workspace() {
        let lead = tempfile::tempdir().unwrap();
        let worker = tempfile::tempdir().unwrap();
        std::fs::write(lead.path().join("marker"), "lead").unwrap();
        std::fs::write(worker.path().join("marker"), "worker").unwrap();

        let mut agent = crate::agent::Agent::new();
        agent.set_workspace_root(lead.path());
        let mut ctx = ToolContext::new(worker.path());
        ctx.exec = Some(Arc::clone(&agent.exec));
        let spawned = exec_tool(
            Arc::new(ctx),
            r#"{"action":"spawn","program":"cat","args":["marker"]}"#.into(),
        )
        .await;
        assert!(!spawned.is_error, "{}", spawned.content);
        let child: ExecProcess = serde_json::from_str(&spawned.content).unwrap();
        let direct = agent.spawn_exec("cat", &["marker".into()]).unwrap();
        let child = agent.wait_exec(&child.process_id).unwrap();
        let direct = agent.wait_exec(&direct.process_id).unwrap();
        assert_eq!(
            (child.stdout.as_str(), direct.stdout.as_str()),
            ("worker", "lead")
        );
    }

    #[test]
    fn process_id_and_write_stdin() {
        let registry = Arc::new(ExecRegistry::new());
        let proc = registry.spawn("cat", &[]).expect("spawn cat");
        assert!(!proc.process_id.is_empty());
        let n = registry
            .write_stdin(&proc.process_id, b"hello\n")
            .expect("write");
        assert_eq!(n, 6);
        registry.kill(&proc.process_id).ok();
    }

    #[test]
    fn unknown_process_does_not_silent_pass() {
        let registry = ExecRegistry::new();
        assert!(registry.write_stdin("missing", b"x").is_err());
    }

    #[test]
    fn large_stdout_is_drained_without_deadlock() {
        let registry = Arc::new(ExecRegistry::new());
        let proc = registry
            .spawn("seq", &["1".into(), "20000".into()])
            .expect("spawn seq");
        let output = registry.wait(&proc.process_id).expect("wait");
        assert!(
            output.stdout.lines().count() >= 20_000,
            "stdout was not fully drained: {} lines",
            output.stdout.lines().count()
        );
        assert_eq!(output.exit_code, Some(0));
    }

    #[test]
    fn wait_closes_stdin_so_cat_exits() {
        let registry = Arc::new(ExecRegistry::new());
        let proc = registry.spawn("cat", &[]).expect("spawn cat");
        registry
            .write_stdin(&proc.process_id, b"ok\n")
            .expect("write");
        let output = registry
            .wait_timeout(&proc.process_id, Duration::from_secs(2))
            .expect("wait");
        assert_eq!(output.exit_code, Some(0));
        assert_eq!(output.stdout, "ok\n");
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn wait_survives_inspector_unavailability_while_the_child_runs() {
        let registry = Arc::new(ExecRegistry::new());
        let workspace = tempfile::tempdir().unwrap();
        let done = workspace.path().join("done");
        let command = format!(
            "exec >/dev/null 2>&1; sleep 0.2; touch '{}'; exit 7",
            done.display()
        );
        registry.settlement.set_inspector(move |pid| {
            if !done.exists() {
                return Err("process inspection command timed out".into());
            }
            inspect_process_group(pid, Duration::from_millis(500))
        });
        let process = registry.spawn("/bin/sh", &["-c".into(), command]).unwrap();
        let result = registry.wait_timeout(&process.process_id, Duration::from_secs(3));
        *registry.settlement.inspector.lock() = None;
        registry.shutdown().unwrap();
        assert_eq!(result.unwrap().exit_code, Some(7));
    }

    #[cfg(unix)]
    #[test]
    fn retrying_an_exec_clears_only_its_own_settlement_error() {
        let agent = crate::agent::Agent::new();
        let first = agent
            .spawn_exec("/bin/sh", &["-c".into(), "exit 7".into()])
            .unwrap();
        let second = agent.spawn_exec("sleep", &["60".into()]).unwrap();
        let control = agent.exec.settlement_control();
        control.set_inspector(|pid| Err(format!("inspection unavailable for {pid}")));
        let first_error = agent.wait_exec(&first.process_id).unwrap_err();
        agent.kill_exec(&second.process_id).unwrap_err();
        *control.inspector.lock() = None;

        agent.kill_exec(&second.process_id).unwrap();
        let pending = agent.process_settlement_error();
        let output = agent.wait_exec(&first.process_id).unwrap();
        assert_eq!(output.exit_code, Some(7));
        assert_eq!(
            (pending, agent.process_settlement_error()),
            (Some(first_error), None)
        );
    }

    #[test]
    fn wait_kills_stuck_child_instead_of_hanging() {
        let registry = Arc::new(ExecRegistry::new());
        let proc = registry
            .spawn("sleep", &["30".into()])
            .expect("spawn sleep");
        let started = Instant::now();
        let output = registry
            .wait_timeout(&proc.process_id, Duration::from_millis(200))
            .expect("wait timeout");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "wait hung for {:?}",
            started.elapsed()
        );
        assert!(output.exit_code.is_none());
        assert!(output.stderr.contains("timed out"));
    }
}
