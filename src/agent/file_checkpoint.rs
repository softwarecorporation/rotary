//! Process-local file history, independent of git's index and session messages.
//! Only successful builtin writes participate. A prompt guard seals even on
//! cancellation, so a retained tool context cannot append to a later prompt.

use super::{Agent, ToolContext};
use parking_lot::Mutex;
use rustix::fs::{openat, renameat_with, unlinkat, AtFlags, Mode, OFlags, RenameFlags};
use std::collections::BTreeMap;
use std::fs::{File, Permissions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

const MAX_FILE: usize = 1024 * 1024;

tokio::task_local! {
    pub(super) static CURRENT: Option<Turn>;
}

#[derive(Clone, PartialEq, Eq)]
struct Image {
    text: Arc<str>,
    mode: u32,
    owner: (u32, u32),
}

enum Observation {
    Excluded,
    Eligible(Option<Image>),
}

struct Change {
    from: Option<Image>,
    to: Option<Image>,
}

type Changes = BTreeMap<PathBuf, Change>;

#[derive(Default)]
struct History {
    turns: Vec<Changes>,
    cursor: usize,
}

struct Workspace {
    path: PathBuf,
    directory: File,
    retained: Mutex<Vec<PathBuf>>,
    remove_backup: fn(&File, &Path, AtFlags) -> rustix::io::Result<()>,
}

impl Workspace {
    fn check(&self) -> io::Result<()> {
        let pinned = self.directory.metadata()?;
        let current = self.path.symlink_metadata()?;
        if pinned.dev() != current.dev() || pinned.ino() != current.ino() {
            return Err(conflict(&self.path));
        }
        Ok(())
    }
}

pub(super) struct Journal {
    root: Arc<Workspace>,
    history: Arc<Mutex<History>>,
    pub(super) active: Option<Turn>,
}

#[derive(Clone)]
pub(super) struct Turn {
    root: Arc<Workspace>,
    pending: Arc<Mutex<Option<Changes>>>,
}

pub(super) struct Guard {
    turn: Turn,
    history: Arc<Mutex<History>>,
}

impl Journal {
    pub(super) fn begin(&mut self) -> Guard {
        let turn = Turn {
            root: self.root.clone(),
            pending: Arc::new(Mutex::new(Some(Changes::new()))),
        };
        self.active = Some(turn.clone());
        Guard {
            turn,
            history: self.history.clone(),
        }
    }

    pub(super) fn clear(&self) {
        *self.history.lock() = History::default();
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let Some(mut changes) = self.turn.pending.lock().take() else {
            return;
        };
        changes.retain(|_, c| c.from != c.to);
        if !changes.is_empty() {
            let mut history = self.history.lock();
            let cursor = history.cursor;
            history.turns.truncate(cursor);
            history.turns.push(changes);
            history.cursor += 1;
        }
    }
}

fn conflict(path: &Path) -> io::Error {
    io::Error::other(format!("file checkpoint conflict: {}", path.display()))
}

impl Agent {
    /// Start a fresh in-memory journal for this workspace. Requires Git ignore
    /// checks; unknown eligibility, hidden paths, binary, large or potentially
    /// sensitive files are excluded. Secret detection is heuristic. No shell,
    /// MCP, independent subagent, or arbitrary external changes are recorded.
    pub fn enable_file_checkpoints(&mut self) -> io::Result<()> {
        let root = self.workspace_root.canonicalize()?;
        if !git_visible(&root, Path::new(".")) {
            return Err(io::Error::other("file checkpoints require a Git worktree"));
        }
        self.checkpoints = Some(Journal {
            root: Arc::new(Workspace {
                directory: File::from(rustix::fs::open(
                    &root,
                    OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                    Mode::empty(),
                )?),
                path: root,
                retained: Mutex::default(),
                remove_backup: |dir, name, flags| unlinkat(dir, name, flags),
            }),
            history: Default::default(),
            active: None,
        });
        Ok(())
    }

    /// Drain absolute paths of backups retained after a committed change or
    /// a conflicting rollback. Inspect these before deleting them.
    pub fn take_file_checkpoint_backups(&self) -> Vec<PathBuf> {
        self.checkpoints
            .as_ref()
            .map_or_else(Vec::new, |j| std::mem::take(&mut *j.root.retained.lock()))
    }

    /// Return (undoable, redoable) counts of prompts with eligible changes.
    pub fn file_checkpoint_counts(&self) -> (usize, usize) {
        self.checkpoints.as_ref().map_or((0, 0), |j| {
            let h = j.history.lock();
            (h.cursor, h.turns.len() - h.cursor)
        })
    }

    /// Check for conflicts and list affected workspace-relative paths, without writing.
    pub fn preview_undo(&self, n: usize) -> io::Result<Vec<PathBuf>> {
        self.restore_files(n, false, false)
    }

    /// Check the next `n` redo checkpoints without writing.
    pub fn preview_redo(&self, n: usize) -> io::Result<Vec<PathBuf>> {
        self.restore_files(n, true, false)
    }

    /// Undo `n` file-changing prompts. Does not alter messages or Git's index.
    pub fn undo(&mut self, n: usize) -> io::Result<Vec<PathBuf>> {
        self.restore_files(n, false, true)
    }

    /// Reapply `n` undone file-changing prompts.
    pub fn redo(&mut self, n: usize) -> io::Result<Vec<PathBuf>> {
        self.restore_files(n, true, true)
    }

    fn restore_files(&self, n: usize, redo: bool, apply: bool) -> io::Result<Vec<PathBuf>> {
        let journal = self
            .checkpoints
            .as_ref()
            .ok_or_else(|| io::Error::other("file checkpoints disabled"))?;
        let root = &journal.root.path;
        if self.workspace_root.canonicalize()? != *root {
            return Err(conflict(root));
        }
        let mut history = journal.history.lock();
        let mut cursor = history.cursor;
        let mut plan = Changes::new();
        if n == 0
            || n > if redo {
                history.turns.len() - cursor
            } else {
                cursor
            }
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid checkpoint count",
            ));
        }
        for _ in 0..n {
            let index = if redo { cursor } else { cursor - 1 };
            cursor = if redo { cursor + 1 } else { cursor - 1 };
            for (path, change) in &history.turns[index] {
                let (from, to) = if redo {
                    (&change.from, &change.to)
                } else {
                    (&change.to, &change.from)
                };
                if let Some(prior) = plan.get_mut(path) {
                    // Never jump over an intervening edit between two prompts.
                    if &prior.to != from {
                        return Err(conflict(path));
                    }
                    prior.to = to.clone();
                } else {
                    plan.insert(
                        path.clone(),
                        Change {
                            from: from.clone(),
                            to: to.clone(),
                        },
                    );
                }
            }
        }
        for (path, change) in &plan {
            let full = root.join(path);
            if !self.write_paths.allows(root, &path.to_string_lossy())
                || self
                    .worktree_claim
                    .as_ref()
                    .is_some_and(|c| !c.allows(&full))
                || self
                    .sandbox
                    .as_ref()
                    .is_some_and(|s| s.validate_path(&full, true).is_err())
                || !git_visible(root, path)
                || Target::open(&journal.root, path)?.read()? != change.from
            {
                return Err(conflict(path));
            }
        }
        plan.retain(|_, c| c.from != c.to);
        if apply {
            if !plan.is_empty() {
                self.clear_reads();
                self.invalidate_verification("file restore");
            }
            let mut applied: Vec<(&Path, &Change)> = Vec::new();
            if !plan.is_empty() {
                self.tool_cache.invalidate_all();
            }
            for (path, change) in &plan {
                if let Err(error) = replace(&journal.root, path, &change.from, &change.to) {
                    let mut partial = false;
                    for (p, c) in applied.into_iter().rev() {
                        partial |= replace(&journal.root, p, &c.to, &c.from).is_err();
                    }
                    if partial {
                        return Err(io::Error::other(format!("{error}; rollback incomplete")));
                    }
                    return Err(error);
                }
                applied.push((path.as_path(), change));
            }
            history.cursor = cursor;
        }
        Ok(plan.into_keys().collect())
    }
}

fn git_visible(root: &Path, path: &Path) -> bool {
    Command::new("git")
        .current_dir(root)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .args(["check-ignore", "--no-index", "-q", "--"])
        .arg(path)
        .output()
        .is_ok_and(|out| out.status.code() == Some(1))
}

fn eligible(path: &Path) -> bool {
    path.components().all(|part| {
        let Component::Normal(name) = part else {
            return false;
        };
        let Some(name) = name.to_str() else {
            return false;
        };
        let name = name.to_ascii_lowercase();
        !name.starts_with('.')
            && !name.contains(char::is_control)
            && !crate::secrets::is_sensitive_env_var(&name)
            && ![
                "passwd",
                "auth",
                "cookie",
                "id_rsa",
                "id_ed25519",
                "id_ecdsa",
                "private",
                ".env",
                ".pem",
                ".p12",
                ".pfx",
                ".jks",
                ".kdbx",
            ]
            .iter()
            .any(|part| name.contains(part))
            && !matches!(
                name.as_str(),
                "target" | "node_modules" | "dist" | "build" | "vendor" | "env"
            )
    })
}

fn safe_text(text: &str) -> bool {
    if text.len() > MAX_FILE || text.contains('\0') {
        return false;
    }
    let lower = text.to_ascii_lowercase();
    ![
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "api-key",
        "authorization",
        "credential",
        "private key",
        "bearer ",
        "akia",
        "github_pat_",
        "xoxb-",
    ]
    .iter()
    .any(|term| lower.contains(term))
        && crate::secrets::Redactor::new()
            .find_secrets(text)
            .is_empty()
}

impl ToolContext {
    pub(crate) fn checkpoint_write(
        &self,
        requested: &str,
        full: &Path,
        source: Option<&str>,
        next: &str,
    ) -> Option<io::Result<()>> {
        let turn = CURRENT.try_with(Clone::clone).ok()??;
        let path = full.strip_prefix(&turn.root.path).ok()?;
        let requested = Path::new(requested);
        let relative = if requested.is_absolute() {
            requested
                .strip_prefix(&turn.root.path)
                .or_else(|_| requested.strip_prefix(&self.workspace_root))
                .ok()
        } else {
            Some(requested)
        };
        if !eligible(path) {
            return None;
        }
        // An alias cannot be recorded, but may rewrite a pending canonical target.
        let direct = relative.is_some_and(|p| p.strip_prefix(".").unwrap_or(p) == path);
        let safe = direct && safe_text(next);
        let mut lock = turn.pending.lock();
        let Some(changes) = lock.as_mut() else {
            return Some(Err(conflict(path)));
        };
        let record = safe && git_visible(&turn.root.path, path);
        if !record && !changes.contains_key(path) {
            return None;
        }
        let target = match Target::open(&turn.root, path) {
            Ok(target) => target,
            Err(e) => return Some(Err(e)),
        };
        let before = match target.observe() {
            Ok(Observation::Eligible(before)) => before,
            Ok(Observation::Excluded) if !changes.contains_key(path) => return None,
            Ok(Observation::Excluded) => return Some(Err(conflict(path))),
            Err(e) => return Some(Err(e)),
        };
        if source.is_some_and(|src| before.as_ref().is_none_or(|i| &*i.text != src))
            || changes.get(path).is_some_and(|c| c.to != before)
        {
            return Some(Err(conflict(path)));
        }
        if before.as_ref().is_some_and(|i| !safe_text(&i.text)) {
            return None;
        }
        if source.is_none() {
            if let (Some(reads), Some(image)) = (super::reads::current(), &before) {
                if let Err(error) = reads.check_overwrite(full, image.text.as_bytes()) {
                    return Some(Err(error));
                }
            }
        }
        let after = Some(Image {
            text: next.into(),
            mode: before.as_ref().map_or(0o600, |i| i.mode),
            owner: target.owner,
        });
        if before == after {
            // Even an unchanged rewrite can now be ignored by Git.
            if !record {
                changes.remove(path);
            }
            return Some(Ok(()));
        }
        Some(replace(&turn.root, path, &before, &after).map(|()| {
            if !record {
                changes.remove(path);
                return;
            }
            changes
                .entry(path.to_owned())
                .or_insert(Change {
                    from: before,
                    to: None,
                })
                .to = after;
        }))
    }
}

// Anchor each operation to a directory descriptor. No symlink traversal, no
// truncation, and never rename over a file placed by a racing editor.
struct Target<'a> {
    dir: File,
    name: &'a Path,
    full: PathBuf,
    owner: (u32, u32),
}

impl<'a> Target<'a> {
    fn open(root: &Workspace, path: &'a Path) -> io::Result<Self> {
        root.check()?;
        let flags = OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let mut dir = root.directory.try_clone()?;
        for component in path.parent().ok_or_else(|| conflict(path))?.iter() {
            dir = File::from(openat(&dir, component, flags, Mode::empty())?);
            if rustix::fs::statat(&dir, ".git", AtFlags::SYMLINK_NOFOLLOW).err()
                != Some(rustix::io::Errno::NOENT)
            {
                return Err(conflict(path));
            }
        }
        let parent = dir.metadata()?;
        let gid = if cfg!(target_os = "macos") || parent.mode() & 0o2000 != 0 {
            parent.gid()
        } else {
            rustix::process::getegid().as_raw()
        };
        Ok(Self {
            dir,
            name: Path::new(path.file_name().ok_or_else(|| conflict(path))?),
            full: root.path.join(path),
            owner: (rustix::process::geteuid().as_raw(), gid),
        })
    }

    fn read(&self) -> io::Result<Option<Image>> {
        match self.observe()? {
            Observation::Eligible(image) => Ok(image),
            Observation::Excluded => Err(conflict(&self.full)),
        }
    }

    fn observe(&self) -> io::Result<Observation> {
        // A directory rename must not bypass the file's write permissions.
        let flags = OFlags::RDWR | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC;
        let file = match openat(&self.dir, self.name, flags, Mode::empty()) {
            Ok(fd) => File::from(fd),
            Err(rustix::io::Errno::NOENT) => return Ok(Observation::Eligible(None)),
            Err(e) => return Err(e.into()),
        };
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(conflict(self.name));
        }
        if meta.nlink() != 1
            || meta.len() > MAX_FILE as u64
            || meta.mode() & 0o7000 != 0
            || (meta.uid(), meta.gid()) != self.owner
            || !plain_metadata(&file, &self.full)?
        {
            return Ok(Observation::Excluded);
        }
        let mut bytes = Vec::new();
        file.take(MAX_FILE as u64 + 1).read_to_end(&mut bytes)?;
        if bytes.len() != meta.len() as usize {
            return Err(conflict(self.name));
        }
        let Ok(text) = String::from_utf8(bytes) else {
            return Ok(Observation::Excluded);
        };
        Ok(Observation::Eligible(Some(Image {
            text: text.into(),
            mode: meta.mode() & 0o777,
            owner: self.owner,
        })))
    }
}

// Linux exposes POSIX ACLs as xattrs. Darwin stores ACLs separately, so
// check the inode and reject any ACL entries or flags reported by system ls.
#[cfg(target_os = "linux")]
fn plain_metadata(file: &File, _: &Path) -> io::Result<bool> {
    Ok(rustix::fs::flistxattr_query(file)? == 0)
}

#[cfg(target_os = "macos")]
fn plain_metadata(file: &File, path: &Path) -> io::Result<bool> {
    let mut attrs = [0; 1024];
    let Ok(len) = rustix::fs::flistxattr(file, &mut attrs[..]) else {
        return Ok(false);
    };
    if attrs[..len]
        .split(|b| *b == 0)
        .any(|attr| !attr.is_empty() && attr != b"com.apple.provenance")
    {
        return Ok(false);
    }
    let output = Command::new("/bin/ls")
        .env_clear()
        .env("LC_ALL", "C")
        .arg("-ldienO")
        .arg(path)
        .output()?;
    let listing = String::from_utf8_lossy(&output.stdout);
    let mut fields = listing.split_ascii_whitespace();
    Ok(output.status.success()
        && output.stderr.is_empty()
        && listing.lines().count() == 1
        && fields.next().and_then(|n| n.parse::<u64>().ok()) == Some(file.metadata()?.ino())
        && fields.nth(4) == Some("-"))
}

fn replace(
    root: &Workspace,
    path: &Path,
    from: &Option<Image>,
    to: &Option<Image>,
) -> io::Result<()> {
    let target = Target::open(root, path)?;
    if target.read()? != *from {
        return Err(conflict(path));
    }
    let dir = &target.dir;
    let move_new = |a: &Path, b: &Path| renameat_with(dir, a, dir, b, RenameFlags::NOREPLACE);
    let backup = PathBuf::from(format!(".rx4-{}", uuid::Uuid::new_v4()));
    let staged = PathBuf::from(format!(".rx4-{}", uuid::Uuid::new_v4()));
    if let Some(image) = to {
        let flags = OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::CLOEXEC;
        let mut file = File::from(openat(dir, &staged, flags, Mode::from_raw_mode(0o600))?);
        let prepare = (|| -> io::Result<()> {
            let meta = file.metadata()?;
            if (meta.uid(), meta.gid()) != image.owner
                || !plain_metadata(&file, &target.full.with_file_name(&staged))?
            {
                return Err(conflict(path));
            }
            file.write_all(image.text.as_bytes())?;
            file.set_permissions(Permissions::from_mode(image.mode))
        })();
        if let Err(e) = prepare {
            let _ = unlinkat(dir, &staged, AtFlags::empty());
            return Err(e);
        }
    }
    let mut moved = false;
    let result = (|| -> io::Result<()> {
        if from.is_some() {
            move_new(target.name, &backup)?;
            moved = true;
            let old = Target {
                dir: dir.try_clone()?,
                name: &backup,
                full: target.full.with_file_name(&backup),
                owner: target.owner,
            };
            if old.read()? != *from {
                return Err(conflict(path));
            }
        }
        if to.is_some() {
            move_new(&staged, target.name)?;
        }
        Ok(())
    })();
    if result.is_err() {
        if to.is_some() {
            let _ = unlinkat(dir, &staged, AtFlags::empty());
        }
        if moved && move_new(&backup, target.name).is_err() {
            let backup = target.full.with_file_name(&backup);
            root.retained.lock().push(backup.clone());
            return Err(io::Error::other(format!(
                "conflict at {}; original retained as {}",
                path.display(),
                backup.display()
            )));
        }
    } else if moved {
        // The new state is already visible. Cleanup cannot change commit
        // status: the caller must journal this write and include it in rollback.
        if let Err(error) = (root.remove_backup)(dir, &backup, AtFlags::empty()) {
            let backup = target.full.with_file_name(&backup);
            tracing::warn!(path = %backup.display(), %error, "file checkpoint backup retained");
            root.retained.lock().push(backup);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;

    fn setup() -> (tempfile::TempDir, Agent) {
        let dir = tempfile::tempdir().unwrap();
        assert!(Command::new("git")
            .args(["init", "-q"])
            .current_dir(dir.path())
            .status()
            .unwrap()
            .success());
        let mut agent = Agent::new();
        agent.set_workspace_root(dir.path());
        let tools = crate::agent::ToolRegistry::new();
        crate::tools::register_builtin_tools(&tools);
        agent.set_tools(tools);
        agent.set_policy(crate::permissions::Policy::full_access());
        agent.enable_file_checkpoints().unwrap();
        (dir, agent)
    }

    async fn write_turn(agent: &mut Agent, files: &[(&str, &str)]) {
        let _guard = agent.checkpoints.as_mut().unwrap().begin();
        let ctx = Arc::new(agent.tool_context());
        let calls: Vec<_> = files
            .iter()
            .enumerate()
            .map(|(id, (path, content))| crate::agent::ToolCall {
                id: id.to_string(),
                name: "write".into(),
                arguments: serde_json::json!({"path":path,"content":content}).to_string(),
            })
            .collect();
        for result in agent.execute_tools_sync(&calls, &ctx, None).await {
            assert!(!result.is_error, "{}", result.content);
        }
    }

    #[tokio::test]
    async fn restoring_files_invalidates_cached_listings() {
        let (_dir, mut agent) = setup();
        write_turn(&mut agent, &[("created.txt", "text")]).await;
        let ctx = Arc::new(agent.tool_context());
        let call = crate::agent::ToolCall {
            id: "list".into(),
            name: "ls".into(),
            arguments: r#"{"path":"."}"#.into(),
        };
        let listed = async |agent: &Agent| {
            let (_, result) = agent.execute_single_tool(&call, &ctx).await;
            assert!(!result.is_error, "{}", result.content);
            result.content.contains("created.txt")
        };
        assert!(listed(&agent).await);
        agent.undo(1).unwrap();
        assert!(!listed(&agent).await);
        agent.redo(1).unwrap();
        assert!(listed(&agent).await);
    }

    #[tokio::test]
    async fn retained_backups_do_not_lose_committed_writes_or_cursor_updates() {
        let (dir, mut agent) = setup();
        let workspace = Arc::get_mut(&mut agent.checkpoints.as_mut().unwrap().root).unwrap();
        workspace.remove_backup = |_, _, _| Err(rustix::io::Errno::ACCESS);
        let file = dir.path().join("file");
        fs::write(&file, "original").unwrap();
        write_turn(&mut agent, &[("./file", "modified")]).await;
        assert_eq!(agent.preview_undo(1).unwrap(), [Path::new("file")]);
        agent.undo(1).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "original");
        assert_eq!(agent.file_checkpoint_counts(), (0, 1));
        let backups = agent.take_file_checkpoint_backups();
        assert_eq!(backups.len(), 2);
        assert!(backups.iter().all(|path| path.is_absolute()));
        assert_eq!(fs::read_to_string(&backups[0]).unwrap(), "original");
        assert_eq!(fs::read_to_string(&backups[1]).unwrap(), "modified");
        assert!(agent.take_file_checkpoint_backups().is_empty());
    }

    #[tokio::test]
    async fn newly_ignored_rewrite_leaves_only_unrelated_files_undoable() {
        for next in ["rewritten", "original"] {
            let (dir, mut agent) = setup();
            write_turn(
                &mut agent,
                &[
                    ("a", "original"),
                    ("b", "other"),
                    (".gitignore", "a\n"),
                    ("a", next),
                ],
            )
            .await;
            assert_eq!(agent.undo(1).unwrap(), [Path::new("b")]);
            assert!(!dir.path().join("b").exists());
            assert_eq!(fs::read_to_string(dir.path().join("a")).unwrap(), next);
            assert_eq!(agent.redo(1).unwrap(), [Path::new("b")]);
        }
    }

    #[tokio::test]
    async fn alias_rewrite_leaves_only_unrelated_files_undoable() {
        let (dir, mut agent) = setup();
        symlink("a", dir.path().join("alias")).unwrap();
        write_turn(
            &mut agent,
            &[("a", "original"), ("b", "other"), ("alias", "rewritten")],
        )
        .await;
        assert_eq!(agent.undo(1).unwrap(), [Path::new("b")]);
        assert!(!dir.path().join("b").exists());
        assert_eq!(
            fs::read_to_string(dir.path().join("a")).unwrap(),
            "rewritten"
        );
        assert_eq!(agent.redo(1).unwrap(), [Path::new("b")]);
        assert_eq!(
            fs::read_to_string(dir.path().join("alias")).unwrap(),
            "rewritten"
        );
    }

    #[tokio::test]
    async fn excluded_rewrite_leaves_only_unrelated_files_undoable() {
        let (dir, mut agent) = setup();
        write_turn(
            &mut agent,
            &[("a", "safe"), ("b", "keep"), ("a", "token: example")],
        )
        .await;
        assert_eq!(agent.undo(1).unwrap(), [Path::new("b")]);
        assert!(!dir.path().join("b").exists());
        assert_eq!(agent.redo(1).unwrap(), [Path::new("b")]);
        assert_eq!(
            fs::read_to_string(dir.path().join("a")).unwrap(),
            "token: example"
        );
    }

    #[tokio::test]
    async fn excluded_files_use_normal_writes_but_cannot_be_restored_over() {
        let (dir, mut agent) = setup();
        let root = dir.path();
        fs::write(root.join("large"), vec![b'a'; MAX_FILE + 1]).unwrap();
        fs::write(root.join("binary"), [0xff]).unwrap();
        fs::write(root.join("linked"), "old").unwrap();
        fs::hard_link(root.join("linked"), root.join("alias")).unwrap();
        write_turn(
            &mut agent,
            &[("large", "ok"), ("binary", "ok"), ("linked", "ok")],
        )
        .await;
        for name in ["large", "binary", "linked", "alias"] {
            assert_eq!(fs::read_to_string(root.join(name)).unwrap(), "ok");
        }
        assert_eq!(agent.file_checkpoint_counts(), (0, 0));
        write_turn(&mut agent, &[("binary", "now eligible")]).await;
        fs::write(root.join("binary"), [0xff]).unwrap();
        assert!(agent.undo(1).is_err());
        assert_eq!(fs::read(root.join("binary")).unwrap(), [0xff]);
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn acl_is_preserved_on_write_and_blocks_restore() {
        let (dir, mut agent) = setup();
        let file = dir.path().join("file");
        write_turn(&mut agent, &[("file", "created")]).await;
        assert!(Command::new("/bin/chmod")
            .args(["+a", "everyone allow read"])
            .arg(&file)
            .status()
            .unwrap()
            .success());
        assert!(agent.undo(1).is_err());
        let ino = file.metadata().unwrap().ino();
        write_turn(&mut agent, &[("file", "ordinary")]).await;
        assert_eq!(file.metadata().unwrap().ino(), ino);
        assert_eq!(agent.file_checkpoint_counts(), (1, 0));
        assert_eq!(fs::read_to_string(file).unwrap(), "ordinary");
    }

    #[tokio::test]
    async fn grouped_writes_preserve_dirty_files_and_branch_after_undo() {
        let (dir, mut agent) = setup();
        let a = dir.path().join("a");
        let b = dir.path().join("src/b");
        fs::write(&a, "dirty\r\n").unwrap();
        fs::set_permissions(&a, Permissions::from_mode(0o755)).unwrap();
        write_turn(&mut agent, &[("a", "one"), ("a", "two"), ("src/b", "new")]).await;
        write_turn(&mut agent, &[("a", "three")]).await;
        fs::write(dir.path().join("other"), "mine").unwrap();
        assert_eq!(agent.file_checkpoint_counts(), (2, 0));
        assert!(agent.undo(0).is_err());
        assert!(agent.undo(3).is_err());
        let preview = agent.preview_undo(2).unwrap();
        assert_eq!(preview, [Path::new("a"), Path::new("src/b")]);
        assert_eq!(fs::read_to_string(&a).unwrap(), "three");
        assert_eq!(agent.undo(2).unwrap(), preview);
        assert_eq!(fs::read_to_string(&a).unwrap(), "dirty\r\n");
        assert_eq!(fs::metadata(&a).unwrap().mode() & 0o777, 0o755);
        assert!(!b.exists());
        assert_eq!(
            fs::read_to_string(dir.path().join("other")).unwrap(),
            "mine"
        );
        assert_eq!(agent.preview_redo(2).unwrap(), preview);
        agent.redo(2).unwrap();
        assert_eq!(fs::read_to_string(&a).unwrap(), "three");
        assert_eq!(fs::read_to_string(&b).unwrap(), "new");
        agent.undo(1).unwrap();
        write_turn(&mut agent, &[("a", "branch")]).await;
        assert!(agent.redo(1).is_err());
        agent.clear_messages();
        assert_eq!(agent.file_checkpoint_counts(), (0, 0));
    }

    #[tokio::test]
    async fn conflicts_preflight_every_file_and_every_boundary() {
        let (dir, mut agent) = setup();
        write_turn(&mut agent, &[("a", "one"), ("b", "two")]).await;
        let b = dir.path().join("b");
        fs::write(&b, "mine").unwrap();
        assert!(agent.undo(1).is_err());
        assert!(dir.path().join("a").exists());
        write_turn(&mut agent, &[("b", "three")]).await;
        assert!(agent.undo(2).is_err());
        assert_eq!(fs::read_to_string(&b).unwrap(), "three");
        agent.undo(1).unwrap();
        assert_eq!(fs::read_to_string(&b).unwrap(), "mine");
        fs::write(&b, "mine again").unwrap();
        assert!(agent.redo(1).is_err());
        assert_eq!(agent.file_checkpoint_counts(), (1, 1));
    }

    #[tokio::test]
    async fn stale_edits_and_late_contexts_cannot_overwrite_user_changes() {
        let (dir, mut agent) = setup();
        let guard = agent.checkpoints.as_mut().unwrap().begin();
        let ctx = agent.tool_context();
        let file = dir.path().canonicalize().unwrap().join("file");
        fs::write(&file, "mine").unwrap();
        CURRENT
            .scope(Some(guard.turn.clone()), async {
                assert!(ctx
                    .checkpoint_write("file", &file, Some("stale"), "next")
                    .unwrap()
                    .is_err());
                drop(guard);
                assert!(ctx
                    .checkpoint_write("file", &file, None, "late")
                    .unwrap()
                    .is_err());
            })
            .await;
        assert!(ctx
            .checkpoint_write("file", &file, None, "outside")
            .is_none());
        assert_eq!(fs::read_to_string(file).unwrap(), "mine");
        assert_eq!(agent.file_checkpoint_counts(), (0, 0));
    }

    #[tokio::test]
    async fn excludes_sensitive_ignored_and_linked_paths_and_rechecks_on_restore() {
        let (dir, mut agent) = setup();
        let root = dir.path();
        fs::write(root.join(".gitignore"), "ignored/\n").unwrap();
        fs::write(root.join("old"), "password = example").unwrap();
        fs::write(root.join("real"), "before").unwrap();
        symlink("real", root.join("alias")).unwrap();
        write_turn(
            &mut agent,
            &[
                (".env", "value"),
                ("ignored/file", "value"),
                ("old", "safe"),
                ("new", "token: example"),
                ("cert.pem", "value"),
                ("alias", "value"),
            ],
        )
        .await;
        assert_eq!(agent.file_checkpoint_counts(), (0, 0));
        write_turn(&mut agent, &[("src/file", "after")]).await;
        fs::write(root.join(".gitignore"), "src/\n").unwrap();
        assert!(agent.undo(1).is_err());
        fs::remove_file(root.join(".gitignore")).unwrap();
        fs::rename(root.join("src"), root.join("elsewhere")).unwrap();
        symlink("elsewhere", root.join("src")).unwrap();
        assert!(agent.undo(1).is_err());
        assert_eq!(
            fs::read_to_string(root.join("elsewhere/file")).unwrap(),
            "after"
        );
    }
}
