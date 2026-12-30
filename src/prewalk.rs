//! Prewalk / plan-yolo: investigate on the big model, apply on smol.
//!
//! Hosts enable the capability. The first real write switches one-way to the
//! smol/apply model. Reads never switch. There is no switch-back mid-session.
//!
//! Environment (hosts may set these):
//! - `RX4_PREWALK=1` — enable the mode
//! - `RX4_SMOL_MODEL` — apply model id (required to actually switch)
//! - `RX4_INVESTIGATE_MODEL` — plan/investigate model id

use crate::permissions::{is_process_tool, is_write_tool};

/// One-way investigate → apply switch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prewalk {
    enabled: bool,
    investigate_model: String,
    smol_model: Option<String>,
    switched: bool,
}

impl Prewalk {
    pub fn new(investigate_model: impl Into<String>, smol_model: Option<String>) -> Self {
        Self {
            enabled: true,
            investigate_model: investigate_model.into(),
            smol_model,
            switched: false,
        }
    }

    /// Disabled prewalk that still tracks an investigate model.
    pub fn disabled(investigate_model: impl Into<String>) -> Self {
        Self {
            enabled: false,
            investigate_model: investigate_model.into(),
            smol_model: None,
            switched: false,
        }
    }

    /// Read `RX4_PREWALK`, `RX4_SMOL_MODEL`, `RX4_INVESTIGATE_MODEL`.
    pub fn from_env() -> Self {
        let investigate = std::env::var("RX4_INVESTIGATE_MODEL")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "investigate".into());
        let smol = std::env::var("RX4_SMOL_MODEL")
            .ok()
            .filter(|s| !s.is_empty());
        let enabled = matches!(
            std::env::var("RX4_PREWALK").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
        );
        Self {
            enabled,
            investigate_model: investigate,
            smol_model: smol,
            switched: false,
        }
    }

    pub fn enable(&mut self) {
        self.enabled = true;
    }

    pub fn set_smol_model(&mut self, model: impl Into<String>) {
        self.smol_model = Some(model.into());
    }

    pub fn set_investigate_model(&mut self, model: impl Into<String>) {
        if !self.switched {
            self.investigate_model = model.into();
        }
    }

    pub fn current_model(&self) -> &str {
        if self.switched {
            self.smol_model
                .as_deref()
                .unwrap_or(&self.investigate_model)
        } else {
            &self.investigate_model
        }
    }

    pub fn smol_model(&self) -> Option<&str> {
        self.smol_model.as_deref()
    }

    pub fn is_switched(&self) -> bool {
        self.switched
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Record a tool. The first mutating call switches one-way when smol is set.
    /// Returns `true` if this call performed the switch.
    pub fn record_tool(&mut self, name: &str, args: Option<&str>) -> bool {
        if !self.enabled || self.switched {
            return false;
        }
        if !is_mutating_call(name, args) {
            return false;
        }
        match &self.smol_model {
            Some(_) => {
                self.switched = true;
                true
            }
            None => {
                tracing::info!(
                    "prewalk: first write seen but RX4_SMOL_MODEL / smol_model unset; staying on {}",
                    self.investigate_model
                );
                false
            }
        }
    }
}

/// Write tools, hashline apply, and shells that mutate.
pub fn is_mutating_call(name: &str, args: Option<&str>) -> bool {
    // Session-scoped planning metadata is not a workspace write.
    if name == "todo" {
        return false;
    }
    if name == "hashline_edit" || is_write_tool(name) {
        return true;
    }
    if is_process_tool(name) {
        return args.map(shell_mutates).unwrap_or(true);
    }
    matches!(name, "shell" | "exec" | "delete" | "rename" | "move")
}

fn shell_mutates(args: &str) -> bool {
    let owned = extract_command(args);
    let cmd = owned.as_deref().unwrap_or(args);
    let Some(cmd) = simple_shell_list(cmd.trim()) else {
        return true;
    };
    if cmd.is_empty() {
        return false;
    }
    // Mutation markers (redirects, find -delete, pipes) beat the RO whitelist.
    if crate::permissions::has_unsupported_shell_syntax(cmd) {
        return true;
    }
    crate::permissions::shell_segments(cmd)
        .iter()
        .any(|seg| segment_mutates(seg))
}

fn segment_mutates(cmd: &str) -> bool {
    let argv = crate::permissions::shell_argv(cmd);
    let mut args = argv.iter().map(String::as_str);
    let command = args.next().unwrap_or_default();
    if command == "find" {
        while let Some(arg) = args.next() {
            match arg {
                // A pattern or format can itself be named after an action.
                "-name" | "-iname" | "-path" | "-ipath" | "-wholename" | "-iwholename"
                | "-lname" | "-ilname" | "-regex" | "-iregex" | "-printf" | "-newer"
                | "-anewer" | "-cnewer" | "-samefile" | "-files0-from" => {
                    args.next();
                }
                predicate
                    if predicate.strip_prefix("-newer").is_some_and(|xy| {
                        matches!(
                            xy.as_bytes(),
                            [b'a' | b'B' | b'c' | b'm', b'a' | b'B' | b'c' | b'm' | b't']
                        )
                    }) =>
                {
                    args.next();
                }
                "-delete" | "-exec" | "-execdir" | "-ok" | "-okdir" | "-fprint" | "-fprint0"
                | "-fprintf" | "-fls" => return true,
                _ => {}
            }
        }
        return false;
    }
    if command == "git" {
        return match args.next() {
            Some("diff" | "log" | "show") => args
                .take_while(|arg| *arg != "--")
                .any(|arg| arg == "--output" || arg.starts_with("--output=")),
            Some("status" | "blame" | "rev-parse") => false,
            _ => true,
        };
    }
    const RO: &[&str] = &[
        "ls", "cat", "head", "tail", "pwd", "echo", "true", "false", "rg", "grep", "wc", "date",
        "whoami", "which", "type",
    ];
    !RO.contains(&command)
}

// Ignore a trailing comment only at an unquoted word boundary. A newline
// after it can start another command, so keep multi-line input conservative.
fn simple_shell_list(command: &str) -> Option<&str> {
    let mut chars = command.char_indices().peekable();
    let mut quote = None;
    let mut word_start = true;
    while let Some((i, c)) = chars.next() {
        if c == '\\' && quote != Some('\'') {
            chars.next()?;
            word_start = false;
            continue;
        }
        if let Some(delimiter) = quote {
            if c == delimiter {
                quote = None;
            }
            continue;
        }
        match c {
            '\'' | '"' => quote = Some(c),
            '#' if word_start => {
                return (!command[i..].contains('\n')).then(|| command[..i].trim_end());
            }
            // `||` separates commands; only a single `|` starts a pipeline.
            '|' if chars.next_if(|&(_, next)| next == '|').is_some() => {}
            '|' | '(' | ')' => return None,
            _ => {}
        }
        word_start = matches!(c, ' ' | '\t' | ';' | '&' | '|');
    }
    quote.is_none().then_some(command)
}

fn extract_command(args: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(args).ok()?;
    v.get("command")
        .or_else(|| v.get("cmd"))
        .and_then(|x| x.as_str())
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_write_switches_one_way() {
        let mut p = Prewalk::new("big-model", Some("smol-model".into()));
        assert_eq!(p.current_model(), "big-model");
        assert!(!p.record_tool("read", None));
        assert_eq!(p.current_model(), "big-model");
        assert!(p.record_tool("write", Some(r#"{"path":"a"}"#)));
        assert!(p.is_switched());
        assert_eq!(p.current_model(), "smol-model");
        assert!(!p.record_tool("edit", None));
        assert_eq!(p.current_model(), "smol-model");
        assert!(!p.record_tool("read", None));
        assert_eq!(p.current_model(), "smol-model");
    }

    #[test]
    fn reads_do_not_switch() {
        let mut p = Prewalk::new("big", Some("smol".into()));
        assert!(!p.record_tool("read", Some(r#"{"path":"x"}"#)));
        assert!(!p.record_tool("grep", None));
        assert!(!p.record_tool("ls", None));
        assert!(!p.is_switched());
    }

    #[test]
    fn hashline_edit_switches() {
        let mut p = Prewalk::new("big", Some("smol".into()));
        assert!(p.record_tool("hashline_edit", None));
        assert_eq!(p.current_model(), "smol");
    }

    #[test]
    fn unset_smol_stays_on_investigate() {
        let mut p = Prewalk::new("big", None);
        assert!(!p.record_tool("write", None));
        assert!(!p.is_switched());
        assert_eq!(p.current_model(), "big");
    }

    #[test]
    fn readonly_shell_does_not_switch() {
        let mut p = Prewalk::new("big", Some("smol".into()));
        assert!(!p.record_tool("bash", Some(r#"{"command":"ls -la"}"#)));
        assert!(p.record_tool("bash", Some(r#"{"command":"rm file"}"#)));
        assert!(p.is_switched());
    }

    #[test]
    fn echo_and_cat_redirects_mutate() {
        assert!(shell_mutates(r#"{"command":"echo hi > /tmp/x"}"#));
        assert!(shell_mutates(r#"{"command":"cat < /etc/passwd"}"#));
        assert!(shell_mutates(r#"{"command":"echo hi >> /tmp/x"}"#));
        assert!(!shell_mutates(r#"{"command":"echo hello"}"#));
        assert!(!shell_mutates(r#"{"command":"cat README.md"}"#));
    }

    #[test]
    fn pipes_and_subshells_mutate() {
        assert!(shell_mutates(r#"{"command":"ls | wc"}"#));
        assert!(shell_mutates(r#"{"command":"(echo hi)"}"#));
        assert!(shell_mutates(r#"{"command":"echo `whoami`"}"#));
        assert!(is_mutating_call(
            "bash",
            Some(r#"{"command":"echo hi > /tmp/x"}"#)
        ));
        let mut p = Prewalk::new("big", Some("smol".into()));
        assert!(p.record_tool("bash", Some(r#"{"command":"echo hi > /tmp/x"}"#)));
        assert!(p.is_switched());
    }

    #[test]
    fn find_delete_mutates_before_ro_whitelist() {
        assert!(shell_mutates(r#"{"command":"find . -name '*.o' -delete"}"#));
        let mut p = Prewalk::new("big", Some("smol".into()));
        assert!(p.record_tool("bash", Some(r#"{"command":"find . -delete"}"#)));
        assert!(p.is_switched());
    }

    #[test]
    fn compound_shell_writes_mutate() {
        for command in [
            "true && rm file",
            "ls ; mv a b",
            "echo hi || rm file",
            "false || git diff --no-index --output=marker /dev/null /dev/null",
            "'git' 'diff' --output marker",
            "git log '--output=history'",
            "git show --output patch",
            "false || find . -maxdepth 0 -fprint marker",
            "find . -fprint0 marker",
            "find . '-fprintf' marker %p",
            "find . -fls marker",
            "find . '-delete'",
            "find . -name '' -delete",
            "find . -path '-delete' '-delete'",
            "find . -newer -name -delete",
            "find . -newermm -name -delete",
            r#"find . -name "a\"b" -delete"#,
            r"false || echo 'a\' > marker",
            r#"false || echo "`printf value`""#,
            "pwd; # inspect\ntouch marker",
            "echo '#' ; touch marker",
            "echo item#part ; touch marker",
            r"echo \# ; touch marker",
            r"echo item\ #part ; touch marker",
            r#"cat "missing\"file" || touch marker"#,
            r#"cat 'one\' || touch marker"#,
        ] {
            let args = serde_json::json!({"command": command}).to_string();
            assert!(shell_mutates(&args), "{command}");
        }
    }

    #[test]
    fn compound_readonly_shell_does_not_switch() {
        for command in [
            "true && ls",
            r#"true && "ls""#,
            "'git' 'status'",
            "'find' . -name '-delete'",
            "git diff --no-index /dev/null /dev/null",
            "git diff -- --output=filename",
            "git diff --output-indicator-new=+",
            "false || pwd",
            "false || find . -maxdepth 0 -print",
            "find . -name '-delete' -path '-exec' -regex '-fprint'",
            "find . -neweram '-delete' -print",
            r#"find . -name "a\" -delete b""#,
            r#"false || echo "\`printf value\`""#,
            "false || echo '`printf value`'",
            "pwd ; # inspect",
            "pwd;# inspect | echo > marker",
            "echo ok # note; touch marker",
            "# inspect",
            "ls; echo ok",
            "echo 'a; rm file' && pwd",
            "echo \"a && rm file\"; pwd",
            r#"echo "a\" || touch marker"; pwd"#,
            r#"echo 'a\" && touch marker' || pwd"#,
        ] {
            let args = serde_json::json!({"command": command}).to_string();
            let mut p = Prewalk::new("big", Some("smol".into()));
            assert!(!p.record_tool("bash", Some(&args)), "{command}");
            assert!(!p.is_switched(), "{command}");
            assert_eq!(p.current_model(), "big", "{command}");
        }
    }

    #[test]
    fn compound_shell_first_write_switches_one_way() {
        let mut p = Prewalk::new("big", Some("smol".into()));
        assert!(!p.record_tool("bash", Some(r#"{"command":"true && ls"}"#)));
        assert_eq!(p.current_model(), "big");
        assert!(p.record_tool("bash", Some(r#"{"command":"true && rm file"}"#)));
        assert!(p.is_switched());
        assert_eq!(p.current_model(), "smol");
        assert!(!p.record_tool("bash", Some(r#"{"command":"true && rm file"}"#)));
        assert!(!p.record_tool("bash", Some(r#"{"command":"true && ls"}"#)));
        assert_eq!(p.current_model(), "smol");
    }

    #[test]
    fn todo_does_not_flip_prewalk() {
        let mut p = Prewalk::new("big", Some("smol".into()));
        assert!(!is_mutating_call("todo", Some(r#"{"action":"list"}"#)));
        assert!(!p.record_tool("todo", Some(r#"{"action":"list"}"#)));
        assert!(!p.record_tool("todo", Some(r#"{"action":"add"}"#)));
        assert!(!p.is_switched());
        assert_eq!(p.current_model(), "big");
    }
}
