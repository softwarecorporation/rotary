//! Session-local schema selection. The shared registry remains authoritative.
use super::{mode, Agent, RwLock, ToolCall, ToolRegistry, ToolResult};
use crate::permissions::{authorize, Decision};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) const NAME: &str = "mcp__discover";
const PAGE: usize = 20;

pub(super) fn is_synthetic(tools: &ToolRegistry, name: &str) -> bool {
    name == NAME && !tools.contains(NAME)
}

#[derive(Default)]
pub(super) struct Discovery {
    loaded: RwLock<HashMap<String, uuid::Uuid>>,
    vetoed: AtomicBool,
}

fn qualified(name: &str) -> bool {
    name.strip_prefix("mcp__")
        .and_then(|rest| rest.split_once("__"))
        .is_some_and(|(server, tool)| !server.is_empty() && !tool.is_empty())
}

// Hosts may change the public scope independently of the dispatch profile.
fn scope_filter<'a>(
    scope: mode::Scope,
    dispatch: Option<&'a mode::Profile>,
    extra: &'a [String],
) -> impl Fn(&str) -> bool + 'a {
    let public = mode::profile(scope);
    move |name| {
        mode::tool_allowed_with_extra(&public, extra, name)
            && dispatch.is_none_or(|profile| mode::tool_allowed_with_extra(profile, extra, name))
    }
}

impl Agent {
    /// Defer `mcp__server__tool` schemas until selected via `mcp__discover`.
    /// Off by default. Clearing messages, replacing tools or disabling discovery
    /// forgets selections. A host registration under `mcp__discover` wins.
    /// In that case, or if scope, policy or a hook blocks discovery, all
    /// in-scope MCP schemas stay eager. Clearing messages or replacing
    /// the registry resets the veto. Custom authorizers must explicitly opt in
    /// via `Authorizer::supports_progressive_mcp` or scoped schemas stay eager.
    /// Search and load expose in-scope metadata, not execution rights: even a
    /// policy-denied tool may appear. Every direct call still runs the usual gates.
    pub fn set_progressive_mcp(&mut self, enabled: bool) {
        if enabled {
            self.progressive_mcp.get_or_insert_with(Default::default);
        } else {
            self.progressive_mcp = None;
        }
    }

    pub(super) fn model_tool_definitions(&self) -> Vec<Value> {
        let Some(discovery) = &self.progressive_mcp else {
            return self.tools.definitions();
        };
        let allowed = scope_filter(
            self.scope,
            self.scope_profile.as_ref(),
            &self.extra_allowed_tools,
        );
        // Policy can rule out discovery, but only scope limits MCP metadata.
        if self.tools.contains(NAME)
            || discovery.vetoed.load(Ordering::Relaxed)
            || !allowed(NAME)
            || self
                .authorizer
                .as_ref()
                .is_some_and(|auth| !auth.supports_progressive_mcp())
            || authorize(&self.policy, NAME, "{}", None) == Decision::Deny
        {
            return self
                .tools
                .filtered_definitions(|name, _| !name.starts_with("mcp__") || allowed(name));
        }
        let mut count = 0;
        let loaded = discovery.loaded.read();
        let mut definitions = self.tools.filtered_definitions(|name, id| {
            if !qualified(name) {
                return !name.starts_with("mcp__") || allowed(name);
            }
            if !allowed(name) {
                return false;
            }
            count += 1;
            loaded.get(name) == Some(&id)
        });
        if count > 0 {
            let pos = definitions.partition_point(|d| d["name"].as_str().is_some_and(|n| n < NAME));
            definitions.insert(pos, json!({
                "name": NAME,
                "description": format!("Search {count} MCP tools by name or description (empty query lists tools). Pass exact names in load to expose their schemas next turn, then call them directly. Does not execute them."),
                "parameters": {"type":"object", "additionalProperties":false, "properties":{
                    "query":{"type":"string"}, "offset":{"type":"integer","minimum":0},
                    "load":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":PAGE}
                }}
            }));
        }
        definitions
    }
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Request {
    query: String,
    offset: usize,
    load: Option<Vec<String>>,
}

impl Discovery {
    pub(super) fn record_veto(&self) {
        self.vetoed.store(true, Ordering::Relaxed);
    }

    pub(super) fn clear(&self) {
        self.loaded.write().clear();
        self.vetoed.store(false, Ordering::Relaxed);
    }

    pub(super) fn run(
        &self,
        tools: &ToolRegistry,
        scope: mode::Scope,
        dispatch: Option<&mode::Profile>,
        extra: &[String],
        call: &ToolCall,
    ) -> ToolResult {
        let allowed = scope_filter(scope, dispatch, extra);
        let Ok(request) = serde_json::from_str::<Request>(&call.arguments) else {
            return ToolResult::err(
                &call.id,
                "Expected query and optional offset, or load with exact MCP names",
            );
        };
        let eligible = |name: &str| qualified(name) && allowed(name);
        if let Some(names) = request.load {
            let invalid = || {
                ToolResult::err(
                    &call.id,
                    "Expected 1–20 registered, in-scope MCP tool names",
                )
            };
            if !(1..=PAGE).contains(&names.len()) || !names.iter().all(|name| eligible(name)) {
                return invalid();
            }
            let Some(selections) = names
                .into_iter()
                .map(|name| tools.registration_id(&name).map(|id| (name, id)))
                .collect::<Option<Vec<_>>>()
            else {
                return invalid();
            };
            self.loaded.write().extend(selections);
            return ToolResult::ok(
                &call.id,
                "Schemas loaded. Call the selected tools directly.",
            );
        }

        let query = request.query.to_lowercase();
        let mut matches = tools.names().into_iter().filter(|n| eligible(n)).filter_map(|name| {
            let description = tools.description(&name)?;
            let text = format!("{name} {description}").to_lowercase();
            query.split_whitespace().all(|term| text.contains(term)).then(|| {
                json!({"name":name, "description":description.chars().take(120).collect::<String>()})
            })
        }).skip(request.offset);
        let results: Vec<_> = matches.by_ref().take(PAGE).collect();
        let next = matches.next().map(|_| request.offset + PAGE);
        ToolResult::ok(
            &call.id,
            json!({"tools":results,"next_offset":next}).to_string(),
        )
    }
}

#[cfg(all(test, feature = "providers"))]
mod tests {
    use super::*;
    use crate::agent::{ToolDefinition, ToolEffect};
    use crate::hooks::{HookDecision, HookEvent, HookRegistry};
    use crate::mode::Scope;
    use crate::permissions::Policy;
    use crate::provider::{Message, Provider, ProviderError, StreamEvent, StreamResult};
    use parking_lot::Mutex;
    use std::sync::Arc;

    const TARGET: &str = "mcp__tickets__lookup";

    #[derive(Default)]
    struct Recorder {
        calls: Vec<(&'static str, Value)>,
        requests: Mutex<Vec<(Vec<Value>, String)>>,
    }

    #[async_trait::async_trait]
    impl Provider for Recorder {
        fn id(&self) -> &str {
            "recorder"
        }
        fn name(&self) -> &str {
            self.id()
        }

        async fn stream(
            &self,
            messages: &[Message],
            _: &Option<String>,
            _: &str,
            tools: &[Value],
            _: Option<&str>,
        ) -> Result<StreamResult, ProviderError> {
            let mut requests = self.requests.lock();
            let i = requests.len();
            requests.push((tools.to_vec(), messages.last().unwrap().content.clone()));
            let event = match self.calls.get(i) {
                Some((name, args)) => StreamEvent::ToolCall(ToolCall {
                    id: format!("call_{i}"),
                    name: name.to_string(),
                    arguments: args.to_string(),
                }),
                None => StreamEvent::Delta("done".into()),
            };
            Ok(Box::new(futures::stream::iter([
                Ok(event),
                Ok(StreamEvent::Done),
            ])))
        }
    }

    fn setup(calls: Vec<(&'static str, Value)>) -> (Agent, Arc<Recorder>) {
        let mut agent = Agent::new();
        agent.set_policy(Policy::full_access());
        let recorder = Arc::new(Recorder {
            calls,
            ..Default::default()
        });
        agent.set_provider(recorder.clone());
        for name in (0..100).map(|i| format!("mcp__docs__item{i:03}")).chain([
            TARGET.into(),
            "read".into(),
            "write".into(),
        ]) {
            let description = if name == TARGET {
                "Resolve incidents"
            } else {
                "Other"
            };
            agent.tools.register(
                ToolDefinition::new_fn(
                    name,
                    description,
                    r#"{"type":"object","properties":{"ticket_id":{"type":"string"}}}"#,
                    |_, _| Box::pin(async { ToolResult::ok("id", "executed") }),
                )
                .with_effect(ToolEffect::Network),
            );
        }
        (agent, recorder)
    }

    fn names(tools: &[Value]) -> Vec<&str> {
        tools.iter().map(|t| t["name"].as_str().unwrap()).collect()
    }

    #[tokio::test]
    async fn provider_sees_only_selected_schemas_until_clear() {
        let (mut agent, recorder) = setup(vec![
            (NAME, json!({"query":"INCIDENTS"})),
            (NAME, json!({"load":[TARGET]})),
            (TARGET, json!({"ticket_id":"42"})),
        ]);
        agent.set_progressive_mcp(true);
        agent.prompt("check").await.unwrap();
        agent.clear_messages();
        agent.prompt("again").await.unwrap();
        let requests = recorder.requests.lock();
        assert_eq!(names(&requests[0].0), [NAME, "read", "write"]);
        assert_eq!(requests[1].0, requests[0].0);
        assert!(requests[1].1.contains(TARGET));
        assert!(!requests[1].1.contains("mcp__docs"));
        assert!(!requests[1].1.contains("ticket_id"));
        assert_eq!(names(&requests[2].0), [NAME, TARGET, "read", "write"]);
        assert_eq!(
            requests[2].0[1]["parameters"]["properties"]["ticket_id"]["type"],
            "string"
        );
        assert!(requests[3].1.contains("executed"));
        assert_eq!(requests[4].0, requests[0].0);
    }

    #[tokio::test]
    async fn default_and_disabled_requests_are_eager() {
        let (mut agent, recorder) = setup(vec![]);
        agent.prompt("default").await.unwrap();
        agent.set_progressive_mcp(true);
        agent.set_progressive_mcp(false);
        agent.prompt("disabled").await.unwrap();
        for (tools, _) in recorder.requests.lock().iter() {
            assert_eq!(*tools, agent.tools.definitions());
        }
    }

    #[tokio::test]
    async fn plan_scope_hides_and_rejects_discovery() {
        let (mut agent, recorder) = setup(vec![(NAME, json!({"load":[TARGET]}))]);
        agent.set_progressive_mcp(true);
        agent.set_scope(Scope::Plan);
        agent.prompt("plan").await.unwrap();
        let requests = recorder.requests.lock();
        assert_eq!(names(&requests[0].0), ["read", "write"]);
        assert!(requests[1].1.contains("not in scope"));
    }

    #[tokio::test]
    async fn public_plan_rejects_discovery_before_asking_for_approval() {
        struct NoPrompt;
        impl crate::permissions::Approver for NoPrompt {
            fn approve(&self, _: &ToolCall) -> Decision {
                panic!("hidden discovery must not ask for approval")
            }
        }
        let (mut agent, recorder) = setup(vec![(NAME, json!({}))]);
        agent.scope = Scope::Plan;
        agent.set_policy(Policy::workspace_write());
        agent.set_approver(Arc::new(NoPrompt));
        agent.set_progressive_mcp(true);
        agent.prompt("plan").await.unwrap();
        assert!(recorder.requests.lock()[1].1.contains("not in scope"));
    }

    #[tokio::test]
    async fn host_managed_plan_limits_discovery_on_both_dispatch_paths() {
        let (mut agent, recorder) = setup(vec![(NAME, json!({}))]);
        agent.tools.register(ToolDefinition::new_fn(
            "mcp__status",
            "Status",
            "{}",
            |_, _| Box::pin(async { ToolResult::ok("id", "status") }),
        ));
        agent.scope = Scope::Plan;
        agent.allow_extra_tools([NAME, TARGET]);
        agent.set_progressive_mcp(true);
        agent.prompt("search").await.unwrap();
        assert_eq!(
            names(&recorder.requests.lock()[0].0),
            [NAME, "read", "write"]
        );
        let search: Value = serde_json::from_str(&recorder.requests.lock()[1].1).unwrap();
        assert_eq!(
            search["tools"],
            json!([{"name":TARGET,"description":"Resolve incidents"}])
        );

        let ctx = Arc::new(agent.tool_context());
        let discover = |args: Value| ToolCall {
            id: "discover".into(),
            name: NAME.into(),
            arguments: args.to_string(),
        };
        let forbidden = discover(json!({"load":["mcp__docs__item000"]}));
        assert!(agent.execute_single_tool(&forbidden, &ctx).await.1.is_error);
        let allowed = discover(json!({"load":[TARGET]}));
        assert!(!agent.execute_single_tool(&allowed, &ctx).await.1.is_error);
        assert!(names(&agent.model_tool_definitions()).contains(&TARGET));
    }

    #[tokio::test]
    async fn cached_plan_limits_discovery_even_when_public_scope_is_coding() {
        let (mut agent, recorder) = setup(vec![
            (TARGET, json!({})),
            (NAME, json!({})),
            (NAME, json!({"load":["mcp__docs__item000"]})),
            (NAME, json!({"load":[TARGET]})),
        ]);
        agent.set_scope(Scope::Plan);
        agent.allow_extra_tools([TARGET]);
        agent.scope = Scope::Coding;
        agent.set_policy(Policy::full_access());
        agent.set_progressive_mcp(true);
        assert_eq!(
            names(&agent.model_tool_definitions()),
            [TARGET, "read", "write"]
        );
        agent.allow_extra_tools([NAME, TARGET]);
        agent.prompt("check ticket").await.unwrap();
        let requests = recorder.requests.lock();
        assert!(requests[1].1.contains("executed"));
        let search: Value = serde_json::from_str(&requests[2].1).unwrap();
        assert_eq!(
            search["tools"],
            json!([{"name":TARGET,"description":"Resolve incidents"}])
        );
        assert!(requests[3].1.contains("in-scope MCP tool names"));
        assert_eq!(names(&requests[4].0), [NAME, TARGET, "read", "write"]);
    }

    #[tokio::test]
    async fn host_discovery_and_eager_mcp_schemas_follow_scope() {
        let (mut agent, recorder) = setup(vec![(NAME, json!({}))]);
        agent.tools.register(ToolDefinition::new_fn(
            NAME,
            "Host discovery",
            "{}",
            |_, _| Box::pin(async { ToolResult::ok("id", "host") }),
        ));
        agent.set_progressive_mcp(true);
        agent.set_scope(Scope::Plan);
        agent.prompt("plan").await.unwrap();
        agent.allow_extra_tools([NAME, TARGET]);
        agent.prompt("again").await.unwrap();
        let requests = recorder.requests.lock();
        assert_eq!(names(&requests[0].0), ["read", "write"]);
        assert!(requests[1].1.contains("not in scope"));
        assert_eq!(names(&requests[2].0), [NAME, TARGET, "read", "write"]);
        assert_eq!(requests[2].0[0]["description"], "Host discovery");
    }

    #[tokio::test]
    async fn plan_keeps_explicitly_allowed_mcp_tool_eager_without_discovery() {
        let (mut agent, recorder) = setup(vec![(TARGET, json!({"ticket_id":"42"}))]);
        agent.set_progressive_mcp(true);
        agent.set_scope(Scope::Plan);
        agent.allow_extra_tools([TARGET]);
        agent.policy.allowlist.push(TARGET.into());
        agent.prompt("check ticket").await.unwrap();
        let requests = recorder.requests.lock();
        assert_eq!(names(&requests[0].0), [TARGET, "read", "write"]);
        assert!(requests[1].1.contains("executed"));
    }

    #[tokio::test]
    async fn policy_excluding_discovery_keeps_all_in_scope_schemas_eager() {
        let (mut agent, recorder) = setup(vec![
            (NAME, json!({})),
            (TARGET, json!({"ticket_id":"42"})),
            ("mcp__docs__item000", json!({})),
        ]);
        agent.set_scope(Scope::Coding);
        agent.policy.allowlist.push(TARGET.into());
        agent.set_progressive_mcp(true);
        agent.prompt("check ticket").await.unwrap();
        let requests = recorder.requests.lock();
        assert_eq!(names(&requests[0].0), agent.tools.names());
        assert!(requests[1].1.contains("denied by policy"));
        assert!(requests[2].1.contains("executed"));
        assert!(requests[3].1.contains("denied by policy"));
    }

    #[tokio::test]
    async fn custom_authorizer_keeps_scoped_schemas_eager_without_probes() {
        use crate::permissions::{Approver, Authorizer};

        #[derive(Default)]
        struct TicketsOnly(Mutex<Vec<String>>);
        impl Authorizer for TicketsOnly {
            fn authorize(
                &self,
                _: &Policy,
                tool: &str,
                _: &str,
                _: Option<&dyn Approver>,
                _: Option<&std::path::Path>,
            ) -> Decision {
                self.0.lock().push(tool.into());
                if tool == TARGET {
                    Decision::Allow
                } else {
                    Decision::Deny
                }
            }
        }

        let (mut agent, recorder) = setup(vec![(NAME, json!({})), (TARGET, json!({}))]);
        agent.set_scope(Scope::Plan);
        agent.allow_extra_tools([NAME, TARGET]);
        agent.policy.allowlist = vec!["read".into()];
        let gate = Arc::new(TicketsOnly::default());
        agent.set_authorizer(gate.clone());
        agent.set_progressive_mcp(true);
        agent.prompt("check ticket").await.unwrap();
        let requests = recorder.requests.lock();
        assert_eq!(*gate.0.lock(), [NAME, TARGET]);
        assert!(requests[1].1.contains("denied by policy"));
        assert!(requests[2].1.contains("executed"));
        assert_eq!(names(&requests[0].0), [TARGET, "read", "write"]);
    }

    #[tokio::test]
    async fn discovery_denial_or_pending_approval_restores_eager_schemas() {
        struct TicketsOnly(Decision);
        impl crate::permissions::Approver for TicketsOnly {
            fn approve(&self, call: &ToolCall) -> Decision {
                if call.name == TARGET {
                    Decision::Allow
                } else {
                    self.0
                }
            }
        }

        for (decision, message) in [
            (Decision::Deny, "denied by policy"),
            (Decision::Ask, "approval required"),
        ] {
            let (mut agent, recorder) = setup(vec![(NAME, json!({})), (TARGET, json!({}))]);
            agent.set_policy(Policy::workspace_write());
            agent.set_approver(Arc::new(TicketsOnly(decision)));
            agent.set_progressive_mcp(true);
            let pending = Arc::new(AtomicBool::new(false));
            let observed = pending.clone();
            agent.subscribe(move |event| {
                if matches!(event, crate::agent::Event::ApprovalRequired(_)) {
                    observed.store(true, Ordering::Relaxed);
                }
            });
            agent.prompt("check ticket").await.unwrap();
            let requests = recorder.requests.lock();
            assert_eq!(names(&requests[0].0), [NAME, "read", "write"]);
            assert!(requests[1].1.contains(message));
            assert_eq!(pending.load(Ordering::Relaxed), decision == Decision::Ask);
            assert_eq!(requests[1].0, agent.tools.definitions());
            assert!(requests[2].1.contains("executed"));
        }
    }

    #[tokio::test]
    async fn discovery_hook_veto_does_not_block_known_calls_or_bypass_target_hooks() {
        let (mut agent, recorder) = setup(vec![
            (NAME, json!({})),
            (TARGET, json!({"ticket_id":"42"})),
            ("mcp__docs__item000", json!({})),
        ]);
        agent.set_progressive_mcp(true);
        agent.set_scope(Scope::Plan);
        agent.allow_extra_tools([NAME, TARGET, "mcp__docs__item000"]);
        agent.set_policy(Policy::full_access());
        agent.policy.denylist.push("mcp__docs__item000".into());
        let hooks = HookRegistry::new();
        hooks.add(|event| match event {
            HookEvent::BeforeTool { tool } if tool.name != TARGET => HookDecision::Deny {
                reason: "hook veto".into(),
            },
            _ => HookDecision::Allow,
        });
        agent.set_hooks(hooks);
        agent.prompt("check ticket").await.unwrap();
        agent.clear_messages();
        agent.prompt("again").await.unwrap();
        let requests = recorder.requests.lock();
        assert_eq!(names(&requests[0].0), [NAME, "read", "write"]);
        assert!(requests[1].1.contains("hook veto"));
        assert_eq!(
            names(&requests[1].0),
            ["mcp__docs__item000", TARGET, "read", "write"]
        );
        assert!(requests[2].1.contains("executed"));
        assert!(requests[3].1.contains("hook veto"));
        assert_eq!(requests[3].0, requests[1].0);
        assert_eq!(requests[4].0, requests[0].0);
    }

    #[tokio::test]
    async fn policy_denied_metadata_is_searchable_but_execution_is_denied() {
        let (mut agent, recorder) = setup(vec![
            (NAME, json!({"load":[TARGET, "read"]})),
            (NAME, json!({"query":"incidents"})),
            (NAME, json!({"load":[TARGET]})),
            (TARGET, json!({})),
        ]);
        agent.set_progressive_mcp(true);
        let mut policy = Policy::full_access();
        policy.denylist.push(TARGET.into());
        agent.set_policy(policy);
        agent.prompt("check").await.unwrap();
        let requests = recorder.requests.lock();
        assert_eq!(requests[0].0, requests[1].0);
        assert_eq!(requests[0].0, requests[2].0);
        assert!(requests[2].1.contains(TARGET));
        assert_eq!(names(&requests[3].0), [NAME, TARGET, "read", "write"]);
        assert!(requests[4].1.contains("denied by policy"));
    }

    #[tokio::test]
    async fn replacing_a_registration_invalidates_only_its_selection() {
        let other = "mcp__docs__item000";
        let (mut agent, recorder) = setup(vec![(NAME, json!({"load":[TARGET, other]}))]);
        agent.set_progressive_mcp(true);
        agent.prompt("load").await.unwrap();
        agent.tools.register(ToolDefinition::new_fn(
            TARGET,
            "Replacement",
            "{}",
            |_, _| Box::pin(async { ToolResult::ok("id", "replacement") }),
        ));
        agent.prompt("again").await.unwrap();
        let requests = recorder.requests.lock();
        assert_eq!(
            names(&requests[1].0),
            [NAME, other, TARGET, "read", "write"]
        );
        assert_eq!(names(&requests[2].0), [NAME, other, "read", "write"]);
    }

    #[tokio::test]
    async fn policy_wrapper_can_opt_in_without_bypassing_approval() {
        use crate::permissions::{AlwaysDeny, Approver, Authorizer, PolicyAuthorizer};

        #[derive(Default)]
        struct AskOnLookup(Mutex<Vec<String>>);
        impl Authorizer for AskOnLookup {
            fn supports_progressive_mcp(&self) -> bool {
                true
            }

            fn authorize(
                &self,
                policy: &Policy,
                tool: &str,
                args: &str,
                approver: Option<&dyn Approver>,
                root: Option<&std::path::Path>,
            ) -> Decision {
                self.0.lock().push(tool.into());
                match PolicyAuthorizer.authorize(policy, tool, args, approver, root) {
                    Decision::Allow if tool == TARGET => Decision::Ask,
                    decision => decision,
                }
            }
        }

        let (mut agent, recorder) =
            setup(vec![(NAME, json!({"load":[TARGET]})), (TARGET, json!({}))]);
        let gate = Arc::new(AskOnLookup::default());
        agent.set_authorizer(gate.clone());
        agent.set_approver(Arc::new(AlwaysDeny));
        agent.set_progressive_mcp(true);
        agent.prompt("check").await.unwrap();
        let requests = recorder.requests.lock();
        assert_eq!(*gate.0.lock(), [NAME, TARGET]);
        assert_eq!(names(&requests[0].0), [NAME, "read", "write"]);
        assert_eq!(names(&requests[1].0), [NAME, TARGET, "read", "write"]);
        assert!(requests[2].1.contains("denied by policy"));
    }
}
