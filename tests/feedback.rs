#![cfg(all(feature = "native", not(feature = "script")))]

use rx4::agent::ToolContext;

#[test]
fn feedback_keeps_downstream_context_updates_public() {
    let ctx = ToolContext {
        actor_id: "host".into(),
        ..ToolContext::new(".")
    };
    assert_eq!(ctx.actor_id, "host");
}
