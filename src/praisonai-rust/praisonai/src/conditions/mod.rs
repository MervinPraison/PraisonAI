//! Conditions Module for PraisonAI Rust SDK
//!
//! Provides condition protocols and implementations for workflow routing.
//! Enables unified condition evaluation across AgentFlow and AgentTeam.
//!
//! `evaluate` answers `false` when a condition cannot be evaluated, and logs a
//! warning. `try_evaluate` returns the reason instead; use it wherever an error
//! can be reported.
//!
//! # Example
//!
//! ```
//! use praisonai::conditions::{ConditionProtocol, DictCondition, ExpressionCondition};
//! use praisonai::conditions::RoutingConditionProtocol;
//! use std::collections::HashMap;
//!
//! let context = HashMap::from([
//!     ("score".to_string(), serde_json::json!(90)),
//!     ("decision".to_string(), serde_json::json!("approved")),
//! ]);
//!
//! // Expression-based condition
//! let passed = ExpressionCondition::new("score > 80");
//! assert!(passed.evaluate(&context));
//! // A typo is an error, not just `false`
//! assert!(ExpressionCondition::new("scroe > 80").try_evaluate(&context).is_err());
//!
//! // Dictionary-based condition
//! let route = DictCondition::new("decision")
//!     .when("approved", vec!["publish".to_string()])
//!     .when("rejected", vec!["revise".to_string()]);
//! assert_eq!(route.get_target(&context), ["publish"]);
//! ```

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::error::Result;

mod expression;

/// Protocol trait for condition implementations.
///
/// This defines the essential interface that any condition must provide.
/// It enables unified condition evaluation across AgentFlow (string-based)
/// and AgentTeam (dict-based) systems.
pub trait ConditionProtocol: Send + Sync {
    /// Evaluate the condition against the given context.
    ///
    /// # Arguments
    ///
    /// * `context` - Dictionary containing variables for evaluation.
    ///               May include workflow variables, previous outputs, etc.
    ///
    /// # Returns
    ///
    /// Boolean result of condition evaluation.
    /// Returns false on evaluation errors (fail-safe).
    fn evaluate(&self, context: &HashMap<String, serde_json::Value>) -> bool;

    /// Evaluate the condition, or say why it cannot be evaluated.
    ///
    /// Conditions that cannot fail keep this default.
    fn try_evaluate(&self, context: &HashMap<String, serde_json::Value>) -> Result<bool> {
        Ok(self.evaluate(context))
    }
}

/// Extended protocol for conditions that support routing to targets.
///
/// This extends ConditionProtocol with the ability to return target
/// tasks/steps based on the condition evaluation.
pub trait RoutingConditionProtocol: ConditionProtocol {
    /// Get the target tasks/steps based on condition evaluation.
    ///
    /// # Arguments
    ///
    /// * `context` - Dictionary containing variables for evaluation.
    ///
    /// # Returns
    ///
    /// List of target task/step names to route to.
    /// Returns empty list if no match found.
    fn get_target(&self, context: &HashMap<String, serde_json::Value>) -> Vec<String>;
}

/// Simple expression-based condition.
///
/// A condition is one comparison, or one boolean variable:
///
/// | Form | Example |
/// |---|---|
/// | comparison: `==` `!=` `<` `<=` `>` `>=` | `score > 80`, `status == 'approved'` |
/// | text search, ignoring case | `'error' in message` |
/// | list search for an item that is `==` | `tags contains 'new'` |
/// | boolean variable | `is_valid` |
/// | nested value | `user.age >= 18` |
/// | Python SDK syntax | `{{status}} == approved`, `{{message}}` |
///
/// - Text needs quotes, except next to a `{{placeholder}}`. A quoted text has no
///   escapes; use the other kind of quote inside it.
/// - `<`, `<=`, `>` and `>=` compare as numbers when both sides are numbers or
///   text that is a number, else as text. `==` compares two texts as text.
/// - `and`, `or` and parentheses are not supported, and are an error. Text that
///   has them needs quotes: `{{title}} == 'terms and conditions'`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpressionCondition {
    /// The expression to evaluate
    pub expression: String,
}

impl ExpressionCondition {
    /// Create a new expression condition.
    pub fn new(expression: impl Into<String>) -> Self {
        Self {
            expression: expression.into(),
        }
    }

    /// Check the syntax without a context, for example when a workflow is
    /// built.
    pub fn validate(&self) -> Result<()> {
        expression::Expression::parse(&self.expression).map(drop)
    }
}

impl ConditionProtocol for ExpressionCondition {
    fn evaluate(&self, context: &HashMap<String, serde_json::Value>) -> bool {
        self.try_evaluate(context).unwrap_or_else(|error| {
            tracing::warn!(condition = %self.expression, %error, "condition counts as false");
            false
        })
    }

    fn try_evaluate(&self, context: &HashMap<String, serde_json::Value>) -> Result<bool> {
        expression::Expression::parse(&self.expression)?.evaluate(context)
    }
}

/// Dictionary-based condition for routing.
///
/// Maps values to target tasks/steps. A value without a route of its own is
/// also tried in lower case, so that a model's "Approved" finds `approved`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DictCondition {
    /// Variable name to check
    pub variable: String,
    /// Mapping of values to target tasks
    pub routes: HashMap<String, Vec<String>>,
    /// Default targets if no match
    pub default: Vec<String>,
}

impl DictCondition {
    /// Create a new dict condition.
    pub fn new(variable: impl Into<String>) -> Self {
        Self {
            variable: variable.into(),
            routes: HashMap::new(),
            default: Vec::new(),
        }
    }

    /// Add a route for a value.
    pub fn when(mut self, value: impl Into<String>, targets: Vec<String>) -> Self {
        self.routes.insert(value.into(), targets);
        self
    }

    /// Set default targets.
    pub fn default_targets(mut self, targets: Vec<String>) -> Self {
        self.default = targets;
        self
    }
}

impl DictCondition {
    /// The route for the variable's value, not counting the default.
    fn route(&self, context: &HashMap<String, serde_json::Value>) -> Option<&Vec<String>> {
        let key = match context.get(&self.variable)? {
            serde_json::Value::String(s) => s.clone(),
            value @ (serde_json::Value::Bool(_) | serde_json::Value::Number(_)) => {
                value.to_string()
            }
            _ => return None,
        };
        self.routes
            .get(&key)
            .or_else(|| self.routes.get(&key.trim().to_lowercase()))
    }
}

impl ConditionProtocol for DictCondition {
    fn evaluate(&self, context: &HashMap<String, serde_json::Value>) -> bool {
        self.route(context).is_some() || !self.default.is_empty()
    }
}

impl RoutingConditionProtocol for DictCondition {
    fn get_target(&self, context: &HashMap<String, serde_json::Value>) -> Vec<String> {
        self.route(context).unwrap_or(&self.default).clone()
    }
}

/// Closure-based condition.
///
/// Wraps a closure for custom condition logic.
pub struct ClosureCondition<F>
where
    F: Fn(&HashMap<String, serde_json::Value>) -> bool + Send + Sync,
{
    condition: F,
}

impl<F> ClosureCondition<F>
where
    F: Fn(&HashMap<String, serde_json::Value>) -> bool + Send + Sync,
{
    /// Create a new closure condition.
    pub fn new(condition: F) -> Self {
        Self { condition }
    }
}

impl<F> ConditionProtocol for ClosureCondition<F>
where
    F: Fn(&HashMap<String, serde_json::Value>) -> bool + Send + Sync,
{
    fn evaluate(&self, context: &HashMap<String, serde_json::Value>) -> bool {
        (self.condition)(context)
    }
}

/// Evaluate a condition expression against a context.
///
/// Convenience function for simple condition evaluation.
pub fn evaluate_condition(
    expression: &str,
    context: &HashMap<String, serde_json::Value>,
) -> bool {
    ExpressionCondition::new(expression).evaluate(context)
}

/// Like [`evaluate_condition`], but says why a condition cannot be evaluated.
pub fn try_evaluate_condition(
    expression: &str,
    context: &HashMap<String, serde_json::Value>,
) -> Result<bool> {
    ExpressionCondition::new(expression).try_evaluate(context)
}

/// Builder for creating conditions.
pub struct If;

impl If {
    /// Create an expression condition.
    pub fn expr(expression: impl Into<String>) -> ExpressionCondition {
        ExpressionCondition::new(expression)
    }

    /// Create a dict condition.
    pub fn dict(variable: impl Into<String>) -> DictCondition {
        DictCondition::new(variable)
    }

    /// Create a closure condition.
    pub fn closure<F>(f: F) -> ClosureCondition<F>
    where
        F: Fn(&HashMap<String, serde_json::Value>) -> bool + Send + Sync,
    {
        ClosureCondition::new(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_context(pairs: &[(&str, serde_json::Value)]) -> HashMap<String, serde_json::Value> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    #[test]
    fn test_expression_condition_numeric_greater() {
        let cond = ExpressionCondition::new("score > 80");
        
        let ctx = make_context(&[("score", serde_json::json!(90))]);
        assert!(cond.evaluate(&ctx));

        let ctx = make_context(&[("score", serde_json::json!(70))]);
        assert!(!cond.evaluate(&ctx));
    }

    #[test]
    fn test_expression_condition_numeric_equal() {
        let cond = ExpressionCondition::new("count == 5");
        
        let ctx = make_context(&[("count", serde_json::json!(5))]);
        assert!(cond.evaluate(&ctx));

        let ctx = make_context(&[("count", serde_json::json!(3))]);
        assert!(!cond.evaluate(&ctx));
    }

    #[test]
    fn test_expression_condition_string_equal() {
        let cond = ExpressionCondition::new("status == 'approved'");
        
        let ctx = make_context(&[("status", serde_json::json!("approved"))]);
        assert!(cond.evaluate(&ctx));

        let ctx = make_context(&[("status", serde_json::json!("rejected"))]);
        assert!(!cond.evaluate(&ctx));
    }

    #[test]
    fn test_expression_condition_not_equal() {
        let cond = ExpressionCondition::new("status != 'pending'");
        
        let ctx = make_context(&[("status", serde_json::json!("approved"))]);
        assert!(cond.evaluate(&ctx));

        let ctx = make_context(&[("status", serde_json::json!("pending"))]);
        assert!(!cond.evaluate(&ctx));
    }

    #[test]
    fn test_expression_condition_boolean() {
        let cond = ExpressionCondition::new("is_valid");
        
        let ctx = make_context(&[("is_valid", serde_json::json!(true))]);
        assert!(cond.evaluate(&ctx));

        let ctx = make_context(&[("is_valid", serde_json::json!(false))]);
        assert!(!cond.evaluate(&ctx));
    }

    #[test]
    fn test_expression_condition_missing_variable() {
        let cond = ExpressionCondition::new("score > 80");
        let ctx = make_context(&[]);
        assert!(!cond.evaluate(&ctx));
    }

    #[test]
    fn test_dict_condition_basic() {
        let cond = DictCondition::new("decision")
            .when("approved", vec!["process_task".to_string()])
            .when("rejected", vec!["revision_task".to_string()]);

        let ctx = make_context(&[("decision", serde_json::json!("approved"))]);
        assert!(cond.evaluate(&ctx));
        assert_eq!(cond.get_target(&ctx), vec!["process_task"]);

        let ctx = make_context(&[("decision", serde_json::json!("rejected"))]);
        assert!(cond.evaluate(&ctx));
        assert_eq!(cond.get_target(&ctx), vec!["revision_task"]);
    }

    #[test]
    fn test_dict_condition_default() {
        let cond = DictCondition::new("decision")
            .when("approved", vec!["process_task".to_string()])
            .default_targets(vec!["fallback_task".to_string()]);

        let ctx = make_context(&[("decision", serde_json::json!("unknown"))]);
        assert!(cond.evaluate(&ctx));
        assert_eq!(cond.get_target(&ctx), vec!["fallback_task"]);
    }

    #[test]
    fn test_dict_condition_no_match_no_default() {
        let cond = DictCondition::new("decision")
            .when("approved", vec!["process_task".to_string()]);

        let ctx = make_context(&[("decision", serde_json::json!("unknown"))]);
        assert!(!cond.evaluate(&ctx));
        assert!(cond.get_target(&ctx).is_empty());
    }

    #[test]
    fn test_closure_condition() {
        let cond = ClosureCondition::new(|ctx| {
            ctx.get("score")
                .and_then(|v| v.as_f64())
                .map(|s| s > 80.0)
                .unwrap_or(false)
        });

        let ctx = make_context(&[("score", serde_json::json!(90))]);
        assert!(cond.evaluate(&ctx));

        let ctx = make_context(&[("score", serde_json::json!(70))]);
        assert!(!cond.evaluate(&ctx));
    }

    #[test]
    fn test_evaluate_condition_function() {
        let ctx = make_context(&[("score", serde_json::json!(90))]);
        assert!(evaluate_condition("score > 80", &ctx));
        assert!(!evaluate_condition("score < 80", &ctx));
    }

    #[test]
    fn test_if_builder() {
        let expr_cond = If::expr("score > 80");
        let ctx = make_context(&[("score", serde_json::json!(90))]);
        assert!(expr_cond.evaluate(&ctx));

        let dict_cond = If::dict("status")
            .when("ok", vec!["proceed".to_string()]);
        let ctx = make_context(&[("status", serde_json::json!("ok"))]);
        assert!(dict_cond.evaluate(&ctx));
    }

    #[test]
    fn test_expression_condition_greater_equal() {
        let cond = ExpressionCondition::new("score >= 80");
        
        let ctx = make_context(&[("score", serde_json::json!(80))]);
        assert!(cond.evaluate(&ctx));

        let ctx = make_context(&[("score", serde_json::json!(79))]);
        assert!(!cond.evaluate(&ctx));
    }

    #[test]
    fn test_expression_condition_less_than() {
        let cond = ExpressionCondition::new("score < 50");
        
        let ctx = make_context(&[("score", serde_json::json!(30))]);
        assert!(cond.evaluate(&ctx));

        let ctx = make_context(&[("score", serde_json::json!(60))]);
        assert!(!cond.evaluate(&ctx));
    }

    #[test]
    fn a_condition_that_cannot_be_evaluated_says_why() {
        let ctx = make_context(&[
            ("a", serde_json::json!(1)),
            ("b", serde_json::json!(true)),
            ("text", serde_json::json!("private")),
            ("list", serde_json::json!([1])),
        ]);
        for (expression, reason) in [
            ("", "a value is missing"),
            ("a >", "a value is missing"),
            ("== 1", "a value is missing"),
            ("a = 1", "unknown operator"),
            ("a === 1", "unknown operator"),
            ("a => 1", "unknown operator"),
            ("a > 0 and b == true", "second or unknown operator"),
            ("text == 'x' or b", "without `and` or `or`"),
            ("0 < a < 2", "second or unknown operator"),
            ("text == 'x", "no closing '"),
            ("text == 'x\"", "no closing '"),
            ("{{a > 1", "no closing `}}`"),
            ("{{ }} > 1", "empty"),
            ("{{a}}-{{b}} == 1", "expected an operator"),
            ("x{{a}} == 1", "mixes text and a placeholder"),
            ("missing > 1", "`missing`"),
            ("{{missing}} == x", "`missing`"),
            ("text == unquoted", "`unquoted`"),
            ("a.b > 1", "`a.b`"),
            ("a", "a number, not a boolean"),
            ("not b", "`not b`"),
            ("text > 1", "cannot order text and a number"),
            ("b < 2", "cannot order a boolean and a number"),
            ("1 < inf", "`inf`"),
            ("a contains 1 2", "`1 2`"),
            ("error not in {{text}}", "`not`"),
            ("{{text}} not in {{list}}", "expected an operator"),
            ("'x' in {{a.b}}", "`a.b`"),
            ("{{b}} != true and false", "without `and`"),
            ("{{b}} != false OR true", "without `and`"),
            ("{{b}} != true && false", "without `and`"),
            ("{{b}} != true||false", "without `and`"),
            ("{{b}} != (true)", "parentheses"),
            ("true and false == {{b}}", "without `and`"),
        ] {
            let error = try_evaluate_condition(expression, &ctx)
                .unwrap_err()
                .to_string();
            assert!(error.contains(reason), "{expression}: {error}");
            assert!(!error.contains("private"), "{error}");
            assert!(!evaluate_condition(expression, &ctx), "{expression}");
        }
        assert!(ExpressionCondition::new("later > 1").validate().is_ok());
        for expression in ["later >", "{{flag}} != true and false", "a and b"] {
            let condition = ExpressionCondition::new(expression);
            assert!(condition.validate().is_err(), "{expression}");
        }
    }

    #[test]
    fn search_text_and_python_syntax() {
        let ctx = make_context(&[
            ("message", serde_json::json!("An ERROR in parsing")),
            ("tags", serde_json::json!(["new", 7])),
            ("status", serde_json::json!("in review")),
            ("flag", serde_json::json!(true)),
            ("empty", serde_json::json!("")),
            ("no", serde_json::json!("False")),
            ("zero", serde_json::json!(0)),
            ("begin", serde_json::json!("é")),
            ("title", serde_json::json!("terms and conditions")),
            ("state", serde_json::json!("OR")),
            ("place", serde_json::json!("Portland Oregon")),
        ]);
        for expression in [
            "'error' in message",
            "message\tcontains 'error'",
            "tags contains 'new'",
            "7 in tags",
            "error in {{message}}",
            "{{message}} contains ERROR in pars",
            "{{status}} == in review",
            "{{flag}} == true",
            "{{flag}}",
            "{{message}}",
            "begin == 'é'",
            "'é'==begin",
            "{{title}} == 'terms and conditions'",
            "{{state}} == OR",
            "{{place}} == Portland Oregon",
        ] {
            assert!(
                try_evaluate_condition(expression, &ctx).unwrap(),
                "{expression}"
            );
        }
        for expression in [
            "'warning' in message",
            "'ne' in tags",
            "tags contains 'NEW'",
            "{{empty}}",
            "{{no}}",
            "{{zero}}",
            "{{flag}} != true",
        ] {
            assert!(
                !try_evaluate_condition(expression, &ctx).unwrap(),
                "{expression}"
            );
        }
    }

    #[test]
    fn hostile_input_is_refused_quickly() {
        for unit in ["(", "'", "{{", ">", " in ", "\u{1F600}", "a and "] {
            let expression = unit.repeat(100_000);
            assert!(try_evaluate_condition(&expression, &HashMap::new()).is_err());
        }
    }

    #[test]
    fn a_decision_finds_its_route_in_any_case() {
        let route = If::dict("decision").when("approved", vec!["publish".to_string()]);
        let ctx = make_context(&[("decision", serde_json::json!("Approved "))]);
        assert_eq!(route.get_target(&ctx), ["publish"]);
        assert!(route.evaluate(&ctx));
        let ctx = make_context(&[("decision", serde_json::json!(["approved"]))]);
        assert!(!route.evaluate(&ctx));
    }
}
