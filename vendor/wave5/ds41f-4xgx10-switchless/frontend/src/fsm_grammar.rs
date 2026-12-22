//! Zero-dependency Draft-07 JSON Schema Finite-State Machine (FSM), Speculative Jump-Forward
//! Deterministic Span Extractor, and Deterministic Schema Validator/Repair Engine.
//!
//! Strictly opt-in (`<model>-strict`, `--strict-schema`, or per-request `strict_schema: true`);
//! standard base model requests bypass this module completely with zero overhead.

use serde_json::{Map, Number, Value};
use std::collections::{HashMap, HashSet};

// ------------------------------------------------------------------ Schema IR

pub const TY_NULL: u8 = 1 << 0;
pub const TY_BOOL: u8 = 1 << 1;
pub const TY_INT: u8 = 1 << 2;
pub const TY_NUMBER: u8 = 1 << 3;
pub const TY_STRING: u8 = 1 << 4;
pub const TY_ARRAY: u8 = 1 << 5;
pub const TY_OBJECT: u8 = 1 << 6;
pub const TY_ANY: u8 = TY_NULL | TY_BOOL | TY_INT | TY_NUMBER | TY_STRING | TY_ARRAY | TY_OBJECT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdditionalProps {
    AllowAny,
    Deny,
    Schema(NodeId),
}

#[derive(Clone, Debug)]
pub struct SchemaNode {
    pub types: u8,
    pub const_val: Option<Value>,
    pub enum_vals: Option<Vec<Value>>,
    /// Declared object properties in schema insertion order (`preserve_order`).
    pub properties: Vec<(String, NodeId)>,
    pub required: Vec<String>,
    pub additional_properties: AdditionalProps,
    pub items: Option<NodeId>,
    pub prefix_items: Vec<NodeId>,
    pub min_items: Option<usize>,
    pub max_items: Option<usize>,
    pub unique_items: bool,
    pub min_length: Option<usize>,
    pub max_length: Option<usize>,
    pub minimum: Option<f64>,
    pub maximum: Option<f64>,
    pub exclusive_minimum: Option<f64>,
    pub exclusive_maximum: Option<f64>,
    pub multiple_of: Option<f64>,
    pub any_of: Vec<NodeId>,
    pub one_of: Vec<NodeId>,
    pub all_of: Vec<NodeId>,
}

impl Default for SchemaNode {
    fn default() -> Self {
        SchemaNode {
            types: TY_ANY,
            const_val: None,
            enum_vals: None,
            properties: Vec::new(),
            required: Vec::new(),
            additional_properties: AdditionalProps::AllowAny,
            items: None,
            prefix_items: Vec::new(),
            min_items: None,
            max_items: None,
            unique_items: false,
            min_length: None,
            max_length: None,
            minimum: None,
            maximum: None,
            exclusive_minimum: None,
            exclusive_maximum: None,
            multiple_of: None,
            any_of: Vec::new(),
            one_of: Vec::new(),
            all_of: Vec::new(),
        }
    }
}

/// Compiled JSON Schema Draft-07 arena with `$ref` resolution.
#[derive(Clone, Debug)]
pub struct CompiledSchema {
    pub nodes: Vec<SchemaNode>,
    pub root: NodeId,
    pub raw: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaViolation {
    pub path: String,
    pub message: String,
}

impl std::fmt::Display for SchemaViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

fn parse_type_name(s: &str) -> u8 {
    match s {
        "null" => TY_NULL,
        "boolean" => TY_BOOL,
        "integer" => TY_INT,
        "number" => TY_NUMBER | TY_INT,
        "string" => TY_STRING,
        "array" => TY_ARRAY,
        "object" => TY_OBJECT,
        _ => 0,
    }
}

fn value_type_bit(v: &Value) -> u8 {
    match v {
        Value::Null => TY_NULL,
        Value::Bool(_) => TY_BOOL,
        Value::Number(n) => {
            if is_json_integer(n) {
                TY_INT | TY_NUMBER
            } else {
                TY_NUMBER
            }
        }
        Value::String(_) => TY_STRING,
        Value::Array(_) => TY_ARRAY,
        Value::Object(_) => TY_OBJECT,
    }
}

fn is_json_integer(n: &Number) -> bool {
    let s = n.to_string();
    if !s.contains(['.', 'e', 'E']) {
        return true;
    }
    s.parse::<f64>().is_ok_and(|f| f.is_finite() && f.fract() == 0.0)
}

fn number_as_f64(n: &Number) -> Option<f64> {
    n.to_string().parse::<f64>().ok().filter(|f| f.is_finite())
}

fn val_as_usize(v: &Value) -> Option<usize> {
    let s = v.as_number()?.to_string();
    if s.contains(['.', 'e', 'E', '-']) {
        let f: f64 = s.parse().ok()?;
        (f >= 0.0 && f.fract() == 0.0).then_some(f as usize)
    } else {
        s.parse().ok()
    }
}

fn val_as_f64(v: &Value) -> Option<f64> {
    v.as_number().and_then(number_as_f64)
}

/// Resolve a JSON pointer (`#/$defs/Foo`, `#/definitions/Bar`) against the root schema.
fn resolve_ref<'a>(root: &'a Value, ptr: &str) -> Option<&'a Value> {
    let tail = ptr.strip_prefix("#/")?;
    let mut cur = root;
    for seg in tail.split('/') {
        let unescaped = seg.replace("~1", "/").replace("~0", "~");
        cur = cur.as_object()?.get(&unescaped)?;
    }
    Some(cur)
}

struct Compiler<'a> {
    root_val: &'a Value,
    nodes: Vec<SchemaNode>,
    ref_cache: HashMap<String, NodeId>,
}

impl<'a> Compiler<'a> {
    fn compile_node(&mut self, v: &Value, depth: usize) -> Result<NodeId, String> {
        if depth > 64 {
            return Err("JSON schema nesting depth exceeded 64".into());
        }
        if let Some(b) = v.as_bool() {
            let id = NodeId(self.nodes.len());
            self.nodes.push(SchemaNode {
                types: if b { TY_ANY } else { 0 },
                ..Default::default()
            });
            return Ok(id);
        }
        let obj = v.as_object().ok_or("JSON schema node must be an object or boolean")?;

        // Handle local `$ref` with memoization for recursive schemas.
        if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
            if let Some(&cached) = self.ref_cache.get(ref_str) {
                return Ok(cached);
            }
            let target = resolve_ref(self.root_val, ref_str)
                .ok_or_else(|| format!("unresolved JSON schema $ref: {ref_str}"))?;
            let placeholder = NodeId(self.nodes.len());
            self.nodes.push(SchemaNode::default());
            self.ref_cache.insert(ref_str.to_string(), placeholder);
            let compiled = self.compile_object(target.as_object().ok_or("$ref target must be an object")?, depth + 1)?;
            self.nodes[placeholder.0] = compiled;
            return Ok(placeholder);
        }

        let id = NodeId(self.nodes.len());
        self.nodes.push(SchemaNode::default());
        let compiled = self.compile_object(obj, depth + 1)?;
        self.nodes[id.0] = compiled;
        Ok(id)
    }

    fn compile_object(&mut self, obj: &Map<String, Value>, depth: usize) -> Result<SchemaNode, String> {
        let mut node = SchemaNode::default();

        if let Some(ty) = obj.get("type") {
            let mask = match ty {
                Value::String(s) => parse_type_name(s),
                Value::Array(arr) => arr
                    .iter()
                    .filter_map(Value::as_str)
                    .fold(0u8, |acc, s| acc | parse_type_name(s)),
                _ => 0,
            };
            if mask != 0 {
                node.types = mask;
            }
        }

        if let Some(c) = obj.get("const") {
            node.const_val = Some(c.clone());
            node.types &= value_type_bit(c);
        }

        if let Some(arr) = obj.get("enum").and_then(Value::as_array) {
            let mut emask = 0u8;
            for item in arr {
                emask |= value_type_bit(item);
            }
            node.enum_vals = Some(arr.clone());
            if emask != 0 {
                node.types &= emask;
            }
        }

        if let Some(props) = obj.get("properties").and_then(Value::as_object) {
            for (k, pv) in props {
                let child = self.compile_node(pv, depth + 1)?;
                node.properties.push((k.clone(), child));
            }
            // If `type` was omitted but `properties` is present, keep TY_ANY unless explicit.
            if obj.get("type").is_none() && obj.get("anyOf").is_none() && obj.get("oneOf").is_none() {
                node.types = TY_OBJECT;
            }
        }

        if let Some(req) = obj.get("required").and_then(Value::as_array) {
            for r in req {
                if let Some(s) = r.as_str() {
                    if !node.required.iter().any(|x| x == s) {
                        node.required.push(s.to_string());
                    }
                }
            }
        }

        if let Some(ap) = obj.get("additionalProperties") {
            node.additional_properties = match ap {
                Value::Bool(true) => AdditionalProps::AllowAny,
                Value::Bool(false) => AdditionalProps::Deny,
                Value::Object(_) => AdditionalProps::Schema(self.compile_node(ap, depth + 1)?),
                _ => AdditionalProps::AllowAny,
            };
        }

        if let Some(items) = obj.get("items") {
            match items {
                Value::Array(arr) => {
                    for it in arr {
                        node.prefix_items.push(self.compile_node(it, depth + 1)?);
                    }
                }
                _ => {
                    node.items = Some(self.compile_node(items, depth + 1)?);
                }
            }
            if obj.get("type").is_none() && obj.get("anyOf").is_none() && obj.get("oneOf").is_none() {
                node.types = TY_ARRAY;
            }
        }

        node.min_items = obj.get("minItems").and_then(val_as_usize);
        node.max_items = obj.get("maxItems").and_then(val_as_usize);
        node.unique_items = obj.get("uniqueItems").and_then(Value::as_bool).unwrap_or(false);
        node.min_length = obj.get("minLength").and_then(val_as_usize);
        node.max_length = obj.get("maxLength").and_then(val_as_usize);
        node.minimum = obj.get("minimum").and_then(val_as_f64);
        node.maximum = obj.get("maximum").and_then(val_as_f64);
        node.exclusive_minimum = obj.get("exclusiveMinimum").and_then(val_as_f64);
        node.exclusive_maximum = obj.get("exclusiveMaximum").and_then(val_as_f64);
        node.multiple_of = obj.get("multipleOf").and_then(val_as_f64).filter(|&x| x > 0.0);

        for (key, dst) in [
            ("anyOf", &mut node.any_of),
            ("oneOf", &mut node.one_of),
            ("allOf", &mut node.all_of),
        ] {
            if let Some(arr) = obj.get(key).and_then(Value::as_array) {
                for sub in arr {
                    dst.push(self.compile_node(sub, depth + 1)?);
                }
            }
        }
        // Narrow union types when `type` was omitted and `anyOf`/`oneOf` is present.
        if obj.get("type").is_none() {
            let union = if !node.any_of.is_empty() { &node.any_of } else { &node.one_of };
            if !union.is_empty() {
                let mut umask = 0u8;
                for &cid in union {
                    umask |= self.nodes[cid.0].types;
                }
                if umask != 0 {
                    node.types = umask;
                }
            }
        }

        Ok(node)
    }
}

impl CompiledSchema {
    pub fn compile(schema: &Value) -> Result<Self, String> {
        let mut c = Compiler {
            root_val: schema,
            nodes: Vec::with_capacity(16),
            ref_cache: HashMap::new(),
        };
        let root = c.compile_node(schema, 0)?;
        Ok(CompiledSchema {
            nodes: c.nodes,
            root,
            raw: schema.clone(),
        })
    }

    pub fn node(&self, id: NodeId) -> &SchemaNode {
        &self.nodes[id.0]
    }

    /// Full Draft-07 validation of a parsed JSON `Value`.
    pub fn validate(&self, value: &Value) -> Vec<SchemaViolation> {
        let mut out = Vec::new();
        self.validate_node(self.root, value, "$", &mut out, 0);
        out
    }

    fn validate_node(
        &self,
        id: NodeId,
        val: &Value,
        path: &str,
        out: &mut Vec<SchemaViolation>,
        depth: usize,
    ) {
        if depth > 64 {
            return;
        }
        let n = &self.nodes[id.0];
        if n.types == 0 {
            out.push(SchemaViolation {
                path: path.into(),
                message: "schema forbids all values".into(),
            });
            return;
        }
        let vbit = value_type_bit(val);
        // Special-case integer vs number: if schema allows only TY_INT (not TY_NUMBER), require integer.
        let type_ok = if (n.types & TY_NUMBER) != 0 {
            (vbit & n.types) != 0
        } else if (n.types & TY_INT) != 0 {
            match val {
                Value::Number(num) => is_json_integer(num),
                _ => (vbit & n.types) != 0,
            }
        } else {
            (vbit & n.types) != 0
        };
        if !type_ok {
            out.push(SchemaViolation {
                path: path.into(),
                message: format!("type mismatch: value {} does not match allowed schema types", crate::pyjson::dumps(val)),
            });
            return;
        }

        if let Some(c) = &n.const_val {
            if !json_values_equal(val, c) {
                out.push(SchemaViolation {
                    path: path.into(),
                    message: format!("expected const {}", crate::pyjson::dumps(c)),
                });
            }
        }
        if let Some(enums) = &n.enum_vals {
            if !enums.iter().any(|e| json_values_equal(val, e)) {
                out.push(SchemaViolation {
                    path: path.into(),
                    message: format!(
                        "value {} not in enum [{}]",
                        crate::pyjson::dumps(val),
                        enums.iter().map(crate::pyjson::dumps).collect::<Vec<_>>().join(", ")
                    ),
                });
            }
        }

        match val {
            Value::String(s) => {
                let clen = s.chars().count();
                if let Some(min) = n.min_length {
                    if clen < min {
                        out.push(SchemaViolation {
                            path: path.into(),
                            message: format!("string length {clen} < minLength {min}"),
                        });
                    }
                }
                if let Some(max) = n.max_length {
                    if clen > max {
                        out.push(SchemaViolation {
                            path: path.into(),
                            message: format!("string length {clen} > maxLength {max}"),
                        });
                    }
                }
            }
            Value::Number(num) => {
                if let Some(f) = number_as_f64(num) {
                    if let Some(min) = n.minimum {
                        if f < min {
                            out.push(SchemaViolation { path: path.into(), message: format!("{f} < minimum {min}") });
                        }
                    }
                    if let Some(max) = n.maximum {
                        if f > max {
                            out.push(SchemaViolation { path: path.into(), message: format!("{f} > maximum {max}") });
                        }
                    }
                    if let Some(emin) = n.exclusive_minimum {
                        if f <= emin {
                            out.push(SchemaViolation { path: path.into(), message: format!("{f} <= exclusiveMinimum {emin}") });
                        }
                    }
                    if let Some(emax) = n.exclusive_maximum {
                        if f >= emax {
                            out.push(SchemaViolation { path: path.into(), message: format!("{f} >= exclusiveMaximum {emax}") });
                        }
                    }
                    if let Some(mo) = n.multiple_of {
                        let rem = (f / mo).round() * mo - f;
                        if rem.abs() > 1e-9 * mo.abs().max(1.0) {
                            out.push(SchemaViolation { path: path.into(), message: format!("{f} is not a multipleOf {mo}") });
                        }
                    }
                }
            }
            Value::Array(arr) => {
                if let Some(min) = n.min_items {
                    if arr.len() < min {
                        out.push(SchemaViolation { path: path.into(), message: format!("array len {} < minItems {min}", arr.len()) });
                    }
                }
                if let Some(max) = n.max_items {
                    if arr.len() > max {
                        out.push(SchemaViolation { path: path.into(), message: format!("array len {} > maxItems {max}", arr.len()) });
                    }
                }
                if n.unique_items {
                    let mut seen: HashSet<String> = HashSet::with_capacity(arr.len());
                    for (idx, item) in arr.iter().enumerate() {
                        let k = canonical_json_key(item);
                        if !seen.insert(k) {
                            out.push(SchemaViolation {
                                path: format!("{path}[{idx}]"),
                                message: "duplicate item violates uniqueItems".into(),
                            });
                        }
                    }
                }
                for (idx, item) in arr.iter().enumerate() {
                    let child = n.prefix_items.get(idx).copied().or(n.items);
                    if let Some(cid) = child {
                        self.validate_node(cid, item, &format!("{path}[{idx}]"), out, depth + 1);
                    }
                }
            }
            Value::Object(map) => {
                for req in &n.required {
                    if !map.contains_key(req) {
                        out.push(SchemaViolation {
                            path: format!("{path}.{req}"),
                            message: format!("missing required property '{req}'"),
                        });
                    }
                }
                for (k, v) in map {
                    let child_path = format!("{path}.{k}");
                    if let Some(&(_, cid)) = n.properties.iter().find(|(pk, _)| pk == k) {
                        self.validate_node(cid, v, &child_path, out, depth + 1);
                    } else {
                        match n.additional_properties {
                            AdditionalProps::AllowAny => {}
                            AdditionalProps::Deny => {
                                out.push(SchemaViolation {
                                    path: child_path,
                                    message: format!("unexpected additional property '{k}'"),
                                });
                            }
                            AdditionalProps::Schema(cid) => {
                                self.validate_node(cid, v, &child_path, out, depth + 1);
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        if !n.all_of.is_empty() {
            for &cid in &n.all_of {
                self.validate_node(cid, val, path, out, depth + 1);
            }
        }
        if !n.any_of.is_empty() {
            let any_ok = n.any_of.iter().any(|&cid| {
                let mut sub = Vec::new();
                self.validate_node(cid, val, path, &mut sub, depth + 1);
                sub.is_empty()
            });
            if !any_ok {
                out.push(SchemaViolation {
                    path: path.into(),
                    message: "value did not match any branch of anyOf".into(),
                });
            }
        }
        if !n.one_of.is_empty() {
            let matches = n
                .one_of
                .iter()
                .filter(|&&cid| {
                    let mut sub = Vec::new();
                    self.validate_node(cid, val, path, &mut sub, depth + 1);
                    sub.is_empty()
                })
                .count();
            if matches != 1 {
                out.push(SchemaViolation {
                    path: path.into(),
                    message: format!("value matched {matches} branches of oneOf (expected 1)"),
                });
            }
        }
    }

    /// Compute the deterministic forced literal prefix from the root of this schema
    /// (e.g. `{"name": "` or `{"status": "ok", "items": [`).
    pub fn forced_initial_span(&self) -> String {
        let mut out = String::new();
        self.forced_value_span(self.root, &mut out, 0);
        out
    }

    /// Compute the deterministic forced literal span for a single value node, returning `true`
    /// if the ENTIRE value was emitted deterministically (so a parent object can chain right
    /// into `, "next_key": ` or `}`!).
    pub fn forced_value_span(&self, id: NodeId, out: &mut String, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        let n = &self.nodes[id.0];
        if let Some(c) = &n.const_val {
            out.push_str(&crate::pyjson::dumps(c));
            return true;
        }
        if let Some(enums) = &n.enum_vals {
            if enums.len() == 1 {
                out.push_str(&crate::pyjson::dumps(&enums[0]));
                return true;
            }
            if !enums.is_empty() && enums.iter().all(Value::is_string) {
                let strs: Vec<&str> = enums.iter().filter_map(Value::as_str).collect();
                let lcp = longest_common_str_prefix(&strs);
                out.push('"');
                crate::pyjson::write_str_inner(out, lcp);
                return false;
            }
        }
        match n.types {
            TY_NULL => {
                out.push_str("null");
                true
            }
            TY_STRING => {
                out.push('"');
                false
            }
            TY_ARRAY => {
                out.push('[');
                if n.min_items.unwrap_or(0) >= 1 {
                    if let Some(cid) = n.prefix_items.first().copied().or(n.items) {
                        self.forced_value_span(cid, out, depth + 1);
                    }
                }
                false
            }
            TY_OBJECT => {
                out.push('{');
                let req_keys = self.ordered_required_keys(id);
                if req_keys.is_empty() {
                    if n.additional_properties == AdditionalProps::Deny && n.properties.is_empty() {
                        out.push('}');
                        return true;
                    }
                    return false;
                }
                // Chain deterministic required keys in schema order as long as each child value
                // itself is 100% deterministic (const / 1-element enum / null / empty closed object).
                for (idx, key) in req_keys.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    crate::pyjson::write_str(out, key);
                    out.push_str(": ");
                    let child_complete = if let Some(&(_, cid)) = n.properties.iter().find(|(pk, _)| pk == key) {
                        self.forced_value_span(cid, out, depth + 1)
                    } else {
                        false
                    };
                    if !child_complete {
                        return false;
                    }
                }
                if n.additional_properties == AdditionalProps::Deny
                    && n.properties.iter().all(|(pk, _)| req_keys.iter().any(|r| r == pk))
                {
                    out.push('}');
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    /// Required keys of an object node in schema declaration order (followed by any required keys
    /// not listed under `properties`).
    pub fn ordered_required_keys(&self, id: NodeId) -> Vec<String> {
        let n = &self.nodes[id.0];
        let mut keys = Vec::new();
        for (pk, _) in &n.properties {
            if n.required.iter().any(|r| r == pk) {
                keys.push(pk.clone());
            }
        }
        for rk in &n.required {
            if !keys.iter().any(|k| k == rk) {
                keys.push(rk.clone());
            }
        }
        keys
    }

    /// Compute the deterministic DSML parameter header prefix for the first required parameter
    /// of a forced tool invocation (when its schema type is unambiguously string vs non-string).
    pub fn forced_dsml_first_param(&self) -> Option<(String, bool)> {
        let reqs = self.ordered_required_keys(self.root);
        let first = reqs.into_iter().next()?;
        let root_node = &self.nodes[self.root.0];
        let (_, cid) = root_node.properties.iter().find(|(pk, _)| pk == &first)?;
        let cty = self.nodes[cid.0].types;
        if cty == TY_STRING {
            Some((first, true))
        } else if cty != 0 && (cty & TY_STRING) == 0 {
            Some((first, false))
        } else {
            None
        }
    }
}

fn longest_common_str_prefix<'a>(strs: &[&'a str]) -> &'a str {
    let Some(&first) = strs.first() else { return "" };
    let mut end = first.len();
    for &s in &strs[1..] {
        let mut i = 0;
        for (ca, cb) in first[..end].chars().zip(s.chars()) {
            if ca != cb {
                break;
            }
            i += ca.len_utf8();
        }
        end = i;
        if end == 0 {
            break;
        }
    }
    &first[..end]
}

fn json_values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(na), Value::Number(nb)) => {
            if na.to_string() == nb.to_string() {
                true
            } else {
                match (number_as_f64(na), number_as_f64(nb)) {
                    (Some(fa), Some(fb)) => (fa - fb).abs() <= 1e-12 * fa.abs().max(fb.abs()).max(1.0),
                    _ => false,
                }
            }
        }
        (Value::Array(aa), Value::Array(ab)) => {
            aa.len() == ab.len() && aa.iter().zip(ab).all(|(x, y)| json_values_equal(x, y))
        }
        (Value::Object(oa), Value::Object(ob)) => {
            oa.len() == ob.len()
                && oa.iter().all(|(k, va)| ob.get(k).is_some_and(|vb| json_values_equal(va, vb)))
        }
        _ => a == b,
    }
}

pub fn canonical_json_key(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut entries: Vec<(&String, &Value)> = m.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = String::from("{");
            for (i, (k, val)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                crate::pyjson::write_str(&mut out, k);
                out.push(':');
                out.push_str(&canonical_json_key(val));
            }
            out.push('}');
            out
        }
        Value::Array(a) => {
            let mut out = String::from("[");
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&canonical_json_key(item));
            }
            out.push(']');
            out
        }
        Value::Number(n) => crate::pyjson::number_repr(n),
        _ => crate::pyjson::dumps(v),
    }
}

// ------------------------------------------------------------------ Streaming Token-by-Token FSM

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FsmError {
    pub byte_offset: usize,
    pub path: String,
    pub reason: String,
}

impl std::fmt::Display for FsmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "byte {} at {}: {}", self.byte_offset, self.path, self.reason)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FsmStatus {
    InProgress,
    Complete,
    Rejected(FsmError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjState {
    StartOrKey,
    ExpectColon,
    AfterValue,
    ExpectKeyAfterComma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrState {
    StartOrValue,
    AfterValue,
    ExpectValueAfterComma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StrEsc {
    None,
    Slash,
    Hex(u8, u16),
}

#[derive(Clone, Debug)]
enum Frame {
    ExpectValue { node: NodeId },
    InObject {
        node: NodeId,
        state: ObjState,
        seen_keys: Vec<String>,
        current_key: String,
    },
    InArray {
        node: NodeId,
        state: ArrState,
        count: usize,
    },
    InString {
        node: NodeId,
        buf: String,
        esc: StrEsc,
        is_key: bool,
        char_count: usize,
    },
    InNumber {
        node: NodeId,
        buf: String,
        saw_dot: bool,
        saw_exp: bool,
    },
    InKeyword {
        node: NodeId,
        buf: String,
    },
}

/// Incremental streaming JSON Schema Draft-07 finite-state machine + jump-forward planner.
#[derive(Clone, Debug)]
pub struct JsonSchemaFsm {
    schema: CompiledSchema,
    stack: Vec<Frame>,
    bytes_fed: usize,
    complete: bool,
    rejected: Option<FsmError>,
}

impl JsonSchemaFsm {
    pub fn new(schema: CompiledSchema) -> Self {
        let root = schema.root;
        JsonSchemaFsm {
            schema,
            stack: vec![Frame::ExpectValue { node: root }],
            bytes_fed: 0,
            complete: false,
            rejected: None,
        }
    }

    pub fn schema(&self) -> &CompiledSchema {
        &self.schema
    }

    pub fn status(&self) -> FsmStatus {
        if let Some(ref e) = self.rejected {
            FsmStatus::Rejected(e.clone())
        } else if self.complete {
            FsmStatus::Complete
        } else {
            FsmStatus::InProgress
        }
    }

    pub fn is_complete(&self) -> bool {
        self.complete && self.rejected.is_none()
    }

    pub fn is_rejected(&self) -> bool {
        self.rejected.is_some()
    }

    /// Probe feeding UTF-8 bytes into a cloned FSM. Returns `None` on rejection, `Some(true)` if complete,
    /// `Some(false)` if still validly in progress.
    pub fn probe_bytes(&self, bytes: &[u8]) -> Option<bool> {
        let s = std::str::from_utf8(bytes).ok()?;
        let mut p = self.clone();
        match p.push_str(s) {
            FsmStatus::Rejected(_) => None,
            FsmStatus::Complete => Some(true),
            FsmStatus::InProgress => Some(false),
        }
    }

    /// Inspect the next DSML parameter opening (`name`, `is_string`, `node_id`) when waiting for a key
    /// inside a root object (used for scoped real-time DSML parameter value masking).
    pub fn next_dsml_param_node(&self) -> Option<(NodeId, bool)> {
        if self.complete || self.rejected.is_some() || self.stack.len() != 1 {
            return None;
        }
        let Some(Frame::InObject { node, state, seen_keys, .. }) = self.stack.last() else {
            return None;
        };
        if !matches!(state, ObjState::StartOrKey | ObjState::ExpectKeyAfterComma | ObjState::AfterValue) {
            return None;
        }
        let n = self.schema.node(*node);
        let reqs = self.schema.ordered_required_keys(*node);
        let k = reqs.iter().find(|k| !seen_keys.iter().any(|s| s == *k))?;
        let &(_, cid) = n.properties.iter().find(|(pk, _)| pk == k)?;
        let child = self.schema.node(cid);
        if child.types == TY_STRING {
            Some((cid, true))
        } else if child.types != 0 && (child.types & TY_STRING) == 0 {
            Some((cid, false))
        } else {
            None
        }
    }

    /// Inspect the active value node if the FSM is currently expecting or inside a constrained scalar
    /// value (`const`, `enum`, `bool`, `null`, `int`, `number`).
    pub fn active_constrained_value(&self) -> Option<(NodeId, bool)> {
        if self.complete || self.rejected.is_some() {
            return None;
        }
        match self.stack.last()? {
            Frame::ExpectValue { node } | Frame::InNumber { node, .. } | Frame::InKeyword { node, .. } => {
                let n = self.schema.node(*node);
                let is_str = n.types == TY_STRING;
                let constrained = n.const_val.is_some()
                    || n.enum_vals.is_some()
                    || (n.types != 0 && (n.types & !(TY_BOOL | TY_NULL | TY_INT | TY_NUMBER)) == 0);
                if constrained { Some((*node, is_str)) } else { None }
            }
            Frame::InString { node, is_key: false, .. } => {
                let n = self.schema.node(*node);
                if n.const_val.is_some() || n.enum_vals.is_some() {
                    Some((*node, true))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Remaining string value suffixes when inside an `InString` value with `const` or `enum`,
    /// or full allowed string values when in `ExpectValue` for a `TY_STRING` `const`/`enum`.
    fn allowed_str_suffixes(&self, node_id: NodeId) -> Option<Vec<String>> {
        let n = self.schema.node(node_id);
        let prefix = match self.stack.last() {
            Some(Frame::InString { node, buf, is_key: false, .. }) if *node == node_id => buf.as_str(),
            _ => "",
        };
        if let Some(Value::String(cs)) = &n.const_val {
            return cs.strip_prefix(prefix).map(|r| vec![r.to_string()]);
        }
        if let Some(enums) = &n.enum_vals {
            if enums.iter().all(Value::is_string) {
                let out: Vec<String> = enums
                    .iter()
                    .filter_map(Value::as_str)
                    .filter_map(|s| s.strip_prefix(prefix).map(str::to_string))
                    .collect();
                if !out.is_empty() {
                    return Some(out);
                }
            }
        }
        None
    }

    /// Allowed literal JSON token strings (e.g. `["true", "false"]`, `["null"]`, or serialized enum/const).
    fn expected_literals(&self, node_id: NodeId) -> Option<Vec<String>> {
        let n = self.schema.node(node_id);
        if let Some(cv) = &n.const_val {
            return Some(vec![serde_json::to_string(cv).ok()?]);
        }
        if let Some(enums) = &n.enum_vals {
            let mut out = Vec::with_capacity(enums.len());
            for v in enums {
                out.push(serde_json::to_string(v).ok()?);
            }
            return if out.is_empty() { None } else { Some(out) };
        }
        if n.types == TY_BOOL {
            return Some(vec!["true".into(), "false".into()]);
        }
        if n.types == TY_NULL {
            return Some(vec!["null".into()]);
        }
        if n.types == (TY_BOOL | TY_NULL) {
            return Some(vec!["true".into(), "false".into(), "null".into()]);
        }
        None
    }

    /// Total UTF-8 bytes fed into the FSM so far (for mid-stream jump-forward deduplication).
    pub fn bytes_fed(&self) -> usize {
        self.bytes_fed
    }

    /// Compute the next deterministic DSML tool-parameter jump-forward span when `self` is tracking
    /// a strict tool call whose arguments are serialized in DeepSeek DSML format
    /// (`<｜DSML｜ parameter name="..." string="true|false">...`).
    /// Returns an empty string when the next DSML token is non-deterministic.
    pub fn next_forced_dsml_span(&self) -> String {
        if self.complete || self.rejected.is_some() {
            return String::new();
        }
        if matches!(self.stack.last(), Some(Frame::InNumber { .. } | Frame::InKeyword { .. })) {
            let mut probe = self.clone();
            if matches!(probe.push_str(" "), FsmStatus::Rejected(_)) {
                return String::new();
            }
            return probe.next_forced_dsml_span_inner();
        }
        self.next_forced_dsml_span_inner()
    }

    fn next_forced_dsml_span_inner(&self) -> String {
        if self.complete || self.rejected.is_some() || self.stack.len() != 1 {
            return String::new();
        }
        let Some(Frame::InObject { node, state, seen_keys, .. }) = self.stack.last() else {
            return String::new();
        };
        if !matches!(state, ObjState::StartOrKey | ObjState::AfterValue) {
            return String::new();
        }
        let n = self.schema.node(*node);
        let reqs = self.schema.ordered_required_keys(*node);
        if let Some(k) = reqs.iter().find(|k| !seen_keys.iter().any(|s| s == *k)) {
            let Some(&(_, cid)) = n.properties.iter().find(|(pk, _)| pk == k) else {
                return String::new();
            };
            let child = self.schema.node(cid);
            let is_str = if child.types == TY_STRING {
                "true"
            } else if child.types != 0 && (child.types & TY_STRING) == 0 {
                "false"
            } else {
                return String::new();
            };
            let mut out = String::with_capacity(k.len() + 48);
            if *state == ObjState::AfterValue {
                out.push('\n');
            }
            out.push('<');
            out.push_str(crate::encoding::DSML);
            out.push_str(" parameter name=\"");
            out.push_str(k);
            out.push_str("\" string=\"");
            out.push_str(is_str);
            out.push_str("\">");
            if is_str == "true" {
                if let Some(Value::String(cs)) = &child.const_val {
                    out.push_str(cs);
                    out.push_str("</");
                    out.push_str(crate::encoding::DSML);
                    out.push_str(" parameter>");
                } else if let Some(evals) = &child.enum_vals {
                    let strs: Vec<&str> = evals.iter().filter_map(Value::as_str).collect();
                    if strs.len() == evals.len() && !strs.is_empty() {
                        let lcp = longest_common_str_prefix(&strs);
                        if !lcp.is_empty() {
                            out.push_str(lcp);
                        }
                    }
                }
            } else {
                self.schema.forced_value_span(cid, &mut out, 0);
            }
            return out;
        }
        if n.additional_properties == AdditionalProps::Deny
            && n.properties.iter().all(|(pk, _)| seen_keys.iter().any(|s| s == pk))
        {
            return format!("\n</{} invoke>", crate::encoding::DSML);
        }
        String::new()
    }

    /// Compute the maximal deterministic forced literal span at the current FSM state by chaining
    /// forced single-step spans through a sandboxed clone of the FSM (guarantees every emitted
    /// character is valid and chains through consecutive `const` fields + closing `}`/`]`).
    /// Returns an empty string when the next token is non-deterministic (model must sample).
    pub fn next_forced_span(&self) -> String {
        if self.complete || self.rejected.is_some() {
            return String::new();
        }
        let mut probe = self.clone();
        let mut total = String::new();
        for _ in 0..32 {
            let step = probe.next_forced_span_one();
            if step.is_empty() {
                break;
            }
            if matches!(probe.push_str(&step), FsmStatus::Rejected(_)) {
                break;
            }
            total.push_str(&step);
            if probe.complete {
                break;
            }
        }
        total
    }

    fn next_forced_span_one(&self) -> String {
        if self.complete || self.rejected.is_some() {
            return String::new();
        }
        let mut out = String::new();
        match self.stack.last() {
            Some(Frame::ExpectValue { node }) => {
                self.schema.forced_value_span(*node, &mut out, 0);
            }
            Some(Frame::InObject { node, state, seen_keys, .. }) => {
                let n = self.schema.node(*node);
                let reqs = self.schema.ordered_required_keys(*node);
                let next_req = reqs.iter().find(|k| !seen_keys.iter().any(|s| s == *k));
                match state {
                    ObjState::StartOrKey => {
                        if let Some(k) = next_req {
                            crate::pyjson::write_str(&mut out, k);
                            out.push_str(": ");
                            if let Some(&(_, cid)) = n.properties.iter().find(|(pk, _)| pk == k) {
                                self.schema.forced_value_span(cid, &mut out, 0);
                            }
                        } else if n.additional_properties == AdditionalProps::Deny && n.properties.is_empty() {
                            out.push('}');
                        }
                    }
                    ObjState::ExpectKeyAfterComma => {
                        if let Some(k) = next_req {
                            crate::pyjson::write_str(&mut out, k);
                            out.push_str(": ");
                            if let Some(&(_, cid)) = n.properties.iter().find(|(pk, _)| pk == k) {
                                self.schema.forced_value_span(cid, &mut out, 0);
                            }
                        }
                    }
                    ObjState::AfterValue => {
                        if let Some(k) = next_req {
                            out.push_str(", ");
                            crate::pyjson::write_str(&mut out, k);
                            out.push_str(": ");
                            if let Some(&(_, cid)) = n.properties.iter().find(|(pk, _)| pk == k) {
                                self.schema.forced_value_span(cid, &mut out, 0);
                            }
                        } else if n.additional_properties == AdditionalProps::Deny
                            && n.properties.iter().all(|(pk, _)| seen_keys.iter().any(|s| s == pk))
                        {
                            out.push('}');
                        }
                    }
                    ObjState::ExpectColon => {
                        out.push_str(": ");
                    }
                }
            }
            Some(Frame::InArray { node, state, count }) => {
                let n = self.schema.node(*node);
                match state {
                    ArrState::StartOrValue => {
                        if n.min_items.unwrap_or(0) > *count {
                            if let Some(cid) = n.prefix_items.get(*count).copied().or(n.items) {
                                self.schema.forced_value_span(cid, &mut out, 0);
                            }
                        } else if n.max_items == Some(*count) {
                            out.push(']');
                        }
                    }
                    ArrState::AfterValue => {
                        if n.min_items.unwrap_or(0) > *count {
                            out.push_str(", ");
                            if let Some(cid) = n.prefix_items.get(*count).copied().or(n.items) {
                                self.schema.forced_value_span(cid, &mut out, 0);
                            }
                        } else if n.max_items == Some(*count) {
                            out.push(']');
                        }
                    }
                    ArrState::ExpectValueAfterComma => {
                        if let Some(cid) = n.prefix_items.get(*count).copied().or(n.items) {
                            self.schema.forced_value_span(cid, &mut out, 0);
                        }
                    }
                }
            }
            _ => {}
        }
        out
    }

    /// Feed a streamed UTF-8 chunk incrementally token-by-token.
    pub fn push_str(&mut self, chunk: &str) -> FsmStatus {
        for ch in chunk.chars() {
            if self.rejected.is_some() {
                break;
            }
            self.step_char(ch);
            self.bytes_fed += ch.len_utf8();
        }
        self.status()
    }

    /// Signal end-of-stream (completes trailing root numbers/keywords and verifies full closure).
    pub fn finish(&mut self) -> FsmStatus {
        if self.rejected.is_some() {
            return self.status();
        }
        if matches!(self.stack.last(), Some(Frame::InNumber { .. } | Frame::InKeyword { .. })) {
            self.close_scalar_token();
        }
        if self.rejected.is_some() {
            return self.status();
        }
        if self.stack.is_empty() && self.complete {
            FsmStatus::Complete
        } else {
            self.reject("unexpected end of JSON stream before schema completed");
            self.status()
        }
    }

    fn current_path(&self) -> String {
        let mut p = String::from("$");
        for frame in &self.stack {
            match frame {
                Frame::InObject { current_key, .. } if !current_key.is_empty() => {
                    p.push('.');
                    p.push_str(current_key);
                }
                Frame::InArray { count, .. } => {
                    p.push('[');
                    p.push_str(&count.to_string());
                    p.push(']');
                }
                _ => {}
            }
        }
        p
    }

    fn reject(&mut self, reason: impl Into<String>) {
        if self.rejected.is_none() {
            self.rejected = Some(FsmError {
                byte_offset: self.bytes_fed,
                path: self.current_path(),
                reason: reason.into(),
            });
        }
    }

    fn on_value_completed(&mut self) {
        if let Some(parent) = self.stack.last_mut() {
            match parent {
                Frame::InObject { state, current_key, .. } => {
                    current_key.clear();
                    *state = ObjState::AfterValue;
                }
                Frame::InArray { state, count, .. } => {
                    *count += 1;
                    *state = ArrState::AfterValue;
                }
                _ => {}
            }
        } else {
            self.complete = true;
        }
    }

    fn close_scalar_token(&mut self) {
        let Some(frame) = self.stack.pop() else { return };
        match frame {
            Frame::InNumber { node, buf, .. } => {
                let Ok(val) = serde_json::from_str::<Value>(&buf) else {
                    self.reject(format!("invalid JSON number literal {buf:?}"));
                    return;
                };
                if !val.is_number() {
                    self.reject(format!("expected JSON number, got {buf:?}"));
                    return;
                }
                let mut errs = Vec::new();
                self.schema.validate_node(node, &val, &self.current_path(), &mut errs, 0);
                if let Some(e) = errs.into_iter().next() {
                    self.reject(e.message);
                    return;
                }
                self.on_value_completed();
            }
            Frame::InKeyword { node, buf } => {
                let val = match buf.as_str() {
                    "true" => Value::Bool(true),
                    "false" => Value::Bool(false),
                    "null" => Value::Null,
                    _ => {
                        self.reject(format!("invalid JSON literal {buf:?}"));
                        return;
                    }
                };
                let mut errs = Vec::new();
                self.schema.validate_node(node, &val, &self.current_path(), &mut errs, 0);
                if let Some(e) = errs.into_iter().next() {
                    self.reject(e.message);
                    return;
                }
                self.on_value_completed();
            }
            other => {
                self.stack.push(other);
            }
        }
    }

    fn step_char(&mut self, ch: char) {
        if self.complete {
            if !matches!(ch, ' ' | '\t' | '\n' | '\r') {
                self.reject(format!("unexpected trailing character {ch:?} after complete JSON"));
            }
            return;
        }

        // Loop handles scalar token termination followed immediately by a delimiter (`,`, `}`, `]`).
        loop {
            let Some(top) = self.stack.last() else {
                self.complete = true;
                if !matches!(ch, ' ' | '\t' | '\n' | '\r') {
                    self.reject(format!("unexpected trailing character {ch:?}"));
                }
                return;
            };

            match top {
                Frame::InString { .. } => {
                    self.step_string_char(ch);
                    return;
                }
                Frame::InNumber { node, saw_dot, saw_exp, .. } => {
                    let node = *node;
                    let saw_dot = *saw_dot;
                    let saw_exp = *saw_exp;
                    if ch.is_ascii_digit() || matches!(ch, '+' | '-') {
                        if let Some(Frame::InNumber { buf, .. }) = self.stack.last_mut() {
                            buf.push(ch);
                        }
                        return;
                    }
                    if ch == '.' {
                        let n = self.schema.node(node);
                        if (n.types & TY_NUMBER) == 0 && (n.types & TY_INT) != 0 {
                            self.reject("fractional decimal point not allowed for integer schema");
                            return;
                        }
                        if saw_dot || saw_exp {
                            self.reject("duplicate decimal point in number");
                            return;
                        }
                        if let Some(Frame::InNumber { buf, saw_dot: sd, .. }) = self.stack.last_mut() {
                            buf.push('.');
                            *sd = true;
                        }
                        return;
                    }
                    if matches!(ch, 'e' | 'E') {
                        if saw_exp {
                            self.reject("duplicate exponent in number");
                            return;
                        }
                        if let Some(Frame::InNumber { buf, saw_exp: se, .. }) = self.stack.last_mut() {
                            buf.push(ch);
                            *se = true;
                        }
                        return;
                    }
                    // Delimiter ends the number; validate it and re-process `ch` in parent frame!
                    self.close_scalar_token();
                    if self.rejected.is_some() {
                        return;
                    }
                    if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                        return;
                    }
                    continue;
                }
                Frame::InKeyword { node, buf } => {
                    let node = *node;
                    if ch.is_ascii_alphabetic() {
                        let mut next = buf.clone();
                        next.push(ch);
                        let n = self.schema.node(node);
                        let allow_bool = (n.types & TY_BOOL) != 0;
                        let allow_null = (n.types & TY_NULL) != 0;
                        let valid_prefix = (allow_bool && ("true".starts_with(&next) || "false".starts_with(&next)))
                            || (allow_null && "null".starts_with(&next));
                        if !valid_prefix {
                            self.reject(format!("unexpected keyword prefix {next:?}"));
                            return;
                        }
                        if let Some(Frame::InKeyword { buf: b, .. }) = self.stack.last_mut() {
                            b.push(ch);
                        }
                        return;
                    }
                    self.close_scalar_token();
                    if self.rejected.is_some() {
                        return;
                    }
                    if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                        return;
                    }
                    continue;
                }
                Frame::ExpectValue { node } => {
                    if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                        return;
                    }
                    let node = *node;
                    self.stack.pop();
                    self.start_value(node, ch);
                    return;
                }
                Frame::InObject { node, state, seen_keys, .. } => {
                    if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                        return;
                    }
                    let node = *node;
                    let state = *state;
                    match state {
                        ObjState::StartOrKey => match ch {
                            '}' => {
                                let n = self.schema.node(node);
                                for req in &n.required {
                                    if !seen_keys.iter().any(|k| k == req) {
                                        self.reject(format!("missing required property '{req}'"));
                                        return;
                                    }
                                }
                                self.stack.pop();
                                self.on_value_completed();
                                return;
                            }
                            '"' => {
                                self.stack.push(Frame::InString {
                                    node,
                                    buf: String::new(),
                                    esc: StrEsc::None,
                                    is_key: true,
                                    char_count: 0,
                                });
                                return;
                            }
                            _ => {
                                self.reject(format!("expected object key '\"' or '}}', got {ch:?}"));
                                return;
                            }
                        },
                        ObjState::ExpectKeyAfterComma => match ch {
                            '"' => {
                                self.stack.push(Frame::InString {
                                    node,
                                    buf: String::new(),
                                    esc: StrEsc::None,
                                    is_key: true,
                                    char_count: 0,
                                });
                                return;
                            }
                            _ => {
                                self.reject(format!("expected object key '\"' after ',', got {ch:?}"));
                                return;
                            }
                        },
                        ObjState::ExpectColon => {
                            if ch != ':' {
                                self.reject(format!("expected ':' after object key, got {ch:?}"));
                                return;
                            }
                            let key = match self.stack.last() {
                                Some(Frame::InObject { current_key, .. }) => current_key.clone(),
                                _ => String::new(),
                            };
                            let n = self.schema.node(node);
                            let child = if let Some(&(_, cid)) = n.properties.iter().find(|(pk, _)| pk == &key) {
                                cid
                            } else {
                                match n.additional_properties {
                                    AdditionalProps::AllowAny => {
                                        // Use a synthetic unconstrained node? Simply reuse root if TY_ANY,
                                        // or check if we need a dedicated any-node: push ExpectValue with any.
                                        self.any_node()
                                    }
                                    AdditionalProps::Schema(cid) => cid,
                                    AdditionalProps::Deny => {
                                        self.reject(format!("unexpected additional property '{key}'"));
                                        return;
                                    }
                                }
                            };
                            self.stack.push(Frame::ExpectValue { node: child });
                            return;
                        }
                        ObjState::AfterValue => match ch {
                            ',' => {
                                if let Some(Frame::InObject { state: s, .. }) = self.stack.last_mut() {
                                    *s = ObjState::ExpectKeyAfterComma;
                                }
                                return;
                            }
                            '}' => {
                                let n = self.schema.node(node);
                                for req in &n.required {
                                    if !seen_keys.iter().any(|k| k == req) {
                                        self.reject(format!("missing required property '{req}'"));
                                        return;
                                    }
                                }
                                self.stack.pop();
                                self.on_value_completed();
                                return;
                            }
                            _ => {
                                self.reject(format!("expected ',' or '}}' in object, got {ch:?}"));
                                return;
                            }
                        },
                    }
                }
                Frame::InArray { node, state, count } => {
                    if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                        return;
                    }
                    let node = *node;
                    let state = *state;
                    let count = *count;
                    match state {
                        ArrState::StartOrValue => {
                            if ch == ']' {
                                let n = self.schema.node(node);
                                if let Some(min) = n.min_items {
                                    if count < min {
                                        self.reject(format!("array length {count} < minItems {min}"));
                                        return;
                                    }
                                }
                                self.stack.pop();
                                self.on_value_completed();
                                return;
                            }
                            let n = self.schema.node(node);
                            if let Some(max) = n.max_items {
                                if count >= max {
                                    self.reject(format!("array length exceeds maxItems {max}"));
                                    return;
                                }
                            }
                            let child = n.prefix_items.get(count).copied().or(n.items).unwrap_or_else(|| self.any_node());
                            self.start_value(child, ch);
                            return;
                        }
                        ArrState::ExpectValueAfterComma => {
                            let n = self.schema.node(node);
                            if let Some(max) = n.max_items {
                                if count >= max {
                                    self.reject(format!("array length exceeds maxItems {max}"));
                                    return;
                                }
                            }
                            let child = n.prefix_items.get(count).copied().or(n.items).unwrap_or_else(|| self.any_node());
                            self.start_value(child, ch);
                            return;
                        }
                        ArrState::AfterValue => match ch {
                            ',' => {
                                if let Some(Frame::InArray { state: s, .. }) = self.stack.last_mut() {
                                    *s = ArrState::ExpectValueAfterComma;
                                }
                                return;
                            }
                            ']' => {
                                let n = self.schema.node(node);
                                if let Some(min) = n.min_items {
                                    if count < min {
                                        self.reject(format!("array length {count} < minItems {min}"));
                                        return;
                                    }
                                }
                                self.stack.pop();
                                self.on_value_completed();
                                return;
                            }
                            _ => {
                                self.reject(format!("expected ',' or ']' in array, got {ch:?}"));
                                return;
                            }
                        },
                    }
                }
            }
        }
    }

    fn any_node(&mut self) -> NodeId {
        let id = NodeId(self.schema.nodes.len());
        self.schema.nodes.push(SchemaNode::default());
        id
    }

    fn start_value(&mut self, node: NodeId, ch: char) {
        let n = self.schema.node(node);
        let types = n.types;
        match ch {
            '{' => {
                if (types & TY_OBJECT) == 0 {
                    self.reject("unexpected '{': schema does not allow object");
                    return;
                }
                self.stack.push(Frame::InObject {
                    node,
                    state: ObjState::StartOrKey,
                    seen_keys: Vec::new(),
                    current_key: String::new(),
                });
            }
            '[' => {
                if (types & TY_ARRAY) == 0 {
                    self.reject("unexpected '[': schema does not allow array");
                    return;
                }
                self.stack.push(Frame::InArray {
                    node,
                    state: ArrState::StartOrValue,
                    count: 0,
                });
            }
            '"' => {
                if (types & TY_STRING) == 0 {
                    self.reject("unexpected '\"': schema does not allow string");
                    return;
                }
                self.stack.push(Frame::InString {
                    node,
                    buf: String::new(),
                    esc: StrEsc::None,
                    is_key: false,
                    char_count: 0,
                });
            }
            '-' | '0'..='9' => {
                if (types & (TY_INT | TY_NUMBER)) == 0 {
                    self.reject(format!("unexpected {ch:?}: schema does not allow number"));
                    return;
                }
                self.stack.push(Frame::InNumber {
                    node,
                    buf: ch.to_string(),
                    saw_dot: false,
                    saw_exp: false,
                });
            }
            't' | 'f' => {
                if (types & TY_BOOL) == 0 {
                    self.reject(format!("unexpected {ch:?}: schema does not allow boolean"));
                    return;
                }
                self.stack.push(Frame::InKeyword {
                    node,
                    buf: ch.to_string(),
                });
            }
            'n' => {
                if (types & TY_NULL) == 0 {
                    self.reject("unexpected 'n': schema does not allow null");
                    return;
                }
                self.stack.push(Frame::InKeyword {
                    node,
                    buf: "n".into(),
                });
            }
            _ => {
                self.reject(format!("unexpected character {ch:?} starting JSON value"));
            }
        }
    }

    fn step_string_char(&mut self, ch: char) {
        let Some(Frame::InString { node, mut buf, mut esc, is_key, mut char_count }) = self.stack.pop() else {
            return;
        };
        let mut decoded_char: Option<char> = None;
        match esc {
            StrEsc::None => match ch {
                '"' => {
                    // String completed!
                    if is_key {
                        let n = self.schema.node(node);
                        let known = n.properties.iter().any(|(pk, _)| pk == &buf);
                        if !known && n.additional_properties == AdditionalProps::Deny {
                            self.reject(format!("unexpected additional property '{buf}'"));
                            return;
                        }
                        if let Some(Frame::InObject { state, seen_keys, current_key, .. }) = self.stack.last_mut() {
                            if !seen_keys.iter().any(|k| k == &buf) {
                                seen_keys.push(buf.clone());
                            }
                            *current_key = buf;
                            *state = ObjState::ExpectColon;
                        }
                    } else {
                        let val = Value::String(buf);
                        let mut errs = Vec::new();
                        self.schema.validate_node(node, &val, &self.current_path(), &mut errs, 0);
                        if let Some(e) = errs.into_iter().next() {
                            self.reject(e.message);
                            return;
                        }
                        self.on_value_completed();
                    }
                    return;
                }
                '\\' => {
                    esc = StrEsc::Slash;
                }
                c if (c as u32) < 0x20 => {
                    self.reject(format!("unescaped control character U+{:04X} in string", c as u32));
                    return;
                }
                c => {
                    decoded_char = Some(c);
                }
            },
            StrEsc::Slash => match ch {
                '"' => { decoded_char = Some('"'); esc = StrEsc::None; }
                '\\' => { decoded_char = Some('\\'); esc = StrEsc::None; }
                '/' => { decoded_char = Some('/'); esc = StrEsc::None; }
                'b' => { decoded_char = Some('\u{08}'); esc = StrEsc::None; }
                'f' => { decoded_char = Some('\u{0C}'); esc = StrEsc::None; }
                'n' => { decoded_char = Some('\n'); esc = StrEsc::None; }
                'r' => { decoded_char = Some('\r'); esc = StrEsc::None; }
                't' => { decoded_char = Some('\t'); esc = StrEsc::None; }
                'u' => { esc = StrEsc::Hex(0, 0); }
                _ => {
                    self.reject(format!("invalid JSON string escape \\{ch}"));
                    return;
                }
            },
            StrEsc::Hex(digits, acc) => {
                let Some(d) = ch.to_digit(16) else {
                    self.reject(format!("invalid hex digit {ch:?} in \\u escape"));
                    return;
                };
                let next_acc = (acc << 4) | (d as u16);
                if digits == 3 {
                    decoded_char = Some(char::from_u32(next_acc as u32).unwrap_or('\u{FFFD}'));
                    esc = StrEsc::None;
                } else {
                    esc = StrEsc::Hex(digits + 1, next_acc);
                }
            }
        }

        if let Some(c) = decoded_char {
            buf.push(c);
            char_count += 1;
            if !is_key {
                let n = self.schema.node(node);
                if let Some(max) = n.max_length {
                    if char_count > max {
                        self.reject(format!("string exceeds maxLength {max}"));
                        return;
                    }
                }
                if let Some(Value::String(cs)) = &n.const_val {
                    if !cs.starts_with(&buf) {
                        self.reject(format!("string prefix {buf:?} diverges from const {cs:?}"));
                        return;
                    }
                }
                if let Some(enums) = &n.enum_vals {
                    if enums.iter().all(Value::is_string)
                        && !enums.iter().filter_map(Value::as_str).any(|es| es.starts_with(&buf))
                    {
                        self.reject(format!("string prefix {buf:?} cannot match any allowed enum value"));
                        return;
                    }
                }
            }
        }

        self.stack.push(Frame::InString {
            node,
            buf,
            esc,
            is_key,
            char_count,
        });
    }
}


// ------------------------------------------------------------------ Real-Time Vocab Bitset Index (Wave 5N)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskMode {
    /// Strict JSON stream (Draft-07 `response_format: json_schema`).
    Json,
    /// Scoped DSML tool-parameter value stream (`<｜DSML｜ parameter name="..." string="true|false">...`).
    DsmlParam { is_string: bool },
}

const VM_EMPTY: u16 = 1 << 0;
const VM_SPECIAL: u16 = 1 << 1;
const VM_WS_ONLY: u16 = 1 << 2;
const VM_STR_BODY_SAFE: u16 = 1 << 3;
const VM_HAS_QUOTE_OR_BS: u16 = 1 << 4;

fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Fast, zero-dependency vocabulary byte table + prefix buckets for computing 4,040-word
/// Whitespace before `>`; text after `>` belongs to the next parser state.
/// A BPE token can end partway through a Unicode whitespace character.
fn viable_close_suffix(bytes: &[u8]) -> bool {
    let gt = bytes.iter().position(|&b| b == b'>');
    let prefix = &bytes[..gt.unwrap_or(bytes.len())];
    match std::str::from_utf8(prefix) {
        Ok(s) => s.trim().is_empty(),
        Err(e) if gt.is_none() && e.error_len().is_none() => {
            let (complete, partial) = prefix.split_at(e.valid_up_to());
            std::str::from_utf8(complete).is_ok_and(|s| s.trim().is_empty()) &&
                ['\u{0085}', '\u{00a0}', '\u{1680}', '\u{2000}', '\u{2001}', '\u{2002}',
                 '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}', '\u{2007}', '\u{2008}',
                 '\u{2009}', '\u{200a}', '\u{2028}', '\u{2029}', '\u{202f}', '\u{205f}', '\u{3000}']
                    .into_iter().any(|c| c.encode_utf8(&mut [0; 4]).as_bytes().starts_with(partial))
        }
        Err(_) => false,
    }
}

/// `kTokenMask` (`0x06`) allowed-token bitsets in sub-millisecond time.
pub struct VocabMaskIndex {
    vocab_size: usize,
    arena: Vec<u8>,
    offsets: Vec<u32>,
    flags: Vec<u16>,
    first_byte: Vec<Vec<u32>>,
    ws_words: Vec<u32>,
    str_body_safe_words: Vec<u32>,
    quote_or_bs_ids: Vec<u32>,
    dsml_close_tag: String,
    dsml_close_prefix_ids: Vec<u32>,
    // One mask for each remaining name suffix, one terminator, one fresh marker.
    dsml_parameter_close_masks: [std::sync::OnceLock<Option<Box<[u32]>>>; 11],
}

impl VocabMaskIndex {
    pub fn build(tok: &crate::tokenizer::Tokenizer) -> Self {
        let vocab_size = tok.vocab_size();
        let mut arena = Vec::with_capacity(vocab_size * 6);
        let mut offsets = Vec::with_capacity(vocab_size + 1);
        offsets.push(0);
        let mut flags = Vec::with_capacity(vocab_size);
        let mut first_byte: Vec<Vec<u32>> = vec![Vec::new(); 256];
        let mut ws_words = vec![0u32; crate::protocol::TOKEN_MASK_WORDS];
        let mut str_body_safe_words = vec![0u32; crate::protocol::TOKEN_MASK_WORDS];
        let mut quote_or_bs_ids = Vec::new();
        let dsml_close_tag = format!("</{} parameter>", crate::encoding::DSML);
        let dsml_close_bytes = dsml_close_tag.as_bytes();
        let mut dsml_close_prefix_ids = Vec::new();

        let cap_v = vocab_size.min(crate::protocol::TOKEN_MASK_VOCAB);
        for id in 0..vocab_size {
            let bs = tok.token_bytes(id as u32);
            arena.extend_from_slice(bs);
            offsets.push(arena.len() as u32);

            let mut f = 0u16;
            if bs.is_empty() {
                f |= VM_EMPTY;
            }
            if tok.is_special(id as u32) || tok.is_added(id as u32) {
                f |= VM_SPECIAL;
            }
            if !bs.is_empty() && bs.iter().all(|&b| is_json_ws(b)) {
                f |= VM_WS_ONLY;
                if (f & VM_SPECIAL) == 0 && id < cap_v {
                    ws_words[id >> 5] |= 1u32 << (id & 31);
                }
            }
            let has_qbs = bs.iter().any(|&b| b == b'"' || b == b'\\');
            if has_qbs {
                f |= VM_HAS_QUOTE_OR_BS;
                if (f & VM_SPECIAL) == 0 && id < cap_v {
                    quote_or_bs_ids.push(id as u32);
                }
            } else if !bs.is_empty() && (f & VM_SPECIAL) == 0 && id < cap_v {
                if let Ok(s) = std::str::from_utf8(bs) {
                    if s.bytes().all(|b| b >= 0x20) {
                        f |= VM_STR_BODY_SAFE;
                        str_body_safe_words[id >> 5] |= 1u32 << (id & 31);
                    }
                }
            }
            if !bs.is_empty() && (f & VM_SPECIAL) == 0 && id < cap_v {
                first_byte[bs[0] as usize].push(id as u32);
            }
            if id < cap_v && !bs.is_empty() {
                let trim = trim_leading_ws(bs);
                if !trim.is_empty()
                    && (dsml_close_bytes.starts_with(trim)
                        || (trim.starts_with(dsml_close_bytes)
                            && trim[dsml_close_bytes.len()..].iter().all(|&b| is_json_ws(b))))
                {
                    dsml_close_prefix_ids.push(id as u32);
                }
            }
            flags.push(f);
        }

        VocabMaskIndex {
            vocab_size,
            arena,
            offsets,
            flags,
            first_byte,
            ws_words,
            str_body_safe_words,
            quote_or_bs_ids,
            dsml_close_tag,
            dsml_close_prefix_ids,
            dsml_parameter_close_masks: std::array::from_fn(|_| std::sync::OnceLock::new()),
        }
    }

    /// Protect a trusted parameter close without forcing an ambiguous marker
    /// to become syntax. Before keyword commitment, remove only token pieces
    /// that finish the keyword and already make its tail unrecoverable. After
    /// commitment the released parser can accept only whitespace and `>`.
    pub(crate) fn parameter_close_mask(&self, tail: &str, pending: &[u8]) -> Option<std::borrow::Cow<'_, [u32]>> {
        use crate::dsml_atomic::PARAM_CLOSE_NAMES;
        let name = PARAM_CLOSE_NAMES[1];
        let tail_without_space = tail.strip_prefix(' ').unwrap_or(tail);
        let phase = if tail.is_empty() { name.len() + 1 }
            else if tail_without_space.starts_with(name) { name.len() }
            else if name.starts_with(tail_without_space) { tail_without_space.len() }
            else { return None; };
        if phase == name.len() && !tail_without_space[name.len()..].trim().is_empty() {
            return None;
        }
        if !pending.is_empty() {
            // A pending UTF-8 byte before an ASCII keyword commits to data.
            if phase != name.len() { return Some(std::borrow::Cow::Borrowed(&[])); }
            return self.build_close_mask(phase, pending).map(|w| std::borrow::Cow::Owned(w.into_vec()));
        }
        self.dsml_parameter_close_masks[phase].get_or_init(|| self.build_close_mask(phase, &[]))
            .as_deref().map(std::borrow::Cow::Borrowed)
    }

    fn build_close_mask(&self, phase: usize, pending: &[u8]) -> Option<Box<[u32]>> {
        let [spaced, name] = crate::dsml_atomic::PARAM_CLOSE_NAMES.map(str::as_bytes);
        let committed = name.len();
        let start = committed + 1;
        let cap = self.vocab_size.min(crate::protocol::TOKEN_MASK_VOCAB);
        let mut words = vec![0u32; crate::protocol::TOKEN_MASK_WORDS];
        if phase != committed {
            for id in 0..cap { Self::set_bit(&mut words, id as u32); }
        }
        // The leading bytes of all whitespace accepted by Rust str::trim, or
        // the terminator. Partial UTF-8 whitespace uses the same test below.
        let first: &[u8] = if !pending.is_empty() { &(0x80..=0xbf).collect::<Vec<u8>>() }
            else if phase == start { b" p" }
            else if phase == committed { b"> \t\r\n\x0b\x0c\xc2\xe1\xe2\xe3" }
            else { &name[phase..phase+1] };
        let mut bytes = Vec::new();
        for &b in first {
            for &id in &self.first_byte[b as usize] {
                let piece = self.token_bytes(id);
                if phase == committed {
                    if pending.is_empty() {
                        if viable_close_suffix(piece) { Self::set_bit(&mut words, id); }
                    } else {
                        bytes.clear(); bytes.extend_from_slice(pending); bytes.extend_from_slice(piece);
                        if viable_close_suffix(&bytes) { Self::set_bit(&mut words, id); }
                    }
                } else {
                    let rem = if phase == start { piece.strip_prefix(spaced).or_else(|| piece.strip_prefix(name)) }
                        else { piece.strip_prefix(&name[phase..]) };
                    if rem.is_some_and(|suffix| !viable_close_suffix(suffix)) {
                        words[id as usize >> 5] &= !(1u32 << (id & 31));
                    }
                }
            }
        }
        non_empty_mask(words).map(Vec::into_boxed_slice)
    }

    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let i = id as usize;
        if i >= self.vocab_size {
            return &[];
        }
        let s = self.offsets[i] as usize;
        let e = self.offsets[i + 1] as usize;
        &self.arena[s..e]
    }

    #[inline]
    fn set_bit(words: &mut [u32], id: u32) {
        let i = id as usize;
        if i < crate::protocol::TOKEN_MASK_VOCAB {
            words[i >> 5] |= 1u32 << (i & 31);
        }
    }

    #[inline]
    fn or_words(dst: &mut [u32], src: &[u32]) {
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            *d |= *s;
        }
    }

    /// Compute a 4,040-word allowed-token bitset for the current FSM state and mode.
    /// Returns `None` when no constraint applies, FSM is rejected, or bitset would be empty
    /// (ensuring streaming never stalls).
    pub fn allowed_token_mask(&self, fsm: &JsonSchemaFsm, eos_ids: &[u32], mode: MaskMode) -> Option<Vec<u32>> {
        if fsm.is_rejected() {
            return None;
        }
        match mode {
            MaskMode::Json => self.mask_json(fsm, eos_ids),
            MaskMode::DsmlParam { is_string } => self.mask_dsml_param(fsm, is_string),
        }
    }

    fn mask_json(&self, fsm: &JsonSchemaFsm, eos_ids: &[u32]) -> Option<Vec<u32>> {
        let mut words = vec![0u32; crate::protocol::TOKEN_MASK_WORDS];
        if fsm.is_complete() {
            Self::or_words(&mut words, &self.ws_words);
            for &eos in eos_ids {
                Self::set_bit(&mut words, eos);
            }
            return non_empty_mask(words);
        }
        let top = fsm.stack.last()?;
        match top {
            Frame::ExpectValue { node } | Frame::InKeyword { node, .. } => {
                if let Some(lits) = fsm.expected_literals(*node) {
                    let prefix = match top {
                        Frame::InKeyword { buf, .. } => buf.as_str(),
                        _ => "",
                    };
                    let rems: Vec<&str> = lits.iter().filter_map(|s| s.strip_prefix(prefix)).collect();
                    if rems.is_empty() {
                        return None;
                    }
                    let allow_ws = matches!(top, Frame::ExpectValue { .. });
                    self.fill_literal_candidates(fsm, &rems, allow_ws, true, &mut words);
                    if words.iter().all(|&w| w == 0) {
                        return None;
                    }
                    return Some(words);
                }
                let n = fsm.schema.node(*node);
                let mut fb_mask = [false; 256];
                if matches!(top, Frame::ExpectValue { .. }) {
                    for b in [b' ', b'\t', b'\n', b'\r'] {
                        fb_mask[b as usize] = true;
                    }
                }
                if (n.types & TY_STRING) != 0 { fb_mask[b'"' as usize] = true; }
                if (n.types & (TY_INT | TY_NUMBER)) != 0 {
                    fb_mask[b'-' as usize] = true;
                    for b in b'0'..=b'9' { fb_mask[b as usize] = true; }
                }
                if (n.types & TY_BOOL) != 0 { fb_mask[b't' as usize] = true; fb_mask[b'f' as usize] = true; }
                if (n.types & TY_NULL) != 0 { fb_mask[b'n' as usize] = true; }
                if (n.types & TY_OBJECT) != 0 { fb_mask[b'{' as usize] = true; }
                if (n.types & TY_ARRAY) != 0 { fb_mask[b'[' as usize] = true; }
                self.fill_by_first_bytes(fsm, &fb_mask, &mut words);
                non_empty_mask(words)
            }
            Frame::InNumber { node, saw_dot, saw_exp, buf } => {
                let n = fsm.schema.node(*node);
                let allow_frac = (n.types & TY_NUMBER) != 0;
                let mut fb_mask = [false; 256];
                for b in b'0'..=b'9' { fb_mask[b as usize] = true; }
                if allow_frac && !*saw_dot && !*saw_exp { fb_mask[b'.' as usize] = true; }
                if !*saw_exp && buf.bytes().any(|b| b.is_ascii_digit()) {
                    fb_mask[b'e' as usize] = true;
                    fb_mask[b'E' as usize] = true;
                }
                if *saw_exp && buf.ends_with(['e', 'E']) {
                    fb_mask[b'+' as usize] = true;
                    fb_mask[b'-' as usize] = true;
                }
                // Closing delimiters / whitespace allowed once number is non-empty valid prefix
                if !buf.is_empty() && buf != "-" {
                    for b in [b' ', b'\t', b'\n', b'\r', b',', b'}', b']'] {
                        fb_mask[b as usize] = true;
                    }
                    if fsm.stack.len() == 1 {
                        for &eos in eos_ids {
                            if let Ok(mut p) = std::result::Result::<_, ()>::Ok(fsm.clone()) {
                                p.close_scalar_token();
                                if p.is_complete() {
                                    Self::set_bit(&mut words, eos);
                                }
                            }
                        }
                    }
                }
                self.fill_by_first_bytes(fsm, &fb_mask, &mut words);
                non_empty_mask(words)
            }
            Frame::InString { node, is_key: false, .. } => {
                let n = fsm.schema.node(*node);
                if let Some(rems) = fsm.allowed_str_suffixes(*node) {
                    let mut quoted_rems = Vec::with_capacity(rems.len());
                    for r in &rems {
                        let mut q = r.clone();
                        q.push('"');
                        quoted_rems.push(q);
                    }
                    let refs: Vec<&str> = quoted_rems.iter().map(String::as_str).collect();
                    self.fill_literal_candidates(fsm, &refs, false, true, &mut words);
                    return non_empty_mask(words);
                }
                if n.max_length.is_none() {
                    Self::or_words(&mut words, &self.str_body_safe_words);
                    for &id in &self.quote_or_bs_ids {
                        if fsm.probe_bytes(self.token_bytes(id)).is_some() {
                            Self::set_bit(&mut words, id);
                        }
                    }
                    return non_empty_mask(words);
                }
                None
            }
            Frame::InObject { node, state, seen_keys, .. } => {
                let n = fsm.schema.node(*node);
                let mut fb_mask = [false; 256];
                for b in [b' ', b'\t', b'\n', b'\r'] { fb_mask[b as usize] = true; }
                match state {
                    ObjState::ExpectColon => fb_mask[b':' as usize] = true,
                    ObjState::AfterValue => {
                        fb_mask[b',' as usize] = true;
                        let reqs = fsm.schema.ordered_required_keys(*node);
                        if reqs.iter().all(|k| seen_keys.iter().any(|s| s == k)) {
                            fb_mask[b'}' as usize] = true;
                        }
                    }
                    ObjState::StartOrKey => {
                        fb_mask[b'"' as usize] = true;
                        let reqs = fsm.schema.ordered_required_keys(*node);
                        if reqs.iter().all(|k| seen_keys.iter().any(|s| s == k)) {
                            fb_mask[b'}' as usize] = true;
                        }
                    }
                    ObjState::ExpectKeyAfterComma => fb_mask[b'"' as usize] = true,
                }
                if matches!(state, ObjState::StartOrKey | ObjState::ExpectKeyAfterComma)
                    && n.additional_properties == AdditionalProps::Deny
                {
                    let mut allowed_keys: Vec<String> = n
                        .properties
                        .iter()
                        .filter(|(k, _)| !seen_keys.iter().any(|s| s == k))
                        .map(|(k, _)| {
                            let mut s = String::new();
                            crate::pyjson::write_str(&mut s, k);
                            s
                        })
                        .collect();
                    let reqs = fsm.schema.ordered_required_keys(*node);
                    if *state == ObjState::StartOrKey && reqs.iter().all(|k| seen_keys.iter().any(|s| s == k)) {
                        allowed_keys.push("}".into());
                    }
                    let refs: Vec<&str> = allowed_keys.iter().map(String::as_str).collect();
                    self.fill_literal_candidates(fsm, &refs, true, true, &mut words);
                    return non_empty_mask(words);
                }
                self.fill_by_first_bytes(fsm, &fb_mask, &mut words);
                non_empty_mask(words)
            }
            Frame::InArray { state, .. } => {
                let mut fb_mask = [false; 256];
                for b in [b' ', b'\t', b'\n', b'\r'] { fb_mask[b as usize] = true; }
                match state {
                    ArrState::AfterValue => {
                        fb_mask[b',' as usize] = true;
                        fb_mask[b']' as usize] = true;
                    }
                    ArrState::StartOrValue | ArrState::ExpectValueAfterComma => {
                        if *state == ArrState::StartOrValue { fb_mask[b']' as usize] = true; }
                        for b in [b'"', b'-', b't', b'f', b'n', b'{', b'['] { fb_mask[b as usize] = true; }
                        for b in b'0'..=b'9' { fb_mask[b as usize] = true; }
                    }
                }
                self.fill_by_first_bytes(fsm, &fb_mask, &mut words);
                non_empty_mask(words)
            }
            Frame::InString { is_key: true, .. } => None,
        }
    }

    fn mask_dsml_param(&self, fsm: &JsonSchemaFsm, is_string: bool) -> Option<Vec<u32>> {
        let (node_id, node_is_str) = fsm.active_constrained_value()?;
        let eff_is_str = is_string || node_is_str;
        let close = self.dsml_close_tag.as_bytes();
        let mut words = vec![0u32; crate::protocol::TOKEN_MASK_WORDS];

        if eff_is_str {
            let rems = fsm.allowed_str_suffixes(node_id)?;
            let mut firsts = [false; 256];
            let mut allow_close = false;
            for r in &rems {
                if let Some(&b) = r.as_bytes().first() {
                    firsts[b as usize] = true;
                } else {
                    allow_close = true;
                }
            }
            if allow_close {
                for &id in &self.dsml_close_prefix_ids {
                    Self::set_bit(&mut words, id);
                }
            }
            for b in 0..256 {
                if !firsts[b] {
                    continue;
                }
                for &id in &self.first_byte[b] {
                    let tb = self.token_bytes(id);
                    let ok = rems.iter().any(|r| {
                        let rb = r.as_bytes();
                        if rb.starts_with(tb) {
                            return true;
                        }
                        if tb.starts_with(rb) {
                            let tail = &tb[rb.len()..];
                            return tail.is_empty()
                                || close.starts_with(tail)
                                || (tail.starts_with(close)
                                    && tail[close.len()..].iter().all(|&c| is_json_ws(c)));
                        }
                        false
                    });
                    if ok {
                        Self::set_bit(&mut words, id);
                    }
                }
            }
            return non_empty_mask(words);
        }

        // Non-string DSML param value (boolean, null, integer, number, non-string enum/const):
        // allow valid JSON value tokens AND `</｜DSML｜ parameter>` once the value closes cleanly.
        let can_close_now = match fsm.stack.last() {
            Some(Frame::InNumber { .. } | Frame::InKeyword { .. }) => {
                let mut p = fsm.clone();
                p.close_scalar_token();
                !p.is_rejected()
            }
            _ => fsm.is_complete(),
        };
        if can_close_now {
            for &id in &self.dsml_close_prefix_ids {
                Self::set_bit(&mut words, id);
            }
        }
        if let Some(lits) = fsm.expected_literals(node_id) {
            let prefix = match fsm.stack.last() {
                Some(Frame::InKeyword { buf, .. }) => buf.as_str(),
                _ => "",
            };
            let rems: Vec<&str> = lits.iter().filter_map(|s| s.strip_prefix(prefix)).collect();
            let mut firsts = [false; 256];
            for b in [b' ', b'\t', b'\n', b'\r'] {
                firsts[b as usize] = true;
            }
            for r in &rems {
                if let Some(&b) = r.as_bytes().first() {
                    firsts[b as usize] = true;
                }
            }
            for b in 0..256 {
                if !firsts[b] {
                    continue;
                }
                for &id in &self.first_byte[b] {
                    let tb = self.token_bytes(id);
                    let t = trim_leading_ws(tb);
                    if t.is_empty() {
                        Self::set_bit(&mut words, id);
                        continue;
                    }
                    let ok = rems.iter().any(|r| {
                        let rb = r.as_bytes();
                        if rb.starts_with(t) {
                            return true;
                        }
                        if t.starts_with(rb) {
                            let tail = trim_leading_ws(&t[rb.len()..]);
                            return tail.is_empty()
                                || close.starts_with(tail)
                                || (tail.starts_with(close)
                                    && tail[close.len()..].iter().all(|&c| is_json_ws(c)));
                        }
                        false
                    });
                    if ok {
                        Self::set_bit(&mut words, id);
                    }
                }
            }
            return non_empty_mask(words);
        }

        // Integer / number DSML parameter value
        let n = fsm.schema.node(node_id);
        let allow_frac = (n.types & TY_NUMBER) != 0;
        let mut firsts = [false; 256];
        for b in b'0'..=b'9' { firsts[b as usize] = true; }
        match fsm.stack.last() {
            Some(Frame::ExpectValue { .. }) => {
                firsts[b'-' as usize] = true;
                for b in [b' ', b'\t', b'\n', b'\r'] { firsts[b as usize] = true; }
            }
            Some(Frame::InNumber { saw_dot, saw_exp, buf, .. }) => {
                if allow_frac && !*saw_dot && !*saw_exp { firsts[b'.' as usize] = true; }
                if !*saw_exp && buf.bytes().any(|b| b.is_ascii_digit()) {
                    firsts[b'e' as usize] = true;
                    firsts[b'E' as usize] = true;
                }
                if *saw_exp && buf.ends_with(['e', 'E']) {
                    firsts[b'+' as usize] = true;
                    firsts[b'-' as usize] = true;
                }
            }
            _ => return None,
        }
        for b in 0..256 {
            if !firsts[b] {
                continue;
            }
            for &id in &self.first_byte[b] {
                let tb = self.token_bytes(id);
                if let Some(lt) = tb.iter().position(|&c| c == b'<') {
                    let (val_part, tag_part) = tb.split_at(lt);
                    let tag_ok = close.starts_with(tag_part)
                        || (tag_part.starts_with(close)
                            && tag_part[close.len()..].iter().all(|&c| is_json_ws(c)));
                    if tag_ok {
                        let mut p = fsm.clone();
                        if !val_part.is_empty() {
                            if let Ok(vs) = std::str::from_utf8(val_part) {
                                if matches!(p.push_str(vs), FsmStatus::Rejected(_)) {
                                    continue;
                                }
                            } else {
                                continue;
                            }
                        }
                        if matches!(p.stack.last(), Some(Frame::InNumber { .. })) {
                            p.close_scalar_token();
                            if !p.is_rejected() {
                                Self::set_bit(&mut words, id);
                            }
                        }
                    }
                } else if fsm.probe_bytes(tb).is_some() {
                    Self::set_bit(&mut words, id);
                }
            }
        }
        non_empty_mask(words)
    }

    fn fill_by_first_bytes(&self, fsm: &JsonSchemaFsm, fb_mask: &[bool; 256], words: &mut [u32]) {
        for b in 0..256 {
            if !fb_mask[b] {
                continue;
            }
            for &id in &self.first_byte[b] {
                if (self.flags[id as usize] & VM_WS_ONLY) != 0 {
                    Self::set_bit(words, id);
                } else if fsm.probe_bytes(self.token_bytes(id)).is_some() {
                    Self::set_bit(words, id);
                }
            }
        }
    }

    fn fill_literal_candidates(
        &self,
        fsm: &JsonSchemaFsm,
        rems: &[&str],
        allow_ws: bool,
        allow_trailing_via_fsm: bool,
        words: &mut [u32],
    ) {
        let mut firsts = [false; 256];
        if allow_ws {
            for b in [b' ', b'\t', b'\n', b'\r'] {
                firsts[b as usize] = true;
            }
        }
        for r in rems {
            if let Some(&b) = r.as_bytes().first() {
                firsts[b as usize] = true;
            }
        }
        for b in 0..256 {
            if !firsts[b] {
                continue;
            }
            for &id in &self.first_byte[b] {
                let tb = self.token_bytes(id);
                let t = if allow_ws { trim_leading_ws(tb) } else { tb };
                if allow_ws && t.is_empty() {
                    Self::set_bit(words, id);
                    continue;
                }
                let quick_prefix = rems.iter().any(|r| r.as_bytes().starts_with(t));
                if quick_prefix {
                    Self::set_bit(words, id);
                    continue;
                }
                if allow_trailing_via_fsm && rems.iter().any(|r| t.starts_with(r.as_bytes())) {
                    if fsm.probe_bytes(tb).is_some() {
                        Self::set_bit(words, id);
                    }
                }
            }
        }
    }
}

#[inline]
fn trim_leading_ws(mut b: &[u8]) -> &[u8] {
    while let Some(&c) = b.first() {
        if is_json_ws(c) {
            b = &b[1..];
        } else {
            break;
        }
    }
    b
}

#[inline]
fn non_empty_mask(words: Vec<u32>) -> Option<Vec<u32>> {
    if words.iter().any(|&w| w != 0) { Some(words) } else { None }
}

// ------------------------------------------------------------------ Deterministic Schema Repair

/// Extract the outermost balanced JSON object/array from text (tolerating prose wrappers or fences).
fn extract_json_candidate(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(rest) = s.strip_prefix("```") {
        if let Some(nl) = rest.find('\n') {
            s = rest[nl + 1..].trim_start();
        } else {
            s = rest.trim_start();
        }
        if let Some(body) = s.strip_suffix("```") {
            s = body.trim_end();
        }
    }
    if serde_json::from_str::<Value>(s).is_ok() {
        return s.to_string();
    }
    if let Some(start) = s.find(['{', '[']) {
        let open = s.as_bytes()[start];
        let close = if open == b'{' { b'}' } else { b']' };
        let mut depth = 0i32;
        let mut in_str = false;
        let mut quote = b'"';
        let mut escaped = false;
        for (rel, &b) in s[start..].as_bytes().iter().enumerate() {
            if in_str {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == quote {
                    in_str = false;
                }
                continue;
            }
            if b == b'"' || b == b'\'' {
                in_str = true;
                quote = b;
            } else if b == open {
                depth += 1;
            } else if b == close {
                depth -= 1;
                if depth == 0 {
                    return s[start..=start + rel].to_string();
                }
            }
        }
        return s[start..].to_string();
    }
    s.to_string()
}

/// Deterministic zero-latency repair of a JSON string against `schema`:
/// parses/repairs malformed syntax (fences, Python literals, single quotes, trailing commas),
/// strips forbidden additionalProperties, performs unambiguous scalar/enum/array coercions,
/// and returns `(repaired_json, remaining_violations)`.
pub fn repair_json_against_schema(raw: &str, schema: &CompiledSchema) -> Result<(Value, Vec<SchemaViolation>), String> {
    let cand = extract_json_candidate(raw);
    let mut val: Value = match serde_json::from_str(&cand) {
        Ok(v) => v,
        Err(_) => {
            // Try Python-literal / single-quote / trailing-comma sanitizer
            let fixed = sanitize_pythonic_json(&cand);
            serde_json::from_str(&fixed).map_err(|e| format!("unparseable JSON: {e}"))?
        }
    };
    coerce_value_against_node(schema, schema.root, &mut val, 0);
    let violations = schema.validate(&val);
    Ok((val, violations))
}

fn sanitize_pythonic_json(s: &str) -> String {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n + 8);
    let mut i = 0;
    let mut in_double = false;
    while i < n {
        let b = bytes[i];
        if in_double {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            if b == b'\\' && i + 1 < n {
                let nxt = s[i + 1..].chars().next().unwrap();
                out.push(nxt);
                i += 1 + nxt.len_utf8();
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += ch.len_utf8();
            continue;
        }
        match b {
            b'"' => {
                in_double = true;
                out.push('"');
                i += 1;
            }
            b'\'' => {
                out.push('"');
                i += 1;
                while i < n {
                    let ch = s[i..].chars().next().unwrap();
                    if ch == '\\' && i + 1 < n {
                        let esc = s[i + 1..].chars().next().unwrap();
                        if esc == '\'' {
                            out.push('\'');
                        } else {
                            out.push('\\');
                            out.push(esc);
                        }
                        i += 1 + esc.len_utf8();
                    } else if ch == '\'' {
                        out.push('"');
                        i += 1;
                        break;
                    } else if ch == '"' {
                        out.push_str("\\\"");
                        i += 1;
                    } else {
                        out.push(ch);
                        i += ch.len_utf8();
                    }
                }
            }
            b',' => {
                let mut j = i + 1;
                while j < n && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < n && matches!(bytes[j], b'}' | b']') {
                    i += 1;
                } else {
                    out.push(',');
                    i += 1;
                }
            }
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                let st = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                match &s[st..i] {
                    "True" => out.push_str("true"),
                    "False" => out.push_str("false"),
                    "None" => out.push_str("null"),
                    w => out.push_str(w),
                }
            }
            _ => {
                let ch = s[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

fn coerce_value_against_node(schema: &CompiledSchema, id: NodeId, val: &mut Value, depth: usize) {
    if depth > 64 {
        return;
    }
    let n = schema.node(id);

    // 1. Unambiguous scalar coercions
    match n.types {
        TY_INT => {
            if let Value::String(s) = val {
                if let Ok(iv) = s.trim().parse::<i64>() {
                    *val = Value::Number(Number::from(iv));
                }
            } else if let Value::Number(num) = val {
                if let Some(f) = number_as_f64(num) {
                    if f.fract() == 0.0 && f.abs() < 9e15 {
                        *val = Value::Number(Number::from(f as i64));
                    }
                }
            }
        }
        t if t == (TY_NUMBER | TY_INT) => {
            if let Value::String(s) = val {
                if let Ok(fv) = s.trim().parse::<f64>() {
                    if let Some(num) = Number::from_f64(fv) {
                        *val = Value::Number(num);
                    }
                }
            }
        }
        TY_BOOL => {
            if let Value::String(s) = val {
                match s.trim().to_ascii_lowercase().as_str() {
                    "true" => *val = Value::Bool(true),
                    "false" => *val = Value::Bool(false),
                    _ => {}
                }
            }
        }
        TY_STRING => {
            if let Value::Number(num) = val {
                *val = Value::String(crate::pyjson::number_repr(num));
            } else if let Value::Bool(b) = val {
                *val = Value::String(if *b { "true".into() } else { "false".into() });
            }
        }
        TY_ARRAY => {
            if !val.is_array() && !val.is_null() {
                if let Some(cid) = n.items {
                    let mut wrapped = vec![val.clone()];
                    coerce_value_against_node(schema, cid, &mut wrapped[0], depth + 1);
                    let mut errs = Vec::new();
                    schema.validate_node(cid, &wrapped[0], "$[0]", &mut errs, 0);
                    if errs.is_empty() {
                        *val = Value::Array(wrapped);
                    }
                }
            }
        }
        _ => {}
    }

    // 2. Case-insensitive unique string enum normalization
    if let (Value::String(s), Some(enums)) = (&*val, &n.enum_vals) {
        if !enums.iter().any(|e| e.as_str() == Some(s.as_str())) {
            let lower = s.trim().to_ascii_lowercase();
            let matches: Vec<&str> = enums
                .iter()
                .filter_map(Value::as_str)
                .filter(|e| e.to_ascii_lowercase() == lower)
                .collect();
            if matches.len() == 1 {
                *val = Value::String(matches[0].to_string());
            }
        }
    }

    // 3. Recurse into containers + strip disallowed additionalProperties
    match val {
        Value::Object(map) => {
            if n.additional_properties == AdditionalProps::Deny {
                map.retain(|k, _| n.properties.iter().any(|(pk, _)| pk == k));
            }
            for (k, v) in map.iter_mut() {
                if let Some(&(_, cid)) = n.properties.iter().find(|(pk, _)| pk == k) {
                    coerce_value_against_node(schema, cid, v, depth + 1);
                } else if let AdditionalProps::Schema(cid) = n.additional_properties {
                    coerce_value_against_node(schema, cid, v, depth + 1);
                }
            }
        }
        Value::Array(arr) => {
            for (idx, item) in arr.iter_mut().enumerate() {
                if let Some(cid) = n.prefix_items.get(idx).copied().or(n.items) {
                    coerce_value_against_node(schema, cid, item, depth + 1);
                }
            }
        }
        _ => {}
    }
}

/// Format concise schema-violation diagnostics for a deterministic 1-shot engine repair turn.
pub fn format_repair_instruction(target_label: &str, violations: &[SchemaViolation], schema: &CompiledSchema) -> String {
    let mut msg = format!("Your previous {target_label} violated the required JSON Schema:\n");
    for v in violations.iter().take(8) {
        msg.push_str(&format!("- {v}\n"));
    }
    msg.push_str("\nRequired JSON Schema:\n");
    msg.push_str(&crate::pyjson::dumps(&schema.raw));
    msg.push_str("\n\nOutput ONLY the corrected valid JSON strictly adhering to the schema.");
    msg
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn incremental_fsm_validates_nested_objects_arrays_enums_and_required() {
        let schema_val = json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["buy", "sell", "hold"]},
                "qty": {"type": "integer", "minimum": 1, "maximum": 1000},
                "tags": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 3,
                    "items": {"type": "string", "minLength": 2}
                },
                "meta": {
                    "type": "object",
                    "properties": {
                        "urgent": {"type": "boolean"}
                    },
                    "required": ["urgent"],
                    "additionalProperties": false
                }
            },
            "required": ["action", "qty", "tags", "meta"],
            "additionalProperties": false
        });
        let compiled = CompiledSchema::compile(&schema_val).unwrap();

        // Valid JSON streamed 2 chars at a time
        let ok_json = r#"{"action": "buy", "qty": 25, "tags": ["eq", "tech"], "meta": {"urgent": true}}"#;
        let mut fsm = JsonSchemaFsm::new(compiled.clone());
        for ch in ok_json.chars().collect::<Vec<_>>().chunks(2) {
            let s: String = ch.iter().collect();
            let st = fsm.push_str(&s);
            assert!(!matches!(st, FsmStatus::Rejected(_)), "unexpected reject on {s:?}: {st:?}");
        }
        assert_eq!(fsm.finish(), FsmStatus::Complete);

        // Rejects invalid enum prefix immediately on byte 1 of value ('x' cannot start buy/sell/hold!)
        let mut fsm_enum = JsonSchemaFsm::new(compiled.clone());
        assert_eq!(fsm_enum.push_str(r#"{"action": "x"#), FsmStatus::Rejected(FsmError {
            byte_offset: 12,
            path: "$.action".into(),
            reason: "string prefix \"x\" cannot match any allowed enum value".into(),
        }));

        // Rejects fractional float for integer schema immediately on '.'
        let mut fsm_int = JsonSchemaFsm::new(compiled.clone());
        assert!(matches!(fsm_int.push_str(r#"{"action": "buy", "qty": 12."#), FsmStatus::Rejected(_)));

        // Rejects unexpected additional property immediately after closing key quote
        let mut fsm_add = JsonSchemaFsm::new(compiled.clone());
        assert!(matches!(fsm_add.push_str(r#"{"action": "buy", "rogue""#), FsmStatus::Rejected(_)));

        // Rejects missing required field immediately on `}`
        let mut fsm_req = JsonSchemaFsm::new(compiled.clone());
        assert!(matches!(fsm_req.push_str(r#"{"action": "buy", "qty": 5}"#), FsmStatus::Rejected(_)));

        // Rejects maxItems overflow immediately when 4th element begins
        let mut fsm_arr = JsonSchemaFsm::new(compiled);
        assert!(matches!(
            fsm_arr.push_str(r#"{"action": "buy", "qty": 5, "tags": ["aa","bb","cc","dd""#),
            FsmStatus::Rejected(_)
        ));
    }

    #[test]
    fn jump_forward_extracts_deterministic_literal_spans_step_by_step() {
        let schema_val = json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "arguments": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"const": "celsius"}
                    },
                    "required": ["city", "unit"],
                    "additionalProperties": false
                }
            },
            "required": ["name", "arguments"],
            "additionalProperties": false
        });
        let compiled = CompiledSchema::compile(&schema_val).unwrap();
        let mut fsm = JsonSchemaFsm::new(compiled.clone());

        // Step 0: forced initial span jumps directly through `{"name": "`!
        let s0 = fsm.next_forced_span();
        assert_eq!(s0, r#"{"name": ""#);
        assert_eq!(fsm.push_str(&s0), FsmStatus::InProgress);

        // Model samples ONLY `get_weather"`
        assert_eq!(fsm.push_str(r#"get_weather""#), FsmStatus::InProgress);

        // Step 1: forced span jumps through `, "arguments": {"city": "`!
        let s1 = fsm.next_forced_span();
        assert_eq!(s1, r#", "arguments": {"city": ""#);
        assert_eq!(fsm.push_str(&s1), FsmStatus::InProgress);

        // Model samples ONLY `Tokyo"`
        assert_eq!(fsm.push_str(r#"Tokyo""#), FsmStatus::InProgress);

        // Step 2: maximal forced span jumps through `, "unit": "celsius"}}` in one shot
        // (because `unit` is const AND both inner `arguments` and outer object have `additionalProperties: false`!).
        let s2 = fsm.next_forced_span();
        assert_eq!(s2, r#", "unit": "celsius"}}"#);
        assert_eq!(fsm.push_str(&s2), FsmStatus::Complete);
        assert_eq!(fsm.next_forced_span(), "");
        assert_eq!(fsm.finish(), FsmStatus::Complete);

        // Also test common-prefix enum jump-forward & DSML first param extraction
        let enum_schema = CompiledSchema::compile(&json!({
            "type": "object",
            "properties": {
                "code": {"type": "string", "enum": ["ERR_TIMEOUT", "ERR_NOT_FOUND"]}
            },
            "required": ["code"],
            "additionalProperties": false
        })).unwrap();
        assert_eq!(enum_schema.forced_initial_span(), r#"{"code": "ERR_"#);
        assert_eq!(enum_schema.forced_dsml_first_param(), Some(("code".into(), true)));
    }

    #[test]
    fn deterministic_schema_repair_fixes_malformed_tool_args_and_reports_missing_required() {
        let schema = CompiledSchema::compile(&json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer", "minimum": 1},
                "include_rain": {"type": "boolean"},
                "mode": {"type": "string", "enum": ["Metric", "Imperial"]},
                "filters": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["city", "days"],
            "additionalProperties": false
        })).unwrap();

        // Markdown fenced Pythonic JSON + stringified int/bool + lowercase enum + scalar-for-array + unexpected key!
        let messy = "```json\n{'city': 'Paris', 'days': '3', 'include_rain': 'True', 'mode': 'metric', 'filters': 'wind', 'unexpected_junk': 99,}\n```";
        let (repaired, violations) = repair_json_against_schema(messy, &schema).unwrap();
        assert!(violations.is_empty(), "expected clean repair, got {violations:?}");
        assert_eq!(
            repaired,
            json!({"city": "Paris", "days": 3, "include_rain": true, "mode": "Metric", "filters": ["wind"]})
        );

        // Missing required key cannot be fabricated -> reported cleanly for 1-shot LLM repair!
        let missing = r#"{"city": "Paris"}"#;
        let (_, v2) = repair_json_against_schema(missing, &schema).unwrap();
        assert_eq!(v2.len(), 1);
        assert!(v2[0].message.contains("missing required property 'days'"));
        let prompt = format_repair_instruction("tool call `weather`", &v2, &schema);
        assert!(prompt.contains("missing required property 'days'"));
    }

    #[test]
    fn refs_and_combinators_work_cleanly() {
        let schema = CompiledSchema::compile(&json!({
            "$defs": {
                "Point": {
                    "type": "object",
                    "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                    "required": ["x", "y"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {
                "origin": {"$ref": "#/$defs/Point"},
                "label": {"anyOf": [{"type": "string"}, {"type": "null"}]}
            },
            "required": ["origin", "label"],
            "additionalProperties": false
        })).unwrap();

        assert!(schema.validate(&json!({"origin": {"x": 1.5, "y": -2}, "label": null})).is_empty());
        assert!(schema.validate(&json!({"origin": {"x": 1.5, "y": -2}, "label": "A"})).is_empty());
        assert!(!schema.validate(&json!({"origin": {"x": 1.5}, "label": "A"})).is_empty());
        assert!(!schema.validate(&json!({"origin": {"x": 1.5, "y": 2}, "label": 42})).is_empty());
    }

    #[test]
    fn dsml_tool_call_mid_stream_forced_spans() {
        let schema = CompiledSchema::compile(&json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "const": "celsius"},
                "days": {"type": "integer"}
            },
            "required": ["city", "unit", "days"],
            "additionalProperties": false
        })).unwrap();

        let mut fsm = JsonSchemaFsm::new(schema);
        assert_eq!(fsm.bytes_fed(), 0);
        // After streaming the first parameter `city`:
        assert_eq!(fsm.push_str(r#"{"city": "Paris""#), FsmStatus::InProgress);
        assert!(fsm.bytes_fed() > 0);
        let dsml_next = fsm.next_forced_dsml_span();
        assert_eq!(
            dsml_next,
            format!(
                "\n<{} parameter name=\"unit\" string=\"true\">celsius</{} parameter>",
                crate::encoding::DSML,
                crate::encoding::DSML
            )
        );
        // After `unit` completes, next required is integer `days` (string="false"):
        assert_eq!(fsm.push_str(r#", "unit": "celsius""#), FsmStatus::InProgress);
        assert_eq!(
            fsm.next_forced_dsml_span(),
            format!("\n<{} parameter name=\"days\" string=\"false\">", crate::encoding::DSML)
        );
        // After all properties seen and additionalProperties: false, closes invoke tag:
        assert_eq!(fsm.push_str(r#", "days": 3"#), FsmStatus::InProgress);
        assert_eq!(fsm.next_forced_dsml_span(), format!("\n</{} invoke>", crate::encoding::DSML));
    }
}
