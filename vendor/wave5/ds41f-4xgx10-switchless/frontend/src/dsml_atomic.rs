//! Production DSML parser, kept separate from the incremental observer.
//! Tool call deltas are emitted together only after the complete invocation validates.

use super::encoding::{Delta, ThinkingMode, ToolPrefill, DSML, EOS, THINK_END, THINK_START};
use crate::pyjson::dumps as to_json;
use serde_json::Value;

fn decode_dsml_to_arguments(args: &[(String, String, String)]) -> String {
    let parts: Vec<String> = args
        .iter()
        .map(|(k, v, is_str)| {
            let value = if is_str == "true" {
                to_json(&Value::String(v.clone()))
            } else {
                v.clone()
            };
            format!("{}: {}", to_json(&Value::String(k.clone())), value)
        })
        .collect();
    format!("{{{}}}", parts.join(", "))
}

fn parameter_body(s: &str) -> Option<&str> {
    s.strip_suffix('<').or_else(|| s.strip_suffix("<\n"))
}

fn match_param(s: &str) -> Option<(String, String, String)> {
    // Exact legacy form, including literal double quotes in a parameter name.
    let rest = parameter_body(s)?.trim_start().strip_prefix("name=\"")?;
    let mut from = 0;
    while let Some(p) = rest[from..].find("\" string=\"") {
        let name_end = from + p;
        let after = &rest[name_end + 10..];
        for flag in ["true", "false"] {
            if let Some(v) = after.strip_prefix(flag).and_then(|x| x.strip_prefix("\">")) {
                return Some((rest[..name_end].into(), flag.into(), v.into()));
            }
        }
        from = name_end + 1;
    }
    // Accept spacing the grammar observer already allows, without accepting
    // extra/missing attributes, an ambiguous quoted name, or arbitrary flags.
    fn ws(c: char) -> bool { matches!(c, ' ' | '\t' | '\r' | '\n') }
    let (name, attrs) = rest.split_once('"')?;
    let trimmed = attrs.trim_start_matches(ws);
    if trimmed.len() == attrs.len() { return None; }
    let (flag, tail) = trimmed.strip_prefix("string=\"")?.split_once('"')?;
    if !matches!(flag, "true" | "false") { return None; }
    let value = tail.trim_start_matches(ws).strip_prefix('>')?;
    Some((name.into(), flag.into(), value.into()))
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    Reasoning,
    Content,
    Calls,
    Name,
    Param,
    AfterParam,
    Failed,
    Done,
}

const DSML_OPEN: &str = "<｜DSML｜";
const DSML_CLOSE: &str = "</｜DSML｜";
const PARAM_CLOSE_MARKER: &str = "/｜DSML｜";
pub(crate) const PARAM_CLOSE_NAMES: [&str; 2] = [" parameter", "parameter"];

/// Incremental output protocol decoder. Markers are recognized at any position, including
/// across UTF-8/token/chunk boundaries. Malformed protocol is never downgraded to API text.
/// Complete calls are atomic; unfinished or ambiguous arguments are not executed.
pub struct AtomicParser {
    phase: Phase,
    buf: String,
    calls: usize,
    name: String,
    args: Vec<(String, String, String)>,
    tools: bool,
    error: Option<&'static str>,
    strict_tokens: bool,
    offset: usize,
    controls: std::collections::VecDeque<usize>,
    pub saw_eos: bool,
}

/// Remove reserved model-only tokens, not arbitrary XML/code, from a complete parameter.
fn clean_protocol(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while !rest.is_empty() {
        let marks = [THINK_START, THINK_END, "<｜", "<|", "</｜", "</|"];
        let found = marks
            .iter()
            .filter_map(|m| rest.find(m).map(|p| (p, *m)))
            .min_by_key(|x| x.0);
        let Some((p, m)) = found else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..p]);
        rest = &rest[p..];
        let end = if m == THINK_START || m == THINK_END {
            Some(m.len())
        } else if let Some(p) = rest.find('>') {
            if rest[..p].ends_with('｜') || rest[..p].ends_with('|') {
                Some(p + 1)
            } else {
                out.push_str(&rest[..p + 1]);
                rest = &rest[p + 1..];
                continue;
            }
        } else {
            None
        };
        match end {
            Some(n) => rest = &rest[n..],
            None => break,
        }
    }
    out
}

/// Find a DSML tag, tolerating both released tag-name spellings. Returned offsets are
/// UTF-8 boundaries. The payload is never normalized or scanned as markup before its close.
fn closing(s: &str, name: &str) -> Option<(usize, usize)> {
    let mut from = 0;
    while let Some(p) = s[from..].find(DSML_CLOSE) {
        let start = from + p;
        let end = s[start..].find('>')? + start + 1;
        if s[start + DSML_CLOSE.len()..end - 1].trim() == name {
            return Some((start, end));
        }
        from = end;
    }
    None
}

fn opening(s: &str, name: &str) -> Option<(usize, usize)> {
    let mut from = 0;
    while let Some(p) = s[from..].find(DSML_OPEN) {
        let start = from + p;
        let tail = &s[start + DSML_OPEN.len()..];
        let t = tail.trim_start();
        if t.starts_with(name)
            && t[name.len()..]
                .chars()
                .next()
                .map_or(false, |c| c.is_whitespace() || c == '>')
        {
            return Some((
                start,
                start + DSML_OPEN.len() + tail.len() - t.len() + name.len(),
            ));
        }
        from = start + DSML_OPEN.len();
    }
    None
}

impl AtomicParser {
    pub fn with_tools(mode: ThinkingMode, tools: bool) -> Self {
        Self {
            phase: if mode == ThinkingMode::Thinking {
                Phase::Reasoning
            } else {
                Phase::Content
            },
            buf: String::new(),
            calls: 0,
            name: String::new(),
            args: Vec::new(),
            tools,
            error: None,
            strict_tokens: false,
            offset: 0,
            controls: Default::default(),
            saw_eos: false,
        }
    }
    pub fn with_prefill(
        mode: ThinkingMode,
        tools: bool,
        prefill: ToolPrefill,
        strict_tokens: bool,
    ) -> Self {
        let mut p = Self::with_tools(mode, tools);
        p.strict_tokens = strict_tokens;
        if mode == ThinkingMode::Chat && tools {
            match prefill {
                ToolPrefill::Calls => p.phase = Phase::Calls,
                ToolPrefill::Invoke(name) => {
                    p.phase = Phase::AfterParam;
                    p.name = name;
                }
                ToolPrefill::None => {}
            }
        }
        p
    }
    pub fn in_reasoning(&self) -> bool {
        self.phase == Phase::Reasoning
    }
    pub fn reopen_after_premature_eos(&mut self) {
        if self.phase == Phase::Done && self.error.is_none() {
            self.phase = Phase::Content;
            self.saw_eos = false;
        }
    }
    pub fn push_think_end_wrap(&mut self, pre: &str, post: &str, out: &mut Vec<Delta>) {
        self.push_token(pre, false, false, false, out);
        self.push_token(THINK_END, true, false, false, out);
        self.push_token(post, false, false, false, out);
    }
    pub fn push_token(
        &mut self,
        text: &str,
        think: bool,
        dsml: bool,
        eos: bool,
        out: &mut Vec<Delta>,
    ) {
        if self.strict_tokens {
            let marker = if think {
                THINK_END
            } else if dsml {
                DSML
            } else if eos {
                EOS
            } else {
                ""
            };
            if !marker.is_empty() && text.ends_with(marker) {
                self.controls
                    .push_back(self.offset + self.buf.len() + text.len() - marker.len());
            }
        }
        self.push(text, out);
    }
    fn control(&self, at: usize) -> bool {
        !self.strict_tokens || self.controls.contains(&(self.offset + at))
    }
    /// Only unresolved or committed close candidates are tracked. A genuine
    /// DSML marker followed by a different word stays in the argument, just
    /// as in the released parser; ordinary token spelling is never trusted.
    pub(crate) fn parameter_close_tail<'a>(&'a self, held: &str) -> Option<std::borrow::Cow<'a, str>> {
        use std::borrow::Cow;
        if !self.strict_tokens || self.phase != Phase::Param {
            return None;
        }
        self.buf.match_indices(PARAM_CLOSE_MARKER).filter_map(|(at, marker)| {
            if !self.control(at + 1) || parameter_body(&self.buf[..at]).is_none() {
                return None;
            }
            let visible = &self.buf[at + marker.len()..];
            // StopMatcher may withhold ordinary bytes, but Gen flushes the
            // boundary of every genuine DSML control token. Thus a withheld
            // suffix can complete a visible marker, not introduce a new one.
            let tail = if held.is_empty() { Cow::Borrowed(visible) }
                else { Cow::Owned([visible, held].concat()) };
            PARAM_CLOSE_NAMES.iter().any(|name|
                name.starts_with(tail.as_ref()) || tail.starts_with(name)).then_some(tail)
        }).next().filter(|tail| !PARAM_CLOSE_NAMES.iter().any(|name| {
            tail.strip_prefix(name).and_then(|rest| rest.split_once('>'))
                .is_some_and(|(before, _)| before.trim().is_empty())
        }))
    }
    pub fn tool_calls_seen(&self) -> usize {
        self.calls
    }
    pub fn protocol_error(&self) -> Option<&'static str> {
        self.error
    }
    pub fn push(&mut self, text: &str, out: &mut Vec<Delta>) {
        if matches!(self.phase, Phase::Done | Phase::Failed) {
            return;
        }
        const MAX_PENDING_TOOL_BYTES: usize = 2 << 20;
        if self.buf.len().saturating_add(text.len()) > MAX_PENDING_TOOL_BYTES {
            self.fail("tool invocation exceeds parser byte limit");
            return;
        }
        self.buf.push_str(text);
        self.advance(out, false);
    }
    pub fn finish(&mut self, out: &mut Vec<Delta>) {
        self.advance(out, true);
        if matches!(self.phase, Phase::Name | Phase::Param | Phase::AfterParam) {
            self.fail("incomplete tool invocation")
        }
        self.buf.clear();
        self.phase = Phase::Done;
    }
    fn fail(&mut self, message: &'static str) {
        self.error = Some(message);
        self.buf.clear();
        self.phase = Phase::Failed;
    }
    fn consume(&mut self, n: usize) {
        self.buf.drain(..n);
        self.offset += n;
        while self.controls.front().is_some_and(|&at| at < self.offset) {
            self.controls.pop_front();
        }
    }
    fn text(&self, s: String, out: &mut Vec<Delta>) {
        if !s.is_empty() {
            out.push(if self.phase == Phase::Reasoning {
                Delta::Reasoning(s)
            } else {
                Delta::Content(s)
            });
        }
    }
    fn emit_call(&mut self, out: &mut Vec<Delta>) {
        if clean_protocol(&self.name) != self.name {
            self.fail("reserved token in tool name");
            return;
        }
        let name = std::mem::take(&mut self.name);
        let arguments = decode_dsml_to_arguments(&self.args);
        out.push(Delta::ToolCallStart(self.calls, name));
        out.push(Delta::ToolCallArgs(self.calls, arguments));
        out.push(Delta::ToolCallEnd(self.calls));
        self.calls += 1;
        self.args.clear();
    }
    fn holdback(s: &str, markers: &[&str]) -> usize {
        markers
            .iter()
            .flat_map(|m| {
                (1..m.len().min(s.len() + 1)).rev().filter(|&k| {
                    s.is_char_boundary(s.len() - k) && m.starts_with(&s[s.len() - k..])
                })
            })
            .max()
            .unwrap_or(0)
    }
    fn advance(&mut self, out: &mut Vec<Delta>, at_end: bool) {
        loop {
            match self.phase {
                Phase::Reasoning | Phase::Content => {
                    let markers = [
                        EOS,
                        THINK_START,
                        THINK_END,
                        "\n\n<｜DSML｜",
                        DSML_OPEN,
                        DSML_CLOSE,
                        "<｜",
                        "<|",
                        "</｜",
                        "</|",
                        "｜DSML｜",
                    ];
                    let hit = markers
                        .iter()
                        .filter_map(|&m| {
                            let shift = match m {
                                DSML_OPEN => 1,
                                DSML_CLOSE => 2,
                                "\n\n<｜DSML｜" => 3,
                                _ => 0,
                            };
                            self.buf
                                .match_indices(m)
                                .find(|&(p, _)| {
                                    if matches!(
                                        m,
                                        EOS | THINK_END
                                            | DSML_OPEN
                                            | DSML_CLOSE
                                            | "\n\n<｜DSML｜"
                                            | DSML
                                    ) {
                                        self.control(p + shift)
                                    } else {
                                        !self.strict_tokens
                                    }
                                })
                                .map(|(p, _)| (p, m))
                        })
                        .min_by_key(|x| x.0);
                    let Some((p, marker)) = hit else {
                        let keep = Self::holdback(&self.buf, &markers);
                        let n = self.buf.len() - keep;
                        self.text(self.buf[..n].to_string(), out);
                        self.consume(n);
                        // At EOF a reserved-marker prefix is withheld, never flushed as content.
                        if at_end {
                            if self.strict_tokens || !(self.buf.starts_with("<｜")
                                || self.buf.starts_with("<|")
                                || self.buf.starts_with("</｜")
                                || self.buf.starts_with("</|")
                                || self.buf.starts_with("<thi")
                                || self.buf.starts_with("</thi")
                                || self.buf.starts_with("｜DS"))
                            {
                                self.text(self.buf.clone(), out);
                            }
                            self.buf.clear()
                        }
                        return;
                    };
                    if !at_end {
                        let pending = Self::holdback(&self.buf, &markers);
                        let start = self.buf.len() - pending;
                        if pending > 0 && start < p {
                            self.text(self.buf[..start].to_string(), out);
                            self.consume(start);
                            return;
                        }
                    }
                    if p > 0 {
                        self.text(self.buf[..p].to_string(), out);
                        self.consume(p);
                    }
                    if marker == "\n\n<｜DSML｜" {
                        self.consume(2);
                        continue;
                    }
                    if marker == EOS {
                        self.saw_eos = true;
                        self.consume(self.buf.len());
                        self.phase = Phase::Done;
                        return;
                    }
                    if marker == THINK_END {
                        self.consume(marker.len());
                        self.phase = Phase::Content;
                        continue;
                    }
                    if marker == THINK_START {
                        self.consume(marker.len());
                        self.phase = Phase::Reasoning;
                        continue;
                    }
                    let Some(e) = self.buf.find('>') else {
                        if at_end {
                            self.buf.clear()
                        }
                        return;
                    };
                    if marker == DSML_OPEN {
                        let tag = self.buf[DSML_OPEN.len()..e].trim().to_string();
                        if matches!(tag.as_str(), "calls" | "tool_calls" | "function_calls") {
                            if !self.tools {
                                self.fail("tool protocol without declared tools");
                                return;
                            }
                            self.consume(e + 1);
                            self.phase = Phase::Calls;
                            continue;
                        }
                        if let Some((0, end)) = opening(&self.buf, "invoke").filter(|_| self.control(1)) {
                            if !self.tools {
                                self.fail("tool protocol without declared tools");
                                return;
                            }
                            self.consume(end);
                            self.phase = Phase::Name;
                            continue;
                        }
                        self.fail("unrecognized tool protocol tag");
                        return;
                    }
                    // Reserved model tokens and stray closing protocol tags are not user text.
                    self.consume(e + 1);
                }
                Phase::Calls => {
                    let n = self.buf.len() - self.buf.trim_start().len();
                    self.consume(n);
                    if self.buf.is_empty() {
                        return;
                    }
                    if self.buf.starts_with(EOS) && self.control(0) {
                        self.saw_eos = true;
                        self.consume(self.buf.len());
                        self.phase = Phase::Done;
                        return;
                    }
                    if let Some((0, end)) = closing(&self.buf, "calls")
                        .or_else(|| closing(&self.buf, "tool_calls"))
                        .or_else(|| closing(&self.buf, "function_calls"))
                        .filter(|_| self.control(2))
                    {
                        self.consume(end);
                        self.phase = Phase::Content;
                        continue;
                    }
                    if self.buf.starts_with(DSML_CLOSE) && !self.buf.contains('>') {
                        if at_end {
                            self.fail("incomplete closing tool tag")
                        }
                        return;
                    }
                    if self.buf.starts_with(DSML_OPEN) {
                        if let Some((0, end)) = opening(&self.buf, "invoke").filter(|_| self.control(1)) {
                            self.consume(end);
                            self.phase = Phase::Name;
                            continue;
                        }
                        if !self.buf.contains('>') && !at_end {
                            return;
                        }
                        self.fail("invalid tool invocation header");
                        return;
                    }
                    // Wait for split markers; never return malformed protocol as content.
                    if !at_end
                        && [DSML_OPEN, DSML_CLOSE, EOS]
                            .iter()
                            .any(|m| m.starts_with(&self.buf))
                    {
                        return;
                    }
                    self.fail("invalid tool block framing");
                    return;
                }
                Phase::Name => {
                    let param = opening(&self.buf, "parameter").filter(|(p, _)| self.control(p + 1));
                    let end = closing(&self.buf, "invoke").filter(|(p, _)| self.control(p + 2));
                    let next = match (param, end) {
                        (Some(a), Some(b)) if a.0 < b.0 => Some((a.0, a.1, false)),
                        (_, Some(b)) => Some((b.0, b.1, true)),
                        (Some(a), None) => Some((a.0, a.1, false)),
                        _ => None,
                    };
                    let Some((p, consumed, done)) = next else {
                        if at_end {
                            self.fail("incomplete tool invocation")
                        }
                        return;
                    };
                    let header = self.buf[..p].trim();
                    let Some(name) = header
                        .strip_prefix("name=\"")
                        .and_then(|h| h.strip_suffix("\">"))
                    else {
                        self.fail("invalid tool invocation header");
                        return;
                    };
                    self.name = name.to_string();
                    self.args.clear();
                    self.consume(consumed);
                    if done {
                        self.emit_call(out);
                        if self.error.is_some() {
                            return;
                        }
                        self.phase = Phase::Calls;
                    } else {
                        self.phase = Phase::Param;
                    }
                }
                Phase::Param => {
                    let stops = ["/｜DSML｜ parameter", "/｜DSML｜parameter"];
                    let hit = stops
                        .iter()
                        .filter_map(|m| self.buf.match_indices(m).find(|&(p, _)| self.control(p + 1)).map(|(p, _)| (p, *m)))
                        .min_by_key(|x| x.0);
                    let Some((p, m)) = hit else {
                        if at_end {
                            self.fail("incomplete tool parameter")
                        }
                        return;
                    };
                    let tail = p + m.len();
                    let Some(extra) = self.buf[tail..].find('>') else {
                        if at_end {
                            self.fail("incomplete parameter close")
                        }
                        return;
                    };
                    if !self.buf[tail..tail + extra].trim().is_empty() {
                        self.fail("invalid parameter close");
                        return;
                    }
                    let Some((name, flag, value)) = match_param(&self.buf[..p]) else {
                        self.fail("invalid tool parameter");
                        return;
                    };
                    if name.is_empty() || clean_protocol(&name) != name {
                        self.fail("invalid parameter name");
                        return;
                    }
                    if self.args.iter().any(|(n, _, _)| n == &name) {
                        self.fail("duplicate tool parameter");
                        return;
                    }
                    let mut value = if self.strict_tokens { value } else { clean_protocol(&value) };
                    if flag == "false" {
                        // The 1214 wire also emits bare Python scalars, but never
                        // rewrite quoted strings or admit Python containers/expressions.
                        value = match value.trim() {
                            "True" => "true".into(),
                            "False" => "false".into(),
                            "None" => "null".into(),
                            _ => value,
                        };
                        if serde_json::from_str::<Value>(&value).is_err() {
                            self.fail("invalid JSON tool parameter");
                            return;
                        }
                    }
                    self.args.push((name, value, flag));
                    self.consume(tail + extra + 1);
                    self.phase = Phase::AfterParam;
                }
                Phase::AfterParam => {
                    let n = self.buf.len() - self.buf.trim_start().len();
                    self.consume(n);
                    if self.buf.is_empty() {
                        if at_end {
                            self.fail("incomplete tool invocation")
                        }
                        return;
                    }
                    if let Some((0, end)) = closing(&self.buf, "invoke").filter(|_| self.control(2)) {
                        self.consume(end);
                        self.emit_call(out);
                        if self.error.is_some() {
                            return;
                        }
                        self.phase = Phase::Calls;
                        continue;
                    }
                    if let Some((0, end)) = opening(&self.buf, "parameter").filter(|_| self.control(1)) {
                        self.consume(end);
                        self.phase = Phase::Param;
                        continue;
                    }
                    if !self.strict_tokens && self.buf.starts_with("</") {
                        let Some(end) = self.buf.find('>') else {
                            if at_end {
                                self.fail("incomplete closing tag")
                            }
                            return;
                        };
                        self.consume(end + 1);
                        continue;
                    }
                    if !at_end
                        && [DSML_OPEN, DSML_CLOSE]
                            .iter()
                            .any(|m| m.starts_with(&self.buf) || self.buf.starts_with(m))
                    {
                        return;
                    }
                    self.fail("invalid parameter framing");
                    return;
                }
                Phase::Failed | Phase::Done => {
                    self.buf.clear();
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn wire_run(
        text: &str,
        width: usize,
        tools: bool,
    ) -> (String, String, Vec<(String, String)>, Option<&'static str>) {
        let mut p = AtomicParser::with_tools(ThinkingMode::Chat, tools);
        let mut ds = Vec::new();
        for chunk in text.chars().collect::<Vec<_>>().chunks(width) {
            p.push(&chunk.iter().collect::<String>(), &mut ds)
        }
        p.finish(&mut ds);
        let (mut r, mut c, mut calls) = (String::new(), String::new(), Vec::new());
        for d in ds {
            match d {
                Delta::Reasoning(s) => r.push_str(&s),
                Delta::Content(s) => c.push_str(&s),
                Delta::ToolCallStart(_, n) => calls.push((n, String::new())),
                Delta::ToolCallArgs(_, a) => calls.last_mut().unwrap().1.push_str(&a),
                Delta::ToolCallEnd(_) => {}
            }
        }
        assert!(
            !c.contains("DSML")
                && !c.contains("place_holder_mm_span")
                && !c.contains("<think>")
                && !c.contains("</think>"),
            "{c:?}"
        );
        (r, c, calls, p.protocol_error())
    }
    const WIRE_CALL: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"exec_command\">\n<｜DSML｜ parameter name=\"cmd\" string=\"true\">pwd</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    #[test]
    fn wire_anywhere_all_chunk_widths() {
        for prefix in ["", "Prose", "Prose\n", "Prose\n\n"] {
            let text = format!("{prefix}{WIRE_CALL}{EOS}");
            for w in 1..=text.chars().count() {
                let (_, c, calls, e) = wire_run(&text, w, true);
                assert_eq!(c, prefix.strip_suffix("\n\n").unwrap_or(prefix));
                assert_eq!(
                    calls,
                    vec![("exec_command".into(), "{\"cmd\": \"pwd\"}".into())]
                );
                assert!(e.is_none());
            }
        }
    }
    #[test]
    fn wire_captured_r4_redundant_closes() {
        let text = WIRE_CALL.replace(
            "</｜DSML｜ invoke>",
            "</ Chapters>\n</｜DSML｜ parameter>\n</｜DSML｜ invoke>",
        );
        for w in 1..=text.chars().count() {
            let (_, _, calls, e) = wire_run(&text, w, true);
            assert_eq!(calls.len(), 1);
            assert!(e.is_none());
        }
    }
    #[test]
    fn wire_multiple_blocks_and_trailing_prose() {
        let text = format!("First{WIRE_CALL}After{WIRE_CALL}Done{EOS}");
        for w in 1..=text.chars().count() {
            let (_, c, calls, e) = wire_run(&text, w, true);
            assert_eq!(c, "FirstAfterDone");
            assert_eq!(calls.len(), 2);
            assert!(e.is_none());
        }
    }
    #[test]
    fn wire_both_spellings_and_whitespace() {
        let text = WIRE_CALL
            .replace(" calls", "tool_calls")
            .replace(" invoke", "invoke")
            .replace(" parameter", "parameter")
            .replace('\n', "\r\n  ");
        for w in 1..=text.chars().count() {
            let (_, _, calls, e) = wire_run(&text, w, true);
            assert_eq!(calls.len(), 1);
            assert!(e.is_none());
        }
    }
    #[test]
    fn parameter_header_whitespace_without_attribute_repair() {
        let valid = WIRE_CALL.replace("\" string=\"true\">", "\" \tstring=\"true\" >");
        for width in 1..=valid.chars().count() {
            let (_, _, calls, error) = wire_run(&valid, width, true);
            assert_eq!(error, None);
            assert_eq!(calls[0].1, "{\"cmd\": \"pwd\"}");
        }
        for invalid in [
            WIRE_CALL.replace(" string=\"true\"", ""),
            WIRE_CALL.replace(" string=\"true\"", "  string=\"maybe\""),
            WIRE_CALL.replace(" string=\"true\"", "  bogus=\"true\"  string=\"true\""),
            WIRE_CALL.replace("pwd</", "pwd/"),
        ] {
            let (_, _, calls, error) = wire_run(&invalid, 1, true);
            assert!(calls.is_empty());
            assert_eq!(error, Some("invalid tool parameter"));
        }
    }
    #[test]
    fn close_mask_requires_open_angle() {
        for (prefix, valid) in [("</", true), ("<\n/", true), ("/", false)] {
            let mut p = AtomicParser::with_prefill(ThinkingMode::Chat, true,
                ToolPrefill::Invoke("exec_command".into()), true);
            let mut deltas = Vec::new();
            p.push_token("<｜DSML｜", false, true, false, &mut deltas);
            p.push_token(&format!(" parameter name=\"cmd\" string=\"true\">pwd{prefix}｜DSML｜"), false, true, false, &mut deltas);
            assert_eq!(p.parameter_close_tail("").is_some(), valid);
            assert!(deltas.is_empty());
        }
    }
    #[test]
    fn wire_special_tokens_and_stray_think() {
        let text = format!("a</think>b<｜place_holder_mm_span_0｜>c<|place_holder_mm_span|>d{EOS}");
        for w in 1..=text.chars().count() {
            let (_, c, _, e) = wire_run(&text, w, false);
            assert_eq!(c, "abcd");
            assert!(e.is_none());
        }
    }
    #[test]
    fn wire_special_tokens_in_argument() {
        let text = WIRE_CALL.replace(">pwd<", ">p<｜place_holder_mm_span_0｜>wd<");
        for w in 1..=text.chars().count() {
            let (_, _, calls, e) = wire_run(&text, w, true);
            assert_eq!(calls[0].1, "{\"cmd\": \"pwd\"}");
            assert!(e.is_none());
        }
    }
    #[test]
    fn wire_truncated_never_raw() {
        let chars: Vec<_> = WIRE_CALL.chars().collect();
        for n in 1..chars.len() {
            let text: String = chars[..n].iter().collect();
            let _ = wire_run(&text, 1, true);
        }
    }
    #[test]
    fn wire_corruption_fails_closed() {
        for text in [
            WIRE_CALL.replace("parameter name", "hicles name"),
            WIRE_CALL.replace("string=\"true\"", "string=\"false\""),
            WIRE_CALL.replace("</｜DSML｜ parameter>", ""),
        ] {
            for w in 1..=text.chars().count() {
                let (_, _, calls, e) = wire_run(&text, w, true);
                assert!(calls.is_empty());
                assert!(e.is_some());
            }
        }
    }
    #[test]
    fn invocation_commits_only_after_valid_close() {
        let (params, close) = WIRE_CALL.split_once("</｜DSML｜ invoke>").unwrap();
        let mut parser = AtomicParser::with_tools(ThinkingMode::Chat, true);
        let mut deltas = Vec::new();
        parser.push(params, &mut deltas);
        assert!(deltas.is_empty());
        parser.push(&format!("</｜DSML｜ invoke>{close}"), &mut deltas);
        assert!(matches!(deltas.as_slice(), [Delta::ToolCallStart(..), Delta::ToolCallArgs(..), Delta::ToolCallEnd(..)]));

        for invalid in [
            WIRE_CALL.replace("</｜DSML｜ invoke>", "<｜DSML｜ parameter name=\"cmd\" string=\"true\">dup</｜DSML｜ parameter></｜DSML｜ invoke>"),
            WIRE_CALL.replace("</｜DSML｜ parameter>", "</｜DSML｜ parameterx>"),
            WIRE_CALL.replace("name=\"cmd\"", "name=\"\""),
            WIRE_CALL.replace("string=\"true\">pwd", "string=\"false\">[True]"),
        ] {
            let (_, _, calls, err) = wire_run(&invalid, 1, true);
            assert!(calls.is_empty(), "invalid invocation committed: {invalid}");
            assert!(err.is_some(), "invalid invocation did not fail: {invalid}");
        }
    }

    #[test]
    fn wire_no_tools_never_passes_protocol() {
        let (_, _, calls, e) = wire_run(WIRE_CALL, 1, false);
        assert!(calls.is_empty());
        assert!(e.is_some());
    }
    #[test]
    fn wire_plain_text_identity() {
        for text in [
            "hello\n\n",
            "x < 5",
            "x <",
            "こんにちは\n",
            "compact JSON: {\"a\":1}",
        ] {
            for w in 1..=text.chars().count() {
                let (_, c, _, e) = wire_run(text, w, false);
                assert_eq!(c, text);
                assert!(e.is_none());
            }
        }
    }

    #[test]
    fn wire_quoted_names_and_literal_close_in_value() {
        let text = WIRE_CALL
            .replace("name=\"cmd\"", "name=\"a\"b\"")
            .replace(">pwd<", ">x</｜DSML｜ invoke>y<<");
        for w in 1..=text.chars().count() {
            let (_, _, calls, e) = wire_run(&text, w, true);
            assert!(e.is_none());
            assert_eq!(calls[0].1, "{\"a\\\"b\": \"x</｜DSML｜ invoke>y<\"}");
        }
    }
    #[test]
    fn wire_nested_protocol_in_tool_name_rejected() {
        let text = WIRE_CALL.replace("exec_command", "read\">\n\n\n<｜DSML｜ invoke name=\"a b");
        for w in 1..=text.chars().count() {
            let (_, _, calls, e) = wire_run(&text, w, true);
            assert!(calls.is_empty());
            assert_eq!(e, Some("reserved token in tool name"));
        }
    }
}
