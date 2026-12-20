//! The JSON flattening walk, copied from the path-index branch
//! (`src/superfile/fts/json_path.rs`, `flatten` + `FlattenVisitor`), so the
//! typed paths here are spelled exactly as the path index spells them:
//! `.key` per object step (with `\`, `.`, `[`, `]` escaped), `[]` per array
//! step. Prototype copy only; a real implementation would share the one walk.

use jiter::{Jiter, JiterError, Peek};

/// Deepest nesting the walk enters, as in the path index.
pub const MAX_DEPTH: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JsonNode<'a> {
    Object,
    Array,
    String(&'a str),
    Number(&'a [u8]),
    Bool(bool),
    Null,
}

pub trait FlattenVisitor {
    fn node(&mut self, path: &str, node: JsonNode<'_>);
}

pub fn push_key(path: &mut String, key: &str) {
    path.push('.');
    for c in key.chars() {
        match c {
            '\\' | '.' | '[' | ']' => {
                path.push('\\');
                path.push(c);
            }
            '\u{1f}' => path.push_str("\\u"),
            c => path.push(c),
        }
    }
}

/// Encoded path of a key list (no array steps).
pub fn encode_keys(keys: &[&str]) -> String {
    let mut p = String::new();
    for k in keys {
        push_key(&mut p, k);
    }
    p
}

pub fn flatten<V: FlattenVisitor>(text: &str, visitor: &mut V) -> bool {
    let mut jiter = Jiter::new(text.as_bytes());
    let Ok(root) = jiter.peek() else {
        return false;
    };
    if root != Peek::Object && root != Peek::Array {
        return false;
    }
    let mut walk = Walk {
        path: String::new(),
        visitor,
    };
    walk.children(&mut jiter, root, 0).is_ok()
}

struct Broken;
impl From<JiterError> for Broken {
    fn from(_: JiterError) -> Self {
        Broken
    }
}

struct Walk<'v, V> {
    path: String,
    visitor: &'v mut V,
}

impl<V: FlattenVisitor> Walk<'_, V> {
    fn children(&mut self, jiter: &mut Jiter<'_>, peek: Peek, depth: usize) -> Result<(), Broken> {
        let base = self.path.len();
        if peek == Peek::Object {
            let mut key = jiter.known_object()?;
            while let Some(k) = key {
                push_key(&mut self.path, k);
                let child = jiter.peek()?;
                self.node(jiter, child, depth + 1)?;
                self.path.truncate(base);
                key = jiter.next_key()?;
            }
        } else {
            let mut item = jiter.known_array()?;
            while let Some(child) = item {
                self.path.push_str("[]");
                self.node(jiter, child, depth + 1)?;
                self.path.truncate(base);
                item = jiter.array_step()?;
            }
        }
        Ok(())
    }

    fn node(&mut self, jiter: &mut Jiter<'_>, peek: Peek, depth: usize) -> Result<(), Broken> {
        if depth > MAX_DEPTH {
            jiter.known_skip(peek)?;
            return Ok(());
        }
        match peek {
            Peek::Object => {
                self.visitor.node(&self.path, JsonNode::Object);
                self.children(jiter, peek, depth)
            }
            Peek::Array => {
                self.visitor.node(&self.path, JsonNode::Array);
                self.children(jiter, peek, depth)
            }
            Peek::String => {
                let v = jiter.known_str()?;
                self.visitor.node(&self.path, JsonNode::String(v));
                Ok(())
            }
            Peek::True | Peek::False => {
                let v = jiter.known_bool(peek)?;
                self.visitor.node(&self.path, JsonNode::Bool(v));
                Ok(())
            }
            Peek::Null => {
                jiter.known_null()?;
                self.visitor.node(&self.path, JsonNode::Null);
                Ok(())
            }
            _ if peek.is_num() => {
                let raw = jiter.known_number_bytes(peek)?;
                self.visitor.node(&self.path, JsonNode::Number(raw));
                Ok(())
            }
            _ => Err(Broken),
        }
    }
}

/// Parse-path lookup, as `json_get_*` does it: walk keys with jiter and
/// return the value's kind at the end. This is the "today" cost: one jiter
/// pass per row that stops at the key.
pub enum Got<'a> {
    Int(i64),
    Float(f64),
    Str(std::borrow::Cow<'a, str>),
    Other,
}

pub fn json_get<'a>(text: &'a str, keys: &[&str]) -> Option<Got<'a>> {
    let mut j = Jiter::new(text.as_bytes());
    let mut peek = j.peek().ok()?;
    for k in keys {
        if peek != Peek::Object {
            return None;
        }
        let mut key = j.known_object().ok()?;
        let mut found = false;
        while let Some(kk) = key {
            if kk == *k {
                found = true;
                break;
            }
            let p = j.peek().ok()?;
            j.known_skip(p).ok()?;
            key = j.next_key().ok()?;
        }
        if !found {
            return None;
        }
        peek = j.peek().ok()?;
    }
    if peek.is_num() {
        let raw = j.known_number_bytes(peek).ok()?;
        let s = std::str::from_utf8(raw).ok()?;
        if let Ok(i) = s.parse::<i64>() {
            return Some(Got::Int(i));
        }
        return s.parse::<f64>().ok().map(Got::Float);
    }
    if peek == Peek::String {
        let s = j.known_str().ok()?;
        return Some(Got::Str(std::borrow::Cow::Owned(s.to_owned())));
    }
    Some(Got::Other)
}
