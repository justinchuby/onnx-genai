//! Token-aware GBNF replay, including an initial piece truncated by a trigger.
//!
//! Reuse the bounded GBNF parser. A token terminal consumes one original model
//! token; a scalar terminal consumes its supplied bytes, not a guessed spelling.
use super::{Atom, Expression, MAX_ITEMS, parse};
use anyhow::{Context, Result, ensure};
use std::{collections::HashSet, sync::Arc};

/// UTF-8 has at most four bytes per scalar; only its incomplete suffix is
/// retained between events. This is an encoding bound, independent of models.
pub(super) const UTF8_PENDING_BYTES: usize = char::MAX.len_utf8() - 1;
#[derive(Clone, Default)]
struct Utf8Pending {
    bytes: [u8; UTF8_PENDING_BYTES],
    length: usize,
}
impl Utf8Pending {
    fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.length]
    }
    fn from_incomplete(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= UTF8_PENDING_BYTES,
            "GBNF replay UTF-8 remainder exceeds its {UTF8_PENDING_BYTES}-byte encoding bound; report this decoder invariant failure"
        );
        let mut pending = Self::default();
        pending.bytes[..bytes.len()].copy_from_slice(bytes);
        pending.length = bytes.len();
        Ok(pending)
    }
}

type NodeId = usize;

/// Validated program storage geometry. Only the actual AST counting pass
/// constructs this for production; rule references are indices, never expanded.
#[derive(Clone, Copy)]
struct ProgramObjectCount(usize);
impl ProgramObjectCount {
    fn checked(count: usize) -> Result<Self> {
        ensure!(
            count <= MAX_ITEMS,
            "GBNF replay program needs {count} nodes, exceeding its {MAX_ITEMS}-node limit; simplify the grammar"
        );
        Ok(Self(count))
    }
}

/// Unique typed object storage, including nontrivial Drop values. This owns
/// actual global-allocator storage paired with prior external-capacity
/// admission; it is not a registered MemoryManager allocation or RSS estimate.
/// No unfunded Box/Vec/raw ownership can escape this private owner.
struct ScopedProgramObjects<T> {
    // Declaration order matters: storage deallocates before admission refunds.
    storage: Box<[std::mem::MaybeUninit<T>]>,
    initialized: usize,
    _admission: crate::ProcessorExternalAdmission,
}
impl<T> ScopedProgramObjects<T> {
    fn new(count: ProgramObjectCount, scope: &crate::ProcessorAllocationScope) -> Result<Self> {
        let layout = std::alloc::Layout::array::<std::mem::MaybeUninit<T>>(count.0).context(
            "GBNF program object layout exceeds addressable memory; simplify the grammar",
        )?;
        let bytes = u64::try_from(layout.size()).context(
            "GBNF program object bytes exceed the Host authority counter; simplify the grammar",
        )?;
        let admission = scope.reserve_external(bytes, crate::ProcessorAllocationRole::Program)
            .with_context(|| format!("admit GBNF program object storage for {} nodes ({bytes} bytes) before physical allocation; release retained programs or increase Host/process headroom", count.0))?;
        let pointer = if layout.size() == 0 {
            // Zero capacity (and zero-sized T) has no fabricated allocation.
            std::ptr::NonNull::<std::mem::MaybeUninit<T>>::dangling()
        } else {
            // SAFETY: exact checked nonzero layout, funded above. Allocation
            // remains uninitialized until typed push writes each complete T.
            let pointer = unsafe { std::alloc::alloc(layout) }.cast::<std::mem::MaybeUninit<T>>();
            std::ptr::NonNull::new(pointer).ok_or_else(|| onnx_runtime_memory_api::MemoryError::AllocationFailed {
                tier: "host", requested: bytes,
                reason: format!("global allocator returned null for GBNF program objects aligned to {} bytes; free Host memory or reduce the grammar", layout.align()),
            })?
        };
        // SAFETY: pointer is uniquely owned with precisely this slice's layout;
        // a zero-sized slice uses an aligned dangling pointer and never allocates.
        // MaybeUninit permits the uninitialized tail and has no T destructor.
        let storage = unsafe {
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                pointer.as_ptr(),
                count.0,
            ))
        };
        Ok(Self {
            storage,
            initialized: 0,
            _admission: admission,
        })
    }
    fn push(&mut self, value: T) -> Result<usize> {
        let index = self.initialized;
        ensure!(
            index < self.storage.len(),
            "GBNF compiler exceeded its planned {} object slots at node {index}; report a compiler count-plan mismatch",
            self.storage.len()
        );
        self.storage[index].write(value);
        // No fallible operation separates the complete write and prefix update.
        self.initialized += 1;
        Ok(index)
    }
    fn replace(&mut self, index: usize, value: T) -> Result<()> {
        ensure!(
            index < self.initialized,
            "GBNF compiler tried to replace uninitialized program node {index}; report a compiler count-plan mismatch"
        );
        // SAFETY: exactly this prefix was initialized by push. Replace publishes
        // a complete valid T before the old value is dropped, including unwind.
        let slot = unsafe { self.storage[index].assume_init_mut() };
        let old = std::mem::replace(slot, value);
        drop(old);
        Ok(())
    }
    fn finish(self) -> Result<Self> {
        ensure!(
            self.initialized == self.storage.len(),
            "GBNF compiler initialized {} nodes but planned {}; report a compiler count-plan mismatch",
            self.initialized,
            self.storage.len()
        );
        Ok(self)
    }
}
impl<T> std::ops::Deref for ScopedProgramObjects<T> {
    type Target = [T];
    fn deref(&self) -> &Self::Target {
        // SAFETY: only push increments this prefix, after writing a complete T;
        // replace preserves initialization. The uninitialized tail is never read.
        unsafe { std::slice::from_raw_parts(self.storage.as_ptr().cast::<T>(), self.initialized) }
    }
}
impl<T> Drop for ScopedProgramObjects<T> {
    fn drop(&mut self) {
        let initialized = std::mem::take(&mut self.initialized);
        // SAFETY: exactly this prefix contains initialized T values. Slice drop
        // glue cleans all remaining elements if one destructor unwinds. The Box
        // then deallocates MaybeUninit storage (without another T drop), followed
        // by the actual capacity admission field, in declaration order.
        unsafe {
            std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                self.storage.as_mut_ptr().cast::<T>(),
                initialized,
            ));
        }
    }
}

fn planned_program_objects(rules: &[super::Rule]) -> Result<ProgramObjectCount> {
    fn add(total: &mut usize, additional: usize) -> Result<()> {
        *total = total.checked_add(additional).filter(|count| *count <= MAX_ITEMS)
            .with_context(|| format!("GBNF replay program exceeds its {MAX_ITEMS}-node limit while adding {additional} nodes; simplify the grammar"))?;
        Ok(())
    }
    fn expression(value: &Expression, total: &mut usize) -> Result<()> {
        for sequence in value {
            for item in sequence {
                match &item.atom {
                    Atom::Reference(_) => {}
                    Atom::Literal(text) => {
                        add(total, text.chars().count())?;
                        add(total, 1)?;
                    }
                    Atom::Class(_) | Atom::Any | Atom::Token { .. } => add(total, 1)?,
                    Atom::Group(group) => expression(group, total)?,
                }
                add(total, item.repeats.len())?;
            }
            add(total, 1)?;
        }
        add(total, 1)
    }
    let mut count = 0;
    add(&mut count, rules.len())?;
    for rule in rules {
        let value = rule.expression.as_ref().with_context(|| format!("GBNF replay rule {:?} has no parsed expression; repair its declaration before compiling", rule.name))?;
        expression(value, &mut count)?;
    }
    ProgramObjectCount::checked(count)
}

/// Scalar bounds have no tuple casts or padding-dependent representation.
/// Inline Unicode constants need no heap; compiled class arrays retain their
/// exact scope/process funding through the final shared program owner.
#[derive(Clone)]
enum ScalarRanges {
    Inline { bounds: [u32; 4], length: usize },
    Shared(Arc<crate::ProcessorArray<u32>>),
}
impl ScalarRanges {
    fn single(scalar: u32) -> Self {
        Self::Inline {
            bounds: [scalar, scalar, 0, 0],
            length: 2,
        }
    }
    fn any() -> Self {
        Self::Inline {
            bounds: [0, 0xd7ff, 0xe000, 0x10ffff],
            length: 4,
        }
    }
    fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        let bounds = match self {
            Self::Inline { bounds, length } => &bounds[..*length],
            Self::Shared(bounds) => bounds.as_slice(),
        };
        bounds.chunks_exact(2).map(|pair| (pair[0], pair[1]))
    }
}

/// Zero/one edges fit directly in the node. Larger edge lists are immutable
/// initialized usize arrays; no temporary Vec materializes numeric indices.
#[derive(Clone)]
enum NodeIndices {
    Empty,
    One(NodeId),
    Shared(Arc<crate::ProcessorArray<NodeId>>),
}
impl NodeIndices {
    fn as_slice(&self) -> &[NodeId] {
        match self {
            Self::Empty => &[],
            Self::One(id) => std::slice::from_ref(id),
            Self::Shared(indices) => indices.as_slice(),
        }
    }
    fn iter(&self) -> std::slice::Iter<'_, NodeId> {
        self.as_slice().iter()
    }
}

enum ProgramIndexBuffer {
    Empty,
    One(NodeId),
    Owned(Arc<crate::ProcessorArray<NodeId>>),
}
impl ProgramIndexBuffer {
    fn new(
        length: usize,
        scope: &crate::ProcessorAllocationScope,
        label: &'static str,
    ) -> Result<Self> {
        match length {
            0 => Ok(Self::Empty),
            1 => Ok(Self::One(0)),
            _ => scope.allocate(length, crate::ProcessorAllocationRole::Program)
                .with_context(|| format!("admit compiled GBNF {label} index array of {length} nodes before compiling its members; release retained programs or increase Host/process headroom"))
                .map(Arc::new).map(Self::Owned),
        }
    }
    fn as_mut_slice(&mut self) -> Result<&mut [NodeId]> {
        match self {
            Self::Empty => Ok(&mut []),
            Self::One(id) => Ok(std::slice::from_mut(id)),
            Self::Owned(indices) => Ok(Arc::get_mut(indices)
                .context("compiled GBNF index construction acquired a shared owner before freeze; fill the unique admitted buffer before publishing its immutable program")?
                .as_mut_slice()),
        }
    }
    fn freeze(self) -> NodeIndices {
        match self {
            Self::Empty => NodeIndices::Empty,
            Self::One(id) => NodeIndices::One(id),
            Self::Owned(indices) => NodeIndices::Shared(indices),
        }
    }
}

#[derive(Clone)]
enum Node {
    Scalar(ScalarRanges),
    Token {
        id: u32,
        negate: bool,
    },
    Sequence(NodeIndices),
    Choice(NodeIndices),
    Repeat {
        body: NodeId,
        min: usize,
        max: Option<usize>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Frame {
    Node(NodeId),
    Repeat {
        body: NodeId,
        min: usize,
        max: Option<usize>,
    },
}

type Stack = Vec<Frame>;

/// A reversible recognizer for raw token events. Rejected events and resource
/// failures leave the cursor unchanged. Clone makes an independent checkpoint.
#[derive(Clone)]
pub struct GbnfReplay {
    nodes: Arc<ScopedProgramObjects<Node>>,
    stacks: Vec<Stack>,
    pending_utf8: Utf8Pending,
    bytes: usize,
    max_bytes: usize,
}

struct Compiler<'scope> {
    nodes: ScopedProgramObjects<Node>,
    scope: &'scope crate::ProcessorAllocationScope,
}
impl Compiler<'_> {
    fn push(&mut self, node: Node) -> Result<NodeId> {
        ensure!(
            self.nodes.len() < MAX_ITEMS,
            "GBNF replay program exceeds {MAX_ITEMS} nodes; simplify the grammar"
        );
        self.nodes.push(node)
    }
    fn expression(
        &mut self,
        expression: &Expression,
        resolve: &mut impl FnMut(&str) -> Result<u32>,
    ) -> Result<NodeId> {
        let mut choices = ProgramIndexBuffer::new(expression.len(), self.scope, "choice")?;
        for (sequence, choice_slot) in expression.iter().zip(choices.as_mut_slice()?) {
            let mut items = ProgramIndexBuffer::new(sequence.len(), self.scope, "sequence")?;
            for (item, item_slot) in sequence.iter().zip(items.as_mut_slice()?) {
                let mut node = match &item.atom {
                    Atom::Reference(id) => *id,
                    Atom::Literal(text) => {
                        let mut scalars = ProgramIndexBuffer::new(
                            text.chars().count(),
                            self.scope,
                            "literal scalar sequence",
                        )?;
                        for (scalar, slot) in text.chars().zip(scalars.as_mut_slice()?) {
                            *slot = self.push(Node::Scalar(ScalarRanges::single(scalar as u32)))?;
                        }
                        self.push(Node::Sequence(scalars.freeze()))?
                    }
                    Atom::Class(class) => {
                        let next_node = self.nodes.len();
                        let ranges = class_ranges(class, self.scope).with_context(|| {
                            format!("compile GBNF character class at program node {next_node}")
                        })?;
                        self.push(Node::Scalar(ranges))?
                    }
                    Atom::Any => self.push(Node::Scalar(ScalarRanges::any()))?,
                    Atom::Token { spelling, negate } => self.push(Node::Token {
                        id: resolve(spelling)
                            .with_context(|| format!("resolve GBNF replay token {spelling}"))?,
                        negate: *negate,
                    })?,
                    Atom::Group(group) => self.expression(group, resolve)?,
                };
                for &(min, max) in &item.repeats {
                    node = self.push(Node::Repeat {
                        body: node,
                        min,
                        max,
                    })?;
                }
                *item_slot = node;
            }
            *choice_slot = self.push(Node::Sequence(items.freeze()))?;
        }
        self.push(Node::Choice(choices.freeze()))
    }
}

fn class_ranges(class: &str, scope: &crate::ProcessorAllocationScope) -> Result<ScalarRanges> {
    use regex_syntax::hir::{Class, HirKind};
    let hir = regex_syntax::Parser::new()
        .parse(class)
        .context("compile GBNF replay character class")?;
    match hir.kind() {
        HirKind::Class(Class::Unicode(class)) => {
            let count = class.ranges().len();
            let length = count.checked_mul(2).context("GBNF Unicode class bound count overflows address space; simplify the character class")?;
            let mut bounds = scope.allocate::<u32>(length, crate::ProcessorAllocationRole::Program)
                .with_context(|| format!("admit compiled GBNF Unicode class with {count} scalar intervals ({length} u32 bounds) before populating its immutable owner; release retained programs or increase Host/process headroom"))?;
            for (range, pair) in class
                .ranges()
                .iter()
                .zip(bounds.as_mut_slice().chunks_exact_mut(2))
            {
                pair[0] = range.start() as u32;
                pair[1] = range.end() as u32;
            }
            Ok(ScalarRanges::Shared(Arc::new(bounds)))
        }
        // regex-syntax simplifies singleton classes to literals.
        HirKind::Literal(literal) => {
            let text = std::str::from_utf8(&literal.0).context("decode GBNF singleton class")?;
            let mut chars = text.chars();
            let scalar = chars.next().context("GBNF singleton class is empty")? as u32;
            ensure!(
                chars.next().is_none(),
                "GBNF class compiled to multiple scalars; use a character class"
            );
            Ok(ScalarRanges::single(scalar))
        }
        _ => anyhow::bail!(
            "GBNF replay class did not compile to Unicode ranges; use scalar character classes"
        ),
    }
}

fn enqueue(queue: &mut Vec<Stack>, queued: &mut usize, visited: usize, stack: Stack) -> Result<()> {
    let total = queued
        .checked_add(stack.len().max(1))
        .context("GBNF replay queued state size overflow")?;
    ensure!(
        total.saturating_add(visited) <= MAX_ITEMS,
        "GBNF replay expansion exceeds {MAX_ITEMS} stack cells; simplify ambiguous or deeply recursive grammar rules"
    );
    *queued = total;
    queue.push(stack);
    Ok(())
}

impl GbnfReplay {
    /// Resolve token spellings through the model's actual vocabulary. The byte
    /// budget covers the authored grammar and, separately, accepted replay data.
    /// Scope governs actual typed Node object storage, compiled Unicode bounds
    /// and sequence/choice index arrays. Node storage uses prior external-capacity
    /// admission, not a registered allocator/RSS claim. Parsed AST and replay
    /// stacks remain separate ownership work; callers supply UTF-8 scratch.
    pub fn compile(
        source: &str,
        max_bytes: usize,
        mut resolve: impl FnMut(&str) -> Result<u32>,
        scope: &crate::ProcessorAllocationScope,
    ) -> Result<Self> {
        let parsed = parse(source, max_bytes)?;
        let capacity = planned_program_objects(&parsed.rules)?;
        let mut nodes = ScopedProgramObjects::new(capacity, scope)?;
        for _ in &parsed.rules {
            nodes.push(Node::Sequence(NodeIndices::Empty))?;
        }
        let mut compiler = Compiler { nodes, scope };
        for (id, rule) in parsed.rules.iter().enumerate() {
            let body = compiler.expression(
                rule.expression
                    .as_ref()
                    .context("GBNF replay rule is undefined")?,
                &mut resolve,
            )?;
            compiler
                .nodes
                .replace(id, Node::Sequence(NodeIndices::One(body)))?;
        }
        let root = *parsed
            .names
            .get("root")
            .context("GBNF replay root is missing")?;
        let mut cursor = Self {
            nodes: Arc::new(compiler.nodes.finish()?),
            stacks: Vec::new(),
            pending_utf8: Utf8Pending::default(),
            bytes: 0,
            max_bytes,
        };
        cursor.stacks = cursor.close(vec![vec![Frame::Node(root)]])?;
        Ok(cursor)
    }

    fn close(&self, mut queue: Vec<Stack>) -> Result<Vec<Stack>> {
        let mut seen = HashSet::new();
        let mut ready = Vec::new();
        let mut cells = 0usize;
        let mut queued = queue.iter().map(|stack| stack.len().max(1)).sum::<usize>();
        ensure!(
            queued <= MAX_ITEMS,
            "GBNF replay expansion exceeds {MAX_ITEMS} stack cells; simplify the grammar"
        );
        while let Some(mut stack) = queue.pop() {
            queued -= stack.len().max(1);
            if !seen.insert(stack.clone()) {
                continue;
            }
            cells = cells
                .checked_add(stack.len().max(1))
                .context("GBNF replay state size overflow")?;
            ensure!(
                cells <= MAX_ITEMS,
                "GBNF replay expansion exceeds {MAX_ITEMS} stack cells; simplify ambiguous or deeply recursive grammar rules"
            );
            match stack.pop() {
                None => ready.push(stack),
                Some(Frame::Node(id)) => match &self.nodes[id] {
                    Node::Scalar(_) | Node::Token { .. } => {
                        stack.push(Frame::Node(id));
                        ready.push(stack);
                    }
                    Node::Sequence(items) => {
                        stack.extend(items.iter().rev().copied().map(Frame::Node));
                        enqueue(&mut queue, &mut queued, cells, stack)?;
                    }
                    Node::Choice(choices) => {
                        for &id in choices.iter() {
                            let mut branch = stack.clone();
                            branch.push(Frame::Node(id));
                            enqueue(&mut queue, &mut queued, cells, branch)?;
                        }
                    }
                    Node::Repeat { body, min, max } => {
                        stack.push(Frame::Repeat {
                            body: *body,
                            min: *min,
                            max: *max,
                        });
                        enqueue(&mut queue, &mut queued, cells, stack)?;
                    }
                },
                Some(Frame::Repeat { body, min, max }) => {
                    if min == 0 {
                        enqueue(&mut queue, &mut queued, cells, stack.clone())?;
                    }
                    if max != Some(0) {
                        stack.push(Frame::Repeat {
                            body,
                            min: min.saturating_sub(1),
                            max: max.map(|n| n - 1),
                        });
                        stack.push(Frame::Node(body));
                        enqueue(&mut queue, &mut queued, cells, stack)?;
                    }
                }
            }
        }
        Ok(ready)
    }

    pub(crate) fn fits_piece(&self, bytes: usize) -> bool {
        self.bytes
            .checked_add(bytes)
            .is_some_and(|count| count <= self.max_bytes)
    }

    /// Whether an ending is legal. As in llama.cpp, completed token-reference
    /// branches may end independently of partial UTF-8 in the token's spelling.
    pub fn is_accepting(&self) -> bool {
        self.stacks.iter().any(Vec::is_empty)
    }

    /// Accept exactly one original model token and its actual replay piece.
    /// A trigger may truncate this piece without changing `token_id`.
    /// `utf8_workspace` is initialized caller-owned storage for pending suffix
    /// plus this piece. Empty-pending events borrow their piece without a copy;
    /// short storage fails before cursor mutation. No Scope admission occurs here.
    pub fn consume(
        &mut self,
        token_id: u32,
        piece: &[u8],
        utf8_workspace: &mut [u8],
    ) -> Result<bool> {
        let next_bytes = self
            .bytes
            .checked_add(piece.len())
            .context("GBNF replay byte count overflow")?;
        ensure!(
            next_bytes <= self.max_bytes,
            "GBNF replay would exceed max_constraint_bytes={}; shorten generated output or increase the explicit byte budget",
            self.max_bytes
        );
        let previous = self.pending_utf8.as_slice();
        let combined = if previous.is_empty() {
            piece
        } else {
            let length = previous.len().checked_add(piece.len()).context(
                "GBNF replay UTF-8 concatenation length overflows; shorten this byte piece",
            )?;
            let capacity = utf8_workspace.len();
            let combined = utf8_workspace.get_mut(..length).with_context(|| format!("GBNF replay UTF-8 workspace needs {length} initialized bytes for {} pending bytes plus {} piece bytes, but the caller supplied {capacity}; pre-admit a sufficiently large workspace before replay", previous.len(), piece.len()))?;
            combined[..previous.len()].copy_from_slice(previous);
            combined[previous.len()..].copy_from_slice(piece);
            &*combined
        };
        // Invalid bytes can still satisfy an explicit token reference. The
        // upstream decoder starts fresh on the next piece after that invalid
        // event; only a valid incomplete UTF-8 scalar carries between pieces.
        let (text, pending, invalid_utf8) = match std::str::from_utf8(combined) {
            Ok(text) => (text, &[][..], false),
            Err(error) if error.error_len().is_none() => (
                std::str::from_utf8(&combined[..error.valid_up_to()])?,
                &combined[error.valid_up_to()..],
                false,
            ),
            Err(_) => ("", &[][..], true),
        };
        let mut accepted = Vec::new();
        let mut text_stacks = Vec::new();
        for stack in &self.stacks {
            match stack.last().and_then(|frame| match frame {
                Frame::Node(id) => Some(&self.nodes[*id]),
                _ => None,
            }) {
                Some(Node::Token { id, negate }) => {
                    if (token_id == *id) != *negate {
                        let mut stack = stack.clone();
                        stack.pop();
                        accepted.push(stack);
                    }
                }
                Some(Node::Scalar(_)) if !invalid_utf8 => text_stacks.push(stack.clone()),
                _ => {}
            }
        }
        for scalar in text.chars() {
            let mut next = Vec::new();
            for mut stack in text_stacks {
                if let Some(Frame::Node(id)) = stack.last()
                    && let Node::Scalar(ranges) = &self.nodes[*id]
                    && ranges
                        .iter()
                        .any(|(lo, hi)| (lo..=hi).contains(&(scalar as u32)))
                {
                    stack.pop();
                    next.push(stack);
                }
            }
            text_stacks = self.close(next)?;
        }
        if !pending.is_empty() {
            let Some((lo, hi)) = utf8_extent(pending) else {
                return Ok(false);
            };
            text_stacks.retain(|stack| matches!(stack.last(), Some(Frame::Node(id)) if matches!(&self.nodes[*id], Node::Scalar(ranges) if ranges.iter().any(|(a,b)| a <= hi && lo <= b))));
        }
        accepted.extend(text_stacks);
        let stacks = self.close(accepted)?;
        if stacks.is_empty() {
            return Ok(false);
        }
        let pending = Utf8Pending::from_incomplete(pending)?;
        self.stacks = stacks;
        self.pending_utf8 = pending;
        self.bytes = next_bytes;
        Ok(true)
    }
}

fn utf8_extent(prefix: &[u8]) -> Option<(u32, u32)> {
    let (&first, rest) = prefix.split_first()?;
    let (length, mut value, minimum) = match first {
        0xc2..=0xdf => (2, u32::from(first & 0x1f), 0x80),
        0xe0..=0xef => (3, u32::from(first & 0x0f), 0x800),
        0xf0..=0xf4 => (4, u32::from(first & 7), 0x10000),
        _ => return None,
    };
    if prefix.len() >= length {
        return None;
    }
    for &byte in rest {
        if byte & 0xc0 != 0x80 {
            return None;
        }
        value = (value << 6) | u32::from(byte & 0x3f);
    }
    let bits = 6 * (length - prefix.len());
    let lo = (value << bits).max(minimum);
    let hi = ((value << bits) | ((1 << bits) - 1)).min(0x10ffff);
    (lo <= hi).then_some((lo, hi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token_candidate::ConstraintMaskTestExt as _;
    fn grammar(source: &str) -> GbnfReplay {
        GbnfReplay::compile(
            source,
            4096,
            |spelling| Ok(if spelling == "<[7]>" { 7 } else { 8 }),
            &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        )
        .unwrap()
    }
    fn node_bytes(count: usize) -> u64 {
        u64::try_from(count.checked_mul(std::mem::size_of::<Node>()).unwrap()).unwrap()
    }
    fn process_scope(
        limit: u64,
    ) -> (
        crate::ProcessorAllocationScope,
        onnx_runtime_memory_governor::ProcessMemoryManager,
        Arc<onnx_runtime_memory_governor::LedgerGovernor>,
    ) {
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, ProcessMemoryLimits, ProcessMemoryManager,
        };
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: limit,
            ..ProcessMemoryLimits::UNLIMITED
        })
        .unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            onnx_runtime_memory_api::DeviceKey::HOST,
            0,
            1024,
            0,
        )));
        let scope =
            crate::ProcessorAllocationScope::external_host(books.clone(), &manager).unwrap();
        (scope, manager, books)
    }
    fn shared_bounds(cursor: &GbnfReplay) -> &crate::ProcessorArray<u32> {
        cursor
            .nodes
            .iter()
            .find_map(|node| match node {
                Node::Scalar(ScalarRanges::Shared(bounds)) => Some(bounds.as_ref()),
                _ => None,
            })
            .expect("fixture must compile a nonliteral Unicode class")
    }
    #[test]
    fn actual_node_object_admission_refuses_before_range_fill_and_retries_on_same_process_scope() {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor as _;
        let nodes = node_bytes(4);
        let (scope, manager, books) = process_scope(nodes + 16);
        let blocker = scope
            .allocate::<u8>(17, crate::ProcessorAllocationRole::Scratch)
            .unwrap();
        let failure = GbnfReplay::compile("root ::= [a-cx-z]", 4096, |_| unreachable!(), &scope)
            .err()
            .expect("Node object storage must be denied before allocating its class bounds");
        assert!(
            format!("{failure:#}").contains("admit GBNF program object storage for 4 nodes"),
            "{failure:#}"
        );
        assert_eq!(books.used(Tier::Host), 17);
        assert_eq!(manager.process_used(Tier::Host), 17);
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
        drop(blocker);
        let cursor =
            GbnfReplay::compile("root ::= [a-cx-z]", 4096, |_| unreachable!(), &scope).unwrap();
        assert_eq!(cursor.nodes.len(), 4);
        assert_eq!(books.used(Tier::Host), nodes + 16);
        assert_eq!(manager.process_used(Tier::Host), nodes + 16);
        assert_eq!(shared_bounds(&cursor).as_slice(), &[97, 99, 120, 122]);
        drop(cursor);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    #[test]
    fn partial_typed_node_prefix_drops_each_initialized_arc_and_refunds_count_mismatch() {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor as _;
        let (scope, manager, books) = process_scope(node_bytes(3) + 8);
        let witness = Arc::new(
            scope
                .allocate::<u32>(2, crate::ProcessorAllocationRole::Program)
                .unwrap(),
        );
        let mut objects =
            ScopedProgramObjects::new(ProgramObjectCount::checked(3).unwrap(), &scope).unwrap();
        objects
            .push(Node::Scalar(ScalarRanges::Shared(witness.clone())))
            .unwrap();
        objects.push(Node::Sequence(NodeIndices::One(0))).unwrap();
        assert_eq!(
            objects.len(),
            2,
            "the third object slot must remain unread and undropped"
        );
        assert_eq!(Arc::strong_count(&witness), 2);
        assert_eq!(manager.process_used(Tier::Host), node_bytes(3) + 8);
        let failure = objects
            .finish()
            .err()
            .expect("underfilled count plan must not be published");
        assert!(format!("{failure:#}").contains("initialized 2 nodes but planned 3"));
        assert_eq!(
            Arc::strong_count(&witness),
            1,
            "only the initialized Node clone was dropped exactly once"
        );
        assert_eq!(books.used(Tier::Host), 8);
        assert_eq!(manager.process_used(Tier::Host), 8);
        drop(witness);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    #[test]
    fn typed_object_unwind_drops_remaining_initialized_values_before_storage_admission_refund() {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{
            LedgerGovernor, MemoryGovernor as _, ProcessMemoryManager,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Probe {
            id: usize,
            counts: Arc<[AtomicUsize; 3]>,
            funded: Arc<AtomicUsize>,
            books: Arc<LedgerGovernor>,
            manager: ProcessMemoryManager,
            expected: u64,
        }
        impl Drop for Probe {
            fn drop(&mut self) {
                if self.books.used(Tier::Host) == self.expected
                    && self.manager.process_used(Tier::Host) == self.expected
                {
                    self.funded.fetch_add(1, Ordering::SeqCst);
                }
                self.counts[self.id].fetch_add(1, Ordering::SeqCst);
                if self.id == 1 {
                    panic!("intentional nontrivial object destructor unwind");
                }
            }
        }
        let bytes = u64::try_from(5 * std::mem::size_of::<Probe>()).unwrap();
        let (scope, manager, books) = process_scope(bytes);
        let counts = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
        let funded = Arc::new(AtomicUsize::new(0));
        let mut objects =
            ScopedProgramObjects::new(ProgramObjectCount::checked(5).unwrap(), &scope).unwrap();
        for id in 0..3 {
            objects
                .push(Probe {
                    id,
                    counts: counts.clone(),
                    funded: funded.clone(),
                    books: books.clone(),
                    manager: manager.clone(),
                    expected: bytes,
                })
                .unwrap();
        }
        assert_eq!(objects.len(), 3);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(objects)));
        assert!(result.is_err());
        assert_eq!(
            counts.each_ref().map(|count| count.load(Ordering::SeqCst)),
            [1, 1, 1]
        );
        assert_eq!(
            funded.load(Ordering::SeqCst),
            3,
            "all initialized destructors run while the complete physical storage remains funded"
        );
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
    }
    #[test]
    fn ast_node_count_is_exact_without_replaying_resolvers_or_expanding_recursive_rules() {
        use onnx_runtime_memory_api::Tier;
        let scope = crate::ProcessorAllocationScope::standalone(4096);
        let mut resolved = Vec::new();
        let mut cursor = GbnfReplay::compile(
            "root ::= <[7]> \"x\" <[8]>",
            4096,
            |spelling| {
                resolved.push(spelling.to_owned());
                Ok(if spelling == "<[7]>" { 7 } else { 8 })
            },
            &scope,
        )
        .unwrap();
        assert_eq!(resolved, ["<[7]>", "<[8]>"]);
        assert_eq!(cursor.nodes.len(), 7);
        assert!(cursor.consume(7, &[0xff], &mut []).unwrap());
        assert!(cursor.consume(0, b"x", &mut []).unwrap());
        assert!(cursor.consume(8, &[0xff], &mut []).unwrap());
        assert!(cursor.is_accepting());
        let recursive = parse("root ::= \"a\" root | \"\"", 4096).unwrap();
        assert_eq!(
            planned_program_objects(&recursive.rules).unwrap().0,
            7,
            "rule references count as edges instead of recursively expanding their target"
        );
        let refused = crate::ProcessorAllocationScope::standalone(0);
        let source = format!("root ::= \"{}\"", "a".repeat(MAX_ITEMS));
        let failure = GbnfReplay::compile(&source, source.len(), |_| unreachable!(), &refused)
            .err()
            .expect("the actual AST requires more than MAX_ITEMS objects");
        assert!(
            format!("{failure:#}").contains("node limit"),
            "count rejection must precede any Host admission: {failure:#}"
        );
        assert_eq!(refused.memory_governor().used(Tier::Host), 0);
    }
    #[test]
    fn empty_typed_program_storage_has_no_fabricated_backing_or_process_charge() {
        use onnx_runtime_memory_api::Tier;
        let (scope, manager, _) = process_scope(0);
        let objects =
            ScopedProgramObjects::<Node>::new(ProgramObjectCount::checked(0).unwrap(), &scope)
                .unwrap();
        assert!(objects.is_empty());
        let objects = objects.finish().unwrap();
        assert!(objects.is_empty());
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
        drop(objects);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }

    #[test]
    fn short_utf8_workspace_preserves_pending_cursor_and_allows_same_cursor_retry() {
        let mut cursor = grammar("root ::= \"😀\"");
        assert!(cursor.consume(0, &[0xf0, 0x9f, 0x98], &mut []).unwrap());
        let stacks = cursor.stacks.clone();
        assert_eq!(cursor.pending_utf8.as_slice(), &[0xf0, 0x9f, 0x98]);
        let failure = cursor.consume(1, &[0x80], &mut [0; 3]).unwrap_err();
        assert!(format!("{failure:#}").contains("needs 4 initialized bytes"));
        assert_eq!(cursor.bytes, 3);
        assert_eq!(cursor.stacks, stacks);
        assert_eq!(cursor.pending_utf8.as_slice(), &[0xf0, 0x9f, 0x98]);
        assert!(!cursor.is_accepting());
        let mut workspace = [0; 4];
        assert!(cursor.consume(1, &[0x80], &mut workspace).unwrap());
        assert_eq!(workspace, [0xf0, 0x9f, 0x98, 0x80]);
        assert_eq!(cursor.bytes, 4);
        assert!(cursor.pending_utf8.as_slice().is_empty());
        assert!(cursor.is_accepting());
    }
    #[test]
    fn inline_utf8_remainder_preserves_one_to_four_byte_scalars_invalid_bytes_and_token_eof() {
        for text in ["a", "é", "世", "😀"] {
            let source = format!("root ::= \"{text}\"");
            let initial = grammar(&source);
            for split in 0..text.len() {
                let mut cursor = initial.clone();
                if split > 0 {
                    assert!(
                        cursor
                            .consume(0, &text.as_bytes()[..split], &mut [])
                            .unwrap()
                    );
                    assert!(!cursor.is_accepting());
                    assert!(cursor.pending_utf8.length <= UTF8_PENDING_BYTES);
                }
                assert!(
                    cursor
                        .consume(1, &text.as_bytes()[split..], &mut [0; 4])
                        .unwrap()
                );
                assert!(cursor.is_accepting());
                assert!(cursor.pending_utf8.as_slice().is_empty());
            }
            let mut invalid = initial.clone();
            assert!(!invalid.consume(0, &[0xff], &mut []).unwrap());
            assert_eq!(invalid.bytes, 0);
            assert!(invalid.pending_utf8.as_slice().is_empty());
            assert!(invalid.consume(1, text.as_bytes(), &mut []).unwrap());
        }
        let mut framed = grammar("root ::= <[7]> | \"😀\"");
        assert!(framed.consume(7, &[0xf0], &mut []).unwrap());
        assert!(
            framed.is_accepting(),
            "a completed original-token branch may end independently of an incomplete scalar branch"
        );
        let mut invalid_token = grammar("root ::= <[7]>");
        assert!(invalid_token.consume(7, &[0xff], &mut []).unwrap());
        assert!(invalid_token.is_accepting());
        assert!(invalid_token.pending_utf8.as_slice().is_empty());
    }

    #[test]
    fn compiled_sequence_indices_enforce_real_process_quota_and_retain_exact_shared_backing() {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor as _;
        let index_bytes = 5 * std::mem::size_of::<NodeId>() as u64;
        let nodes = node_bytes(9); // placeholder + 5 scalars + literal/outer sequence + choice
        let (scope, manager, books) = process_scope(nodes + index_bytes + 1);
        let blocker = scope
            .allocate::<u8>(2, crate::ProcessorAllocationRole::Scratch)
            .unwrap();
        let failure = GbnfReplay::compile("root ::= \"hello\"", 4096, |_| unreachable!(), &scope)
            .err()
            .expect("the actual five-element literal edge payload must not fit beside the blocker");
        assert!(
            format!("{failure:#}").contains("literal scalar sequence index array of 5 nodes"),
            "{failure:#}"
        );
        assert_eq!(manager.process_used(Tier::Host), 2);
        drop(blocker);
        let cursor =
            GbnfReplay::compile("root ::= \"hello\"", 4096, |_| unreachable!(), &scope).unwrap();
        assert_eq!(cursor.nodes.len(), 9);
        let edges = cursor
            .nodes
            .iter()
            .find_map(|node| match node {
                Node::Sequence(NodeIndices::Shared(edges)) => Some(edges.as_ref()),
                _ => None,
            })
            .expect("authored five-scalar literal must have a shared compiled edge list");
        assert_eq!(edges.as_slice(), &[1, 2, 3, 4, 5]);
        let pointer = edges.as_slice().as_ptr();
        let mut retained = cursor.clone();
        let retained_edges = retained
            .nodes
            .iter()
            .find_map(|node| match node {
                Node::Sequence(NodeIndices::Shared(edges)) => Some(edges.as_ref()),
                _ => None,
            })
            .unwrap();
        assert_eq!(retained_edges.as_slice().as_ptr(), pointer);
        assert!(Arc::ptr_eq(&cursor.nodes, &retained.nodes));
        assert_eq!(books.used(Tier::Host), nodes + index_bytes);
        assert_eq!(manager.process_used(Tier::Host), nodes + index_bytes);
        drop(scope);
        drop(cursor);
        assert_eq!(manager.process_used(Tier::Host), nodes + index_bytes);
        assert!(retained.consume(0, b"hello", &mut [0u8; 64]).unwrap());
        assert!(retained.is_accepting());
        drop(retained);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.used(Tier::Host), 0);
    }
    #[test]
    fn failed_later_sequence_index_admission_refunds_all_earlier_edge_owners_before_retry() {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor as _;
        let edge_bytes = 2 * std::mem::size_of::<NodeId>() as u64;
        let (scope, manager, books) = process_scope(node_bytes(9) + 3 * edge_bytes - 1);
        let failure = GbnfReplay::compile("root ::= \"ab\" \"cd\"", 4096, |_| unreachable!(), &scope).err().expect("outer two-item sequence and first two-scalar literal must leave no room for the second literal");
        assert!(
            format!("{failure:#}").contains("literal scalar sequence index array of 2 nodes"),
            "{failure:#}"
        );
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
        let mut retry =
            GbnfReplay::compile("root ::= \"ab\"", 4096, |_| unreachable!(), &scope).unwrap();
        assert_eq!(manager.process_used(Tier::Host), node_bytes(6) + edge_bytes);
        assert_eq!(retry.nodes.len(), 6);
        assert!(retry.consume(0, b"ab", &mut [0u8; 64]).unwrap());
        assert!(retry.is_accepting());
        drop(retry);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    #[test]
    fn funded_choice_and_sequence_indices_preserve_nullable_unicode_and_token_reference_order() {
        use onnx_runtime_memory_api::Tier;
        let word = std::mem::size_of::<NodeId>() as u64;
        let nodes = node_bytes(16); // group branches and optional x, counted independently of the planner
        let (scope, manager, _) = process_scope(nodes + 7 * word);
        let initial = GbnfReplay::compile(
            "root ::= (\"ab\" | \"é\" | <[7]>) \"x\"?",
            4096,
            |_| Ok(7),
            &scope,
        )
        .unwrap();
        assert_eq!(
            manager.process_used(Tier::Host),
            nodes + 7 * word,
            "three choice IDs, two outer sequence IDs and two literal scalar IDs are the complete heap index payloads"
        );
        assert_eq!(initial.nodes.len(), 16);
        for text in ["ab", "abx", "é", "éx"] {
            let mut cursor = initial.clone();
            assert!(
                cursor.consume(0, text.as_bytes(), &mut [0u8; 64]).unwrap(),
                "{text}"
            );
            assert!(cursor.is_accepting(), "{text}");
        }
        let mut referenced = initial.clone();
        assert!(
            referenced.consume(7, b"\xff", &mut [0u8; 64]).unwrap(),
            "token references consume original token identity independently of its scalar spelling"
        );
        assert!(referenced.is_accepting());
        assert!(referenced.consume(9, b"x", &mut [0u8; 64]).unwrap());
        assert!(referenced.is_accepting());
        assert_eq!(manager.process_used(Tier::Host), nodes + 7 * word);
        drop(referenced);
        drop(initial);
        assert_eq!(manager.process_used(Tier::Host), 0);
        let forward = grammar("root ::= unit unit\nunit ::= \"x\"");
        let mut repeated = forward.clone();
        assert!(repeated.consume(0, b"x", &mut [0u8; 64]).unwrap());
        assert!(!repeated.is_accepting());
        assert!(repeated.consume(0, b"x", &mut [0u8; 64]).unwrap());
        assert!(repeated.is_accepting());
        let mut too_long = forward.clone();
        assert!(!too_long.consume(0, b"xxx", &mut [0u8; 64]).unwrap());
        let nullable = grammar("root ::= (\"\" | \"a\") \"b\"");
        for (text, expected) in [("b", true), ("ab", true), ("c", false), ("aab", false)] {
            let mut cursor = nullable.clone();
            assert_eq!(
                cursor.consume(0, text.as_bytes(), &mut [0u8; 64]).unwrap(),
                expected,
                "nullable choice: {text}"
            );
            if expected {
                assert!(cursor.is_accepting());
            }
        }
        let negated = grammar("root ::= (!<[8]> | \"ab\") \"x\"");
        let mut blocked = negated.clone();
        assert!(!blocked.consume(8, b"ignored", &mut [0u8; 64]).unwrap());
        let mut original_identity = negated.clone();
        assert!(
            original_identity
                .consume(7, b"ignored", &mut [0u8; 64])
                .unwrap()
        );
        assert!(!original_identity.is_accepting());
        assert!(original_identity.consume(0, b"x", &mut [0u8; 64]).unwrap());
        assert!(original_identity.is_accepting());
        let mut literal_branch = negated.clone();
        assert!(
            literal_branch.consume(8, b"ab", &mut [0u8; 64]).unwrap(),
            "the scalar alternative remains available even when the token-reference alternative excludes that token ID"
        );
        assert!(!literal_branch.is_accepting());
        assert!(literal_branch.consume(0, b"x", &mut [0u8; 64]).unwrap());
        assert!(literal_branch.is_accepting());
    }

    #[test]
    fn compiled_unicode_bounds_enforce_actual_process_quota_and_share_last_owner_lifetime() {
        use onnx_runtime_memory_api::{MemoryRole, Tier};
        use onnx_runtime_memory_governor::MemoryGovernor as _;
        let nodes = node_bytes(4); // placeholder, scalar, sequence, choice
        let (scope, manager, books) = process_scope(nodes + 24);
        let blocker = scope
            .allocate::<u8>(12, crate::ProcessorAllocationRole::Scratch)
            .unwrap();
        let failure = GbnfReplay::compile("root ::= [a-cx-z]", 4096, |_| unreachable!(), &scope)
            .err()
            .expect(
                "the real shared process has only twelve bytes left for sixteen bytes of bounds",
            );
        assert!(
            format!("{failure:#}").contains("compiled GBNF Unicode class with 2 scalar intervals"),
            "{failure:#}"
        );
        assert_eq!(books.used(Tier::Host), 12);
        assert_eq!(manager.process_used(Tier::Host), 12);
        drop(blocker);
        let cursor =
            GbnfReplay::compile("root ::= [a-cx-z]", 4096, |_| unreachable!(), &scope).unwrap();
        assert_eq!(cursor.nodes.len(), 4);
        assert_eq!(shared_bounds(&cursor).as_slice(), &[97, 99, 120, 122]);
        let pointer = shared_bounds(&cursor).as_slice().as_ptr();
        let mut retained = cursor.clone();
        assert!(Arc::ptr_eq(&cursor.nodes, &retained.nodes));
        assert_eq!(shared_bounds(&retained).as_slice().as_ptr(), pointer);
        assert_eq!(
            books.used(Tier::Host),
            nodes + 16,
            "cursor cloning cannot duplicate immutable range payloads"
        );
        assert_eq!(manager.process_used(Tier::Host), nodes + 16);
        let snapshot = manager.snapshot().unwrap();
        assert_eq!(
            snapshot.external_capacities.len(),
            2,
            "actual Node storage and immutable range storage have distinct capacity owners"
        );
        assert!(
            snapshot
                .external_capacities
                .iter()
                .all(|record| record.role == (MemoryRole::Workspace { step_scoped: false }))
        );
        drop(snapshot);
        drop(scope);
        drop(cursor);
        assert_eq!(
            manager.process_used(Tier::Host),
            nodes + 16,
            "the last cursor retains exact authority and process funding after the source scope drops"
        );
        assert!(retained.consume(0, b"z", &mut [0u8; 64]).unwrap());
        assert!(retained.is_accepting());
        drop(retained);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
    }
    #[test]
    fn failed_later_unicode_class_compile_refunds_partial_program_and_preserves_retry() {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::MemoryGovernor as _;
        let edge_bytes = 2 * std::mem::size_of::<NodeId>() as u64;
        let (scope, manager, books) = process_scope(node_bytes(5) + edge_bytes + 24);
        let failure = GbnfReplay::compile(
            "root ::= [a-cx-z] [d-fq-s]",
            4096,
            |_| unreachable!(),
            &scope,
        )
        .err()
        .expect(
            "the second sixteen-byte class must be denied, after the first was actually admitted",
        );
        assert!(format!("{failure:#}").contains("compiled GBNF Unicode class"));
        assert!(
            format!("{failure:#}").contains("program node 2"),
            "the first class and actual two-edge sequence must already be admitted: {failure:#}"
        );
        assert_eq!(
            books.used(Tier::Host),
            0,
            "failed constructor releases its earlier initialized range owner"
        );
        assert_eq!(manager.process_used(Tier::Host), 0);
        // Retaining one program while compiling another must still reach the
        // range admission, not merely fail its newly governed Node allocation.
        manager
            .set_process_limit(Tier::Host, 2 * node_bytes(4) + 24)
            .unwrap();
        let mut retry =
            GbnfReplay::compile("root ::= [a-cx-z]", 4096, |_| unreachable!(), &scope).unwrap();
        assert_eq!(manager.process_used(Tier::Host), node_bytes(4) + 16);
        let failure = GbnfReplay::compile("root ::= [d-fq-s]", 4096, |_| unreachable!(), &scope)
            .err()
            .expect("a second actual Node owner fits, but its range payload must still be refused");
        assert!(
            format!("{failure:#}").contains("compiled GBNF Unicode class"),
            "{failure:#}"
        );
        assert_eq!(books.used(Tier::Host), node_bytes(4) + 16);
        assert!(retry.consume(0, b"a", &mut [0u8; 64]).unwrap());
        assert!(retry.is_accepting());
        drop(retry);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    #[test]
    fn compiled_unicode_bound_values_preserve_positive_negated_singleton_and_split_utf8_semantics()
    {
        for (source, values) in [
            (
                "root ::= [a-cx-z]",
                &[
                    ("a", true),
                    ("b", true),
                    ("c", true),
                    ("x", true),
                    ("z", true),
                    ("d", false),
                ][..],
            ),
            (
                "root ::= [^a-c]",
                &[("b", false), ("d", true), ("é", true), ("😀", true)][..],
            ),
            (
                "root ::= [é-ê😀-🙏]",
                &[
                    ("é", true),
                    ("ê", true),
                    ("😀", true),
                    ("🙏", true),
                    ("ë", false),
                    ("🦀", false),
                    ("a", false),
                ][..],
            ),
            ("root ::= [x]", &[("x", true), ("y", false)][..]),
            ("root ::= .", &[("a", true), ("é", true), ("😀", true)][..]),
        ] {
            let initial = grammar(source);
            for &(text, expected) in values {
                let mut cursor = initial.clone();
                assert_eq!(
                    cursor.consume(0, text.as_bytes(), &mut [0u8; 64]).unwrap(),
                    expected,
                    "{source}: {text}"
                );
                if expected {
                    assert!(cursor.is_accepting(), "{source}: {text}");
                }
                if expected && text.len() > 1 {
                    for split in 1..text.len() {
                        let mut cursor = initial.clone();
                        assert!(
                            cursor
                                .consume(0, &text.as_bytes()[..split], &mut [0u8; 64])
                                .unwrap(),
                            "{source}: {text}, split={split}"
                        );
                        assert!(!cursor.is_accepting());
                        assert!(
                            cursor
                                .consume(1, &text.as_bytes()[split..], &mut [0u8; 64])
                                .unwrap()
                        );
                        assert!(cursor.is_accepting());
                    }
                }
            }
            let mut invalid = initial.clone();
            assert!(
                !invalid.consume(0, b"\xff", &mut [0u8; 64]).unwrap(),
                "a scalar class must reject invalid UTF-8 without consuming its state"
            );
            assert_eq!(invalid.bytes, 0);
        }
    }
    #[test]
    fn inline_singleton_literal_and_unicode_any_bounds_need_no_heap_range_payload() {
        use onnx_runtime_memory_api::Tier;
        let scope = crate::ProcessorAllocationScope::standalone(node_bytes(5));
        for (source, nodes) in [
            ("root ::= [x]", 4),
            ("root ::= \"x\"", 5),
            ("root ::= .", 4),
        ] {
            let mut cursor = GbnfReplay::compile(source, 4096, |_| unreachable!(), &scope).unwrap();
            assert!(
                cursor
                    .nodes
                    .iter()
                    .all(|node| !matches!(node, Node::Scalar(ScalarRanges::Shared(_))))
            );
            assert_eq!(
                scope.memory_governor().used(Tier::Host),
                node_bytes(nodes),
                "the actual Node objects are funded; inline scalar/edge bounds add no heap payload and AST/stacks remain separate"
            );
            assert_eq!(cursor.nodes.len(), nodes);
            assert!(cursor.consume(0, b"x", &mut [0u8; 64]).unwrap());
            assert!(cursor.is_accepting());
        }
    }

    #[test]
    fn replay_preserves_identity_of_truncated_and_negated_token_pieces() {
        for source in [r#"root ::= <[7]> "x""#, r#"root ::= !<[8]> "x""#] {
            let mut cursor = grammar(source);
            assert!(cursor.consume(7, b"tail", &mut [0u8; 64]).unwrap());
            assert!(!cursor.is_accepting());
            assert!(cursor.consume(9, b"x", &mut [0u8; 64]).unwrap());
            assert!(cursor.is_accepting());
        }
    }
    #[test]
    fn replay_keeps_text_and_token_branches_and_rejection_is_transactional() {
        let mut cursor = grammar(r#"root ::= (<[7]> "A" | "tailB")"#);
        assert!(cursor.consume(7, b"tail", &mut [0u8; 64]).unwrap());
        let mut other = cursor.clone();
        assert!(!cursor.consume(1, b"X", &mut [0u8; 64]).unwrap());
        assert!(cursor.consume(1, b"A", &mut [0u8; 64]).unwrap());
        assert!(other.consume(1, b"B", &mut [0u8; 64]).unwrap());
        assert!(cursor.is_accepting() && other.is_accepting());
    }
    #[test]
    fn replay_handles_split_unicode_classes_repetition_and_recursion() {
        let mut cursor = grammar(r#"root ::= [é]+ ("(" root ")")?"#);
        assert!(cursor.consume(1, &[0xc3], &mut [0u8; 64]).unwrap());
        assert!(!cursor.consume(1, b"x", &mut [0u8; 64]).unwrap());
        assert!(cursor.consume(1, &[0xa9], &mut [0u8; 64]).unwrap());
        assert!(cursor.is_accepting());
        assert!(cursor.consume(1, "(é)".as_bytes(), &mut [0u8; 64]).unwrap());
        assert!(cursor.is_accepting());
    }
    #[test]
    fn replay_rejects_wrong_token_identity_and_illegal_unicode_prefix() {
        assert!(
            !grammar("root ::= <[7]>")
                .consume(8, b"tail", &mut [0u8; 64])
                .unwrap()
        );
        assert!(
            !grammar("root ::= [a-z]")
                .consume(1, &[0xc3], &mut [0u8; 64])
                .unwrap()
        );
        assert!(
            !grammar("root ::= .")
                .consume(1, &[0xed, 0xa0], &mut [0u8; 64])
                .unwrap()
        );
    }
    #[test]
    fn replay_token_identity_survives_a_truncated_utf8_scalar() {
        let mut cursor = grammar("root ::= <[7]>");
        assert!(cursor.consume(7, &[0xa9], &mut [0u8; 64]).unwrap());
        assert!(cursor.is_accepting());
        for piece in [&[0xa9][..], &[0xff][..], &[0xc3, 0x28][..]] {
            let mut cursor = grammar(r#"root ::= <[7]> "x""#);
            assert!(cursor.consume(7, piece, &mut [0u8; 64]).unwrap());
            let mut checkpoint = cursor.clone();
            assert!(!cursor.consume(9, b"wrong", &mut [0u8; 64]).unwrap());
            assert!(cursor.consume(9, b"x", &mut [0u8; 64]).unwrap());
            assert!(checkpoint.consume(9, b"x", &mut [0u8; 64]).unwrap());
            assert!(cursor.is_accepting() && checkpoint.is_accepting());
        }
    }
    #[test]
    fn replay_singleton_class_quantifiers_and_finite_bounds() {
        let mut cursor = grammar("root ::= [x]{2,3}");
        assert!(cursor.consume(1, b"xx", &mut [0u8; 64]).unwrap());
        assert!(cursor.is_accepting());
        assert!(cursor.consume(1, b"x", &mut [0u8; 64]).unwrap());
        assert!(!cursor.consume(1, b"x", &mut [0u8; 64]).unwrap());
        assert!(cursor.is_accepting());
    }
    #[test]
    fn replay_byte_budget_failure_does_not_change_state() {
        let mut cursor = GbnfReplay::compile(
            "root ::= .+",
            16,
            |_| unreachable!(),
            &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        )
        .unwrap();
        assert!(cursor.consume(1, b"a", &mut [0u8; 64]).unwrap());
        assert!(
            cursor
                .consume(1, &[b'a'; 16], &mut [0u8; 64])
                .unwrap_err()
                .to_string()
                .contains("max_constraint_bytes=16")
        );
        assert!(cursor.consume(1, b"b", &mut [0u8; 64]).unwrap());
        assert!(cursor.is_accepting());
    }

    #[test]
    fn replay_ambiguous_expansion_has_a_transactional_state_budget() {
        let mut cursor = grammar(r#"root ::= "x" root root | """#);
        for _ in 0..200 {
            let before = cursor.clone();
            match cursor.consume(1, b"x", &mut [0u8; 64]) {
                Ok(true) => assert!(cursor.is_accepting()),
                Ok(false) => panic!("recursive grammar accepts every x prefix"),
                Err(error) => {
                    assert!(error.to_string().contains("stack cells"), "{error:#}");
                    assert_eq!(cursor.stacks, before.stacks);
                    assert_eq!(cursor.bytes, before.bytes);
                    return;
                }
            }
        }
        panic!("ambiguous replay did not reach its declared expansion budget");
    }

    #[test]
    fn replay_full_token_masks_match_existing_grammar_backend() -> Result<()> {
        use crate::logits::{
            GrammarConstraintKind, LlguidanceConstraint, ProcessorContext, TokenCandidate,
        };
        let pieces = ["a", "b", "ab", "é", ""];
        for source in [
            r#"root ::= [a-b]{1,3}"#,
            r#"root ::= ("a" root "b") | "é""#,
            r#"root ::= ("ab" | "é")+"#,
            r#"root ::= <[2]> "a""#,
            r#"root ::= !<[2]> "b""#,
        ] {
            let resolve = |_: &str| Ok(2);
            let initial = GbnfReplay::compile(
                source,
                4096,
                resolve,
                &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
            )?;
            let lark = super::super::render_rules(&parse(source, 4096)?, &mut |_: &str| Ok(2))?;
            let reference = LlguidanceConstraint::from_token_bytes(
                GrammarConstraintKind::Lark,
                &lark,
                pieces
                    .iter()
                    .map(|s| s.as_bytes().to_vec())
                    .collect::<Vec<_>>(),
                &[4],
                "",
                &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
                4096,
            )?
            .with_completion_only_eos(vec![4]);
            let candidates = pieces
                .iter()
                .enumerate()
                .map(|(id, text)| TokenCandidate {
                    token_id: id as u32,
                    text,
                    is_eos: id == 4,
                })
                .collect::<Vec<_>>();
            let mut pending = vec![(initial, Vec::new())];
            while let Some((cursor, history)) = pending.pop() {
                let mask = reference.mask_owned_for_test(
                    &ProcessorContext {
                        generated_tokens: &history,
                        ..Default::default()
                    },
                    &candidates,
                )?;
                for (id, &piece) in pieces.iter().enumerate() {
                    let mut next = cursor.clone();
                    let allowed = if id == 4 {
                        cursor.is_accepting()
                    } else {
                        next.consume(id as u32, piece.as_bytes(), &mut [0u8; 64])?
                    };
                    assert_eq!(
                        allowed, mask[id],
                        "{source}: history={history:?}, candidate={id}"
                    );
                    if allowed && id != 4 && history.len() < 3 {
                        let mut history = history.clone();
                        history.push(id as u32);
                        pending.push((next, history));
                    }
                }
            }
        }
        Ok(())
    }
}
