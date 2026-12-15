use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::schema::{WorkflowSpec, WorkflowStep};

/// Every effect domain a component declares must have declared semantics.
///
/// Retry class and speculation safety are independent: a `transactional` effect
/// is still unsafe to speculate unless it also declares clonable or rewindable
/// speculation safety.
pub(super) fn validate_effect_declarations(workflow: &WorkflowSpec, errors: &mut Vec<String>) {
    let mut invoked = BTreeSet::new();
    for step in &workflow.steps {
        collect_invoked_components(step, &mut invoked);
    }
    for (name, component) in workflow
        .components
        .iter()
        .filter(|(name, _)| invoked.contains(*name))
    {
        for domain in &component.effects {
            if domain.trim().is_empty() {
                errors.push(format!(
                    "workflow component '{name}' declares an empty effect domain"
                ));
            } else if !workflow.effects.contains_key(domain) {
                errors.push(format!(
                    "workflow component '{name}' declares effect domain '{domain}' that \
                     pipeline.workflow.effects does not describe; every effect must declare its \
                     retry class and speculation safety"
                ));
            }
        }
    }
    for (domain, contract) in &workflow.effects {
        if domain.trim().is_empty() {
            errors.push("pipeline.workflow.effects contains an empty domain name".to_string());
        }
        if matches!(
            contract.speculation_safety,
            crate::schema::SpeculationSafety::Rewindable { max_depth: 0 }
        ) {
            errors.push(format!(
                "pipeline.workflow.effects.{domain}.speculation_safety rewindable max_depth must \
                 be greater than zero; use kind 'none' to forbid speculation"
            ));
        }
    }
}

/// Row-scoped components must expose a derivable row axis on every row-scoped
/// port. The mandatory `compact(selection)`/`release(row)` ABI operates on that
/// axis, so an out-of-range declaration is unexecutable.
pub(super) fn validate_row_scoped_components(workflow: &WorkflowSpec, errors: &mut Vec<String>) {
    for (name, component) in &workflow.components {
        let request_axes = component
            .ports
            .inputs
            .values()
            .chain(component.ports.outputs.values())
            .filter_map(|contract| contract.batch_layout.request_axis())
            .collect::<BTreeSet<_>>();
        let Some(row_scope) = &component.row_scope else {
            // A component that carries per-request state across invocations —
            // which is exactly what a declared effect domain or a declared
            // cache-affecting state means — must say which axis its rows lie on.
            // Row identities are never serialized, so without this the runtime
            // has nothing to drive compact/release with when the batch changes.
            if !request_axes.is_empty()
                && (!component.effects.is_empty() || !component.cache_affects_state.is_empty())
            {
                errors.push(format!(
                    "workflow component '{name}' holds per-request state and has request-aligned \
                     ports but declares no row_scope; the runtime cannot compact or release its \
                     rows without a declared row axis"
                ));
            }
            continue;
        };
        for (direction, ports) in [
            ("input", &component.ports.inputs),
            ("output", &component.ports.outputs),
        ] {
            for (port, contract) in ports {
                if !contract.batch_layout.is_row_scoped() {
                    continue;
                }
                if row_scope.axis >= contract.rank() {
                    errors.push(format!(
                        "workflow component '{name}' declares row_scope axis {} but {direction} \
                         port '{port}' has rank {}",
                        row_scope.axis,
                        contract.rank()
                    ));
                }
                if contract
                    .batch_layout
                    .request_axis()
                    .is_some_and(|axis| axis != row_scope.axis)
                {
                    errors.push(format!(
                        "workflow component '{name}' {direction} port '{port}' is request-aligned \
                         on a different axis than the declared row_scope axis {}",
                        row_scope.axis
                    ));
                }
            }
        }
    }
}

/// Values a packed layout or a pad mask may name from one declaration site.
///
/// A workflow-level contract may only name workflow values. A component port
/// contract may additionally name a sibling port of the same component, because
/// the component's own ABI is what pairs a padded tensor with its lengths or a
/// packed tensor with its offsets; which SSA value reaches that port is the
/// invocation's business, not the port's.
#[derive(Clone, Copy)]
pub(super) struct LayoutReferenceScope<'a> {
    declared: &'a BTreeSet<String>,
    contracts: &'a BTreeMap<String, crate::schema::TensorContract>,
    ports: Option<&'a crate::schema::ComponentPorts>,
}

impl LayoutReferenceScope<'_> {
    fn is_declared(&self, value: &str) -> bool {
        self.declared.contains(value)
            || self.ports.is_some_and(|ports| {
                ports.inputs.contains_key(value) || ports.outputs.contains_key(value)
            })
    }

    /// The contract of a referenced value, when the document states one.
    ///
    /// A value produced by control flow or by a component with inferred ports
    /// has no stated contract; such a reference is checked for existence only,
    /// which is all the document can support.
    fn contract(&self, value: &str) -> Option<&crate::schema::TensorContract> {
        self.ports
            .and_then(|ports| ports.inputs.get(value).or_else(|| ports.outputs.get(value)))
            .or_else(|| self.contracts.get(value))
    }
}

pub(super) fn is_integer_dtype(dtype: &str) -> bool {
    matches!(
        dtype,
        "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32" | "uint64"
    )
}

/// Every value name the workflow declares, with the contracts it states directly.
pub(super) fn workflow_declared_values(
    workflow: &WorkflowSpec,
) -> (
    BTreeSet<String>,
    BTreeMap<String, crate::schema::TensorContract>,
) {
    fn collect_invoke_contracts(
        steps: &[WorkflowStep],
        workflow: &WorkflowSpec,
        contracts: &mut BTreeMap<String, crate::schema::TensorContract>,
    ) {
        for step in steps {
            match step {
                WorkflowStep::Sequence { steps } => {
                    collect_invoke_contracts(steps, workflow, contracts)
                }
                WorkflowStep::Invoke {
                    component, outputs, ..
                } => {
                    let Some(declaration) = workflow.components.get(component) else {
                        continue;
                    };
                    for (port, value) in outputs {
                        if let Some(contract) = declaration.ports.outputs.get(port) {
                            contracts.insert(value.clone(), contract.clone());
                        }
                    }
                }
                WorkflowStep::Loop { setup, steps, .. } => {
                    collect_invoke_contracts(setup, workflow, contracts);
                    collect_invoke_contracts(steps, workflow, contracts);
                }
                WorkflowStep::Branch { cases, default, .. } => {
                    for case in cases.values() {
                        collect_invoke_contracts(std::slice::from_ref(case), workflow, contracts);
                    }
                    if let Some(default) = default {
                        collect_invoke_contracts(
                            std::slice::from_ref(default),
                            workflow,
                            contracts,
                        );
                    }
                }
                WorkflowStep::Emit { .. } => {}
            }
        }
    }

    let mut declared = workflow_step_produced_values(&workflow.steps);
    let mut contracts = BTreeMap::new();
    for (name, input) in &workflow.inputs {
        declared.insert(name.clone());
        contracts.insert(name.clone(), input.contract.clone());
        if let Some(present_as) = &input.present_as {
            declared.insert(present_as.clone());
        }
    }
    for (name, state) in &workflow.state {
        declared.insert(name.clone());
        contracts.insert(name.clone(), state.contract.clone());
    }
    for (name, output) in &workflow.outputs {
        declared.insert(name.clone());
        contracts
            .entry(name.clone())
            .or_insert_with(|| output.contract.clone());
    }
    collect_invoke_contracts(&workflow.steps, workflow, &mut contracts);
    (declared, contracts)
}

/// A packed layout and a validity companion are references, and a reference
/// that resolves to nothing — or to a value that cannot carry what it is asked
/// to carry — is a contract no runtime can execute.
///
/// `token_packed` is the only layout whose meaning lives in other values: the
/// offsets say how many items each owner contributed and the owner map says
/// which owner each item came from. Together they are what lets a runtime split
/// a packed result back into per-request pieces without any serialized row
/// identity, so they must be values that exist, are integers, and are shaped
/// the way that mapping requires. `padding` is the same kind of fact for a
/// padded batch.
pub(super) fn validate_batch_layout_references(workflow: &WorkflowSpec, errors: &mut Vec<String>) {
    let (declared, contracts) = workflow_declared_values(workflow);
    let workflow_scope = LayoutReferenceScope {
        declared: &declared,
        contracts: &contracts,
        ports: None,
    };
    for (name, input) in &workflow.inputs {
        validate_contract_references(
            &format!("workflow input '{name}'"),
            Some(name),
            &input.contract,
            &workflow_scope,
            errors,
        );
    }
    for (name, output) in &workflow.outputs {
        validate_contract_references(
            &format!("workflow output '{name}'"),
            Some(name),
            &output.contract,
            &workflow_scope,
            errors,
        );
    }
    for (name, state) in &workflow.state {
        validate_contract_references(
            &format!("workflow state '{name}'"),
            Some(name),
            &state.contract,
            &workflow_scope,
            errors,
        );
    }
    for (name, component) in &workflow.components {
        let scope = LayoutReferenceScope {
            declared: &declared,
            contracts: &contracts,
            ports: Some(&component.ports),
        };
        for (direction, ports) in [
            ("input", &component.ports.inputs),
            ("output", &component.ports.outputs),
        ] {
            for (port, contract) in ports {
                let path = format!("workflow component '{name}' {direction} '{port}'");
                validate_contract_references(&path, Some(port), contract, &scope, errors);
                validate_packed_extent(&path, direction, contract, &component.ports, errors);
            }
        }
    }
}

/// Where a packed component port's extent comes from, and who produces the
/// companions that state it.
///
/// An output of the same rank and symbols as its input may be a per-item
/// transform or a token merger, and the two split at completely different
/// boundaries. Nothing in the contract distinguishes them, so the package
/// declares which — and a runtime that had to guess would slice the payload at
/// the wrong places and report nothing at all.
pub(super) fn validate_packed_extent(
    path: &str,
    direction: &str,
    contract: &crate::schema::TensorContract,
    ports: &crate::schema::ComponentPorts,
    errors: &mut Vec<String>,
) {
    let levels = contract.batch_layout.levels();
    if levels.is_empty() {
        return;
    }
    for (index, level) in levels.iter().enumerate() {
        if direction == "input" {
            if let Some(extent) = level.extent {
                errors.push(format!(
                    "{path} declares level {index} extent {}; every count of a value a component \
                     consumes is one its caller assembled, so only an output states where a level \
                     came from",
                    extent.name()
                ));
            }
            continue;
        }
        let Some(extent) = level.extent else {
            errors.push(format!(
                "{path} packs items but declares no extent for level {index}; a level either \
                 preserves an input level's units one for one or produces its own, and a runtime \
                 that guessed would split the result at the wrong boundaries"
            ));
            continue;
        };
        // Each level answers for itself. The mixed chain — an inner level the
        // graph produced sitting under an outer one it left exactly as it found
        // it — is the ordinary shape of a token-merging encoder, and a single
        // answer for the whole chain could only be wrong at one end.
        for (role, companion) in [("offsets", &level.offsets), ("owner map", &level.owner)] {
            match extent {
                // Preserving a count means reusing the companions that already
                // describe it. A companion the component's own graph emits
                // describes units that did not exist when the call was
                // assembled, so it cannot be the one being preserved.
                crate::schema::PackedExtent::Preserved => {
                    if ports.outputs.contains_key(companion) {
                        errors.push(format!(
                            "{path} declares level {index} extent preserved but its {role} \
                             '{companion}' is an output port of the same component; preserving a \
                             level means reusing the companions that already described it, and \
                             one the graph emits describes units the caller never assembled"
                        ));
                    }
                }
                // A count the graph decides is described by companions the graph
                // emits. Reusing an input's offsets here would describe a length
                // the output does not have, and the split would land between
                // items.
                crate::schema::PackedExtent::Produced => {
                    if !ports.outputs.contains_key(companion) {
                        errors.push(format!(
                            "{path} declares level {index} extent produced but its {role} \
                             '{companion}' is not an output port of the same component; a level \
                             the graph decides is described by companions the graph emits"
                        ));
                    }
                }
            }
        }
        // Correspondence is by the pair, not by the position. An output that
        // consumed its inner level carries the surviving pair at index zero
        // while the input carries it at index one, so matching by index would
        // reject the ordinary token-merging encoder and accept an output that
        // claims to preserve a grouping nothing handed it.
        if extent == crate::schema::PackedExtent::Preserved
            && !ports.inputs.values().any(|input| {
                input.batch_layout.levels().iter().any(|candidate| {
                    candidate.offsets == level.offsets && candidate.owner == level.owner
                })
            })
        {
            errors.push(format!(
                "{path} declares level {index} extent preserved but no input port of the \
                 component declares an ownership level pairing offsets '{}' with owner map '{}'; \
                 a level is preserved by reusing the very pair that described it, and levels \
                 correspond by that pair rather than by their position, since an output may drop \
                 an inner level it consumed",
                level.offsets, level.owner
            ));
        }
    }
}

/// Two packed values that share a level's offsets share its grouping.
///
/// An `offsets` vector is a complete description of how many units each parent
/// owns, so two values naming the same one at the same level are claiming the
/// same grouping. If they pair it with different owner maps, one of the two is
/// packed against a grouping that does not describe it, and a runtime would
/// split whichever it read second at the wrong boundaries.
/// The two counts a companion pair carries, and the site that first stated them.
pub(super) struct PairExtents<'a> {
    offsets: Option<&'a str>,
    owner: Option<&'a str>,
    first: String,
}

pub(super) fn validate_shared_companions(workflow: &WorkflowSpec, errors: &mut Vec<String>) {
    let (declared, contracts) = workflow_declared_values(workflow);
    let workflow_scope = LayoutReferenceScope {
        declared: &declared,
        contracts: &contracts,
        ports: None,
    };
    let mut sites: Vec<(
        String,
        &crate::schema::TensorContract,
        LayoutReferenceScope<'_>,
    )> = Vec::new();
    for (name, input) in &workflow.inputs {
        sites.push((
            format!("workflow input '{name}'"),
            &input.contract,
            workflow_scope,
        ));
    }
    for (name, output) in &workflow.outputs {
        sites.push((
            format!("workflow output '{name}'"),
            &output.contract,
            workflow_scope,
        ));
    }
    for (name, state) in &workflow.state {
        sites.push((
            format!("workflow state '{name}'"),
            &state.contract,
            workflow_scope,
        ));
    }
    for (component, spec) in &workflow.components {
        let scope = LayoutReferenceScope {
            declared: &declared,
            contracts: &contracts,
            ports: Some(&spec.ports),
        };
        for (direction, ports) in [
            ("input", &spec.ports.inputs),
            ("output", &spec.ports.outputs),
        ] {
            for (port, contract) in ports {
                sites.push((
                    format!("workflow component '{component}' {direction} '{port}'"),
                    contract,
                    scope,
                ));
            }
        }
    }
    // A level is identified by the pair it names, never by where it sits in a
    // chain. An output that consumed its inner level carries the surviving pair
    // at index zero while its input carries the same pair at index one, so a
    // check keyed on position would call two spellings of one grouping a
    // conflict and would miss a genuine one a level apart.
    let mut pairings: BTreeMap<&str, (&str, String)> = BTreeMap::new();
    let mut owners: BTreeMap<&str, String> = BTreeMap::new();
    let mut extents: BTreeMap<(&str, &str), PairExtents<'_>> = BTreeMap::new();
    for (path, contract, scope) in &sites {
        for level in contract.batch_layout.levels() {
            owners
                .entry(level.owner.as_str())
                .or_insert_with(|| path.clone());
            if let Some((previous, first)) = pairings.get(level.offsets.as_str())
                && *previous != level.owner.as_str()
            {
                errors.push(format!(
                    "{path} pairs offsets '{}' with owner map '{}', but {first} pairs the same \
                     offsets with '{previous}'; one offsets vector describes one grouping, so the \
                     two cannot both be right",
                    level.offsets, level.owner
                ));
                continue;
            }
            pairings.insert(level.offsets.as_str(), (level.owner.as_str(), path.clone()));
            // The pair is a mapping from child units to parent units, so the two
            // numbers it carries — the child count and the parent count plus one
            // — are properties of the mapping and not of the port that names it.
            // A port that resolved either to a different symbol would be reading
            // the same vectors as a different grouping.
            let key = (level.offsets.as_str(), level.owner.as_str());
            let stated = (
                scope.contract(&level.offsets).and_then(extent_symbol),
                scope.contract(&level.owner).and_then(extent_symbol),
            );
            match extents.get(&key) {
                Some(seen) => {
                    let first = &seen.first;
                    for (role, previous, now, companion) in [
                        ("offsets", &seen.offsets, &stated.0, &level.offsets),
                        ("owner map", &seen.owner, &stated.1, &level.owner),
                    ] {
                        if let (Some(previous), Some(now)) = (previous, now)
                            && previous != now
                        {
                            errors.push(format!(
                                "{path} resolves the {role} '{companion}' of the level pairing \
                                 '{}' with '{}' to extent '{now}', but {first} resolves the same \
                                 companion to '{previous}'; a pair is one mapping wherever it is \
                                 named, so its counts cannot differ by the port that names it",
                                level.offsets, level.owner
                            ));
                        }
                    }
                }
                None => {
                    extents.insert(
                        key,
                        PairExtents {
                            offsets: stated.0,
                            owner: stated.1,
                            first: path.clone(),
                        },
                    );
                }
            }
        }
    }
    // An owner map indexes into a batch the caller never sees. Its positions
    // exist only once a group has been formed, and the per-request view of a
    // packed value is derived by rebasing that request's offsets to zero — not
    // by reading an owner vector back. So an owner companion is runtime-internal
    // plumbing, and an application cannot hand one in.
    //
    // This reaches the owner and nothing else. Offsets are per-request
    // meaningful and are delivered rebased, and a `valid_lengths` is already
    // relative to the item it measures. A row-scoped length follows the
    // carrier's row plan; a packed/global length stays shared. Neither exposes
    // the invocation-private owner map.
    for (name, first) in &owners {
        let Some(input) = workflow.inputs.get(*name) else {
            continue;
        };
        if input.externally_suppliable {
            errors.push(format!(
                "workflow input '{name}' is externally_suppliable but {first} names it as an \
                 ownership owner map; an owner map indexes into a batch the application never \
                 sees, and the per-request view is derived by rebasing that request's offsets, so \
                 an owner map is runtime-internal and cannot be supplied"
            ));
        }
    }
}

pub(super) fn validate_contract_references(
    path: &str,
    value: Option<&str>,
    contract: &crate::schema::TensorContract,
    scope: &LayoutReferenceScope<'_>,
    errors: &mut Vec<String>,
) {
    if let crate::schema::BatchLayout::TokenPacked { axis, levels, .. } = &contract.batch_layout {
        validate_token_packed_layout(path, value, contract, *axis, levels, scope, errors);
    }
    validate_padding(path, value, contract, scope, errors);
}

/// What a packed value's ownership chain must satisfy for a runtime to be able
/// to fold the packed run back into per-request pieces.
///
/// Everything here is a statement about the graph: names resolve, dtypes and
/// ranks can carry what they are asked to carry, and no two declarations
/// contradict each other. What the companions *contain* — that offsets start at
/// zero, rise monotonically, and end at the packed extent, and that every owner
/// position is in range — is a property of the values themselves. Those are
/// checked where the values live, at invocation time on the device that holds
/// them; reading them at load time would mean copying device memory back to the
/// host to answer a question the document cannot answer anyway.
#[allow(clippy::too_many_arguments)]
pub(super) fn validate_token_packed_layout(
    path: &str,
    value: Option<&str>,
    contract: &crate::schema::TensorContract,
    axis: usize,
    levels: &[crate::schema::OwnershipLevel],
    scope: &LayoutReferenceScope<'_>,
    errors: &mut Vec<String>,
) {
    if axis >= contract.rank() {
        errors.push(format!(
            "{path} packs items along axis {axis}, outside its rank {}",
            contract.rank()
        ));
        return;
    }
    // A per-request piece of a packed value is a contiguous element window only
    // when the items are the outermost stride. An inner packed axis would make
    // every split a strided gather — a full device-side copy of the payload, per
    // row, per invocation — which is the cost packing exists to avoid. This holds
    // wherever `token_packed` appears, not only where a component declares a
    // capacity: an emit rebases offsets and derives per-request owners with no
    // capacity in sight and wants the same contiguity, so a component that
    // declared none has simply not said it could pay for a gather.
    if axis != 0 {
        errors.push(format!(
            "{path} packs items along axis {axis}; a packed axis must be axis 0, because only \
             then is each request's span a contiguous range that can be aliased rather than \
             gathered"
        ));
    }
    if levels.is_empty() {
        errors.push(format!(
            "{path} packs items but declares no ownership levels; a packed run is only \
             attributable to requests through at least one offsets/owner pair"
        ));
        return;
    }
    if levels.len() > MAX_OWNERSHIP_LEVELS {
        errors.push(format!(
            "{path} declares {} ownership levels, more than the {MAX_OWNERSHIP_LEVELS} a packed \
             value may carry; parts in items in rows is the deepest chain this schema states, and \
             a deeper one is a schema change rather than something a package asserts into \
             existence",
            levels.len()
        ));
        return;
    }
    // Every companion is a different vector with a different length, so one
    // value cannot serve two of these roles. Naming it twice is a contradiction
    // the runtime would resolve silently by reading the wrong lengths.
    let mut seen: BTreeMap<&str, String> = BTreeMap::new();
    for (level, role, companion) in contract.batch_layout.companions() {
        let role = format!("level {level} {role}");
        if let Some(previous) = seen.insert(companion, role.clone())
            && previous != role
        {
            errors.push(format!(
                "{path} names '{companion}' as both its {previous} and its {role}; the two are \
                 different vectors of different lengths, so one value cannot be both"
            ));
        }
    }
    let packed_symbol = contract.shape.get(axis).and_then(symbol_of);
    for (index, level) in levels.iter().enumerate() {
        let owner = validate_ownership_level(path, value, index, level, scope, errors);
        // Level zero's owner has one entry per packed position, so the two are
        // the same count and the document has to say so with one symbol. Two
        // symbols is two numbers for one quantity, and a runtime that trusted
        // either would split the payload at the wrong boundaries.
        if index == 0
            && let (Some(packed), Some(owner)) = (packed_symbol, owner.and_then(extent_symbol))
            && packed != owner
        {
            errors.push(format!(
                "{path} packs '{packed}' items on axis {axis} but its level 0 owner map '{}' is \
                 '{owner}' long; the owner map has exactly one entry per packed item, so both \
                 must name the same extent",
                level.owner
            ));
        }
        // A level's offsets is one longer than the count of its parents, which
        // is the count its own owner map indexes into. Reusing the child count
        // there would be an off-by-one the runtime cannot detect.
        if let (Some(offsets), Some(owner)) = (
            scope.contract(&level.offsets).and_then(extent_symbol),
            scope.contract(&level.owner).and_then(extent_symbol),
        ) && offsets == owner
        {
            errors.push(format!(
                "{path} declares level {index} offsets '{}' and owner map '{}' with the same \
                 extent '{offsets}'; offsets carries one entry per parent plus a final total \
                 while the owner map carries one entry per unit, so the two are never equal",
                level.offsets, level.owner
            ));
        }
    }
}

/// Deepest ownership chain a packed value may declare.
///
/// Parts in items in rows — frames in clips in requests, tokens in segments in
/// requests — is what every known workload needs, and each further level
/// multiplies the chain a runtime walks on every split and the corruption cases
/// that have to be tested.
const MAX_OWNERSHIP_LEVELS: usize = 2;

/// Check one level's companions and hand back the owner map's contract.
///
/// Both companions are `shared` rather than `request_aligned`, and that is
/// structural rather than conservative: an exclusive prefix sum is not
/// permutation-followable. Permuting rows does not permute a prefix-offset
/// vector, it invalidates it, so a runtime that compacts rebuilds the chain. A
/// document that labelled either companion request-aligned would be inviting a
/// gather that silently produces nonsense.
pub(super) fn validate_ownership_level<'a>(
    path: &str,
    value: Option<&str>,
    index: usize,
    level: &crate::schema::OwnershipLevel,
    scope: &'a LayoutReferenceScope<'_>,
    errors: &mut Vec<String>,
) -> Option<&'a crate::schema::TensorContract> {
    let mut owner_contract = None;
    for (role, companion) in [("offsets", &level.offsets), ("owner map", &level.owner)] {
        if Some(companion.as_str()) == value {
            errors.push(format!(
                "{path} names itself as its own level {index} {role}; a packed value and the \
                 vector that describes its packing are different values"
            ));
            continue;
        }
        if !scope.is_declared(companion) {
            errors.push(format!(
                "{path} names '{companion}' as its level {index} {role}, which is not a declared \
                 value or port in that scope"
            ));
            continue;
        }
        let Some(companion_contract) = scope.contract(companion) else {
            continue;
        };
        if role == "owner map" {
            owner_contract = Some(companion_contract);
        }
        if companion_contract.dtype != "int64" {
            errors.push(format!(
                "{path} level {index} {role} '{companion}' is {} but must be int64; offsets and \
                 owner positions are indices, and a narrower or floating type cannot address a \
                 group the runtime has already assembled",
                companion_contract.dtype
            ));
        }
        if companion_contract.rank() != 1 {
            errors.push(format!(
                "{path} level {index} {role} '{companion}' has rank {} but must be rank 1; it \
                 carries one entry per unit and nothing else",
                companion_contract.rank()
            ));
        }
        if !companion_contract.batch_layout.is_shared() {
            errors.push(format!(
                "{path} level {index} {role} '{companion}' declares {} but must declare shared; \
                 an exclusive prefix sum is not permutation-followable, so a runtime that \
                 compacts rebuilds it rather than gathering it",
                companion_contract.batch_layout.kind_name()
            ));
        }
        if !companion_contract.padding.is_empty() {
            errors.push(format!(
                "{path} level {index} {role} '{companion}' declares padding of its own; a \
                 companion has exactly one entry per unit, so there is nothing in it to pad"
            ));
        }
    }
    owner_contract
}

/// The shape symbol of a dimension, when it has one.
pub(super) fn symbol_of(dimension: &crate::schema::TensorDimension) -> Option<&str> {
    match dimension {
        crate::schema::TensorDimension::Symbol(symbol) => Some(symbol.as_str()),
        crate::schema::TensorDimension::Fixed(_) | crate::schema::TensorDimension::Any => None,
    }
}

/// The extent symbol of a rank-1 companion.
pub(super) fn extent_symbol(contract: &crate::schema::TensorContract) -> Option<&str> {
    contract
        .shape
        .first()
        .filter(|_| contract.shape.len() == 1)
        .and_then(symbol_of)
}

/// Position of a shape symbol in a contract's declared shape.
pub(super) fn axis_of_symbol(
    contract: &crate::schema::TensorContract,
    symbol: &str,
) -> Option<usize> {
    contract
        .shape
        .iter()
        .position(|dimension| symbol_of(dimension) == Some(symbol))
}

/// What a padded value's validity companions must satisfy.
///
/// Padding is appended, so how much of an entry is real is one number per
/// enclosing position rather than a tensor of booleans. That is what keeps the
/// truth host-resident and cheap: a runtime reads these numbers to assemble and
/// to split every group, and a payload-shaped mask would put that read on the
/// device and turn a free arithmetic check into a hidden transfer.
pub(super) fn validate_padding(
    path: &str,
    value: Option<&str>,
    contract: &crate::schema::TensorContract,
    scope: &LayoutReferenceScope<'_>,
    errors: &mut Vec<String>,
) {
    let mut covered: BTreeSet<&str> = BTreeSet::new();
    for entry in &contract.padding {
        let crate::schema::PaddedDimension {
            dimension,
            valid_lengths,
        } = entry;
        if !covered.insert(dimension.as_str()) {
            errors.push(format!(
                "{path} declares padding on dimension '{dimension}' more than once; one dimension \
                 has one padded extent, so two companions would be two truths about one fact"
            ));
            continue;
        }
        let Some(axis) = axis_of_symbol(contract, dimension) else {
            errors.push(format!(
                "{path} declares padding on dimension '{dimension}', which is not a shape symbol \
                 of the value it pads"
            ));
            continue;
        };
        // Packed items are contiguous by construction, which is the whole point
        // of packing instead of padding. Padding that same dimension would
        // leave two contradictory accounts of where a unit's entries end.
        if contract.batch_layout.packed_axis() == Some(axis) {
            errors.push(format!(
                "{path} declares padding on dimension '{dimension}', which is the axis it packs \
                 items along; packed items are contiguous and carry no padding, so their extent \
                 is already given by the packing's offsets"
            ));
            continue;
        }
        // A compacted batch has no padding rows: the runtime drops a finished
        // row rather than blanking it. A companion that claimed otherwise would
        // describe a batch the runtime never builds.
        if contract.batch_layout.request_axis() == Some(axis) {
            errors.push(format!(
                "{path} declares padding on dimension '{dimension}', which is the axis its \
                 request rows stack along; padding bounds an extent within a row, and the batch \
                 itself carries no padding rows"
            ));
            continue;
        }
        if Some(valid_lengths.as_str()) == value {
            errors.push(format!(
                "{path} names itself as the valid_lengths of its own dimension '{dimension}'; a \
                 padded value and the vector that bounds it are different values"
            ));
            continue;
        }
        if !scope.is_declared(valid_lengths) {
            errors.push(format!(
                "{path} names '{valid_lengths}' as the valid_lengths of dimension '{dimension}', \
                 which is not a declared value or port in that scope"
            ));
            continue;
        }
        let Some(companion) = scope.contract(valid_lengths) else {
            continue;
        };
        if companion.dtype != "int64" {
            errors.push(format!(
                "{path} valid_lengths '{valid_lengths}' is {} but must be int64; it counts real \
                 entries of dimension '{dimension}'",
                companion.dtype
            ));
        }
        let expected_layout = valid_lengths_batch_layout(contract, axis);
        if companion.batch_layout != expected_layout {
            errors.push(format!(
                "{path} valid_lengths '{valid_lengths}' declares {} but must declare {}; it has \
                 one entry per position of the axes outer to '{dimension}' and must preserve the \
                 owning value's request-row layout exactly when that request axis is outer to the \
                 padded dimension",
                describe_batch_layout(&companion.batch_layout),
                describe_batch_layout(&expected_layout),
            ));
        }
        validate_valid_lengths_shape(
            path,
            contract,
            dimension,
            axis,
            valid_lengths,
            companion,
            errors,
        );
    }
}

/// Row-plan participation of a validity companion.
///
/// The companion is the prefix of the carrier ending immediately before the
/// padded axis. If that prefix contains the carrier's request axis, each length
/// belongs to one request position and must follow the same positional
/// positional row plan.
/// If it does not, the length is genuinely broadcast over the request axis and
/// remains shared. This is decided only from the typed carrier, request-axis,
/// and companion declarations.
pub(super) fn valid_lengths_batch_layout(
    carrier: &crate::schema::TensorContract,
    padded_axis: usize,
) -> crate::schema::BatchLayout {
    match &carrier.batch_layout {
        crate::schema::BatchLayout::RequestAligned { axis } if *axis < padded_axis => {
            crate::schema::BatchLayout::RequestAligned { axis: *axis }
        }
        crate::schema::BatchLayout::RequestExpanded { axis, factor } if *axis < padded_axis => {
            crate::schema::BatchLayout::RequestExpanded {
                axis: *axis,
                factor: *factor,
            }
        }
        crate::schema::BatchLayout::Shared
        | crate::schema::BatchLayout::RequestAligned { .. }
        | crate::schema::BatchLayout::RequestExpanded { .. }
        | crate::schema::BatchLayout::TokenPacked { .. }
        | crate::schema::BatchLayout::RuntimeSequenceState => crate::schema::BatchLayout::Shared,
    }
}

pub(super) fn describe_batch_layout(layout: &crate::schema::BatchLayout) -> String {
    match layout {
        crate::schema::BatchLayout::Shared => "shared".to_string(),
        crate::schema::BatchLayout::RequestAligned { axis } => {
            format!("request_aligned on axis {axis}")
        }
        crate::schema::BatchLayout::RequestExpanded { axis, factor } => {
            format!("request_expanded on axis {axis} with factor {factor}")
        }
        crate::schema::BatchLayout::TokenPacked { axis, .. } => {
            format!("token_packed on axis {axis}")
        }
        crate::schema::BatchLayout::RuntimeSequenceState => "runtime_sequence_state".to_string(),
    }
}

/// A validity companion has exactly one entry per position of the axes outer to
/// the dimension it bounds.
///
/// Axes inner to the padded one are not indexed — a length applies to the whole
/// slice — so the companion's shape is the value's shape truncated at the padded
/// axis. Stating that exactly is what lets a runtime index it without knowing
/// what the value means.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_valid_lengths_shape(
    path: &str,
    contract: &crate::schema::TensorContract,
    dimension: &str,
    axis: usize,
    valid_lengths: &str,
    companion: &crate::schema::TensorContract,
    errors: &mut Vec<String>,
) {
    if companion.rank() != axis {
        errors.push(format!(
            "{path} valid_lengths '{valid_lengths}' has rank {} but dimension '{dimension}' is \
             axis {axis}, so it must have rank {axis}: one entry per position of the axes outer \
             to '{dimension}'",
            companion.rank()
        ));
        return;
    }
    let outer = &contract.shape;
    let declared = &companion.shape;
    if outer.len() <= axis || declared.len() != axis {
        return;
    }
    for (index, expected) in outer.iter().take(axis).enumerate() {
        let Some(actual) = declared.get(index) else {
            continue;
        };
        if !dimensions_equal_or_any(actual, expected) {
            errors.push(format!(
                "{path} valid_lengths '{valid_lengths}' declares {} on axis {index} but the value \
                 it bounds declares {} there; the companion carries one entry per position of the \
                 axes outer to '{dimension}'",
                describe_dimension(actual),
                describe_dimension(expected)
            ));
        }
    }
}

pub(super) fn describe_dimension(dimension: &crate::schema::TensorDimension) -> String {
    match dimension {
        crate::schema::TensorDimension::Fixed(fixed) => fixed.to_string(),
        crate::schema::TensorDimension::Symbol(symbol) => format!("'{symbol}'"),
        crate::schema::TensorDimension::Any => "Any".to_string(),
    }
}

pub(super) fn dimensions_equal_or_any(
    left: &crate::schema::TensorDimension,
    right: &crate::schema::TensorDimension,
) -> bool {
    matches!(
        (left, right),
        (
            crate::schema::TensorDimension::Any,
            crate::schema::TensorDimension::Any
        ) | (
            crate::schema::TensorDimension::Any,
            crate::schema::TensorDimension::Fixed(_) | crate::schema::TensorDimension::Symbol(_)
        ) | (
            crate::schema::TensorDimension::Fixed(_) | crate::schema::TensorDimension::Symbol(_),
            crate::schema::TensorDimension::Any
        )
    ) || left == right
}

pub(super) fn dimensions_compatible(
    left: &crate::schema::TensorDimension,
    right: &crate::schema::TensorDimension,
) -> bool {
    !matches!(
        (left, right),
        (
            crate::schema::TensorDimension::Fixed(left),
            crate::schema::TensorDimension::Fixed(right)
        ) if left != right
    )
}

/// A declared batching capacity is a promise about the artifact's own shape, so
/// it must agree with the ports that carry the group.
///
/// Absence of `batch_capacity` already has a meaning — one request row per
/// invocation — so a declared capacity only ever adds claims: these symbols must
/// already agree, the assembled call materializes no more than this, and every
/// dimension left free is reconciled by a declared padding or packing. A
/// capacity that no port can honour would let a scheduler build an invocation
/// the component cannot execute, which is exactly the kind of contradiction that
/// has to fail at load time.
///
/// Everything is keyed by shape symbol. Ports of one component differ in rank —
/// a rank-3 payload, a rank-1 companion, a rank-2 pooled output — so an axis
/// index would name whichever port the author happened to be looking at, while a
/// symbol names the same quantity on all of them.
pub(super) fn validate_batch_capacity(workflow: &WorkflowSpec, errors: &mut Vec<String>) {
    for (name, component) in &workflow.components {
        let Some(capacity) = &component.batch_capacity else {
            continue;
        };
        let path = format!("workflow component '{name}' batch_capacity");
        let ports = &component.ports;
        let declared = declared_symbols(ports);
        let counts = ownership_count_symbols(ports);
        let rooted = group_rooted_symbols(ports);
        let budgeted = validate_budgets(&path, capacity, &declared, &rooted, errors);
        validate_uniform_dimensions(&path, capacity, &declared, &counts, errors);
        validate_level_budgets(&path, ports, &budgeted, errors);
        validate_free_dimensions(&path, capacity, ports, errors);
        if let Some(row_scope) = &component.row_scope {
            validate_capacity_row_scope(&path, row_scope, ports, errors);
        }
    }
}

/// Every shape symbol any port of a component declares, with a port that
/// declares it.
///
/// A level's unit count is often named only by its `owner` companion's extent,
/// and a padded extent only by the payload, so a capacity may legitimately name
/// a symbol that appears on exactly one port.
pub(super) fn declared_symbols(ports: &crate::schema::ComponentPorts) -> BTreeMap<&str, &str> {
    let mut symbols = BTreeMap::new();
    for (port, contract) in ports.inputs.iter().chain(ports.outputs.iter()) {
        for dimension in &contract.shape {
            if let Some(symbol) = symbol_of(dimension) {
                symbols.entry(symbol).or_insert(port.as_str());
            }
        }
    }
    symbols
}

/// Check the footprint bounds and hand back the symbols they bind.
///
/// A `dimensions` list is a nesting path read outermost first, so `[frames,
/// patches]` bounds "for each packed frame, its materialized patch slots". The
/// first symbol is what roots the entry in the group, which is why it must be a
/// quantity the scheduler chooses rather than a property of one item.
pub(super) fn validate_budgets<'a>(
    path: &str,
    capacity: &'a crate::schema::ComponentBatchCapacity,
    declared: &BTreeMap<&str, &str>,
    rooted: &BTreeMap<&str, String>,
    errors: &mut Vec<String>,
) -> BTreeSet<&'a str> {
    let mut budgeted: BTreeSet<&str> = BTreeSet::new();
    let mut bounded: BTreeSet<Vec<&str>> = BTreeSet::new();
    for budget in &capacity.budgets {
        let entry = describe_symbols(&budget.dimensions);
        if budget.dimensions.is_empty() {
            errors.push(format!(
                "{path} declares a budgets entry naming no dimension; a bound with nothing to \
                 bind cannot be evaluated against a group"
            ));
            continue;
        }
        if budget.max_total == 0 {
            errors.push(format!(
                "{path} budgets {entry} at 0; every budget is an upper bound on an assembled \
                 group, and a bound of zero forbids the single-item invocation the component is \
                 otherwise required to serve"
            ));
        }
        // Bounding a per-item extent on its own bounds nothing about the
        // invocation being assembled: `patches` alone counts patches per frame,
        // which is a fact about one item and is the same whether the group holds
        // one of them or a thousand.
        if let Some(first) = budget.dimensions.first()
            && declared.contains_key(first.as_str())
            && !rooted.contains_key(first.as_str())
        {
            errors.push(format!(
                "{path} budgets {entry}, whose outermost dimension '{first}' is a property of one \
                 item rather than a count of them; a budget is a nesting path read outermost \
                 first, and one that never reaches a quantity the scheduler chooses bounds \
                 nothing about the group. Root it at {}, or compose it as a path beginning there",
                describe_declared(
                    &rooted
                        .keys()
                        .map(|symbol| (*symbol, "a group count"))
                        .collect::<BTreeMap<_, _>>()
                )
            ));
        }
        let mut within: BTreeSet<&str> = BTreeSet::new();
        for dimension in &budget.dimensions {
            if !within.insert(dimension.as_str()) {
                errors.push(format!(
                    "{path} budgets {entry}, which names '{dimension}' twice; a composed budget \
                     multiplies distinct extents, and squaring one is not a footprint"
                ));
                continue;
            }
            if !declared.contains_key(dimension.as_str()) {
                errors.push(format!(
                    "{path} budgets '{dimension}', which no port of the component declares; \
                     declared symbols are {}",
                    describe_declared(declared)
                ));
                continue;
            }
            budgeted.insert(dimension.as_str());
        }
        let key: Vec<&str> = budget.dimensions.iter().map(String::as_str).collect();
        if !bounded.insert(key) {
            errors.push(format!(
                "{path} budgets {entry} more than once; two bounds on one footprint is two \
                 numbers for one fact, and a runtime honouring either would be honouring neither"
            ));
        }
    }
    budgeted
}

/// Symbols that count what a scheduler put in a group, so a budget rooted at one
/// bounds the invocation rather than one item.
///
/// Three things count a group: the extent a layout packs, the unit count of each
/// declared ownership level — the `owner` companion's extent — and the batch
/// axis of a row-shaped layout, which is how many rows the scheduler put
/// together. A level's `offsets` extent is the parent count plus one, which
/// counts a group too but is a derived spelling of the level above it, so it
/// never roots a budget.
pub(super) fn group_rooted_symbols(
    ports: &crate::schema::ComponentPorts,
) -> BTreeMap<&str, String> {
    let mut rooted: BTreeMap<&str, String> = BTreeMap::new();
    fn axis_symbol(contract: &crate::schema::TensorContract, axis: usize) -> Option<&str> {
        contract.shape.get(axis).and_then(symbol_of)
    }
    for (port, contract) in ports.inputs.iter().chain(ports.outputs.iter()) {
        match &contract.batch_layout {
            crate::schema::BatchLayout::TokenPacked { axis, levels } => {
                if let Some(symbol) = axis_symbol(contract, *axis) {
                    rooted
                        .entry(symbol)
                        .or_insert_with(|| format!("the packed extent of port '{port}'"));
                }
                for (index, level) in levels.iter().enumerate() {
                    if let Some(symbol) = ports
                        .inputs
                        .get(&level.owner)
                        .or_else(|| ports.outputs.get(&level.owner))
                        .and_then(extent_symbol)
                    {
                        rooted.entry(symbol).or_insert_with(|| {
                            format!("the units of ownership level {index} of port '{port}'")
                        });
                    }
                }
            }
            // A component that pads rather than packs still assembles a group,
            // and what it assembles is rows. Its row axis is therefore the item
            // count a budget roots at, exactly as a packed extent is.
            crate::schema::BatchLayout::RequestAligned { axis }
            | crate::schema::BatchLayout::RequestExpanded { axis, .. } => {
                if let Some(symbol) = axis_symbol(contract, *axis) {
                    rooted
                        .entry(symbol)
                        .or_insert_with(|| format!("the row count of port '{port}'"));
                }
            }
            _ => {}
        }
    }
    rooted
}

/// Symbols that count units rather than describe one.
///
/// A packed extent, and the extents of the companions of an ownership chain,
/// are exactly the numbers that change when a scheduler forms a group. Each is
/// mapped to the site that made it a count, so a refusal can say which
/// declaration it is arguing with.
pub(super) fn ownership_count_symbols(
    ports: &crate::schema::ComponentPorts,
) -> BTreeMap<&str, String> {
    let mut counts: BTreeMap<&str, String> = BTreeMap::new();
    let resolve = |name: &str| {
        ports
            .inputs
            .get(name)
            .or_else(|| ports.outputs.get(name))
            .and_then(extent_symbol)
    };
    for (port, contract) in ports.inputs.iter().chain(ports.outputs.iter()) {
        let levels = contract.batch_layout.levels();
        if levels.is_empty() {
            continue;
        }
        if let Some(axis) = contract.batch_layout.packed_axis()
            && let Some(symbol) = contract.shape.get(axis).and_then(symbol_of)
        {
            counts
                .entry(symbol)
                .or_insert_with(|| format!("the packed extent of port '{port}'"));
        }
        for (index, level) in levels.iter().enumerate() {
            for (role, companion) in [("units", &level.owner), ("run count", &level.offsets)] {
                if let Some(symbol) = resolve(companion) {
                    counts.entry(symbol).or_insert_with(|| {
                        format!("the {role} of ownership level {index} of port '{port}'")
                    });
                }
            }
        }
    }
    counts
}

/// Symbols pinned across a group are stated once and name a property of an item
/// rather than a count of them.
///
/// Pinning is not the opposite of budgeting. A pinned symbol has one extent
/// *within* a group and may differ between groups, so a composed budget that
/// multiplies it by a count is the only thing that bounds the footprint it
/// contributes to; what it may never be is the symbol a layout packs or a
/// level's unit count, because those are what the scheduler chose.
pub(super) fn validate_uniform_dimensions(
    path: &str,
    capacity: &crate::schema::ComponentBatchCapacity,
    declared: &BTreeMap<&str, &str>,
    counts: &BTreeMap<&str, String>,
    errors: &mut Vec<String>,
) {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for symbol in &capacity.uniform_dimensions {
        if !seen.insert(symbol.as_str()) {
            errors.push(format!(
                "{path} lists uniform dimension '{symbol}' twice; the list states which extents \
                 must agree, and stating one twice states nothing further"
            ));
            continue;
        }
        if !declared.contains_key(symbol.as_str()) {
            errors.push(format!(
                "{path} requires uniform dimension '{symbol}', which no port of the component \
                 declares; declared symbols are {}",
                describe_declared(declared)
            ));
            continue;
        }
        // Pinning a count is pinning the raggedness away. `uniform_dimensions`
        // says which properties of an *item* must agree for items to share an
        // invocation; how many items a request contributes is the thing a
        // packed layout exists to let vary, and a package that pinned it would
        // be describing a fixed-shape batch it did not declare.
        if let Some(reason) = counts.get(symbol.as_str()) {
            errors.push(format!(
                "{path} requires uniform dimension '{symbol}', which is {reason} rather than a \
                 property of one item; a uniform dimension says what must agree between items for \
                 them to share an invocation, and pinning a count would forbid the very \
                 raggedness the packed layout declares. Bound it with a budget instead, or drop \
                 the ownership level and declare a fixed group"
            ));
        }
    }
}

/// Every ownership level a component's inputs pack is bounded.
///
/// The units of a level are exactly what a scheduler chooses when it forms a
/// group, so a level with no budget leaves the group unbounded in the one
/// quantity the scheduler controls. Output levels are not budgeted: an extent
/// the graph decides cannot be a precondition on forming the group, and the
/// package could not check a bound on it either.
pub(super) fn validate_level_budgets(
    path: &str,
    ports: &crate::schema::ComponentPorts,
    budgeted: &BTreeSet<&str>,
    errors: &mut Vec<String>,
) {
    for (port, contract) in &ports.inputs {
        for (index, level) in contract.batch_layout.levels().iter().enumerate() {
            let Some(symbol) = ports
                .inputs
                .get(&level.owner)
                .or_else(|| ports.outputs.get(&level.owner))
                .and_then(extent_symbol)
            else {
                continue;
            };
            if !budgeted.contains(symbol) {
                errors.push(format!(
                    "{path} declares no budget for '{symbol}', the units input '{port}' packs at \
                     ownership level {index}; a scheduler chooses how many of those to group, so \
                     an unbudgeted level is unbounded in exactly the quantity it controls"
                ));
            }
        }
    }
}

/// A dimension items may differ on is declared free everywhere, and is
/// reconciled somewhere.
///
/// A fixed literal on a dimension the package has said may vary is a
/// contradiction: the group would have to change a shape the artifact pinned.
/// And a free dimension with neither a padding entry nor a packed axis to
/// consume it is a promise a runtime cannot honour — it would have to invent a
/// reconciliation, which is the silent-wrong-answer class this schema exists to
/// prevent.
pub(super) fn validate_free_dimensions(
    path: &str,
    capacity: &crate::schema::ComponentBatchCapacity,
    ports: &crate::schema::ComponentPorts,
    errors: &mut Vec<String>,
) {
    let companions = port_companions(ports);
    let uniform: BTreeSet<&str> = capacity
        .uniform_dimensions
        .iter()
        .map(String::as_str)
        .collect();
    for (port, contract) in &ports.inputs {
        if companions.contains(port.as_str()) {
            continue;
        }
        let shape = &contract.shape;
        let padded: BTreeSet<&str> = contract
            .padding
            .iter()
            .map(|entry| entry.dimension.as_str())
            .collect();
        for (axis, dimension) in shape.iter().enumerate() {
            if contract.batch_layout.request_axis() == Some(axis) {
                continue;
            }
            if contract.batch_layout.packed_axis() == Some(axis) {
                if symbol_of(dimension).is_none() {
                    errors.push(format!(
                        "{path} groups input '{port}', which packs items along axis {axis} but \
                         fixes that axis at {}; a packed extent is the sum of the group's items \
                         and cannot be a literal",
                        describe_dimension(dimension)
                    ));
                }
                continue;
            }
            let Some(symbol) = symbol_of(dimension) else {
                continue;
            };
            if uniform.contains(symbol) || padded.contains(symbol) {
                continue;
            }
            errors.push(format!(
                "{path} leaves '{symbol}' free on input '{port}' axis {axis} but declares neither \
                 a padding entry on it nor a packed axis that consumes it; a dimension items may \
                 differ on has to say how the difference is reconciled"
            ));
        }
    }
}

/// Ports named by another port's layout or padding rather than carrying a
/// payload of their own.
pub(super) fn port_companions(ports: &crate::schema::ComponentPorts) -> BTreeSet<&str> {
    let mut companions = BTreeSet::new();
    for contract in ports.inputs.values().chain(ports.outputs.values()) {
        for (_, _, companion) in contract.batch_layout.companions() {
            companions.insert(companion);
        }
        for entry in &contract.padding {
            companions.insert(entry.valid_lengths.as_str());
        }
    }
    companions
}

/// Row scope counts rows, and a packed axis counts items.
///
/// One request contributing eight clips makes the two different numbers, so a
/// runtime that compacted per-request state with an item-indexed selection would
/// address the wrong entries entirely. The axis therefore has to be a row axis
/// some port actually declares, and never a packed one.
pub(super) fn validate_capacity_row_scope(
    path: &str,
    row_scope: &crate::schema::ComponentRowScope,
    ports: &crate::schema::ComponentPorts,
    errors: &mut Vec<String>,
) {
    let mut packed_on: Option<&str> = None;
    let mut rows_on = false;
    for (port, contract) in ports.inputs.iter().chain(ports.outputs.iter()) {
        if contract.batch_layout.request_axis() == Some(row_scope.axis) {
            rows_on = true;
        }
        if contract.batch_layout.packed_axis() == Some(row_scope.axis) && packed_on.is_none() {
            packed_on = Some(port.as_str());
        }
    }
    if let Some(port) = packed_on
        && !rows_on
    {
        errors.push(format!(
            "{path} declares row_scope on axis {}, which port '{port}' packs items along; items \
             are not rows — one request contributes many — so per-row state selected by an item \
             position would address the wrong entries",
            row_scope.axis
        ));
        return;
    }
    if !rows_on {
        errors.push(format!(
            "{path} declares row_scope on axis {}, which no port of the component declares as its \
             request axis; per-row state is selected by row position, so the axis has to be one \
             the component's rows actually stack along",
            row_scope.axis
        ));
    }
}

/// A symbol list, spelled for an error message.
pub(super) fn describe_symbols(symbols: &[String]) -> String {
    let listed: Vec<String> = symbols.iter().map(|symbol| format!("'{symbol}'")).collect();
    format!("[{}]", listed.join(", "))
}

/// The symbols a component's ports declare, spelled for an error message.
pub(super) fn describe_declared(declared: &BTreeMap<&str, &str>) -> String {
    let listed: Vec<String> = declared
        .keys()
        .map(|symbol| format!("'{symbol}'"))
        .collect();
    if listed.is_empty() {
        "none".to_string()
    } else {
        listed.join(", ")
    }
}

pub(super) fn validate_state_lifetimes(workflow: &WorkflowSpec, errors: &mut Vec<String>) {
    // Runtime-owned state is private: its storage layout, paging and precision
    // are the runtime's business and are not part of any contract. Such a cell
    // may only become a package output through its group's versioned checkpoint
    // adapter, which is the single portable, cross-build state path. Private
    // prefill/decode and encoder/decoder transfers are a different mechanism
    // entirely: they are fast because they require a matching runtime protocol
    // and build on both ends, and exporting one as if it were portable is how a
    // rolling upgrade corrupts state. Workflow-owned cells are exempt: they are
    // ordinary typed tensors with a graph-visible representation, so publishing
    // one carries no cross-build hazard.
    let checkpointed_groups = workflow
        .serving
        .as_ref()
        .map(|serving| {
            serving
                .state_service
                .groups
                .iter()
                .filter(|(_, group)| group.checkpoint.is_some())
                .map(|(name, _)| name.as_str())
                .collect::<BTreeSet<_>>()
        })
        .unwrap_or_default();
    // Publication is detected on the emitted value, never on the output key: an
    // emit names an SSA value and an output key that need not match, so keying
    // off the output name lets `emit { value: cache, output: cache_dump }`
    // export runtime-owned state under an alias.
    let state_names = workflow
        .state
        .keys()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let published = emitted_state_cells(&workflow.steps, &state_names);
    for (name, cell) in &workflow.state {
        let externally_owned = matches!(
            cell.management,
            crate::schema::StateManagement::Runtime | crate::schema::StateManagement::External
        );
        if externally_owned && (workflow.outputs.contains_key(name) || published.contains(name)) {
            let exportable = cell
                .service_group
                .as_deref()
                .is_some_and(|group| checkpointed_groups.contains(group));
            if !exportable {
                errors.push(format!(
                    "pipeline.workflow.state.{name} is published as a package output but its \
                     state group declares no checkpoint adapter; runtime-owned state is private \
                     and leaves the process portably only through a versioned checkpoint"
                ));
            }
        }
        // Binding a cell to a state service group hands its storage to the
        // runtime, so the declared management must say so.
        if cell.service_group.is_some()
            && cell.management != crate::schema::StateManagement::Runtime
        {
            errors.push(format!(
                "pipeline.workflow.state.{name} binds a state service group but is not declared \
                 management: runtime; the group is the runtime's storage"
            ));
        }
        if externally_owned && cell.release_boundary.is_none() {
            errors.push(format!(
                "pipeline.workflow.state.{name} is {} but declares no release_boundary; \
                 externally owned state has no SSA liveness to free it",
                match cell.management {
                    crate::schema::StateManagement::External => "external",
                    _ => "runtime-managed",
                }
            ));
        }
        if !externally_owned && cell.release_boundary.is_some() {
            errors.push(format!(
                "pipeline.workflow.state.{name} declares a release_boundary but is workflow-owned; \
                 workflow state is freed by SSA liveness"
            ));
        }
        if cell.release_boundary == Some(crate::schema::StateReleaseBoundary::Session)
            && cell.scope != crate::schema::WorkflowStateScope::Session
        {
            errors.push(format!(
                "pipeline.workflow.state.{name} releases at a session boundary but is not \
                 session-scoped"
            ));
        }
    }
}

/// A package that claims a conversation survives its invocations must declare
/// what carries it.
///
/// Session scope on its own says only "keep this"; it says nothing about how
/// the next invocation reaches the kept value. Where the document does answer
/// that — a `service_group` naming the runtime's storage, a `continuation`
/// naming the request binding the conversation rejoins — the answer has to
/// resolve, or a package advertises continuity that silently restarts on every
/// turn. That is the failure this rejects, at the document rather than at the
/// third turn of a conversation.
pub(super) fn validate_session_continuity(workflow: &WorkflowSpec, errors: &mut Vec<String>) {
    let facts = crate::session_state::classify_session_state(workflow);
    let carried = crate::session_state::loop_carried_cells(&workflow.steps);
    let groups = workflow
        .serving
        .as_ref()
        .map(|serving| &serving.state_service.groups);

    let mut continuations = Vec::new();
    for (name, cell) in &workflow.state {
        let path = format!("pipeline.workflow.state.{name}");
        if cell.scope != crate::schema::WorkflowStateScope::Session {
            if cell
                .session
                .as_ref()
                .is_some_and(|lease| lease.continuation.is_some())
            {
                errors.push(format!(
                    "{path} declares a session continuation but is not session-scoped"
                ));
            }
            continue;
        }

        // A session-scoped cell that binds a state service group is that
        // group's storage. Naming a group the document does not declare, or one
        // whose aliases never reach this cell, leaves the lease with nothing to
        // hold — and is why `classify_session_state` does not count such a
        // group as a carrier either.
        if let Some(group_name) = cell.service_group.as_deref() {
            match groups.and_then(|groups| groups.get(group_name)) {
                None => errors.push(format!(
                    "{path} is session-scoped and binds state service group '{group_name}', \
                     which pipeline.workflow.serving.state_service.groups does not declare"
                )),
                Some(group) => {
                    let aliased = group
                        .ports
                        .values()
                        .any(|component| component.contains_key(name));
                    if !aliased {
                        errors.push(format!(
                            "{path} is session-scoped and binds state service group \
                             '{group_name}', but no component alias in that group names it; a \
                             leased cell with no graph port cannot be carried"
                        ));
                    }
                    // A group-backed lease is read where the cell's initializer
                    // is read and written from the alias's `output` port. An
                    // alias with no output names a port the runtime could read
                    // but never advance, so the second turn would replay the
                    // first.
                    let group_is_the_carrier = cell
                        .session
                        .as_ref()
                        .is_none_or(|lease| lease.continuation.is_none())
                        && !carried.contains(name);
                    if group_is_the_carrier
                        && group
                            .ports
                            .values()
                            .filter_map(|component| component.get(name))
                            .any(|alias| alias.output.is_none())
                    {
                        errors.push(format!(
                            "{path} is carried only by state service group '{group_name}', but \
                             an alias for it declares no output port; the lease could be read \
                             and never advanced, so every turn would replay the first"
                        ));
                    }
                    // The lease enters at the alias's `input` port, so some step
                    // has to invoke that component and bind that port. An alias
                    // no step reaches is a lease with no reader.
                    if group_is_the_carrier {
                        let produced = workflow_step_produced_values(&workflow.steps);
                        for (component, alias) in
                            group.ports.iter().filter_map(|(component, aliases)| {
                                aliases.get(name).map(|alias| (component, alias))
                            })
                        {
                            match workflow_component_port_binding(
                                &workflow.steps,
                                component,
                                &alias.input,
                            ) {
                                None => errors.push(format!(
                                    "{path} is carried only by state service group \
                                     '{group_name}', whose alias reads component '{component}' \
                                     port '{}', but no step invokes that component binding that \
                                     port; the lease would have no reader",
                                    alias.input
                                )),
                                // The lease is written to that value before the
                                // pass, which every way of invoking a component
                                // reads — generically, fused into an execution
                                // island, through a host contract, or redirected
                                // by an override. A step that also defines it
                                // would overwrite the lease and restart the
                                // session with no error, so such a package is
                                // refused rather than left to fail quietly.
                                Some(bound) if produced.contains(bound) => errors.push(format!(
                                    "{path} is carried only by state service group \
                                     '{group_name}', but the value '{bound}' its alias reads is \
                                     produced by a step in the same pass, which would overwrite \
                                     the lease; bind the port to a workflow input, or carry the \
                                     cell in the loop"
                                )),
                                Some(_) => {}
                            }
                        }
                    }
                }
            }
        }

        let Some(continuation) = cell
            .session
            .as_ref()
            .and_then(|lease| lease.continuation.as_ref())
        else {
            continue;
        };
        continuations.push(name.clone());

        let crate::schema::SessionContinuation::PromptPrefix {
            prompt_input,
            tokens_output,
        } = continuation;

        if cell.class != crate::schema::WorkflowStateClass::Semantic {
            errors.push(format!(
                "{path} continues a conversation and must be class: semantic; advisory state may \
                 be dropped, and a dropped conversation is a wrong answer rather than a slower one"
            ));
        }
        if cell.management != crate::schema::StateManagement::Runtime {
            errors.push(format!(
                "{path} continues a conversation across invocations, so its storage is the \
                 runtime's and it must declare management: runtime"
            ));
        }
        if cell.release_boundary != Some(crate::schema::StateReleaseBoundary::Session) {
            errors.push(format!(
                "{path} continues a conversation and must declare release_boundary: session; a \
                 conversation released at the invocation it was created in is not one"
            ));
        }
        if carried.contains(name) {
            errors.push(format!(
                "{path} declares a session continuation and is also loop-carried; the lease and \
                 an SSA carry are two answers about the same value"
            ));
        }
        match &cell.recurrence {
            crate::schema::ShapeRecurrence::Bounded { axis, max }
            | crate::schema::ShapeRecurrence::Growing { axis, max, .. } => {
                if *axis != cell.contract.rank().saturating_sub(1) {
                    errors.push(format!(
                        "{path} continues a conversation along axis {axis}, but tokens accumulate \
                         on the final axis of a rank-{} contract",
                        cell.contract.rank()
                    ));
                }
                // A continuation is not loop-carried, so its bound never reaches
                // the carry path where a recurrence value is otherwise resolved.
                // The runtime reads it before the pass runs and again when the
                // pass completes, and both reads need a value that exists by
                // then — which is a declared input, not an SSA value some step
                // produces partway through.
                match workflow.inputs.get(max) {
                    None => errors.push(format!(
                        "{path}.recurrence.max names '{max}', which is not a declared workflow \
                         input; a conversation's bound has to be readable before the turn that \
                         would exceed it runs"
                    )),
                    Some(input) => {
                        validate_integer_scalar_contract(
                            &input.contract,
                            &format!("{path}.recurrence.max"),
                            errors,
                        );
                        if !input.required && input.default.is_none() {
                            errors.push(format!(
                                "{path}.recurrence.max names optional input '{max}', which \
                                 declares no default; a bound a request may omit is not a bound"
                            ));
                        }
                    }
                }
            }
            crate::schema::ShapeRecurrence::Invariant => errors.push(format!(
                "{path} continues a conversation but declares recurrence invariant; a \
                 conversation grows with every turn"
            )),
        }

        match workflow.inputs.get(prompt_input) {
            None => errors.push(format!(
                "{path}.session.continuation.prompt_input names '{prompt_input}', which is not a \
                 declared workflow input"
            )),
            Some(input) => {
                let is_prompt_tokens = matches!(
                    &input.role,
                    crate::schema::SemanticInputRole::Runtime { role, .. }
                        if *role == crate::schema::RuntimeInputRole::PromptTokens
                );
                if !is_prompt_tokens {
                    errors.push(format!(
                        "{path}.session.continuation.prompt_input '{prompt_input}' does not carry \
                         the prompt_tokens runtime role, so prefixing it would change an input \
                         whose meaning this document never stated"
                    ));
                }
                if input.contract.dtype != cell.contract.dtype
                    || input.contract.rank() != cell.contract.rank()
                {
                    errors.push(format!(
                        "{path}.session.continuation.prompt_input '{prompt_input}' has contract \
                         {:?}/rank {} but the cell holds {:?}/rank {}; a prefix must be the same \
                         kind of tensor as what it prefixes",
                        input.contract.dtype,
                        input.contract.rank(),
                        cell.contract.dtype,
                        cell.contract.rank()
                    ));
                }
            }
        }

        match workflow.outputs.get(tokens_output) {
            None => errors.push(format!(
                "{path}.session.continuation.tokens_output names '{tokens_output}', which is not \
                 a declared workflow output"
            )),
            Some(output) => {
                if output.role != crate::schema::WorkflowOutputRole::Tokens {
                    errors.push(format!(
                        "{path}.session.continuation.tokens_output '{tokens_output}' does not \
                         carry the tokens output role, so what it publishes is not what a \
                         conversation accumulates"
                    ));
                }
                if output.contract.dtype != cell.contract.dtype {
                    errors.push(format!(
                        "{path}.session.continuation.tokens_output '{tokens_output}' publishes \
                         {:?} but the cell holds {:?}",
                        output.contract.dtype, cell.contract.dtype
                    ));
                }
            }
        }
    }

    for cell in facts.uncarried() {
        // Advisory state is droppable by declaration, so a lease nothing reads
        // costs correctness nothing. Semantic state is the conversation.
        if workflow
            .state
            .get(cell)
            .is_some_and(|state| state.class == crate::schema::WorkflowStateClass::Semantic)
        {
            errors.push(format!(
                "pipeline.workflow.state.{cell} is session-scoped and semantic, but no loop \
                 carries it, no state service group holds it, and its lease names no \
                 continuation; nothing in this document says how the next invocation reaches \
                 the value the lease keeps"
            ));
        }
    }

    if continuations.len() > 1 {
        errors.push(format!(
            "pipeline.workflow.state declares {} session continuations ({}); a package has one \
             conversation, and two cells claiming it leaves no answer about which one a turn \
             continues",
            continuations.len(),
            continuations.join(", ")
        ));
    }
}
