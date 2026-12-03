//! Explicit request-owned accounting for the maintained matcher.
//!
//! VM steps are actual instruction dispatches. Delegation is separately charged
//! as a conservative bounded `regex-automata` operation, not invented VM steps.
//! A delegated call is an indivisible cancellation quantum: cancellation is
//! checked immediately before and after it. Callers must fund the complete
//! allocation allowance with their real memory governor before entering.
use crate::{Error, Result};
use std::{
    cell::RefCell,
    convert::TryFrom,
    fmt,
    marker::PhantomData,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

/// A cancellation or explicit resource-admission failure, never a no-match.
#[derive(Clone, Debug)]
pub enum BudgetError {
    /// A deep clone or ordinary construction has no prepared actual-root cache.
    ImmutableProfileUnavailable,
    /// Static reusable construction cannot run inside an execution budget.
    CompileDuringExecution,
    /// The owning generation control requested cancellation.
    Cancelled,
    /// The next operation exceeds the shared request work allowance.
    WorkExceeded {
        /// Additional work required by the rejected operation.
        requested: u64,
        /// Work still available; failures leave it unchanged.
        remaining: u64,
    },
    /// The next allocation envelope exceeds its pre-funded allowance.
    AllocationExceeded {
        /// Additional bytes required by the rejected operation.
        requested: u64,
        /// Bytes still available; failures leave them unchanged.
        remaining: u64,
    },
    /// The shared simultaneous backing capacity cannot admit this operation.
    /// This is distinct from cumulative allocation traffic and not no-match.
    LiveCapacityExceeded {
        /// Simultaneous backing requested by the next operation.
        requested: u64,
        /// Unreserved bytes left in this shared live workspace.
        remaining: u64,
    },
    /// A provider's configured program-representation limit refused a valid
    /// compilation attempt. This is not invalid regex syntax or no-match.
    ProgramSizeExceeded {
        /// Approximate provider representation cap, not whole compiler peak.
        limit: usize,
        /// Preserve the actual pinned provider cause for diagnosis.
        source: Arc<regex_automata::nfa::thompson::BuildError>,
    },
    /// Resource-bound arithmetic overflowed before allocation or execution.
    SizeOverflow,
    /// The compiled program has no bounded delegated-engine capacity policy.
    UnfundedProgram,
    /// Prefix execution has no bounded request authority on this thread.
    UnfundedExecution,
    /// Builder source was copied without a prior request-allocation admission.
    UnfundedSource,
    /// The actual caller's Host/process allocation authority refused capacity.
    AdmissionRejected(Arc<dyn std::error::Error + Send + Sync>),
    /// A maintained provider violated its proved payload bound.
    AllocationBoundExceeded {
        /// Backing bytes admitted before allocation.
        admitted: usize,
        /// Provider-reported payload after the operation.
        observed: usize,
    },
}
impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ImmutableProfileUnavailable => f.write_str("actual Regex immutable profile is absent; prepare its Arc at tokenizer/model load before request execution, or reuse the original prepared SysRegex program"),
            Self::CompileDuringExecution => f.write_str("reusable Regex construction belongs to tokenizer/model load; borrow its actual compiled SysRegex program before request execution"),
            Self::Cancelled => f.write_str("regex request was cancelled; stop candidate evaluation and roll back its unpublished state"),
            Self::WorkExceeded{requested,remaining} => write!(f,"regex work admission needs {requested} units with {remaining} remaining; increase the explicit matcher work budget or simplify the pattern/input"),
            Self::AllocationExceeded{requested,remaining} => write!(f,"regex allocation admission needs {requested} bytes with {remaining} remaining; fund a larger matcher workspace before retrying"),
            Self::LiveCapacityExceeded { requested, remaining } => write!(f, "regex simultaneous backing needs {requested} bytes with {remaining} workspace bytes remaining; increase max_decoder_workspace_bytes with matching Host/process headroom and retry the same language"),
            Self::ProgramSizeExceeded{limit,source} => write!(f,"regex provider program exceeded its configured {limit}-byte representation limit ({source}); prepare a larger matcher program capacity with Host/process headroom and retry; syntax/language validity was not rejected"),
            Self::SizeOverflow => f.write_str("regex resource bound overflows; reduce the pattern, input or capture count"),
            Self::UnfundedProgram => f.write_str("regex was compiled without a bounded matcher authority; compile it inside ExecutionBudget::enter before budgeted candidate evaluation"),
            Self::UnfundedExecution => f.write_str("prefix matching needs an explicit request ExecutionBudget; prepare the Engine response matcher or enter the caller's bounded work/allocation authority before evaluation"),
            Self::UnfundedSource => f.write_str("regex builder source has no prior allocation admission; enter the owning ExecutionBudget and construct it with RegexBuilder::new_bounded before copying the pattern"),
            Self::AdmissionRejected(error) => write!(f,"regex caller allocation authority rejected backing: {error}; release live Host/process allocations or increase the configured capacity before retrying"),
            Self::AllocationBoundExceeded {admitted,observed} => write!(f,"regex provider backing exceeded its proved payload bound ({observed} observed, {admitted} admitted); stop matching and report the pinned provider/source mismatch"),
        }
    }
}
impl std::error::Error for BudgetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::AdmissionRejected(error) => Some(error.as_ref()),
            Self::ProgramSizeExceeded { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}
/// A unique physical-capacity owner. An implementation must release backing
/// before dropping/refunding this token; immutable owners may shrink only after
/// the corresponding compiler temporaries have really been destroyed.
pub trait AllocationLease: Send + Sync {
    /// Reduce a unique reservation after actual backing no longer needs it.
    fn shrink_to(&mut self, retained_bytes: u64);
}
/// The real caller's allocation authority, supplied explicitly by the Engine.
/// This is independent of the cumulative work/traffic accounting counter.
pub trait AllocationAuthority: Send + Sync {
    /// Reserve capacity before creating or growing actual matcher backing.
    fn reserve(&self, bytes: u64) -> Result<Box<dyn AllocationLease>>;
}
enum MemoryMode {
    AccountingOnly,
    Owned(Arc<dyn AllocationAuthority>),
}
/// Keep this after the actual backing in every private owner. It cannot clone
/// a reservation or expose allocator-owned data without its lifetime token.
pub(crate) struct AllocationOwner {
    // The enclosing backing must drop before this owner. Its own capacity token
    // is settled before snapshot state/authority references are released.
    lease: Option<Box<dyn AllocationLease>>,
    accounting: Option<(Arc<ExecutionBudget>, u64)>,
}
/// Unique backing-capacity lease for decoder buffers sharing this request.
/// Store this field after its backing; moving it is safe, cloning is forbidden.
/// Accounting-only authorities deliberately provide no physical reservation.
pub struct BackingReservation {
    _owner: AllocationOwner,
}
impl fmt::Debug for BackingReservation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BackingReservation").finish_non_exhaustive()
    }
}

impl AllocationOwner {
    pub(crate) fn shrink_to(&mut self, retained_bytes: u64) {
        if let Some((budget, bytes)) = &mut self.accounting {
            let retained = retained_bytes.min(*bytes);
            if let Some(lease) = self.lease.as_mut() {
                lease.shrink_to(retained);
            }
            let released = *bytes - retained;
            let mut state = budget
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.reserved_live_bytes -= released;
            *bytes = retained;
        }
    }
}
impl Drop for AllocationOwner {
    fn drop(&mut self) {
        drop(self.lease.take());
        if let Some((budget, bytes)) = self.accounting.take() {
            let mut state = budget
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.reserved_live_bytes -= bytes;
            state.live_owners -= 1;
        }
    }
}

/// Monotone request accounting with measured dispatches separate from bounds.
#[derive(Clone, Copy, Debug, Default)]
pub struct BudgetSnapshot {
    /// Actual fancy VM instruction dispatches, not delegated instructions.
    pub vm_steps: u64,
    /// Real entries into the nonASCII fixed-window case-i literal search.
    pub unicode_casefold_searches: u64,
    /// Actual KMP pattern/window scalar comparisons, recorded after comparing.
    pub unicode_casefold_comparisons: u64,
    /// Total admitted conservative work units including actual VM dispatches.
    pub charged_work: u64,
    /// Cumulative admitted allocation-growth/payload envelope; not a heap reading.
    pub admitted_allocation_bytes: u64,
    /// Number of admitted indivisible external matcher searches.
    pub delegated_calls: u64,
    /// Largest admitted conservative external-search quantum.
    pub maximum_delegated_work: u64,
    /// Current uniquely reserved backing capacity; not an allocator reading.
    pub reserved_live_bytes: u64,
    /// Room held across in-flight provider/factory callbacks. It is not a
    /// physical grant and contributes neither a physical peak nor an owner.
    pub pending_backing_bytes: u64,
    /// Peak uniquely reserved backing capacity, independently of traffic.
    pub peak_reserved_live_bytes: u64,
    /// Current physical-capacity owners. Accounting-only mode creates none.
    pub live_owners: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CompilePolicy {
    BoundedCompiler,
    PreparedOnly,
}
/// A request-owned authority shared across regex and decoder operations.
pub struct ExecutionBudget {
    work_limit: u64,
    allocation_limit: u64,
    workspace_limit: Option<u64>,
    delegate_limit: usize,
    cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
    state: Mutex<BudgetSnapshot>,
    memory: MemoryMode,
    compile_policy: CompilePolicy,
}
impl fmt::Debug for ExecutionBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExecutionBudget")
            .field("work_limit", &self.work_limit)
            .field("allocation_limit", &self.allocation_limit)
            .field("workspace_limit", &self.workspace_limit)
            .field("compile_policy", &self.compile_policy)
            .field("snapshot", &self.snapshot())
            .finish()
    }
}
thread_local! { static CURRENT: RefCell<Option<Arc<ExecutionBudget>>> = const { RefCell::new(None) }; }
#[derive(Clone, Debug)]
pub(crate) struct CapturedBudget(Option<Arc<ExecutionBudget>>);
impl CapturedBudget {
    pub(crate) fn enter(&self) -> BudgetGuard {
        BudgetGuard {
            previous: CURRENT.with(|slot| slot.replace(self.0.clone())),
            _thread: PhantomData,
        }
    }
}
pub(crate) fn capture() -> CapturedBudget {
    CapturedBudget(CURRENT.with(|slot| slot.borrow().clone()))
}
pub(crate) fn assert_compilation_allowed() -> Result<()> {
    CURRENT.with(|slot| {
        if slot
            .borrow()
            .as_ref()
            .is_some_and(|budget| budget.compile_policy == CompilePolicy::PreparedOnly)
        {
            Err(Error::Budget(BudgetError::CompileDuringExecution))
        } else {
            Ok(())
        }
    })
}
pub(crate) fn active() -> bool {
    CURRENT.with(|slot| slot.borrow().is_some())
}

/// Thread-affine binding that restores the prior authority when dropped.
#[derive(Debug)]
pub struct BudgetGuard {
    previous: Option<Arc<ExecutionBudget>>,
    _thread: PhantomData<Rc<()>>,
}
impl Drop for BudgetGuard {
    fn drop(&mut self) {
        CURRENT.with(|slot| {
            slot.replace(self.previous.take());
        });
    }
}
impl ExecutionBudget {
    /// Explicit accounting-only mode for isolated policy/semantic checks.
    /// `allocation_limit` bounds cumulative conservative traffic; this mode
    /// supplies no physical capacity owner and must not claim such coverage.
    /// Engine execution uses `owned` with its actual caller authority.
    pub fn accounting(
        work_limit: u64,
        allocation_limit: u64,
        cancelled: Arc<AtomicBool>,
    ) -> Arc<Self> {
        Self::accounting_with_probe(
            work_limit,
            allocation_limit,
            Arc::new(move || cancelled.load(Ordering::Acquire)),
        )
    }
    /// Bind the actual generation-control probe instead of an unrelated flag.
    pub fn accounting_with_probe(
        work_limit: u64,
        allocation_limit: u64,
        cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Arc<Self> {
        Self::accounting_with_probe_and_delegate_limit(
            work_limit,
            allocation_limit,
            1024 * 1024,
            cancelled,
        )
    }
    /// Configure the explicit delegated NFA/cache capacity policy independently
    /// of total request allocations; a larger total grant can fund more stages.
    pub fn accounting_with_probe_and_delegate_limit(
        work_limit: u64,
        allocation_limit: u64,
        delegate_limit: usize,
        cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Arc<Self> {
        Self::from_parts(
            work_limit,
            allocation_limit,
            delegate_limit,
            cancelled,
            MemoryMode::AccountingOnly,
            CompilePolicy::BoundedCompiler,
            None,
        )
    }
    /// Construct an enabled physical owner. Missing authority cannot silently
    /// become an accounting-only or zero-capacity request.
    pub fn owned(
        work_limit: u64,
        allocation_limit: u64,
        delegate_limit: usize,
        cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
        authority: Arc<dyn AllocationAuthority>,
    ) -> Arc<Self> {
        Self::from_parts(
            work_limit,
            allocation_limit,
            delegate_limit,
            cancelled,
            MemoryMode::Owned(authority),
            CompilePolicy::BoundedCompiler,
            None,
        )
    }
    /// Runtime authority for actual model-load programs. New matching-program
    /// construction is forbidden rather than given a fictitiously tiny cap.
    pub fn owned_precompiled(
        work_limit: u64,
        allocation_limit: u64,
        workspace_limit: Option<u64>,
        cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
        authority: Arc<dyn AllocationAuthority>,
    ) -> Arc<Self> {
        Self::from_parts(
            work_limit,
            allocation_limit,
            1,
            cancelled,
            MemoryMode::Owned(authority),
            CompilePolicy::PreparedOnly,
            workspace_limit,
        )
    }
    fn from_parts(
        work_limit: u64,
        allocation_limit: u64,
        delegate_limit: usize,
        cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
        memory: MemoryMode,
        compile_policy: CompilePolicy,
        workspace_limit: Option<u64>,
    ) -> Arc<Self> {
        Arc::new(Self {
            work_limit,
            allocation_limit,
            workspace_limit,
            delegate_limit,
            cancelled,
            state: Mutex::new(BudgetSnapshot::default()),
            memory,
            compile_policy,
        })
    }
    /// Bind this exact request authority to the current synchronous operation.
    pub fn enter(self: &Arc<Self>) -> BudgetGuard {
        BudgetGuard {
            previous: CURRENT.with(|slot| slot.replace(Some(self.clone()))),
            _thread: PhantomData,
        }
    }
    /// Charge non-matcher stage work to the same request authority.
    pub fn charge_work(&self, units: u64) -> Result<()> {
        self.debit(units, 0, false, false)
    }
    /// Pre-admit cumulative conservative allocation payload to the same authority.
    /// The caller separately owns the real memory-governor grant.
    pub fn admit_allocation(&self, bytes: u64) -> Result<()> {
        self.debit(0, bytes, false, false)
    }
    /// Reserve actual shared-decoder backing through this exact authority.
    /// The returned token must outlive the allocation, including every shared
    /// reference. Admission and cancellation run before the allocation begins.
    pub fn reserve_backing(self: &Arc<Self>, bytes: usize) -> Result<BackingReservation> {
        let _binding = self.enter();
        Ok(BackingReservation {
            _owner: reserve_live(bytes)?,
        })
    }
    /// Return a coherent accounting snapshot without resetting limits.
    pub fn snapshot(&self) -> BudgetSnapshot {
        *self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    /// Poll the owning control before a new indivisible operation.
    pub fn check_cancelled(&self) -> Result<()> {
        if (self.cancelled)() {
            Err(Error::Budget(BudgetError::Cancelled))
        } else {
            Ok(())
        }
    }
    fn debit(&self, work: u64, allocation: u64, actual_vm: bool, delegated: bool) -> Result<()> {
        self.check_cancelled()?;
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let remaining = self.work_limit.saturating_sub(state.charged_work);
        if work > remaining {
            return Err(Error::Budget(BudgetError::WorkExceeded {
                requested: work,
                remaining,
            }));
        }
        let remaining = self
            .allocation_limit
            .saturating_sub(state.admitted_allocation_bytes);
        if allocation > remaining {
            return Err(Error::Budget(BudgetError::AllocationExceeded {
                requested: allocation,
                remaining,
            }));
        }
        state.charged_work += work;
        state.admitted_allocation_bytes += allocation;
        if actual_vm {
            state.vm_steps += 1;
        }
        if delegated {
            state.delegated_calls += 1;
            state.maximum_delegated_work = state.maximum_delegated_work.max(work);
        }
        Ok(())
    }
}
/// Retain the exact authority currently bound to this synchronous operation.
/// This only clones an existing capability; it never creates or resets a budget.
pub fn current_execution_budget() -> Option<Arc<ExecutionBudget>> {
    CURRENT.with(|slot| slot.borrow().clone())
}

fn current<T>(run: impl FnOnce(Option<&ExecutionBudget>) -> Result<T>) -> Result<T> {
    let authority = CURRENT.with(|slot| slot.borrow().clone());
    run(authority.as_deref())
}
pub(crate) fn check() -> Result<()> {
    current(|budget| budget.map_or(Ok(()), ExecutionBudget::check_cancelled))
}
pub(crate) fn work(units: usize) -> Result<()> {
    current(|budget| budget.map_or(Ok(()), |b| b.debit(units as u64, 0, false, false)))
}
/// Charge a bounded caller-side scan to the currently entered request.
/// Without an entered authority this remains the existing opaque mode; it does
/// not manufacture a work scope or make any allocation/backing coverage claim.
pub fn charge_external_work(units: usize) -> Result<()> {
    work(units)
}
pub(crate) fn allocation(bytes: usize) -> Result<()> {
    current(|budget| budget.map_or(Ok(()), |b| b.debit(0, bytes as u64, false, false)))
}
pub(crate) fn vm_step() -> Result<()> {
    current(|budget| budget.map_or(Ok(()), |b| b.debit(1, 0, true, false)))
}
pub(crate) fn overflow() -> Error {
    Error::Budget(BudgetError::SizeOverflow)
}
pub(crate) fn thompson_error(error: regex_automata::nfa::thompson::BuildError) -> Error {
    if let Some(limit) = error.size_limit() {
        Error::Budget(BudgetError::ProgramSizeExceeded {
            limit,
            source: Arc::new(error),
        })
    } else {
        Error::CompileError(Box::new(crate::CompileError::ThompsonBuildError(error)))
    }
}
pub(crate) fn growth<T>(capacity: usize, length: usize, additional: usize) -> Result<()> {
    let wanted = length.checked_add(additional).ok_or_else(overflow)?;
    if wanted > capacity {
        // Vec geometric growth retains both old/new buffers during reallocation.
        // Charge the full new-capacity bound; never refund reused scope capacity.
        let target = capacity
            .checked_mul(2)
            .ok_or_else(overflow)?
            .max(wanted)
            .max(8);
        allocation(
            target
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(overflow)?,
        )?;
    }
    Ok(())
}
/// No allocations/searches outside a configured request get surprise limits.
pub(crate) fn reserve_live(bytes: usize) -> Result<AllocationOwner> {
    // No RefCell borrow crosses the actual external governor callback.
    let budget = CURRENT.with(|current| current.borrow().clone());
    let Some(budget) = budget else {
        return Ok(AllocationOwner {
            lease: None,
            accounting: None,
        });
    };
    budget.check_cancelled()?;
    let bytes = u64::try_from(bytes).map_err(|_| overflow())?;
    if bytes == 0 {
        return Ok(AllocationOwner {
            lease: None,
            accounting: None,
        });
    }
    match &budget.memory {
        MemoryMode::AccountingOnly => {
            budget.admit_allocation(bytes)?;
            Ok(AllocationOwner {
                lease: None,
                accounting: None,
            })
        }
        MemoryMode::Owned(authority) => {
            let pending = budget.prepare_live_capacity(bytes)?;
            let lease = authority.reserve(bytes)?;
            // Actual provider funding succeeded. Promote before the traffic
            // check, whose error drops this original grant before its counter.
            let mut owner = pending.commit()?;
            owner.lease = Some(lease);
            budget.admit_allocation(bytes)?;
            Ok(owner)
        }
    }
}

/// Grow uniquely owned backing while both old and new allocations remain funded.
/// No mutable Vec escapes its capacity token. Allocation failure leaves old data
/// and its owner unchanged; old backing is destroyed before its token refunds.
pub(crate) fn reserve_vec<T>(
    values: &mut Vec<T>,
    owner: &mut Option<AllocationOwner>,
    additional: usize,
) -> Result<()> {
    let wanted = values.len().checked_add(additional).ok_or_else(overflow)?;
    if wanted <= values.capacity() {
        return Ok(());
    }
    let target = values
        .capacity()
        .checked_mul(2)
        .ok_or_else(overflow)?
        .max(wanted)
        .max(8);
    let bytes = target
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(overflow)?;
    let mut next_owner = reserve_live(bytes)?;
    let mut next = Vec::new();
    next.try_reserve_exact(target)
        .map_err(|error| Error::Budget(BudgetError::AdmissionRejected(Arc::new(error))))?;
    let observed = next
        .capacity()
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(overflow)?;
    if observed > bytes {
        return Err(Error::Budget(BudgetError::AllocationBoundExceeded {
            admitted: bytes,
            observed,
        }));
    }
    next_owner.shrink_to(observed as u64);
    next.append(values);
    let previous = core::mem::replace(values, next);
    drop(previous);
    let previous_owner = owner.replace(next_owner);
    drop(previous_owner);
    Ok(())
}

pub(crate) fn delegate_cap() -> Option<usize> {
    CURRENT.with(|slot| {
        slot.borrow().as_ref().map(|b| {
            b.delegate_limit
                .min(((b.allocation_limit as usize) / 64).max(1))
        })
    })
}
pub(crate) fn compile_envelope(pattern: usize, cap: usize) -> Result<()> {
    // This explicit envelope covers source/AST/program/capture descriptors and
    // concurrent forward/reverse NFA compiler storage. See RESOURCE_BOUNDARY.md:
    // delegated compiler allocator metadata remains an independently audited
    // boundary, not a claim that memory_usage() counts physical peak allocation.
    let bytes = pattern
        .checked_add(1)
        .and_then(|n| n.checked_mul(256))
        .and_then(|n| cap.checked_mul(24).and_then(|c| n.checked_add(c)))
        .ok_or_else(overflow)?;
    allocation(bytes)?;
    work(pattern.checked_add(cap).ok_or_else(overflow)?)
}
pub(crate) fn delegated_work(units: usize) -> Result<()> {
    current(|budget| budget.map_or(Ok(()), |b| b.debit(units as u64, 0, false, true)))
}
pub(crate) fn requires_bounded_program(bounded: bool) -> Result<()> {
    current(|budget| {
        if budget.is_some() && !bounded {
            Err(Error::Budget(BudgetError::UnfundedProgram))
        } else {
            Ok(())
        }
    })
}

pub(crate) fn requires_admitted_source(admitted: bool) -> Result<()> {
    current(|budget| {
        if budget.is_some() && !admitted {
            Err(Error::Budget(BudgetError::UnfundedSource))
        } else {
            Ok(())
        }
    })
}

/// Record the actual algorithm seam separately from conservative work units.
pub(crate) fn casefold_search_entered() -> Result<()> {
    current(|maybe| {
        if let Some(budget) = maybe {
            let mut state = budget
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.unicode_casefold_searches = state
                .unicode_casefold_searches
                .checked_add(1)
                .ok_or_else(overflow)?;
        }
        Ok(())
    })
}
pub(crate) fn casefold_comparison_completed() -> Result<()> {
    current(|maybe| {
        if let Some(budget) = maybe {
            let mut state = budget
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.unicode_casefold_comparisons = state
                .unicode_casefold_comparisons
                .checked_add(1)
                .ok_or_else(overflow)?;
        }
        Ok(())
    })
}

// Prototype-only explicit synchronous compilation strategy binding. It carries
// no allocation authority and makes no claim about static compiler peak.
std::thread_local! {static REUSABLE_COMPILE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };}
#[derive(Debug)]
pub(crate) struct ReusableCompileGuard {
    previous: bool,
    _thread: core::marker::PhantomData<*mut ()>,
}
impl Drop for ReusableCompileGuard {
    fn drop(&mut self) {
        REUSABLE_COMPILE.with(|slot| slot.set(self.previous));
    }
}
pub(crate) fn reusable_compile() -> bool {
    REUSABLE_COMPILE.with(|slot| slot.get())
}
pub(crate) fn bind_reusable_compile() -> Result<ReusableCompileGuard> {
    if CURRENT.with(|slot| slot.borrow().is_some()) {
        return Err(Error::Budget(BudgetError::CompileDuringExecution));
    }
    Ok(ReusableCompileGuard {
        previous: REUSABLE_COMPILE.with(|slot| slot.replace(true)),
        _thread: core::marker::PhantomData,
    })
}

/// A uniquely owned, already funded caller array. Its slice spans its complete
/// requested scalar payload; it must not retain aliases that outlive this owner.
/// Dropping it destroys backing before releasing its original provider grant.
/// The provider remains responsible for its real allocation authority, just as
/// an AllocationAuthority implementation is responsible for its returned lease.
pub trait ExternalArray: Send + Sync {
    /// Payload scalar stored by this complete uniquely owned array.
    type Element: Copy + Send + Sync;
    /// Borrow its complete scalar payload without detaching the owner.
    fn as_slice(&self) -> &[Self::Element];
    /// Mutate payload values without replacing or resizing its backing.
    fn as_mut_slice(&mut self) -> &mut [Self::Element];
}
/// A live-capacity registration, not a second physical/provider grant. Only
/// bounded slice access escapes; neither the complete owner nor its funding can
/// be replaced or detached. Field order retires backing before its counter.
pub struct TrackedExternalArray<T: ExternalArray> {
    backing: T,
    _capacity: Option<AllocationOwner>,
}
impl<T: ExternalArray> TrackedExternalArray<T> {
    /// Return the registered scalar count.
    pub fn len(&self) -> usize {
        self.backing.as_slice().len()
    }
    /// Whether this registration has an empty scalar payload.
    pub fn is_empty(&self) -> bool {
        self.backing.as_slice().is_empty()
    }
    /// Borrow values while retaining original backing and registration.
    pub fn as_slice(&self) -> &[T::Element] {
        self.backing.as_slice()
    }
    /// Mutate values without allowing backing replacement or resize.
    pub fn as_mut_slice(&mut self) -> &mut [T::Element] {
        self.backing.as_mut_slice()
    }
}
impl<T: ExternalArray> fmt::Debug for TrackedExternalArray<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrackedExternalArray")
            .field("length", &self.len())
            .finish_non_exhaustive()
    }
}
// An in-flight admission reserves room across an external provider callback,
// without holding a Budget mutex or claiming the provider already funded it.
struct PendingCapacity {
    budget: Arc<ExecutionBudget>,
    bytes: u64,
    active: bool,
}
impl PendingCapacity {
    fn commit(mut self) -> Result<AllocationOwner> {
        {
            let mut state = self
                .budget
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let live = state
                .reserved_live_bytes
                .checked_add(self.bytes)
                .ok_or_else(overflow)?;
            let owners = state.live_owners.checked_add(1).ok_or_else(overflow)?;
            state.pending_backing_bytes -= self.bytes;
            state.reserved_live_bytes = live;
            state.peak_reserved_live_bytes = state.peak_reserved_live_bytes.max(live);
            state.live_owners = owners;
        }
        self.active = false;
        Ok(AllocationOwner {
            lease: None,
            accounting: Some((self.budget.clone(), self.bytes)),
        })
    }
}
impl Drop for PendingCapacity {
    fn drop(&mut self) {
        if self.active {
            let mut state = self
                .budget
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.pending_backing_bytes -= self.bytes;
        }
    }
}
impl ExecutionBudget {
    fn prepare_live_capacity(self: &Arc<Self>, bytes: u64) -> Result<PendingCapacity> {
        self.check_cancelled()?;
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let current = state
            .reserved_live_bytes
            .checked_add(state.pending_backing_bytes)
            .ok_or_else(overflow)?;
        if let Some(limit) = self.workspace_limit {
            let remaining = limit.saturating_sub(current);
            if bytes > remaining {
                return Err(Error::Budget(BudgetError::LiveCapacityExceeded {
                    requested: bytes,
                    remaining,
                }));
            }
        }
        state.pending_backing_bytes = state
            .pending_backing_bytes
            .checked_add(bytes)
            .ok_or_else(overflow)?;
        // Check total arithmetic before external callbacks too, including an
        // unlimited soft workspace whose physical provider is still bounded.
        if current.checked_add(bytes).is_none() {
            state.pending_backing_bytes -= bytes;
            return Err(overflow());
        }
        Ok(PendingCapacity {
            budget: self.clone(),
            bytes,
            active: true,
        })
    }
    /// Register one caller-funded array under this same live workspace. This
    /// issues no provider grant and does not debit allocation traffic: the caller
    /// separately admits its traffic envelope before invoking the factory.
    /// The factory runs only after live capacity is available and without a
    /// Budget lock; errors/unwind cancel its uncommitted capacity reservation.
    pub fn track_external_array<T: ExternalArray>(
        self: &Arc<Self>,
        length: usize,
        make: impl FnOnce() -> Result<T>,
    ) -> Result<TrackedExternalArray<T>> {
        let bytes = length
            .checked_mul(core::mem::size_of::<T::Element>())
            .ok_or_else(overflow)?;
        let reservation = if bytes == 0 {
            None
        } else {
            Some(self.prepare_live_capacity(u64::try_from(bytes).map_err(|_| overflow())?)?)
        };
        let backing = make()?;
        self.check_cancelled()?;
        let observed = backing
            .as_slice()
            .len()
            .checked_mul(core::mem::size_of::<T::Element>())
            .ok_or_else(overflow)?;
        if backing.as_slice().len() != length {
            return Err(Error::Budget(BudgetError::AllocationBoundExceeded {
                admitted: bytes,
                observed,
            }));
        }
        let capacity = reservation.map(PendingCapacity::commit).transpose()?;
        Ok(TrackedExternalArray {
            backing,
            _capacity: capacity,
        })
    }
}

pub(crate) fn requires_prefix_execution() -> Result<()> {
    current(|budget| match budget {
        Some(budget) => budget.check_cancelled(),
        None => Err(Error::Budget(BudgetError::UnfundedExecution)),
    })
}
