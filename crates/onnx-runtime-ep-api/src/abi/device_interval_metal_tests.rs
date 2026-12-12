//! Opt-in integration with the staged Metal probe, not the production EP ABI.
//! Run the ignored tests with `NXRT_MLX_INTERVAL_PROBE_PATH` set to the
//! feature-enabled MLX dylib exporting `nxrt_mlx_interval_probe_v1`.

use std::{ffi::c_void, ops::Range, ptr::NonNull, rc::Rc};

use super::{Receipt, Resident, Result, WriteScope, kernel_error};

// Mirrors the feature-only nxrt_mlx_interval_probe_v1 fixture table.
#[repr(C)]
struct Api {
    create: unsafe extern "C" fn() -> *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
    open: unsafe extern "C" fn(*mut c_void, u64),
    submit: unsafe extern "C" fn(*mut c_void, usize, usize, u64) -> *mut c_void,
    scope: unsafe extern "C" fn(*const c_void, *mut usize, *mut u64, *mut usize, *mut usize),
    wait: unsafe extern "C" fn(*mut c_void) -> i32,
    release: unsafe extern "C" fn(*mut c_void),
    terminal: unsafe extern "C" fn(*const c_void) -> i32,
    read: unsafe extern "C" fn(*const c_void, *mut u32, usize) -> i32,
}

struct Image {
    api: NonNull<Api>,
    _library: libloading::Library,
}

impl Image {
    fn load() -> Rc<Self> {
        let path = std::env::var_os("NXRT_MLX_INTERVAL_PROBE_PATH")
            .expect("set NXRT_MLX_INTERVAL_PROBE_PATH to the feature-enabled Metal fixture");
        // SAFETY: The opt-in test path must name the trusted test-feature dylib
        // implementing the exact v1 table above.
        unsafe {
            let library = libloading::Library::new(&path).expect("load Metal receipt fixture");
            let table = library
                .get::<unsafe extern "C" fn() -> *const Api>(b"nxrt_mlx_interval_probe_v1\0")
                .expect("load v1 Metal receipt fixture symbol");
            Rc::new(Self {
                api: NonNull::new(table().cast_mut()).expect("fixture returned no API table"),
                _library: library,
            })
        }
    }

    fn api(&self) -> &Api {
        // SAFETY: The immutable table is live for the lifetime of the image.
        unsafe { self.api.as_ref() }
    }
}

struct Owner {
    raw: NonNull<c_void>,
    image: Rc<Image>,
}

impl Owner {
    fn new(image: &Rc<Image>) -> Rc<Self> {
        // SAFETY: Calls the constructor from the pinned fixture image.
        let raw = unsafe { (image.api().create)() };
        Rc::new(Self {
            raw: NonNull::new(raw).expect("create Metal owner (requires a Metal GPU)"),
            image: Rc::clone(image),
        })
    }

    fn open(&self, gate: u64) {
        // SAFETY: The fixture owner is live and this call stays on its thread.
        unsafe { (self.image.api().open)(self.raw.as_ptr(), gate) };
    }

    fn submit(self: &Rc<Self>, source: usize, target: usize, gate: u64) -> Rc<Command> {
        // SAFETY: The owner is live on this thread; the fixture validates rows and gate.
        let raw = unsafe { (self.image.api().submit)(self.raw.as_ptr(), source, target, gate) };
        Rc::new(Command {
            raw: NonNull::new(raw).expect("enqueue gated Metal command"),
            owner: Rc::clone(self),
        })
    }

    fn snapshot(&self) -> Option<[u32; 6]> {
        let mut rows = [0; 6];
        // SAFETY: The owner and destination are live; rows supplies six writable u32s.
        let status =
            unsafe { (self.image.api().read)(self.raw.as_ptr(), rows.as_mut_ptr(), rows.len()) };
        (status == 0).then_some(rows)
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        // SAFETY: Owns this fixture handle and still pins its code.
        unsafe { (self.image.api().destroy)(self.raw.as_ptr()) };
    }
}

struct OpenOnDrop(Rc<Owner>);

impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.open(u64::MAX);
    }
}

struct Command {
    raw: NonNull<c_void>,
    owner: Rc<Owner>,
}

impl Command {
    fn scope(&self) -> (usize, u64, Range<usize>) {
        let (mut allocation, mut submission, mut start, mut end) = (0, 0, 0, 0);
        // SAFETY: The receipt pins its owner; each result points to writable local storage.
        unsafe {
            (self.owner.image.api().scope)(
                self.raw.as_ptr(),
                &mut allocation,
                &mut submission,
                &mut start,
                &mut end,
            );
        }
        (allocation, submission, start..end)
    }

    fn proof(&self, mut scope: WriteScope) -> Receipt<Rc<Owner>, Rc<Command>> {
        // Preserve the host admission tokens but take the producer identity
        // and exact range from the candidate receipt, not the expected scope.
        let (allocation, submission, bytes) = self.scope();
        scope.producer = Some((allocation, submission));
        scope.bytes = bytes;
        Receipt {
            scope,
            wait: |_, command, _| command.wait(),
        }
    }

    fn wait(&self) -> Result<()> {
        // SAFETY: Only used on the owning thread, after opening the command's gate.
        let status = unsafe { (self.owner.image.api().wait)(self.raw.as_ptr()) };
        if status != 0 {
            return Err(kernel_error(format!(
                "Metal fixture command returned status {status}; discard this allocation"
            )));
        }
        Ok(())
    }

    fn terminal(&self) -> bool {
        // SAFETY: The Metal command and its API image are retained.
        unsafe { (self.owner.image.api().terminal)(self.raw.as_ptr()) != 0 }
    }
}

impl Drop for Command {
    fn drop(&mut self) {
        // SAFETY: Owns the receipt handle and pins the fixture image through release.
        unsafe { (self.owner.image.api().release)(self.raw.as_ptr()) };
    }
}

#[test]
#[ignore = "requires NXRT_MLX_INTERVAL_PROBE_PATH and Metal"]
fn metal_receipts_publish_only_their_own_interval() {
    let image = Image::load();
    let owner = Owner::new(&image);
    let _open_on_drop = OpenOnDrop(Rc::clone(&owner));
    let mut resident = Resident::new(Rc::clone(&owner), 24);
    let first = owner.submit(0, 1, 1);
    let second = owner.submit(1, 4, 2);
    let (allocation, _, _) = first.scope();
    assert_ne!(allocation, 0);
    assert!(!first.terminal() && !second.terminal());
    assert_eq!(owner.snapshot(), None);

    let mut pending = resident.begin(4..8, Rc::clone(&first)).unwrap();
    pending.scope.producer = Some((allocation, 1));
    owner.open(1);
    let proof = first.proof(pending.scope());
    assert_eq!(pending.finish(proof).unwrap(), 4..8);
    assert!(first.terminal() && !second.terminal());
    assert_eq!(owner.snapshot(), None);

    let mut pending = resident.begin(16..20, Rc::clone(&second)).unwrap();
    pending.scope.producer = Some((allocation, 2));
    owner.open(2);
    let proof = second.proof(pending.scope());
    assert_eq!(pending.finish(proof).unwrap(), 16..20);
    assert_eq!(owner.snapshot(), Some([91, 17, 93, 94, 29, 96]));
}

#[test]
#[ignore = "requires NXRT_MLX_INTERVAL_PROBE_PATH and Metal"]
fn metal_receipts_quarantine_on_stale_foreign_or_uncertain_completion() {
    let image = Image::load();
    for failure in ["stale", "foreign", "uncertain"] {
        let owner = Owner::new(&image);
        let open_on_drop = OpenOnDrop(Rc::clone(&owner));
        let mut resident = Resident::new(Rc::clone(&owner), 24);
        let first = owner.submit(0, 1, 1);
        let (allocation, _, _) = first.scope();
        let mut pending = resident.begin(4..8, Rc::clone(&first)).unwrap();
        pending.scope.producer = Some((allocation, 1));
        owner.open(1);
        let proof = first.proof(pending.scope());
        assert_eq!(pending.finish(proof).unwrap(), 4..8);

        let actual = owner.submit(1, 1, 2);
        let retained_receipt = Rc::downgrade(&actual);
        let retained_owner = Rc::downgrade(&owner);
        let mut pending = resident.begin(4..8, Rc::clone(&actual)).unwrap();
        pending.scope.producer = Some((allocation, 2));
        let foreign;
        let _open_other;
        let proof = match failure {
            "stale" => first.proof(pending.scope()),
            "foreign" => {
                let other = Owner::new(&image);
                _open_other = OpenOnDrop(Rc::clone(&other));
                let previous = other.submit(0, 1, 1);
                other.open(1);
                previous.wait().unwrap();
                foreign = other.submit(1, 1, 2);
                assert_eq!((foreign.scope().1, foreign.scope().2), (2, 4..8));
                other.open(2);
                foreign.wait().unwrap();
                foreign.proof(pending.scope())
            }
            "uncertain" => {
                let mut proof = actual.proof(pending.scope());
                proof.wait = |_, command, _| {
                    assert!(!command.terminal());
                    Err(kernel_error(
                        "injected loss of wait result after Metal enqueue",
                    ))
                };
                proof
            }
            _ => unreachable!(),
        };
        // Do not allow a bad receipt to wait on the still-gated local write.
        let mut proof = proof;
        if failure != "uncertain" {
            proof.wait = |_, _, _| panic!("wait called on a mismatched receipt");
        }
        let error = pending.finish(proof).unwrap_err().to_string();
        assert!(error.contains("publication withheld"));
        assert!(error.contains(if failure == "uncertain" {
            "injected loss of wait result"
        } else {
            "receipt does not cover"
        }));
        assert!(!actual.terminal());
        assert_eq!(owner.snapshot(), None);
        assert!(resident.begin(4..8, ()).is_err());
        drop((resident, first, actual, owner, open_on_drop));
        let quarantined = retained_receipt
            .upgrade()
            .expect("receipt must stay pinned");
        assert!(retained_owner.upgrade().is_some());
        // Drain the gated work at teardown, without making it available again.
        quarantined.wait().unwrap();
    }
}
