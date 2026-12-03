//! Eagle-local immutable Rc backing with its original admission outside that allocation.
//! Accounting-credit sharing is bookkeeping, not complete Host/RSS accounting.
use crate::ProcessorExternalAdmission;
use anyhow::Context;
use std::{alloc::Layout, cell::Cell, ops::Deref, rc::Rc};

pub(super) struct EagleRc<T> {
    inner: Option<Rc<T>>,
    credit: Option<Rc<ProcessorExternalAdmission>>,
}
impl<T> Clone for EagleRc<T> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            credit: self.credit.clone(),
        }
    }
}
impl<T> Deref for EagleRc<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.inner.as_deref().expect("live Eagle shared owner")
    }
}
impl<T> EagleRc<T> {
    pub(super) fn allocation_bytes() -> anyhow::Result<u64> {
        let (layout, _) = Layout::array::<Cell<usize>>(2)
            .context("Eagle reference-count layout overflows")?
            .extend(Layout::new::<T>())
            .context("Eagle shared backing layout overflows")?;
        Ok(u64::try_from(layout.pad_to_align().size())?)
    }
    // Value is the last argument: rejection destroys it before refunding credit.
    pub(super) fn new(credit: ProcessorExternalAdmission, value: T) -> anyhow::Result<Self> {
        let required = Self::allocation_bytes()?;
        anyhow::ensure!(
            credit.bytes() >= required,
            "Eagle shared backing {} requires {required} descriptor bytes but has {}; correct the pre-admitted inventory before publishing",
            std::any::type_name::<T>(),
            credit.bytes()
        );
        Ok(Self {
            inner: Some(Rc::new(value)),
            credit: Some(Rc::new(credit)),
        })
    }
    pub(super) fn descriptor_bytes(&self) -> u64 {
        self.credit.as_ref().expect("live Eagle credit").bytes()
    }
    #[cfg(test)]
    pub(super) fn ptr_eq(left: &Self, right: &Self) -> bool {
        Rc::ptr_eq(
            left.inner.as_ref().expect("live Eagle backing"),
            right.inner.as_ref().expect("live Eagle backing"),
        ) && Rc::ptr_eq(
            left.credit.as_ref().expect("live Eagle credit"),
            right.credit.as_ref().expect("live Eagle credit"),
        )
    }
    #[cfg(test)]
    pub(super) fn downgrade(&self) -> EagleWeak<T> {
        EagleWeak {
            inner: Some(Rc::downgrade(self.inner.as_ref().unwrap())),
            credit: self.credit.clone(),
        }
    }
}
impl<T> Drop for EagleRc<T> {
    fn drop(&mut self) {
        // No raw Rc escapes this module. Every strong/weak alias retains the
        // same original credit until its own backing handle has been dropped.
        #[cfg(test)]
        let event = DropEvent {
            identity: Rc::as_ptr(self.inner.as_ref().unwrap()) as usize,
            last_allocation: Rc::strong_count(self.credit.as_ref().unwrap()) == 1,
            phase: "backing",
        };
        drop(self.inner.take());
        #[cfg(test)]
        observe(event);
        drop(self.credit.take());
        #[cfg(test)]
        observe(DropEvent {
            phase: "credit",
            ..event
        });
    }
}
#[cfg(test)]
pub(super) struct EagleWeak<T> {
    inner: Option<std::rc::Weak<T>>,
    credit: Option<Rc<ProcessorExternalAdmission>>,
}
#[cfg(test)]
impl<T> EagleWeak<T> {
    pub(super) fn strong_count(&self) -> usize {
        self.inner.as_ref().unwrap().strong_count()
    }
    pub(super) fn upgrade(&self) -> Option<EagleRc<T>> {
        self.inner.as_ref().unwrap().upgrade().map(|inner| EagleRc {
            inner: Some(inner),
            credit: self.credit.clone(),
        })
    }
}
#[cfg(test)]
impl<T> Drop for EagleWeak<T> {
    fn drop(&mut self) {
        let event = DropEvent {
            identity: self.inner.as_ref().unwrap().as_ptr() as usize,
            last_allocation: Rc::strong_count(self.credit.as_ref().unwrap()) == 1,
            phase: "backing",
        };
        drop(self.inner.take());
        observe(event);
        drop(self.credit.take());
        observe(DropEvent {
            phase: "credit",
            ..event
        });
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) struct DropEvent {
    pub(super) identity: usize,
    pub(super) last_allocation: bool,
    pub(super) phase: &'static str,
}
#[cfg(test)]
type DropObserver = Box<dyn Fn(DropEvent)>;
#[cfg(test)]
thread_local! { static DROP_OBSERVER: std::cell::RefCell<Option<DropObserver>> = const { std::cell::RefCell::new(None) }; }
#[cfg(test)]
fn observe(event: DropEvent) {
    DROP_OBSERVER.with(|observer| {
        if let Some(callback) = observer.borrow().as_ref() {
            callback(event);
        }
    });
}
#[cfg(test)]
pub(super) struct ObserverGuard;
#[cfg(test)]
impl Drop for ObserverGuard {
    fn drop(&mut self) {
        DROP_OBSERVER.with(|observer| {
            observer.borrow_mut().take();
        });
    }
}
#[cfg(test)]
pub(super) fn observe_drops(callback: impl Fn(DropEvent) + 'static) -> ObserverGuard {
    DROP_OBSERVER.with(|observer| {
        assert!(observer.borrow().is_none());
        *observer.borrow_mut() = Some(Box::new(callback));
    });
    ObserverGuard
}
