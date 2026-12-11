//! Every public type is `Send + Sync` (INT-L2), the `limb` module's too: plans and spectra, borrowed
//! or cached, move to and are shared between threads. A compile-time check, so a regression fails
//! the build of this test. Public API only, so it runs against the `std` and the `no_std` crate
//! alike.

use bigbits_fft::{limb, Complex, Convolution, FftError, Product, Shape, Sign, Spectrum, SpectrumPlan, SpectrumStorage, Tuning, Verification};

const fn send_sync<T: Send + Sync>() {}

// Every lifetime: `'static` (cached tables) and any shorter one (lent tables and storage).
fn borrowed<'t>(_: &'t ()) {
    send_sync::<Product<'t>>();
    send_sync::<Convolution<'t>>();
    send_sync::<SpectrumPlan<'t>>();
    send_sync::<Spectrum<'t>>();
    send_sync::<limb::SpectrumPlan<'t>>();
    send_sync::<limb::Spectrum<'t>>();
}

// What a spectrum can be lent: every `SpectrumStorage` is a unique borrow of `Send + Sync` points.
fn storage<'a, S: SpectrumStorage<'a> + Send + Sync>() {}
fn limb_storage<'a, S: limb::SpectrumStorage<'a> + Send + Sync>() {}

const _: () = {
    send_sync::<Product<'static>>();
    send_sync::<Convolution<'static>>();
    send_sync::<SpectrumPlan<'static>>();
    send_sync::<Spectrum<'static>>();
    send_sync::<limb::SpectrumPlan<'static>>();
    send_sync::<limb::Spectrum<'static>>();
    send_sync::<limb::Sign>();
    send_sync::<Complex>();
    send_sync::<Shape>();
    send_sync::<Sign>();
    send_sync::<FftError>();
    send_sync::<Tuning>();
    send_sync::<Verification>();
};

#[test]
fn borrowed_types_and_storage_kinds_are_send_sync() {
    borrowed(&());
    storage::<&mut [Complex]>();
    storage::<&mut [Complex; 4]>();
    #[cfg(feature = "std")]
    storage::<&mut Vec<Complex>>();
    limb_storage::<&mut [u64]>();
    limb_storage::<&mut [u64; 4]>();
    #[cfg(feature = "std")]
    limb_storage::<&mut Vec<u64>>();
}

// A plan on lent tables and a spectrum on lent storage used from another thread.
#[test]
fn lent_plan_and_spectrum_cross_threads() {
    let shape = Shape::Span { len: 4 };
    let mut tables = vec![Complex::ZERO; SpectrumPlan::table_len(shape).unwrap()];
    let plan = SpectrumPlan::new_in(shape, &mut tables, &Tuning::default()).unwrap();
    let mut store = vec![Complex::ZERO; plan.spectrum_len()];
    let x = [Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)];
    let s = plan.forward(&x, &mut store[..]);
    let out = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let mut out = [0i64; 4];
                plan.invert_i64(s, &mut out).map(|()| out)
            })
            .join()
            .unwrap()
    });
    assert_eq!(out, Ok([1, 2, 0, 0]));
}

// A limb plan on lent tables and its spectra on lent storage, made in one thread and inverted in
// another.
#[test]
fn lent_limb_plan_and_spectrum_cross_threads() {
    let weight = limb::SpectrumPlan::term_weight(2, 1);
    let mut tables = vec![0u64; limb::SpectrumPlan::table_len(2, weight).unwrap()];
    let plan = limb::SpectrumPlan::new_in(2, weight, &mut tables, &Tuning::default()).unwrap();
    let mut store = vec![0u64; 2 * plan.spectrum_len()];
    let (xs, ys) = store.split_at_mut(plan.spectrum_len());
    let mut x = plan.forward(&[3, 1], xs);
    x.mul_assign(&plan.forward(&[5], ys));
    let out = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let mut out = [0u64; 3];
                plan.invert_carried(x, 0, &mut out).map(|carry| (out, carry))
            })
            .join()
            .unwrap()
    });
    assert_eq!(out, Ok(([15, 5, 0], 0)));
}
