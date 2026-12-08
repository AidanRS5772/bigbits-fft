//! `SliceFftTwiddles::build` checks the lent buffer and the size before it builds anything, so a
//! short buffer panics with the documented length message, not inside the root oracle (API-C2).

use bigbits_fft::dev::SliceFftTwiddles;
use bigbits_fft::Complex;

#[test]
#[should_panic(expected = "table points and was lent 8")]
fn short_buffer_for_a_small_transform() {
    let mut buf = [Complex::ZERO; 8];
    SliceFftTwiddles::build(1 << 10, &mut buf);
}

// Past the oracle's `2^36` points: the length check still comes first.
#[cfg(target_pointer_width = "64")]
#[test]
#[should_panic(expected = "table points and was lent 8")]
fn short_buffer_for_a_transform_past_the_oracle() {
    let mut buf = [Complex::ZERO; 8];
    SliceFftTwiddles::build((1u64 << 37) as usize, &mut buf);
}

// A size no transform has (11 has a prime factor past 7) is refused by size, before any table.
#[test]
#[should_panic(expected = "no table has 11 points")]
fn size_no_transform_has() {
    let mut buf = [Complex::ZERO; 64];
    SliceFftTwiddles::build(11, &mut buf);
}
