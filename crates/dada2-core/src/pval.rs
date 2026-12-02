#![allow(clippy::excessive_precision, clippy::approx_constant)]
//! Exact port of R 4.6.2 nmath functions (`ppois`, `pgamma`, etc.) and DADA2's `calc_pA` / `get_pA`.
//!
//! Reference sources:
//! - R 4.6.2 nmath (`https://svn.r-project.org/R/tags/R-4-6-2/src/nmath/`):
//!   `ppois.c`, `pgamma.c`, `dpois.c`, `bd0.c`, `stirlerr.c`, `lgamma.c`, `gamma.c`,
//!   `lgammacor.c`, `chebyshev.c`, `pnorm.c`, `dnorm.c`, `nmath.h`, `dpq.h`, `Rmath.h0.in`.
//! - DADA2 1.40.0: `upstream/dada2-1.40.0/src/pval.cpp`, `upstream/dada2-1.40.0/src/dada.h`.
//!
//! Note on libm: R uses system `libm` for `exp`, `log`, `expm1`, `log1p`, `sqrt`, `pow`,
//! `floor`, `trunc`, `nearbyint`, `frexp`, `ldexp`, `sin`. Rust `std` delegates those `f64`
//! methods to `libm` on Linux, and `frexp`/`ldexp` are called directly from `libm`.

use std::ffi::c_int;

/// Cutoff for 2nd-order Taylor approximation of `1 - exp(-E_reads)` in `calc_pA`.
/// Source: `upstream/dada2-1.40.0/src/dada.h:25`.
pub const TAIL_APPROX_CUTOFF: f64 = 1e-7;

// Constants from R 4.6.2 `src/include/Rmath.h0.in` and `nmath` sources.
const M_LN2: f64 = 0.693147180559945309417232121458;
const M_PI: f64 = 3.141592653589793238462643383280;
const M_2PI: f64 = 6.283185307179586476925286766559;
const M_SQRT_32: f64 = 5.656854249492380195206754896838;
const M_1_SQRT_2PI: f64 = 0.398942280401432677939946059934;
const M_LN_2PI: f64 = 1.837877066409345483560659472811;
const M_LN_SQRT_2PI: f64 = 0.918938533204672741780329736406;
const M_LN_SQRT_PID2: f64 = 0.225791352644727432363097614947;
const M_SQRT_2PI: f64 = 2.50662827463100050241576528481104525301;

const DBL_MIN: f64 = f64::MIN_POSITIVE;
const DBL_EPSILON: f64 = f64::EPSILON;
const DBL_MAX: f64 = f64::MAX;
const DBL_MAX_EXP: i32 = 1024;
const DBL_MIN_EXP: i32 = -1021;
const DBL_MANT_DIG: i32 = 53;

/// `M_LN2 * DBL_MAX_EXP / DBL_EPSILON` from `pgamma.c:65`.
const M_CUTOFF: f64 = M_LN2 * (DBL_MAX_EXP as f64) / DBL_EPSILON;

/// `(2^32)^8 = 2^256` from `pgamma.c:61`.
const SCALEFACTOR: f64 = {
    let s1 = 4294967296.0 * 4294967296.0;
    let s2 = s1 * s1;
    s2 * s2
};

extern "C" {
    fn frexp(x: f64, exp: *mut c_int) -> f64;
    fn ldexp(x: f64, exp: c_int) -> f64;
}

#[inline]
fn r_frexp(x: f64) -> (f64, i32) {
    let mut exp: c_int = 0;
    // SAFETY: `frexp` is a standard libm function; `exp` is a valid stack pointer.
    let mant = unsafe { frexp(x, &mut exp) };
    (mant, exp)
}

#[inline]
fn r_ldexp(x: f64, exp: i32) -> f64 {
    // SAFETY: `ldexp` is a standard libm function.
    unsafe { ldexp(x, exp) }
}

#[inline]
fn fmax2(x: f64, y: f64) -> f64 {
    if x < y {
        y
    } else {
        x
    }
}

#[inline]
fn r_forceint(x: f64) -> f64 {
    // `nearbyint(x)` on Linux (`HAVE_NEARBYINT` defined in R)
    x.round_ties_even()
}

#[inline]
fn r_d_0(log_p: bool) -> f64 {
    if log_p {
        f64::NEG_INFINITY
    } else {
        0.0
    }
}

#[inline]
fn r_d_1(log_p: bool) -> f64 {
    if log_p {
        0.0
    } else {
        1.0
    }
}

#[inline]
fn r_dt_0(lower_tail: bool, log_p: bool) -> f64 {
    if lower_tail {
        r_d_0(log_p)
    } else {
        r_d_1(log_p)
    }
}

#[inline]
fn r_dt_1(lower_tail: bool, log_p: bool) -> f64 {
    if lower_tail {
        r_d_1(log_p)
    } else {
        r_d_0(log_p)
    }
}

#[inline]
fn r_d_exp(x: f64, log_p: bool) -> f64 {
    if log_p {
        x
    } else {
        x.exp()
    }
}

#[inline]
fn r_log1_exp(x: f64) -> f64 {
    if x > -M_LN2 {
        (-x.exp_m1()).ln()
    } else {
        (-x.exp()).ln_1p()
    }
}

#[inline]
fn sinpi_r(x: f64) -> f64 {
    let r = x % 2.0;
    let r = if r < 0.0 { r + 2.0 } else { r };
    if r == 0.0 || r == 1.0 {
        0.0
    } else if r == 0.5 {
        1.0
    } else if r == 1.5 {
        -1.0
    } else {
        (M_PI * x).sin()
    }
}

/// Source: R 4.6.2 `src/nmath/chebyshev.c`.
fn chebyshev_eval(x: f64, a: &[f64], n: usize) -> f64 {
    if !(1..=1000).contains(&n) {
        return f64::NAN;
    }
    if !(-1.1..=1.1).contains(&x) {
        return f64::NAN;
    }
    let twox = x * 2.0;
    let mut b2 = 0.0;
    let mut b1 = 0.0;
    let mut b0 = 0.0;
    for i in 1..=n {
        b2 = b1;
        b1 = b0;
        b0 = twox * b1 - b2 + a[n - i];
    }
    (b0 - b2) * 0.5
}

/// Source: R 4.6.2 `src/nmath/lgammacor.c`.
fn lgammacor(x: f64) -> f64 {
    const ALGMCS: [f64; 15] = [
        0.1666389480451863247205729650822e+0,
        -0.1384948176067563840732986059135e-4,
        0.9810825646924729426157171547487e-8,
        -0.1809129475572494194263306266719e-10,
        0.6221098041892605227126015543416e-13,
        -0.3399615005417721944303330599666e-15,
        0.2683181998482698748957538846666e-17,
        -0.2868042435334643284144622399999e-19,
        0.3962837061046434803679306666666e-21,
        -0.6831888753985766870111999999999e-23,
        0.1429227355942498147573333333333e-24,
        -0.3547598158101070547199999999999e-26,
        0.1025680058010470912000000000000e-27,
        -0.3401102254316748799999999999999e-29,
        0.1276642195630062933333333333333e-30,
    ];
    const NALGM: usize = 5;
    const XBIG: f64 = 94906265.62425156;

    if x < 10.0 {
        return f64::NAN;
    } else if x < XBIG {
        let tmp = 10.0 / x;
        return chebyshev_eval(tmp * tmp * 2.0 - 1.0, &ALGMCS, NALGM) / x;
    }
    1.0 / (x * 12.0)
}

/// Source: R 4.6.2 `src/nmath/gamma.c`.
fn gammafn(x: f64) -> f64 {
    const GAMCS: [f64; 42] = [
        0.8571195590989331421920062399942e-2,
        0.4415381324841006757191315771652e-2,
        0.5685043681599363378632664588789e-1,
        -0.4219835396418560501012500186624e-2,
        0.1326808181212460220584006796352e-2,
        -0.1893024529798880432523947023886e-3,
        0.3606925327441245256578082217225e-4,
        -0.6056761904460864218485548290365e-5,
        0.1055829546302283344731823509093e-5,
        -0.1811967365542384048291855891166e-6,
        0.3117724964715322277790254593169e-7,
        -0.5354219639019687140874081024347e-8,
        0.9193275519859588946887786825940e-9,
        -0.1577941280288339761767423273953e-9,
        0.2707980622934954543266540433089e-10,
        -0.4646818653825730144081661058933e-11,
        0.7973350192007419656460767175359e-12,
        -0.1368078209830916025799499172309e-12,
        0.2347319486563800657233471771688e-13,
        -0.4027432614949066932766570534699e-14,
        0.6910051747372100912138336975257e-15,
        -0.1185584500221992907052387126192e-15,
        0.2034148542496373955201026051932e-16,
        -0.3490054341717405849274012949108e-17,
        0.5987993856485305567135051066026e-18,
        -0.1027378057872228074490069778431e-18,
        0.1762702816060529824942759660748e-19,
        -0.3024320653735306260958772112042e-20,
        0.5188914660218397839717833550506e-21,
        -0.8902770842456576692449251601066e-22,
        0.1527474068493342602274596891306e-22,
        -0.2620731256187362900257328332799e-23,
        0.4496464047830538670331046570666e-24,
        -0.7714712731336877911703901525333e-25,
        0.1323635453126044036486572714666e-25,
        -0.2270999412942928816702313813333e-26,
        0.3896418998003991449320816639999e-27,
        -0.6685198115125953327792127999999e-28,
        0.1146998663140024384347613866666e-28,
        -0.1967938586345134677295103999999e-29,
        0.3376448816585338090334890666666e-30,
        -0.5793070335782135784625493333333e-31,
    ];
    const NGAM: usize = 22;
    const XMIN: f64 = -170.5674972726612;
    const XMAX: f64 = 171.61447887182298;
    const XSML: f64 = 2.2474362225598545e-308;

    if x.is_nan() {
        return x;
    }
    if x == 0.0 || (x < 0.0 && x == x.round()) {
        return f64::NAN;
    }

    let y = x.abs();
    let mut value: f64;

    if y <= 10.0 {
        let mut n = x as i32;
        if x < 0.0 {
            n -= 1;
        }
        let y_frac = x - (n as f64);
        n -= 1;
        value = chebyshev_eval(y_frac * 2.0 - 1.0, &GAMCS, NGAM) + 0.9375;
        if n == 0 {
            return value;
        }
        if n < 0 {
            if y_frac < XSML {
                return if x > 0.0 {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
            }
            let cnt = -n;
            for i in 0..cnt {
                value /= x + (i as f64);
            }
            value
        } else {
            for i in 1..=n {
                value *= y_frac + (i as f64);
            }
            value
        }
    } else {
        if x > XMAX {
            return f64::INFINITY;
        }
        if x < XMIN {
            return 0.0;
        }
        if y <= 50.0 && y == ((y as i32) as f64) {
            value = 1.0;
            let yi = y as i32;
            for i in 2..yi {
                value *= i as f64;
            }
        } else {
            let corr = if 2.0 * y == ((2.0 * y) as i32) as f64 {
                stirlerr(y)
            } else {
                lgammacor(y)
            };
            value = ((y - 0.5) * y.ln() - y + M_LN_SQRT_2PI + corr).exp();
        }
        if x > 0.0 {
            return value;
        }
        let sinpiy = sinpi_r(y);
        if sinpiy == 0.0 {
            return f64::INFINITY;
        }
        -M_PI / (y * sinpiy * value)
    }
}

/// Source: R 4.6.2 `src/nmath/lgamma.c`.
fn lgammafn_sign(x: f64, sgn: Option<&mut i32>) -> f64 {
    const XMAX: f64 = 2.5327372760800758e+305;

    if let Some(s) = sgn {
        *s = 1;
        if x < 0.0 && ((-x).floor() % 2.0) == 0.0 {
            *s = -1;
        }
    }
    if x.is_nan() {
        return x;
    }
    if x <= 0.0 && x == x.trunc() {
        return f64::INFINITY;
    }

    let y = x.abs();
    if y < 1e-306 {
        return -y.ln();
    }
    if y <= 10.0 {
        return gammafn(x).abs().ln();
    }
    if y > XMAX {
        return f64::INFINITY;
    }
    if x > 0.0 {
        if x > 1e17 {
            return x * (x.ln() - 1.0);
        } else if x > 4934720.0 {
            return M_LN_SQRT_2PI + (x - 0.5) * x.ln() - x;
        } else {
            return M_LN_SQRT_2PI + (x - 0.5) * x.ln() - x + lgammacor(x);
        }
    }
    let sinpiy = sinpi_r(y).abs();
    if sinpiy == 0.0 {
        return f64::NAN;
    }
    M_LN_SQRT_PID2 + (x - 0.5) * y.ln() - x - sinpiy.ln() - lgammacor(y)
}

#[inline]
fn lgammafn(x: f64) -> f64 {
    lgammafn_sign(x, None)
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:72-118`.
fn logcf(x: f64, i: f64, d: f64, eps: f64) -> f64 {
    let mut c1 = 2.0 * d;
    let mut c2 = i + d;
    let mut c4 = c2 + d;
    let mut a1 = c2;
    let mut b1 = i * (c2 - i * x);
    let mut b2 = d * d * x;
    let mut a2 = c4 * c2 - b2;

    b2 = c4 * b1 - i * b2;

    while (a2 * b1 - a1 * b2).abs() > (eps * b1 * b2).abs() {
        let mut c3 = c2 * c2 * x;
        c2 += d;
        c4 += d;
        a1 = c4 * a2 - c3 * a1;
        b1 = c4 * b2 - c3 * b1;

        c3 = c1 * c1 * x;
        c1 += d;
        c4 += d;
        a2 = c4 * a1 - c3 * a2;
        b2 = c4 * b1 - c3 * b2;

        if b2.abs() > SCALEFACTOR {
            a1 /= SCALEFACTOR;
            b1 /= SCALEFACTOR;
            a2 /= SCALEFACTOR;
            b2 /= SCALEFACTOR;
        } else if b2.abs() < 1.0 / SCALEFACTOR {
            a1 *= SCALEFACTOR;
            b1 *= SCALEFACTOR;
            a2 *= SCALEFACTOR;
            b2 *= SCALEFACTOR;
        }
    }

    a2 / b2
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:121-142`.
fn log1pmx(x: f64) -> f64 {
    const MIN_LOG1_VALUE: f64 = -0.79149064;

    if !(MIN_LOG1_VALUE..=1.0).contains(&x) {
        x.ln_1p() - x
    } else {
        let r = x / (2.0 + x);
        let y = r * r;
        if x.abs() < 1e-2 {
            let two = 2.0;
            r * ((((two / 9.0 * y + two / 7.0) * y + two / 5.0) * y + two / 3.0) * y - x)
        } else {
            let tol_logcf = 1e-14;
            r * (2.0 * y * logcf(y, 3.0, 2.0, tol_logcf) - x)
        }
    }
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:146-213`.
fn lgamma1p(a: f64) -> f64 {
    if a.abs() >= 0.5 {
        return lgammafn(a + 1.0);
    }

    const EULERS_CONST: f64 = 0.5772156649015328606065120900824024;
    const N: usize = 40;
    const COEFFS: [f64; 40] = [
        0.3224670334241132182362075833230126e-0,
        0.6735230105319809513324605383715000e-1,
        0.2058080842778454787900092413529198e-1,
        0.7385551028673985266273097291406834e-2,
        0.2890510330741523285752988298486755e-2,
        0.1192753911703260977113935692828109e-2,
        0.5096695247430424223356548135815582e-3,
        0.2231547584535793797614188036013401e-3,
        0.9945751278180853371459589003190170e-4,
        0.4492623673813314170020750240635786e-4,
        0.2050721277567069155316650397830591e-4,
        0.9439488275268395903987425104415055e-5,
        0.4374866789907487804181793223952411e-5,
        0.2039215753801366236781900709670839e-5,
        0.9551412130407419832857179772951265e-6,
        0.4492469198764566043294290331193655e-6,
        0.2120718480555466586923135901077628e-6,
        0.1004322482396809960872083050053344e-6,
        0.4769810169363980565760193417246730e-7,
        0.2271109460894316491031998116062124e-7,
        0.1083865921489695409107491757968159e-7,
        0.5183475041970046655121248647057669e-8,
        0.2483674543802478317185008663991718e-8,
        0.1192140140586091207442548202774640e-8,
        0.5731367241678862013330194857961011e-9,
        0.2759522885124233145178149692816341e-9,
        0.1330476437424448948149715720858008e-9,
        0.6422964563838100022082448087644648e-10,
        0.3104424774732227276239215783404066e-10,
        0.1502138408075414217093301048780668e-10,
        0.7275974480239079662504549924814047e-11,
        0.3527742476575915083615072228655483e-11,
        0.1711991790559617908601084114443031e-11,
        0.8315385841420284819798357793954418e-12,
        0.4042200525289440065536008957032895e-12,
        0.1966475631096616490411045679010286e-12,
        0.9573630387838555763782200936508615e-13,
        0.4664076026428374224576492565974577e-13,
        0.2273736960065972320633279596737272e-13,
        0.1109139947083452201658320007192334e-13,
    ];
    const C: f64 = 0.2273736845824652515226821577978691e-12;
    const TOL_LOGCF: f64 = 1e-14;

    let mut lgam = C * logcf(-a / 2.0, (N + 2) as f64, 1.0, TOL_LOGCF);
    for i in (0..N).rev() {
        lgam = COEFFS[i] - a * lgam;
    }
    (a * lgam - EULERS_CONST) * a - log1pmx(a)
}

/// Source: R 4.6.2 `src/nmath/stirlerr.c`.
fn stirlerr(n: f64) -> f64 {
    const S0: f64 = 0.083333333333333333333;
    const S1: f64 = 0.00277777777777777777778;
    const S2: f64 = 0.00079365079365079365079365;
    const S3: f64 = 0.000595238095238095238095238;
    const S4: f64 = 0.0008417508417508417508417508;
    const S5: f64 = 0.0019175269175269175269175262;
    const S6: f64 = 0.0064102564102564102564102561;
    const S7: f64 = 0.029550653594771241830065352;
    const S8: f64 = 0.17964437236883057316493850;
    const S9: f64 = 1.3924322169059011164274315;
    const S10: f64 = 13.402864044168391994478957;
    const S11: f64 = 156.84828462600201730636509;
    const S12: f64 = 2193.1033333333333333333333;
    const S13: f64 = 36108.771253724989357173269;
    const S14: f64 = 691472.26885131306710839498;
    const S15: f64 = 15238221.539407416192283370;
    const S16: f64 = 382900751.39141414141414141;

    const SFERR_HALVES: [f64; 31] = [
        0.0,
        0.1534264097200273452913848,
        0.0810614667953272582196702,
        0.0548141210519176538961390,
        0.0413406959554092940938221,
        0.03316287351993628748511048,
        0.02767792568499833914878929,
        0.02374616365629749597132920,
        0.02079067210376509311152277,
        0.01848845053267318523077934,
        0.01664469118982119216319487,
        0.01513497322191737887351255,
        0.01387612882307074799874573,
        0.01281046524292022692424986,
        0.01189670994589177009505572,
        0.01110455975820691732662991,
        0.010411265261972096497478567,
        0.009799416126158803298389475,
        0.009255462182712732917728637,
        0.008768700134139385462952823,
        0.008330563433362871256469318,
        0.007934114564314020547248100,
        0.007573675487951840794972024,
        0.007244554301320383179543912,
        0.006942840107209529865664152,
        0.006665247032707682442354394,
        0.006408994188004207068439631,
        0.006171712263039457647532867,
        0.005951370112758847735624416,
        0.005746216513010115682023589,
        0.005554733551962801371038690,
    ];

    if n <= 23.5 {
        let mut nn = n + n;
        if n <= 15.0 && nn == ((nn as i32) as f64) {
            return SFERR_HALVES[nn as usize];
        }
        if n <= 5.25 {
            if n >= 1.0 {
                let l_n = n.ln();
                return lgammafn(n) + n * (1.0 - l_n) + r_ldexp(l_n - M_LN_2PI, -1);
            } else {
                return lgamma1p(n) - (n + 0.5) * n.ln() + n - M_LN_SQRT_2PI;
            }
        }
        nn = n * n;
        if n > 12.8 {
            return (S0 - (S1 - (S2 - (S3 - (S4 - (S5 - S6 / nn) / nn) / nn) / nn) / nn) / nn)
                / n;
        }
        if n > 12.3 {
            return (S0
                - (S1 - (S2 - (S3 - (S4 - (S5 - (S6 - S7 / nn) / nn) / nn) / nn) / nn) / nn)
                    / nn)
                / n;
        }
        if n > 8.9 {
            return (S0
                - (S1
                    - (S2 - (S3 - (S4 - (S5 - (S6 - (S7 - S8 / nn) / nn) / nn) / nn) / nn) / nn)
                        / nn)
                    / nn)
                / n;
        }
        if n > 7.3 {
            return (S0
                - (S1
                    - (S2
                        - (S3
                            - (S4
                                - (S5 - (S6 - (S7 - (S8 - (S9 - S10 / nn) / nn) / nn) / nn) / nn)
                                    / nn)
                                / nn)
                            / nn)
                        / nn)
                    / nn)
                / n;
        }
        if n > 6.6 {
            return (S0
                - (S1
                    - (S2
                        - (S3
                            - (S4
                                - (S5
                                    - (S6
                                        - (S7 - (S8 - (S9 - (S10 - (S11 - S12 / nn) / nn) / nn) / nn) / nn)
                                            / nn)
                                        / nn)
                                    / nn)
                                / nn)
                            / nn)
                        / nn)
                    / nn)
                / n;
        }
        if n > 6.1 {
            return (S0
                - (S1
                    - (S2
                        - (S3
                            - (S4
                                - (S5
                                    - (S6
                                        - (S7
                                            - (S8
                                                - (S9
                                                    - (S10
                                                        - (S11
                                                            - (S12 - (S13 - S14 / nn) / nn) / nn)
                                                            / nn)
                                                        / nn)
                                                    / nn)
                                                / nn)
                                            / nn)
                                        / nn)
                                    / nn)
                                / nn)
                            / nn)
                        / nn)
                    / nn)
                / n;
        }
        (S0 - (S1
            - (S2
                - (S3
                    - (S4
                        - (S5
                            - (S6
                                - (S7
                                    - (S8
                                        - (S9
                                            - (S10
                                                - (S11
                                                    - (S12
                                                        - (S13
                                                            - (S14 - (S15 - S16 / nn) / nn) / nn)
                                                            / nn)
                                                        / nn)
                                                    / nn)
                                                / nn)
                                            / nn)
                                        / nn)
                                    / nn)
                                / nn)
                            / nn)
                        / nn)
                    / nn)
                / nn)
            / nn)
            / n
    } else {
        let nn = n * n;
        if n > 15.7e6 {
            return S0 / n;
        }
        if n > 6180.0 {
            return (S0 - S1 / nn) / n;
        }
        if n > 205.0 {
            return (S0 - (S1 - S2 / nn) / nn) / n;
        }
        if n > 86.0 {
            return (S0 - (S1 - (S2 - S3 / nn) / nn) / nn) / n;
        }
        if n > 27.0 {
            return (S0 - (S1 - (S2 - (S3 - S4 / nn) / nn) / nn) / nn) / n;
        }
        (S0 - (S1 - (S2 - (S3 - (S4 - S5 / nn) / nn) / nn) / nn) / nn) / n
    }
}

/// Scaling table from R 4.6.2 `src/nmath/bd0.c:102-232`.
/// Each value was written as a `float` (f32) in C, then promoted to `double` (f64) on use.
#[rustfmt::skip]
const BD0_SCALE_BITS: [[u32; 4]; 129] = [
    [0x3f317218, 0xb102e308, 0xa4ca86c4, 0x186ce601],
    [0x3f2f7016, 0xb336df4c, 0xa6a8f2a0, 0x1a95fd24],
    [0x3f2d6a02, 0x32c359f2, 0x26cfb29a, 0x1aaa5f02],
    [0x3f2b8092, 0xb34f6ba8, 0xa679bee8, 0x19085bb8],
    [0x3f299372, 0xb34dcc3a, 0xa71bc0ca, 0x1aab7f59],
    [0x3f27a294, 0x31d65386, 0x25081f3a, 0x174e2085],
    [0x3f25adec, 0xb33548ec, 0xa6c721e8, 0x9957dd4f],
    [0x3f23d72a, 0xb355da8e, 0x260cdbcc, 0x19a2f04e],
    [0x3f21fd00, 0xb368318c, 0xa7442c6c, 0x9a0c93e2],
    [0x3f1ffd20, 0x330d213e, 0x250a8b20, 0x9927ab03],
    [0x3f1e3e40, 0xae8cdfa4, 0x2282fe4a, 0x96e04b7e],
    [0x3f1c5990, 0x3335abbc, 0x26df1c68, 0x9a83af4b],
    [0x3f1a7144, 0x336ce70e, 0x2718b75c, 0x1b16c42e],
    [0x3f18a892, 0x31617e30, 0xa521cb7e, 0x18d679bb],
    [0x3f16dcaa, 0x333906f2, 0xa769cd82, 0x99f888bb],
    [0x3f150d84, 0xb32b124a, 0x2753c31e, 0x1b42eeb2],
    [0x3f133b10, 0x311a1870, 0xa3cb54ac, 0x16fc731b],
    [0x3f118986, 0x333df5fa, 0x25a0b78e, 0x993c6e9b],
    [0x3f0fd51a, 0x32b87094, 0x26c0c0be, 0x99e10bce],
    [0x3f0df902, 0x319d4b10, 0x2597ca60, 0x19c84b60],
    [0x3f0c3e72, 0xb203bc38, 0x2632ad40, 0x18f557eb],
    [0x3f0a80e0, 0xb3203656, 0xa7739148, 0x1b2eec00],
    [0x3f08e5c0, 0x333c3e68, 0xa677ee3c, 0x9929c067],
    [0x3f07224c, 0x323a3992, 0xa60122a4, 0x1a3bd2d3],
    [0x3f0581b6, 0x3334863a, 0x26ae8662, 0x99e0711e],
    [0x3f03b838, 0xb253b4de, 0x25a2911a, 0x19b5d334],
    [0x3f021206, 0xb2534356, 0xa5f7a358, 0x99ae7086],
    [0x3f006916, 0x337e0708, 0x26b7701a, 0x9a8cd166],
    [0x3efd7ac4, 0x32778f32, 0xa4932826, 0x96d8abc9],
    [0x3efa6c3e, 0x32ebdcc0, 0xa6d08a6c, 0x1a4bac63],
    [0x3ef70a0a, 0x32976030, 0x25ee007e, 0x19fc419e],
    [0x3ef3f196, 0xb2563cb6, 0xa4d3440c, 0x1891ae81],
    [0x3ef08450, 0xb1bb45d2, 0xa5f82854, 0x16806b19],
    [0x3eed61aa, 0xb0e9d356, 0x230c39a6, 0x967cbc81],
    [0x3eea3a12, 0x303eddd6, 0xa3ead6d2, 0x172b7e55],
    [0x3ee70d78, 0x32385f3e, 0x2637b7d2, 0x1a3caad1],
    [0x3ee3dbcc, 0x32f61b76, 0xa683f14a, 0x9a650c1e],
    [0x3ee0f782, 0x32e0efea, 0x26c44776, 0x9a7eb5c3],
    [0x3eddbc08, 0x32a3c5fe, 0x26922dc6, 0x1af54ea9],
    [0x3edaced0, 0xb2441584, 0x2518ab9e, 0x9946124d],
    [0x3ed7894a, 0xb25b887a, 0x26311338, 0x198942bc],
    [0x3ed492ea, 0xb20573a8, 0x262ba76a, 0x1a0424cb],
    [0x3ed19820, 0x31013e98, 0x255cd2a8, 0x98d971c5],
    [0x3ece98e0, 0xb2af6096, 0xa5a922f0, 0x18129168],
    [0x3ecb951a, 0x3089a8ac, 0x23d2e04e, 0x17925b87],
    [0x3ec88cc2, 0x3284caea, 0x269dfdae, 0x1a164eeb],
    [0x3ec5d6cc, 0xb10eb0a2, 0x252dc904, 0x190f60ac],
    [0x3ec2c5ac, 0xb20da33c, 0x252b655a, 0x9897ee06],
    [0x3ebfafd0, 0x321d57a4, 0x26230cb2, 0x1a25723b],
    [0x3ebcedb4, 0xb2bf282a, 0x26339ba8, 0x99d08fbd],
    [0x3eba27c4, 0xb2e6070c, 0xa68f4e8c, 0x98b6035e],
    [0x3eb70476, 0xb2aea2f0, 0xa6e39f64, 0x1a98c6b9],
    [0x3eb43640, 0x32f4d8a6, 0xa689ddea, 0x98f7f58e],
    [0x3eb16418, 0xb2546386, 0xa62d090a, 0x985d59fe],
    [0x3eae8dee, 0xb027f636, 0x23a11b1c, 0x16771ff7],
    [0x3eabb3b8, 0x32ba2ad4, 0xa69d5b2a, 0x9a135f26],
    [0x3ea93170, 0xb28a33bc, 0xa5dcfb84, 0x9914a00c],
    [0x3ea64f84, 0x32f0a962, 0xa56ef388, 0x197e9104],
    [0x3ea3696c, 0x32e1402c, 0xa6c9b142, 0x1acfeeb4],
    [0x3ea0dca0, 0x32e67060, 0xa68d2028, 0x19de01bb],
    [0x3e9dee92, 0x326b14b6, 0x26212da4, 0x9966ed96],
    [0x3e9b5abc, 0xb2143eee, 0xa61687a6, 0x1a1c223f],
    [0x3e98c38e, 0x32154418, 0x259f572a, 0x9944c09b],
    [0x3e95c982, 0xb1a8ec5c, 0x2593b4a6, 0x99fec295],
    [0x3e932b10, 0xb26cc79e, 0x2652219c, 0x98ab742f],
    [0x3e90892a, 0x32cc30b0, 0x2639e2e8, 0x1a25430f],
    [0x3e8de3ca, 0x327d1c8c, 0x2643ce2e, 0x188b083e],
    [0x3e8b3ae6, 0xb2a2a2d0, 0x266039cc, 0x19faae21],
    [0x3e888e72, 0x2d7b9338, 0xa15c25ae, 0x1552526e],
    [0x3e8640ea, 0x32060a86, 0x2610c300, 0x99e8b989],
    [0x3e838dc2, 0x32fe6ac8, 0x2651d170, 0x19ff2f7c],
    [0x3e80d6f2, 0xb1dd8c22, 0x25ed9e66, 0x190fab7e],
    [0x3e7d00e2, 0xb1095068, 0xa4fb8fd8, 0x18f143d2],
    [0x3e77856e, 0x31bdc594, 0xa59ade72, 0x9855e47c],
    [0x3e72cc76, 0x322d43f2, 0xa609a5e8, 0x19e1675f],
    [0x3e6d42ec, 0xb26f98d8, 0x234a60b6, 0x16c7ebf5],
    [0x3e687dc0, 0xb1ddaa1a, 0xa5f52b20, 0x99467652],
    [0x3e63b2dc, 0x32726b46, 0x262dacda, 0x19bb7b62],
    [0x3e5ee236, 0xb20e5da8, 0x2616d008, 0x1a759416],
    [0x3e593cc0, 0xb20dce70, 0x25bbab7c, 0x1997fab9],
    [0x3e545f68, 0xb0ddf43a, 0x23c2e790, 0x17dce78c],
    [0x3e4f7c1e, 0x3213b4d2, 0xa5c2ded0, 0x1846400c],
    [0x3e4a92d4, 0x3267a2b6, 0xa5b89bec, 0x99f8ac74],
    [0x3e45a37c, 0x3088d896, 0x24cf9082, 0x989141b7],
    [0x3e418206, 0x3191bcf2, 0x25db8e38, 0x99cc866f],
    [0x3e3c876a, 0x31ee2634, 0xa5c88564, 0x19ee8deb],
    [0x3e378694, 0x31ae56b4, 0x25b9be4a, 0x9948c25d],
    [0x3e327f74, 0x31825fc4, 0x25b7e514, 0x19c44254],
    [0x3e2e4a00, 0x316b2e58, 0xa55948ce, 0x195ccde7],
    [0x3e293730, 0xb262f25e, 0xa585d1c0, 0x186b71e6],
    [0x3e241de6, 0x31ce6e3e, 0xa4ad6c6e, 0x961c969e],
    [0x3e1fd92e, 0xb25356ba, 0x25adf35a, 0x9927008a],
    [0x3e1b8fe2, 0xb27f0b84, 0xa5bc4326, 0x9993aa1d],
    [0x3e166508, 0xb1a0a0da, 0xa5f78c8e, 0x19807704],
    [0x3e121188, 0x321dd288, 0xa66801e4, 0x198b1320],
    [0x3e0db956, 0x32297b3e, 0xa67eb7d0, 0x190d1cb3],
    [0x3e087c72, 0x30894e6c, 0x2418f798, 0x18539f1c],
    [0x3e0419c6, 0xb2002ebe, 0xa6330d4e, 0x180f89c5],
    [0x3dff648a, 0xb1624154, 0xa4aaba36, 0x17ccfc99],
    [0x3df68bca, 0x31683780, 0x253af22e, 0x98e8241f],
    [0x3deda938, 0x2fc3ec94, 0xa307a952, 0x15c0fa53],
    [0x3de4bcbc, 0x31578e92, 0xa184bbe8, 0x95c41ce8],
    [0x3ddbc642, 0xb1a27892, 0xa5f7bde2, 0x18cf0328],
    [0x3dd2c5b0, 0x3142b232, 0x246328e8, 0x18583586],
    [0x3dc9baf2, 0x31aacaf6, 0x25ee1b9c, 0x1743644d],
    [0x3dc0a5f2, 0xb1e039fe, 0xa51b8fc4, 0x992fa040],
    [0x3db78694, 0x312e56b4, 0x2539be4a, 0x98c8c25d],
    [0x3db032c6, 0xb1b6457a, 0x246c77ba, 0x17e27bc9],
    [0x3da70088, 0x310a35ae, 0x24b9fbe6, 0x986946dc],
    [0x3d9dc3ac, 0x31c58db8, 0xa5905652, 0x99b28c4a],
    [0x3d947c1a, 0x30a1db52, 0xa422957c, 0x17cbb449],
    [0x3d8d07de, 0xb1f203ae, 0x258ff30c, 0x194eb6e1],
    [0x3d83acc2, 0xb12671b8, 0xa56cfe4c, 0x19266789],
    [0x3d785186, 0x2d0b1534, 0xa17419b4, 0x94e91153],
    [0x3d657398, 0xb00d47be, 0xa42fc80a, 0x18139060],
    [0x3d564b92, 0xb1747704, 0x24d3ef02, 0x98cddd3a],
    [0x3d434542, 0xb0f7c094, 0x24ee2f66, 0x982c6928],
    [0x3d33fca8, 0xb0f6b426, 0xa4783060, 0x97d894a6],
    [0x3d24a566, 0x2fd36448, 0xa3e1d6a4, 0x95b6e336],
    [0x3d11638e, 0xafc55f16, 0xa3bf383c, 0x94eee1ee],
    [0x3d01eaec, 0x303ce7de, 0xa2ed3e26, 0x16273ac1],
    [0x3ce4c68c, 0x30500c82, 0xa442a0b2, 0x18441e1b],
    [0x3cc598fe, 0xb09ab280, 0x2461d5a4, 0x17db4ded],
    [0x3c9e7522, 0x2f51a95e, 0xa34432d6, 0x97240ace],
    [0x3c7e0546, 0xaff03fc2, 0x22f3e7b6, 0x169d34e0],
    [0x3c3ee23a, 0x307c0854, 0xa3922dae, 0x97d0fa7c],
    [0x3bff0154, 0xafa77cc4, 0x230fc376, 0x1710391e],
    [0x3b7f8056, 0xaf6a77a2, 0x201410d6, 0x142d3699],
    [0x00000000, 0x00000000, 0x00000000, 0x00000000],
];

/// Source: R 4.6.2 `src/nmath/bd0.c:241-355`.
fn ebd0(x: f64, m: f64) -> (f64, f64) {
    const SB: i32 = 10;
    const S: f64 = (1u32 << SB) as f64;
    const N: i32 = 128;

    let mut yl = 0.0f64;
    let mut yh = 0.0f64;

    if x == m {
        return (yh, yl);
    }
    if x == 0.0 {
        return (m, yl);
    }
    if m == 0.0 {
        return (f64::INFINITY, yl);
    }
    if m / x == f64::INFINITY {
        return (m, yl);
    }

    let (r, e) = r_frexp(m / x);

    if M_LN2 * ((-e) as f64) > 1.0 + DBL_MAX / x {
        return (f64::INFINITY, yl);
    }

    let i = ((r - 0.5) * ((2 * N) as f64) + 0.5).floor() as usize;
    let f = (S / (0.5 + (i as f64) / ((2 * N) as f64)) + 0.5).floor();
    let fg = r_ldexp(f, -(e + SB));
    if fg == f64::INFINITY {
        return (fg, yl);
    }

    #[inline(always)]
    fn add1(yh: &mut f64, yl: &mut f64, d: f64) {
        let d1 = (d + 0.5).floor();
        let d2 = d - d1;
        *yh += d1;
        *yl += d2;
    }

    add1(&mut yh, &mut yl, -x * log1pmx((m * fg - x) / x));
    if fg == 1.0 {
        return (yh, yl);
    }
    for (j, &scale_ij) in BD0_SCALE_BITS[i].iter().enumerate() {
        add1(&mut yh, &mut yl, x * (f32::from_bits(scale_ij) as f64));
        add1(
            &mut yh,
            &mut yl,
            -x * (f32::from_bits(BD0_SCALE_BITS[0][j]) as f64) * (e as f64),
        );
        if !yh.is_finite() {
            return (f64::INFINITY, 0.0);
        }
    }

    add1(&mut yh, &mut yl, m);
    add1(&mut yh, &mut yl, -m * fg);
    (yh, yl)
}

/// Source: R 4.6.2 `src/nmath/dpois.c:43-69`.
fn dpois_raw(x: f64, lambda: f64, give_log: bool) -> f64 {
    const X_LRG: f64 = 2.86111748575702815380240589208115399625e+307;

    if lambda == 0.0 {
        return if x == 0.0 {
            r_d_1(give_log)
        } else {
            r_d_0(give_log)
        };
    }
    if !lambda.is_finite() {
        return r_d_0(give_log);
    }
    if x < 0.0 {
        return r_d_0(give_log);
    }
    if x <= lambda * DBL_MIN {
        return r_d_exp(-lambda, give_log);
    }
    if lambda < x * DBL_MIN {
        if !x.is_finite() {
            return r_d_0(give_log);
        }
        return r_d_exp(-lambda + x * lambda.ln() - lgammafn(x + 1.0), give_log);
    }

    let (yh, mut yl) = ebd0(x, lambda);
    yl += stirlerr(x);
    let lrg_x = x >= X_LRG;
    let r = if lrg_x {
        M_SQRT_2PI * x.sqrt()
    } else {
        M_2PI * x
    };
    if give_log {
        -yl - yh - if lrg_x { r.ln() } else { 0.5 * r.ln() }
    } else {
        (-yl).exp() * (-yh).exp() / if lrg_x { r } else { r.sqrt() }
    }
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:282-304`.
fn dpois_wrap(x_plus_1: f64, lambda: f64, give_log: bool) -> f64 {
    if !lambda.is_finite() {
        return r_d_0(give_log);
    }
    if x_plus_1 > 1.0 {
        return dpois_raw(x_plus_1 - 1.0, lambda, give_log);
    }
    if lambda > (x_plus_1 - 1.0).abs() * M_CUTOFF {
        r_d_exp(-lambda - lgammafn(x_plus_1), give_log)
    } else {
        let d = dpois_raw(x_plus_1, lambda, give_log);
        if give_log {
            d + (x_plus_1 / lambda).ln()
        } else {
            d * (x_plus_1 / lambda)
        }
    }
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:309-362`.
fn pgamma_smallx(x: f64, alph: f64, lower_tail: bool, log_p: bool) -> f64 {
    let mut sum = 0.0;
    let mut c = alph;
    let mut n = 0.0;

    loop {
        n += 1.0;
        c *= -x / n;
        let term = c / (alph + n);
        sum += term;
        if term.abs() <= DBL_EPSILON * sum.abs() {
            break;
        }
    }

    if lower_tail {
        let f1 = if log_p { sum.ln_1p() } else { 1.0 + sum };
        let f2 = if alph > 1.0 {
            let f2_raw = dpois_raw(alph, x, log_p);
            if log_p {
                f2_raw + x
            } else {
                f2_raw * x.exp()
            }
        } else if log_p {
            alph * x.ln() - lgamma1p(alph)
        } else {
            x.powf(alph) / lgamma1p(alph).exp()
        };
        if log_p {
            f1 + f2
        } else {
            f1 * f2
        }
    } else {
        let lf2 = alph * x.ln() - lgamma1p(alph);
        if log_p {
            r_log1_exp(sum.ln_1p() + lf2)
        } else {
            let f1m1 = sum;
            let f2m1 = lf2.exp_m1();
            -(f1m1 + f2m1 + f1m1 * f2m1)
        }
    }
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:364-382`.
fn pd_upper_series(x: f64, mut y: f64, log_p: bool) -> f64 {
    let mut term = x / y;
    let mut sum = term;

    loop {
        y += 1.0;
        term *= x / y;
        sum += term;
        if term <= sum * DBL_EPSILON {
            break;
        }
    }

    if log_p {
        sum.ln()
    } else {
        sum
    }
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:388-458`.
fn pd_lower_cf(y: f64, d: f64) -> f64 {
    const MAX_IT: i32 = 200000;

    if y == 0.0 {
        return 0.0;
    }

    let mut f0 = y / d;
    if (y - 1.0).abs() < d.abs() * DBL_EPSILON {
        return f0;
    }

    if f0 > 1.0 {
        f0 = 1.0;
    }
    let mut c2 = y;
    let mut c4 = d;

    let mut a1 = 0.0;
    let mut b1 = 1.0;
    let mut a2 = y;
    let mut b2 = d;

    while b2 > SCALEFACTOR {
        a1 /= SCALEFACTOR;
        b1 /= SCALEFACTOR;
        a2 /= SCALEFACTOR;
        b2 /= SCALEFACTOR;
    }

    let mut i = 0.0;
    let mut of = -1.0;
    let mut f = 0.0;
    while (i as i32) < MAX_IT {
        i += 1.0;
        c2 -= 1.0;
        let mut c3 = i * c2;
        c4 += 2.0;
        a1 = c4 * a2 + c3 * a1;
        b1 = c4 * b2 + c3 * b1;

        i += 1.0;
        c2 -= 1.0;
        c3 = i * c2;
        c4 += 2.0;
        a2 = c4 * a1 + c3 * a2;
        b2 = c4 * b1 + c3 * b2;

        if b2 > SCALEFACTOR {
            a1 /= SCALEFACTOR;
            b1 /= SCALEFACTOR;
            a2 /= SCALEFACTOR;
            b2 /= SCALEFACTOR;
        }

        if b2 != 0.0 {
            f = a2 / b2;
            if (f - of).abs() <= DBL_EPSILON * fmax2(f0, f.abs()) {
                return f;
            }
            of = f;
        }
    }

    f
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:462-502`.
fn pd_lower_series(lambda: f64, mut y: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 0.0;

    while y >= 1.0 && term > sum * DBL_EPSILON {
        term *= y / lambda;
        sum += term;
        y -= 1.0;
    }

    if y != y.floor() {
        let f = pd_lower_cf(y, lambda + 1.0 - y);
        sum += term * f;
    }

    sum
}

/// Source: R 4.6.2 `src/nmath/dnorm.c:34-93`.
fn dnorm4(mut x: f64, mu: f64, sigma: f64, give_log: bool) -> f64 {
    if x.is_nan() || mu.is_nan() || sigma.is_nan() {
        return x + mu + sigma;
    }
    if sigma < 0.0 {
        return f64::NAN;
    }
    if !sigma.is_finite() {
        return r_d_0(give_log);
    }
    if !x.is_finite() && mu == x {
        return f64::NAN;
    }
    if sigma == 0.0 {
        return if x == mu {
            f64::INFINITY
        } else {
            r_d_0(give_log)
        };
    }
    x = (x - mu) / sigma;

    if !x.is_finite() {
        return r_d_0(give_log);
    }

    x = x.abs();
    if x >= 2.0 * DBL_MAX.sqrt() {
        return r_d_0(give_log);
    }
    if give_log {
        return -(M_LN_SQRT_2PI + 0.5 * x * x + sigma.ln());
    }
    if x < 5.0 {
        return M_1_SQRT_2PI * (-0.5 * x * x).exp() / sigma;
    }
    if x > (-2.0 * M_LN2 * ((DBL_MIN_EXP + 1 - DBL_MANT_DIG) as f64)).sqrt() {
        return 0.0;
    }

    let x1 = r_ldexp(r_forceint(r_ldexp(x, 16)), -16);
    let x2 = x - x1;
    M_1_SQRT_2PI / sigma * ((-0.5 * x1 * x1).exp() * ((-0.5 * x2 - x1) * x2).exp())
}

/// Source: R 4.6.2 `src/nmath/pnorm.c:90-286`.
fn pnorm_both(x: f64, i_tail: i32, log_p: bool) -> (f64, f64) {
    const A: [f64; 5] = [
        2.2352520354606839287,
        161.02823106855587881,
        1067.6894854603709582,
        18154.981253343561249,
        0.065682337918207449113,
    ];
    const B: [f64; 4] = [
        47.20258190468824187,
        976.09855173777669322,
        10260.932208618978205,
        45507.789335026729956,
    ];
    const C: [f64; 9] = [
        0.39894151208813466764,
        8.8831497943883759412,
        93.506656132177855979,
        597.27027639480026226,
        2494.5375852903726711,
        6848.1904505362823326,
        11602.651437647350124,
        9842.7148383839780218,
        1.0765576773720192317e-8,
    ];
    const D: [f64; 8] = [
        22.266688044328115691,
        235.38790178262499861,
        1519.377599407554805,
        6485.558298266760755,
        18615.571640885098091,
        34900.952721145977266,
        38912.003286093271411,
        19685.429676859990727,
    ];
    const P: [f64; 6] = [
        0.21589853405795699,
        0.1274011611602473639,
        0.022235277870649807,
        0.001421619193227893466,
        2.9112874951168792e-5,
        0.02307344176494017303,
    ];
    const Q: [f64; 5] = [
        1.28426009614491121,
        0.468238212480865118,
        0.0659881378689285515,
        0.00378239633202758244,
        7.29751555083966205e-5,
    ];

    if x.is_nan() {
        return (x, x);
    }

    let mut cum = 0.0;
    let mut ccum = 0.0;
    let eps = DBL_EPSILON * 0.5;
    let lower = i_tail != 1;
    let upper = i_tail != 0;
    let y = x.abs();

    if y <= 0.67448975 {
        let (xnum, xden) = if y > eps {
            let xsq = x * x;
            let mut xnum = A[4] * xsq;
            let mut xden = xsq;
            for i in 0..3 {
                xnum = (xnum + A[i]) * xsq;
                xden = (xden + B[i]) * xsq;
            }
            (xnum, xden)
        } else {
            (0.0, 0.0)
        };
        let temp = x * (xnum + A[3]) / (xden + B[3]);
        if lower {
            cum = 0.5 + temp;
        }
        if upper {
            ccum = 0.5 - temp;
        }
        if log_p {
            if lower {
                cum = cum.ln();
            }
            if upper {
                ccum = ccum.ln();
            }
        }
    } else if y <= M_SQRT_32 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let temp = (xnum + C[7]) / (xden + D[7]);

        let xsq = r_ldexp(r_ldexp(y, 4).trunc(), -4);
        let del = (y - xsq) * (y + xsq);
        if log_p {
            cum = (-xsq * r_ldexp(xsq, -1)) - r_ldexp(del, -1) + temp.ln();
            if (lower && x > 0.0) || (upper && x <= 0.0) {
                ccum = (-(-xsq * r_ldexp(xsq, -1)).exp() * (-r_ldexp(del, -1)).exp() * temp)
                    .ln_1p();
            }
        } else {
            cum = (-xsq * r_ldexp(xsq, -1)).exp() * (-r_ldexp(del, -1)).exp() * temp;
            ccum = 1.0 - cum;
        }
        if x > 0.0 {
            let t = cum;
            if lower {
                cum = ccum;
            }
            ccum = t;
        }
    } else if (log_p && y < 1e170)
        || (lower && -38.4674 < x && x < 8.2924)
        || (upper && -8.2924 < x && x < 38.4674)
    {
        let xsq = 1.0 / (x * x);
        let mut xnum = P[5] * xsq;
        let mut xden = xsq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * xsq;
            xden = (xden + Q[i]) * xsq;
        }
        let mut temp = xsq * (xnum + P[4]) / (xden + Q[4]);
        temp = (M_1_SQRT_2PI - temp) / y;

        let xsq_d = r_ldexp(r_ldexp(x, 4).trunc(), -4);
        let del = (x - xsq_d) * (x + xsq_d);
        if log_p {
            cum = (-xsq_d * r_ldexp(xsq_d, -1)) - r_ldexp(del, -1) + temp.ln();
            if (lower && x > 0.0) || (upper && x <= 0.0) {
                ccum = (-(-xsq_d * r_ldexp(xsq_d, -1)).exp()
                    * (-r_ldexp(del, -1)).exp()
                    * temp)
                    .ln_1p();
            }
        } else {
            cum = (-xsq_d * r_ldexp(xsq_d, -1)).exp() * (-r_ldexp(del, -1)).exp() * temp;
            ccum = 1.0 - cum;
        }
        if x > 0.0 {
            let t = cum;
            if lower {
                cum = ccum;
            }
            ccum = t;
        }
    } else if x > 0.0 {
        cum = r_d_1(log_p);
        ccum = r_d_0(log_p);
    } else {
        cum = r_d_0(log_p);
        ccum = r_d_1(log_p);
    }

    (cum, ccum)
}

/// Source: R 4.6.2 `src/nmath/pnorm.c:62-87`.
fn pnorm5(mut x: f64, mu: f64, sigma: f64, lower_tail: bool, log_p: bool) -> f64 {
    if x.is_nan() || mu.is_nan() || sigma.is_nan() {
        return x + mu + sigma;
    }
    if !x.is_finite() && mu == x {
        return f64::NAN;
    }
    if sigma <= 0.0 {
        if sigma < 0.0 {
            return f64::NAN;
        }
        return if x < mu {
            r_dt_0(lower_tail, log_p)
        } else {
            r_dt_1(lower_tail, log_p)
        };
    }
    let p = (x - mu) / sigma;
    if !p.is_finite() {
        return if x < mu {
            r_dt_0(lower_tail, log_p)
        } else {
            r_dt_1(lower_tail, log_p)
        };
    }
    x = p;

    let (cum, ccum) = pnorm_both(x, if lower_tail { 0 } else { 1 }, log_p);
    if lower_tail {
        cum
    } else {
        ccum
    }
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:514-548`.
fn dpnorm(mut x: f64, mut lower_tail: bool, lp: f64) -> f64 {
    if x < 0.0 {
        x = -x;
        lower_tail = !lower_tail;
    }

    if x > 10.0 && !lower_tail {
        let mut term = 1.0 / x;
        let mut sum = term;
        let x2 = x * x;
        let mut i = 1.0;

        loop {
            term *= -i / x2;
            sum += term;
            i += 2.0;
            if term.abs() <= DBL_EPSILON * sum {
                break;
            }
        }
        1.0 / sum
    } else {
        let d = dnorm4(x, 0.0, 1.0, false);
        d / lp.exp()
    }
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:556-639`.
fn ppois_asymp(x: f64, lambda: f64, lower_tail: bool, log_p: bool) -> f64 {
    const COEFS_A: [f64; 8] = [
        -1e99,
        2.0 / 3.0,
        -4.0 / 135.0,
        8.0 / 2835.0,
        16.0 / 8505.0,
        -8992.0 / 12629925.0,
        -334144.0 / 492567075.0,
        698752.0 / 1477701225.0,
    ];
    const COEFS_B: [f64; 8] = [
        -1e99,
        1.0 / 12.0,
        1.0 / 288.0,
        -139.0 / 51840.0,
        -571.0 / 2488320.0,
        163879.0 / 209018880.0,
        5246819.0 / 75246796800.0,
        -534703531.0 / 902961561600.0,
    ];

    let dfm = lambda - x;
    let pt_ = -log1pmx(dfm / x);
    let mut s2pt = (2.0 * x * pt_).sqrt();
    if dfm < 0.0 {
        s2pt = -s2pt;
    }

    let mut res12 = 0.0;
    let mut res1_term = x.sqrt();
    let mut res1_ig = res1_term;
    let mut res2_term = s2pt;
    let mut res2_ig = res2_term;
    for i in 1..8 {
        res12 += res1_ig * COEFS_A[i];
        res12 += res2_ig * COEFS_B[i];
        res1_term *= pt_ / (i as f64);
        res2_term *= 2.0 * pt_ / ((2 * i + 1) as f64);
        res1_ig = res1_ig / x + res1_term;
        res2_ig = res2_ig / x + res2_term;
    }

    let mut elfb = x;
    let mut elfb_term = 1.0;
    for b in COEFS_B.iter().skip(1) {
        elfb += elfb_term * *b;
        elfb_term /= x;
    }
    if !lower_tail {
        elfb = -elfb;
    }

    let f = res12 / elfb;
    let np = pnorm5(s2pt, 0.0, 1.0, !lower_tail, log_p);

    if log_p {
        let n_d_over_p = dpnorm(s2pt, !lower_tail, np);
        np + (f * n_d_over_p).ln_1p()
    } else {
        let nd = dnorm4(s2pt, 0.0, 1.0, log_p);
        np + f * nd
    }
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:642-718`.
pub fn pgamma_raw(x: f64, alph: f64, lower_tail: bool, log_p: bool) -> f64 {
    if x <= 0.0 {
        return r_dt_0(lower_tail, log_p);
    }
    if x >= f64::INFINITY {
        return r_dt_1(lower_tail, log_p);
    }

    let res = if x < 1.0 {
        pgamma_smallx(x, alph, lower_tail, log_p)
    } else if x <= alph - 1.0 && x < 0.8 * (alph + 50.0) {
        let sum = pd_upper_series(x, alph, log_p);
        let d = dpois_wrap(alph, x, log_p);
        if !lower_tail {
            if log_p {
                r_log1_exp(d + sum)
            } else {
                1.0 - d * sum
            }
        } else if log_p {
            sum + d
        } else {
            sum * d
        }
    } else if alph - 1.0 < x && alph < 0.8 * (x + 50.0) {
        let d = dpois_wrap(alph, x, log_p);
        let sum = if alph < 1.0 {
            if x * DBL_EPSILON > 1.0 - alph {
                r_d_1(log_p)
            } else {
                let f = pd_lower_cf(alph, x - (alph - 1.0)) * x / alph;
                if log_p {
                    f.ln()
                } else {
                    f
                }
            }
        } else {
            let s = pd_lower_series(x, alph - 1.0);
            if log_p {
                s.ln_1p()
            } else {
                1.0 + s
            }
        };
        if !lower_tail {
            if log_p {
                sum + d
            } else {
                sum * d
            }
        } else if log_p {
            r_log1_exp(d + sum)
        } else {
            1.0 - d * sum
        }
    } else {
        ppois_asymp(alph - 1.0, x, !lower_tail, log_p)
    };

    if !log_p && res < DBL_MIN / DBL_EPSILON {
        pgamma_raw(x, alph, lower_tail, true).exp()
    } else {
        res
    }
}

/// Source: R 4.6.2 `src/nmath/pgamma.c:721-737`.
pub fn pgamma(mut x: f64, alph: f64, scale: f64, lower_tail: bool, log_p: bool) -> f64 {
    if x.is_nan() || alph.is_nan() || scale.is_nan() {
        return x + alph + scale;
    }
    if alph < 0.0 || scale <= 0.0 {
        return f64::NAN;
    }
    x /= scale;
    if x.is_nan() {
        return x;
    }
    if alph == 0.0 {
        return if x <= 0.0 {
            r_dt_0(lower_tail, log_p)
        } else {
            r_dt_1(lower_tail, log_p)
        };
    }
    pgamma_raw(x, alph, lower_tail, log_p)
}

/// Poisson distribution function, matching R 4.6.2 `src/nmath/ppois.c`.
pub fn ppois(mut x: f64, lambda: f64, lower_tail: bool, log_p: bool) -> f64 {
    if x.is_nan() || lambda.is_nan() {
        return x + lambda;
    }
    if lambda < 0.0 {
        return f64::NAN;
    }
    if x < 0.0 {
        return r_dt_0(lower_tail, log_p);
    }
    if lambda == 0.0 {
        return r_dt_1(lower_tail, log_p);
    }
    if !x.is_finite() {
        return r_dt_1(lower_tail, log_p);
    }
    x = (x + 1e-7).floor();

    pgamma(lambda, x + 1.0, 1.0, !lower_tail, log_p)
}

/// Calculate abundance p-value for given `reads` and expected number of reads `e_reads`.
/// Source: `upstream/dada2-1.40.0/src/pval.cpp:44-64`.
pub fn calc_pa(reads: i32, e_reads: f64, prior: bool) -> f64 {
    let n_repeats = (reads - 1) as f64;
    let mut pval = ppois(n_repeats, e_reads, false, false);

    if !prior {
        let mut norm = 1.0 - (-e_reads).exp();
        if norm < TAIL_APPROX_CUTOFF {
            norm = e_reads - 0.5 * e_reads * e_reads;
        }
        pval /= norm;
    }

    pval
}

/// Find abundance p-value for a unique sequence in a cluster (`Bi`).
/// Source: `upstream/dada2-1.40.0/src/pval.cpp:67-89`.
pub fn get_pa(
    reads: usize,
    prior: bool,
    detect_singletons: bool,
    hamming: u32,
    lambda: f64,
    bi_reads: usize,
) -> f64 {
    if (reads == 1 && !prior && !detect_singletons) || hamming == 0 {
        1.0
    } else if lambda == 0.0 {
        0.0
    } else {
        let e_reads = lambda * (bi_reads as f64);
        calc_pa(reads as i32, e_reads, prior || detect_singletons)
    }
}

/// Update abundance p-values and greedy locks for all clusters in `b`.
///
/// Source: `b_p_update` in `upstream/dada2-1.40.0/src/pval.cpp:14-40`.
pub fn b_p_update(b: &mut crate::containers::B, greedy: bool, detect_singletons: bool) {
    for i in 0..b.bi.len() {
        let bi_reads = b.bi[i].reads as usize;
        if b.bi[i].update_e {
            for &raw_idx in &b.bi[i].raw_indices {
                let r = &mut b.raws[raw_idx];
                r.p = get_pa(
                    r.raw.reads as usize,
                    r.raw.prior,
                    detect_singletons,
                    r.comp.hamming,
                    r.comp.lambda,
                    bi_reads,
                );
            }
            b.bi[i].update_e = false;
        }

        if greedy && b.bi[i].check_locks {
            if let Some(center_idx) = b.bi[i].center {
                let center_reads = b.raws[center_idx].raw.reads as f64;
                for &raw_idx in &b.bi[i].raw_indices {
                    let r = &mut b.raws[raw_idx];
                    let e_reads_center = center_reads * r.comp.lambda;
                    if e_reads_center > (r.raw.reads as f64) {
                        r.lock = true;
                    }
                    if raw_idx == center_idx {
                        r.lock = true;
                    }
                }
            }
            b.bi[i].check_locks = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ppois_edge_cases() {
        assert_eq!(ppois(-1.0, 5.0, false, false), 1.0);
        assert_eq!(ppois(0.0, 0.0, false, false), 0.0);
        assert_eq!(ppois(0.0, 0.0, true, false), 1.0);
        assert_eq!(ppois(f64::INFINITY, 5.0, false, false), 0.0);
        assert!(ppois(1.0, -1.0, false, false).is_nan());
        assert!(ppois(f64::NAN, 1.0, false, false).is_nan());
    }

    #[test]
    fn test_calc_pa_tail_approx_and_prior() {
        // When e_reads is very small (< 1e-7), norm uses 2nd-order Taylor approx
        let p_noprior = calc_pa(2, 1e-10, false);
        let p_prior = calc_pa(2, 1e-10, true);
        let expected_norm = 1e-10 - 0.5 * 1e-10 * 1e-10;
        assert_eq!(p_noprior, p_prior / expected_norm);
        assert!((p_noprior - 0.5e-10).abs() < 1e-18);

        // When e_reads == 0.0, ppois(0, 0, false) = 0.0, norm = 0.0 => 0.0/0.0 = NaN
        assert!(calc_pa(1, 0.0, false).is_nan());
        assert_eq!(calc_pa(1, 0.0, true), 0.0);
    }

    #[test]
    fn test_get_pa_branches() {
        // Singleton without prior or detect_singletons -> 1.0
        assert_eq!(get_pa(1, false, false, 2, 1e-4, 1000), 1.0);
        // Singleton with prior -> computed
        let p_singleton_prior = get_pa(1, true, false, 2, 1e-4, 1000);
        assert!(p_singleton_prior > 0.0 && p_singleton_prior < 0.2);
        // Hamming 0 -> 1.0
        assert_eq!(get_pa(50, false, false, 0, 1.0, 1000), 1.0);
        // Lambda 0 -> 0.0
        assert_eq!(get_pa(50, false, false, 2, 0.0, 1000), 0.0);
    }
}
