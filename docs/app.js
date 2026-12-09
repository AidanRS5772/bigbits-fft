/* ============================================================================
   bigbits-fft — Interactive Architecture & API Explorer Script
   Classic non-module JS so docs/index.html works directly via file:// or HTTP.
   All sizing, stages'-order, and balanced-digit formulas mirror src/*.rs.
   ============================================================================ */

(function () {
  "use strict";

  // ==========================================================================
  // Exact Ports of Core Crate Math (src/size.rs, src/transform.rs, src/product.rs)
  // ==========================================================================

  const FFT_ODD_PARTS = [1, 3, 5, 7, 9, 15, 21, 25, 27, 45];

  function trailingZeros(n) {
    if (n <= 0) return 0;
    let z = 0;
    let x = n;
    while (x % 2 === 0) {
      x = Math.floor(x / 2);
      z++;
    }
    return z;
  }

  function fftRadix(n) {
    if (n % 7 === 0) return 7;
    if (n % 5 === 0) return 5;
    if (n % 3 === 0) return 3;
    return 2;
  }

  function sizeParts(size) {
    if (!Number.isInteger(size) || size <= 0) return null;
    const twos = trailingZeros(size);
    const odd = size / Math.pow(2, twos);
    const part = FFT_ODD_PARTS.indexOf(odd);
    return part === -1 ? null : { part, odd, twos, core: Math.pow(2, twos) };
  }

  function findFftSize(min) {
    const target = min <= 0 ? 1 : Math.floor(min);
    let best = Infinity;
    for (const odd of FFT_ODD_PARTS) {
      const need = Math.ceil(target / odd);
      let two = 1;
      while (two < need) two *= 2;
      const size = odd * two;
      if (size < best) best = size;
    }
    return best;
  }

  function findProductDigits(minDigits) {
    return 4 * findFftSize(Math.ceil(minDigits / 4));
  }

  function recombineTwLen(m) {
    const core = Math.pow(2, trailingZeros(m));
    return m === core ? core / 2 : core;
  }

  // Buffer sizes as `size.rs` counts them: lent tables pad each sub-table to 64 bytes
  // (`FFT_TABLE_PAD` = 18 points), and a data buffer of a transform of `SKEW_FROM` points or more
  // has room to start half a 4 KiB page from its tables (`SKEW_POINTS` / `SKEW_WORDS`), smaller
  // ones only to reach a 64-byte boundary (3 points / 7 words).
  const FFT_TABLE_PAD = 18;
  const SKEW_FROM = 1024;
  function fftTablePoints(n) {
    return n <= 1 ? 0 : n - 1 + FFT_TABLE_PAD;
  }
  function leadPoints(n) {
    return n >= SKEW_FROM ? 255 : 3;
  }
  function leadWords(m) {
    return m >= SKEW_FROM ? 511 : 7;
  }

  function productTableWords(digits) {
    if (digits === 0) return 0;
    const m = digits / 2;
    return 2 * (fftTablePoints(m) + 3 + recombineTwLen(m)) + 7;
  }

  function productScratchWords(digits) {
    return digits === 0 ? 0 : 2 * digits + leadWords(digits / 2);
  }

  function extractStages(n) {
    const outer = [];
    let cur = n;
    while (cur > 1 && fftRadix(cur) !== 2) {
      const r = fftRadix(cur);
      outer.push({ radix: r, len: cur, leg: cur / r });
      cur /= r;
    }
    return { outer, core: cur };
  }

  function turnedBits(q, bits) {
    let out = 0;
    let x = q;
    for (let i = 0; i < bits; i++) {
      out = (out << 1) | (x & 1);
      x >>>= 1;
    }
    return out;
  }

  function frequency(n, slot) {
    let curN = n;
    let curSlot = slot;
    let k = 0;
    let step = 1;
    while (curN > 1) {
      const radix = fftRadix(curN);
      curN = Math.floor(curN / radix);
      k += step * Math.floor(curSlot / curN);
      step *= radix;
      curSlot %= curN;
    }
    return k;
  }

  function blockResidues(odd) {
    const res = [];
    for (let d = 0; d < odd; d++) {
      res.push(frequency(odd, d));
    }
    return res;
  }

  function residueBlocks(odd) {
    const res = blockResidues(odd);
    const blk = new Array(odd);
    for (let d = 0; d < odd; d++) blk[res[d]] = d;
    return blk;
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KiB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MiB";
  }

  function fmtNum(n) {
    return Number(n).toLocaleString("en-US");
  }

  // Expose core math for headless verification script if loaded in Node
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      FFT_ODD_PARTS,
      fftRadix,
      sizeParts,
      findFftSize,
      findProductDigits,
      recombineTwLen,
      productTableWords,
      extractStages,
      turnedBits,
      frequency,
      blockResidues,
      residueBlocks,
    };
    return;
  }

  // ==========================================================================
  // 1. Theme, Mobile Menu, Copy Buttons & Scroll Spy
  // ==========================================================================

  function initChrome() {
    const root = document.documentElement;
    let saved = null;
    try {
      saved = localStorage.getItem("bigbits-fft-theme");
    } catch (_) {}
    if (saved === "light" || saved === "dark") {
      root.setAttribute("data-theme", saved);
    }

    function toggleTheme() {
      const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next);
      try {
        localStorage.setItem("bigbits-fft-theme", next);
      } catch (_) {}
    }

    const t1 = document.getElementById("theme-toggle");
    const t2 = document.getElementById("theme-toggle-mobile");
    if (t1) t1.addEventListener("click", toggleTheme);
    if (t2) t2.addEventListener("click", toggleTheme);

    const sidebar = document.getElementById("sidebar");
    const menuBtn = document.getElementById("menu-toggle");
    if (menuBtn && sidebar) {
      menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
      sidebar.querySelectorAll(".nav-link").forEach((link) => {
        link.addEventListener("click", () => sidebar.classList.remove("open"));
      });
    }

    // Copy buttons (delegated)
    document.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".copy-btn");
      if (!btn) return;
      const targetId = btn.getAttribute("data-copy-target");
      const el = targetId ? document.getElementById(targetId) : btn.parentElement.querySelector("code");
      if (!el) return;
      const text = el.textContent || "";
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(() => flashCopy(btn)).catch(() => fallbackCopy(text, btn));
      } else {
        fallbackCopy(text, btn);
      }
    });

    function flashCopy(btn) {
      const prev = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => {
        btn.textContent = prev;
      }, 1400);
    }

    function fallbackCopy(text, btn) {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
        flashCopy(btn);
      } catch (_) {}
      document.body.removeChild(ta);
    }

    // Scroll-spy
    const navLinks = Array.from(document.querySelectorAll(".sidebar-nav .nav-link"));
    const sections = navLinks
      .map((a) => document.querySelector(a.getAttribute("href")))
      .filter(Boolean);

    function updateActiveNav() {
      const y = window.scrollY + 120;
      let current = sections[0];
      for (const sec of sections) {
        if (sec.offsetTop <= y) current = sec;
      }
      if (!current) return;
      navLinks.forEach((a) => {
        a.classList.toggle("active", a.getAttribute("href") === "#" + current.id);
      });
    }

    window.addEventListener("scroll", updateActiveNav, { passive: true });
    updateActiveNav();
  }

  // ==========================================================================
  // 2. Interactive Architecture Map (Public API <-> Internal Systems)
  // ==========================================================================

  const ARCH_DATA = {
    "api-product": {
      title: "Product<'t>",
      badge: "Public API · Level 1",
      file: "src/product.rs",
      section: "#public-api",
      desc: "Big-integer multiplication and squaring: u64 limbs in, carried u64 limbs out. Packs 4 balanced 16-bit digits per limb into half-length Complex buffers, runs DIF -> stages'-order real-FFT recombination -> DIT -> single-pass SIMD round & i128 carry.",
      uses: ["sys-product", "sys-size", "sys-twiddles", "sys-transform", "sys-simd", "api-tuning", "api-error"],
      callChain: [
        "Product::new / new_in -> plan_product -> find_product_digits",
        "mul / sqr -> decompose_packed -> transform::<FftForward>",
        "recombine::<SQR> -> transform::<FftBackward> -> scale_and_accumulate",
      ],
    },
    "api-convolution": {
      title: "Convolution<'t>",
      badge: "Public API · Level 2",
      file: "src/convolution.rs",
      section: "#public-api",
      desc: "Linear or cyclic convolution (and self-convolution via sqr) of Complex (f64) sequences. Never reorders: forward DIF -> SIMD pointwise multiply scaled by 1/n -> backward DIT.",
      uses: ["sys-conv", "sys-size", "sys-twiddles", "sys-transform", "sys-simd", "api-shape", "api-complex", "api-tuning", "api-error"],
      callChain: [
        "Convolution::new / new_in -> plan_shape(Shape)",
        "mul / sqr -> load_complex_padded -> transform::<FftForward>",
        "pointwise_run::<true, SQR>(1/n) -> transform::<FftBackward>",
      ],
    },
    "api-shape": {
      title: "Shape",
      badge: "Public API · Level 2",
      file: "src/size.rs",
      section: "#public-api",
      desc: "Enum selecting Convolution and SpectrumPlan geometry: Shape::Linear { a, b } (a + b - 1 outputs), Shape::Span { len } (arbitrary linear span for batches/middle products), or Shape::Cyclic { n } (exact mod z^n - 1, verified by size_parts).",
      uses: ["api-convolution", "api-spectrum-plan", "sys-size", "api-error"],
      callChain: [
        "Shape::Linear { a, b } -> find_fft_size(a + b - 1)",
        "Shape::Span { len } -> find_fft_size(len)",
        "Shape::Cyclic { n } -> size_parts(n) or FftError::NotASize",
      ],
    },
    "api-spectrum-plan": {
      title: "SpectrumPlan<'t>",
      badge: "Public API · Level 2",
      file: "src/spectrum.rs",
      section: "#public-api",
      desc: "Factory for reusable stages'-order spectra unified around Shape (Linear, Span, Cyclic). Transforms Complex, f64, or i64 inputs once (with fused norm/integrality tracking and zero-padded forward), and inverts approximately (invert / invert_band) or with an exactness proof (invert_exact / invert_i64).",
      uses: ["sys-spectrum", "sys-size", "sys-twiddles", "sys-transform", "api-shape", "api-spectrum", "api-storage", "api-sign", "api-complex", "api-tuning", "api-error"],
      callChain: [
        "SpectrumPlan::new / new_in -> plan_shape(Shape)",
        "forward / forward_real / forward_i64 -> fused norms -> zp transform::<FftForward>",
        "invert_band -> transform::<FftBackward> -> SIMD scale(1/size)",
        "invert_exact / invert_i64 -> early-exit if B >= 1 -> bwd FFT -> SIMD round + check B + d < 1",
      ],
    },
    "api-spectrum": {
      title: "Spectrum<'a>",
      badge: "Public API · Level 2",
      file: "src/spectrum.rs",
      section: "#public-api",
      desc: "Opaque handle to a stages'-order frequency buffer borrowed from SpectrumStorage, tracking reach and dynamic SpectrumError bounds (a1/a2/ainf, e1/e2/einf, exact_int, exact_real) with fused SIMD (sum_sq, max_sq) norm tightening on every mutating operation.",
      uses: ["api-spectrum-plan", "api-storage", "api-sign", "sys-spectrum", "sys-simd"],
      callChain: [
        "add_assign / sub_assign / add_shifted / neg / scale / scale_complex / shift / conj / clear / copy_from",
        "mul_add / mul_sub / mul_add_shifted / sqr_add / sqr_sub / sqr_add_shifted (double-double BETA_W twist roots)",
        "mul_assign / square / mul_conj_assign / mul_conj_add -> fused SIMD pointwise_measured",
        "error_bound() / norm_bound() / reach() / is_zero() / is_exact_int() / is_exact_real() / will_wrap()",
      ],
    },
    "api-storage": {
      title: "SpectrumStorage<'a>",
      badge: "Public API · Sealed Trait",
      file: "src/spectrum.rs",
      section: "#public-api",
      desc: "Sealed trait accepting caller-lent spectrum buffers: &mut [Complex], &mut [Complex; N], or (with std) &mut Vec<Complex> of at least plan.spectrum_len() elements.",
      uses: ["api-spectrum-plan", "api-spectrum", "api-complex"],
      callChain: [
        "storage.points() -> SpectrumPlan::slice_storage(&mut [..size])",
      ],
    },
    "api-sign": {
      title: "Sign",
      badge: "Public API · Level 2",
      file: "src/spectrum.rs",
      section: "#public-api",
      desc: "Two-variant enum (Sign::Plus | Sign::Minus) controlling whether Spectrum::add_shifted, mul_add_shifted, and sqr_add_shifted add or subtract a scaled, shifted term.",
      uses: ["api-spectrum", "sys-spectrum"],
      callChain: [
        "Sign::Plus -> +scale, Sign::Minus -> -scale",
      ],
    },
    "api-complex": {
      title: "Complex",
      badge: "Public API · Primitive",
      file: "src/simd.rs",
      section: "#public-api",
      desc: "#[repr(C)] struct { pub re: f64, pub im: f64 }. ABI-compatible with [f64; 2] and num_complex::Complex<f64>. Used directly by Convolution, SpectrumPlan, and internally by Product via zero-copy cast from &mut [u64].",
      uses: ["api-convolution", "api-spectrum-plan", "api-storage", "sys-simd", "sys-twiddles", "sys-transform"],
      callChain: [
        "#[repr(C)] 16 bytes, align 8 (matches 2x u64 for Product::as_complex_mut)",
      ],
    },
    "api-tuning": {
      title: "Tuning",
      badge: "Public API · Config",
      file: "src/lib.rs & src/preset.rs",
      section: "#tuning-nostd",
      desc: "Copyable, clamped speed-only machine knobs passed to every plan constructor. Exposes leaf_log, prefetch_from, prefetch_ahead, line (plus named()/with_named()), and carries crate-internal twist_run and tile prefetch knobs.",
      uses: ["sys-preset", "sys-transform", "sys-spectrum", "api-product", "api-convolution", "api-spectrum-plan"],
      callChain: [
        "Tuning::default() == Tuning::preset(1) from src/preset.rs",
        "Read by core_even_block, top_pass_8, pass_5/7, add_shifted, bit_reverse",
      ],
    },
    "api-error": {
      title: "FftError",
      badge: "Public API · Error",
      file: "src/size.rs",
      section: "#sizing",
      desc: "#[non_exhaustive] core::error::Error for plan refusal and unproven exactness: TooLarge { len }, NotASize { n }, Imprecise { len_a, len_b }, Unproven { len_a, len_b }, and UnprovenSpectrum { len }.",
      uses: ["sys-size", "api-product", "api-convolution", "api-spectrum-plan", "api-shape"],
      callChain: [
        "Returned by plan constructors, Product::mul / sqr, and SpectrumPlan::invert_exact / invert_i64",
        "Implements Display + core::error::Error in #![no_std]",
      ],
    },
    "sys-product": {
      title: "Real-FFT & Balanced Digits",
      badge: "Domain Kernel",
      file: "src/product.rs",
      section: "#algorithms",
      desc: "SIMD balanced-16-bit limb decomposition (decompose_packed_*), contiguous conjugate-mirror stages'-order real-FFT recombination (recombine_on), and single-pass SIMD magic-bias rounding + isolated i128 carry (scale_and_accumulate_on).",
      uses: ["api-product", "sys-transform", "sys-twiddles", "sys-simd", "sys-size"],
      callChain: [
        "decompose_packed -> transform::<FftForward> -> recombine -> transform::<FftBackward> -> scale_and_accumulate",
      ],
    },
    "sys-conv": {
      title: "Pointwise & Padded Load",
      badge: "Domain Kernel",
      file: "src/convolution.rs",
      section: "#pipelines",
      desc: "SIMD pointwise complex multiply / square with optional 1/n scaling (pointwise_run::<SCALE, SQR>) and zero-padded slice loader (load_complex_padded), shared by Convolution and Spectrum.",
      uses: ["api-convolution", "api-spectrum", "api-spectrum-plan", "sys-transform", "sys-twiddles", "sys-simd"],
      callChain: [
        "pointwise_run::<true, SQR> (Convolution) | pointwise_run::<false, SQR> (Spectrum)",
      ],
    },
    "sys-spectrum": {
      title: "Shifted Twist, Norm Tightening & Exact Invert",
      badge: "Domain Kernel",
      file: "src/spectrum.rs & src/bound.rs",
      section: "#algorithms",
      desc: "SIMD linear, bilinear, square-accumulate, and conjugate kernels with fused blocked (sum_sq, max_sq) norm tightening, bit-doubled compensated double-double twist roots (within BETA_W), and certified invert_exact / invert_i64 rounding.",
      uses: ["api-spectrum-plan", "api-spectrum", "api-sign", "sys-transform", "sys-twiddles", "sys-simd", "sys-size"],
      callChain: [
        "w_n^(d*k) = round(w_run^(d*rev_r(l))) * round(scale * w_core^(d*rev_{t-r}(h)) * w_n^(d*r_b))",
        "SpectrumError tracks (a1, a2, ainf, e1, e2, einf, exact_int, exact_real) with pure-core upward rounding",
      ],
    },
    "sys-size": {
      title: "Size Planner & Const Proofs",
      badge: "Core Subsystem",
      file: "src/size.rs",
      section: "#sizing",
      desc: "Defines FFT_ODD_PARTS (10 smooth odd parts up to 45), find_fft_size, find_product_digits, recombine_tw_len, product_table_words, FftError, and the const _: () exhaustive proof of every *_SLOPE / *_EXTRA bound.",
      uses: ["api-product", "api-convolution", "api-spectrum-plan", "api-shape", "api-error", "sys-product", "sys-spectrum", "sys-twiddles", "sys-transform"],
      callChain: [
        "find_fft_size(min) -> least o * 2^k >= min",
        "const _: () verifies bounds at every valid size and size + 1",
      ],
    },
    "sys-twiddles": {
      title: "Twiddles & RwLock Cache",
      badge: "Core Subsystem",
      file: "src/twiddles.rs",
      section: "#twiddles",
      desc: "Block-anchored (64-entry) SIMD root generator building forward-only tables shared by DIF and DIT. Provides SliceFftTwiddles / ProductLent (zero-heap lent slices) and DYN_FFT_CACHE (std RwLock + 64B AlignedBlock cache).",
      uses: ["api-product", "api-convolution", "api-spectrum-plan", "sys-product", "sys-conv", "sys-spectrum", "sys-transform", "sys-simd", "sys-size"],
      callChain: [
        "with_tables! dispatches lent SliceFftTwiddles vs dyn_fft_table(n)",
        "fill_roots -> 64 exact unit_root + SIMD scale_complex per 64-block",
      ],
    },
    "sys-transform": {
      title: "DIF / DIT Transform Core",
      badge: "Core Subsystem",
      file: "src/transform.rs",
      section: "#transform",
      desc: "In-place transform::<D> engine: outer pass_3 / pass_5 / pass_7 stages over a power-of-two radix-4 (bfly4/pass_4) & fused radix-8 (top_pass_8) core with depth-first leaf_log cache blocking and register-resident narrow_run.",
      uses: ["sys-product", "sys-conv", "sys-spectrum", "sys-twiddles", "sys-simd", "sys-size", "api-tuning"],
      callChain: [
        "FftForward: pass_7/5/3 -> core_block (top_pass_8 / single_layer -> core_even_block -> narrow_run)",
        "FftBackward: exact conjugate transpose in reverse order",
      ],
    },
    "sys-simd": {
      title: "Lanes, Core Math & CPUID",
      badge: "Core Subsystem",
      file: "src/simd.rs",
      section: "#simd",
      desc: "Complex type, pure-core octant-reduced sin_cos_turn & round_ties_even, Lanes trait (Scalar, NEON, Wasm, AVX2, AVX2NoFma, AVX-512), hardware prefetch ahead(), core-only x86 CPUID+XCR0 detector, and by_arch! dispatch macro.",
      uses: ["api-complex", "sys-product", "sys-conv", "sys-spectrum", "sys-transform", "sys-twiddles"],
      callChain: [
        "by_arch! -> compile-time Vector or runtime dispatch_mode() (8/4/3/2/1)",
        "In-lane AVX2 [0,2,1,3] & AVX-512 [0,4,1,5,2,6,3,7] zero-permute loads",
      ],
    },
    "sys-preset": {
      title: "Target Presets",
      badge: "Core Subsystem",
      file: "src/preset.rs",
      section: "#tuning-nostd",
      desc: "Compile-time target Tuning presets: leaf_log=12 & line=128 on AArch64; leaf_log=10 & line=64 on x86-64; prefetch enabled on AArch64/x86-64 and disabled on Wasm/other.",
      uses: ["api-tuning"],
      callChain: [
        "PRESETS -> Tuning::preset(threads) -> Tuning::default()",
      ],
    },
  };

  function initArchMap() {
    const nodes = Array.from(document.querySelectorAll(".arch-node"));
    const inspector = document.getElementById("arch-inspector");
    const resetBtn = document.getElementById("arch-reset");
    let selected = "api-product";

    function render(nodeId) {
      selected = nodeId;
      if (!nodeId) {
        nodes.forEach((n) => n.classList.remove("selected", "related", "dimmed"));
        inspector.innerHTML = `
          <h4>Select a node <span class="pill">Interactive</span></h4>
          <p>Click any of the <strong>10 public API names</strong> in the top band to see which internal subsystems it invokes, or click an <strong>internal subsystem</strong> below to see which public APIs rely on it.</p>
          <ul class="arch-list">
            <li>Level 1: Product &rarr; balanced 16-bit real-FFT</li>
            <li>Level 2: Convolution &amp; SpectrumPlan &rarr; complex DIF/DIT</li>
            <li>Core: size.rs + twiddles.rs + transform.rs + simd.rs</li>
          </ul>
        `;
        return;
      }

      const info = ARCH_DATA[nodeId];
      const relatedSet = new Set(info.uses);
      // Also include reverse connections
      for (const [k, v] of Object.entries(ARCH_DATA)) {
        if (v.uses.includes(nodeId)) relatedSet.add(k);
      }

      nodes.forEach((el) => {
        const id = el.getAttribute("data-node");
        el.classList.remove("selected", "related", "dimmed");
        if (id === nodeId) {
          el.classList.add("selected");
        } else if (relatedSet.has(id)) {
          el.classList.add("related");
        } else {
          el.classList.add("dimmed");
        }
      });

      const chainHtml = info.callChain.map((c) => `<li>${escapeHtml(c)}</li>`).join("");
      inspector.innerHTML = `
        <h4>${escapeHtml(info.title)} <span class="pill cyan">${escapeHtml(info.badge)}</span></h4>
        <div style="font-family:var(--font-mono);font-size:11.5px;color:var(--text-dim);margin-bottom:6px;">Defined in <code>${escapeHtml(info.file)}</code></div>
        <p>${escapeHtml(info.desc)}</p>
        <div style="font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:var(--text-dim);">Execution / Wiring Path</div>
        <ul class="arch-list">${chainHtml}</ul>
        <a href="${info.section}" class="btn primary" style="display:inline-block;text-decoration:none;">Explore deep dive &rarr;</a>
      `;
    }

    nodes.forEach((el) => {
      el.addEventListener("click", () => {
        const id = el.getAttribute("data-node");
        render(selected === id ? null : id);
      });
    });

    if (resetBtn) resetBtn.addEventListener("click", () => render(null));
    render("api-product");

    return { selectNode: render };
  }

  // ==========================================================================
  // 3. Public API Explorer (All 10 Names)
  // ==========================================================================

  const API_TABS = {
    level1: () => `
      <div class="api-grid">
        <div class="api-card full">
          <div class="api-card-head">
            <div>
              <span class="api-name">Product&lt;'t&gt;</span>
              <span class="pill amber" style="margin-left:8px;">Level 1 &middot; src/product.rs</span>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <span class="pill">TABLE_SLOPE = 14</span>
              <span class="pill">SCRATCH_SLOPE = 20</span>
              <span class="pill">u64 limbs</span>
            </div>
          </div>
          <p style="margin:0;color:var(--text-muted);font-size:13.5px;">
            Multiplies or squares arbitrary-precision unsigned integers represented as little-endian <code>&amp;[u64]</code>
            limbs. Internally plans a balanced 16-bit digit length <code>digits = 4 * o * 2<sup>a</sup> &ge; 4 * (len_a + len_b)</code>
            and runs half-length real-FFT packing at <code>m = digits / 2</code> complex points.
          </p>
          <div class="grid-2">
            <div>
              <table class="method-table">
                <thead><tr><th>Method</th><th>Behavior &amp; Internal Wiring</th></tr></thead>
                <tbody>
                  <tr><td><code>Product::new(la, lb, &amp;t)</code></td><td>Returns <code>Product&lt;'static&gt;</code> backed by <code>DYN_FFT_CACHE</code> (<code>std</code>).</td></tr>
                  <tr><td><code>Product::new_in(la, lb, tables, &amp;t)</code></td><td>Builds <code>ProductLent</code> inside caller-lent <code>&amp;'t mut [u64]</code> (0 heap, <code>no_std</code>).</td></tr>
                  <tr><td><code>table_len(la, lb, &amp;t)</code></td><td>Exact <code>u64</code> words for <code>new_in</code>: <code>2 * ((m-1) + recombine_tw_len(m))</code>.</td></tr>
                  <tr><td><code>out_len()</code> / <code>scratch_len()</code></td><td><code>la + lb - 1</code> limbs / <code>2 * digits</code> <code>u64</code> scratch words.</td></tr>
                  <tr><td><code>takes(la, lb)</code></td><td>True if empty or <code>la + lb &le; digits / 4</code> (reusable for shorter operands!).</td></tr>
                  <tr><td><code>mul(a, b, out, scratch) -&gt; u64</code></td><td>2 forward DIFs &rarr; <code>recombine::&lt;false&gt;</code> &rarr; 1 backward DIT &rarr; SIMD carry.</td></tr>
                  <tr><td><code>sqr(a, out, scratch) -&gt; u64</code></td><td>1 forward DIF &rarr; <code>recombine::&lt;true&gt;</code> &rarr; 1 backward DIT &rarr; SIMD carry.</td></tr>
                </tbody>
              </table>
            </div>
            <div class="code-block-wrap">
              <pre><code id="code-product"><span class="kw">use</span> bigbits_fft::{<span class="ty">Product</span>, <span class="ty">Tuning</span>};

<span class="kw">let</span> (a, b) = ([<span class="num">3</span>, <span class="ty">u64</span>::MAX, <span class="num">7</span>], [<span class="ty">u64</span>::MAX, <span class="num">2</span>, <span class="num">5</span>, <span class="ty">u64</span>::MAX]);
<span class="kw">let</span> prod = <span class="ty">Product</span>::<span class="fn">new</span>(a.<span class="fn">len</span>(), b.<span class="fn">len</span>(), &amp;<span class="ty">Tuning</span>::<span class="fn">default</span>())?;
<span class="kw">let mut</span> out = <span class="mac">vec!</span>[<span class="num">0u64</span>; prod.<span class="fn">out_len</span>()];      <span class="cmt">// la + lb - 1 limbs</span>
<span class="kw">let mut</span> scratch = <span class="mac">vec!</span>[<span class="num">0u64</span>; prod.<span class="fn">scratch_len</span>()];

<span class="cmt">// Exact out_len: returns top limb directly</span>
<span class="kw">let</span> top = prod.<span class="fn">mul</span>(&amp;a, &amp;b, &amp;<span class="kw">mut</span> out, &amp;<span class="kw">mut</span> scratch);
<span class="cmt">// Longer out: writes top limb + zeros tail, returns 0</span>
<span class="kw">let mut</span> full = <span class="mac">vec!</span>[<span class="num">0u64</span>; a.<span class="fn">len</span>() + b.<span class="fn">len</span>() + <span class="num">1</span>];
<span class="mac">assert_eq!</span>(prod.<span class="fn">mul</span>(&amp;a, &amp;b, &amp;<span class="kw">mut</span> full, &amp;<span class="kw">mut</span> scratch), <span class="num">0</span>);</code></pre>
              <button class="copy-btn" data-copy-target="code-product">Copy</button>
            </div>
          </div>
        </div>
      </div>
    `,

    "level2-conv": () => `
      <div class="api-grid">
        <div class="api-card">
          <div class="api-card-head">
            <span class="api-name">Shape</span>
            <span class="pill cyan">src/size.rs</span>
          </div>
          <p style="margin:0;color:var(--text-muted);font-size:13.3px;">
            Shared by both <code>Convolution</code> and <code>SpectrumPlan</code>: selects unaliased linear geometry
            (<code>Linear</code> / <code>Span</code>) or wrap-around cyclic geometry modulo <code>z<sup>n</sup> - 1</code>.
          </p>
          <table class="method-table">
            <thead><tr><th>Variant</th><th>Output Length &amp; Transform Size</th></tr></thead>
            <tbody>
              <tr><td><code>Shape::Linear { a, b }</code></td><td><code>a + b - 1</code> outputs (0 if empty); internal size = <code>find_fft_size(a + b - 1)</code>.</td></tr>
              <tr><td><code>Shape::Span { len }</code></td><td><code>len</code> linear outputs (0 if empty); internal size = <code>find_fft_size(len)</code>.</td></tr>
              <tr><td><code>Shape::Cyclic { n }</code></td><td><code>n</code> outputs; <code>n</code> must satisfy <code>size_parts(n)</code> or returns <code>FftError::NotASize</code>.</td></tr>
            </tbody>
          </table>
          <div class="callout" style="margin:4px 0 0;">
            Use <code>Convolution::cyclic_len(min)</code> or <code>SpectrumPlan::cyclic_len(min)</code> to round any
            length up to the least supported cyclic size <code>o &middot; 2<sup>k</sup></code>.
          </div>
        </div>

        <div class="api-card">
          <div class="api-card-head">
            <span class="api-name">Convolution&lt;'t&gt;</span>
            <span class="pill cyan">TABLE_SLOPE = 4 &middot; SCRATCH_SLOPE = 6</span>
          </div>
          <table class="method-table">
            <thead><tr><th>Method</th><th>Internal Behavior</th></tr></thead>
            <tbody>
              <tr><td><code>new / new_in</code></td><td>Cached (<code>'static</code>) or caller-lent <code>SliceFftTwiddles&lt;'t&gt;</code> (<code>size - 1</code> Complex).</td></tr>
              <tr><td><code>len() / scratch_len()</code></td><td>Output points (<code>a+b-1</code> or <code>n</code>) / <code>2 * size</code> Complex scratch.</td></tr>
              <tr><td><code>takes(x, y)</code></td><td>Linear: empty or <code>x + y - 1 &le; len</code>; Cyclic: <code>x &le; n &amp;&amp; y &le; n</code>.</td></tr>
              <tr><td><code>mul / sqr</code></td><td>If <code>len == size</code>, transforms directly in <code>out</code>; else transforms in <code>scratch[..size]</code> and copies prefix.</td></tr>
            </tbody>
          </table>
        </div>

        <div class="api-card full">
          <div class="code-block-wrap">
            <pre><code id="code-conv"><span class="kw">use</span> bigbits_fft::{<span class="ty">Complex</span>, <span class="ty">Convolution</span>, <span class="ty">Shape</span>, <span class="ty">Tuning</span>};

<span class="kw">let</span> x = [<span class="ty">Complex</span>::<span class="fn">new</span>(<span class="num">1.0</span>, <span class="num">0.0</span>), <span class="ty">Complex</span>::<span class="fn">new</span>(<span class="num">2.0</span>, <span class="num">0.0</span>), <span class="ty">Complex</span>::<span class="fn">new</span>(<span class="num">3.0</span>, <span class="num">0.0</span>)];
<span class="kw">let</span> y = [<span class="ty">Complex</span>::<span class="fn">new</span>(<span class="num">4.0</span>, <span class="num">0.0</span>), <span class="ty">Complex</span>::<span class="fn">new</span>(<span class="num">5.0</span>, <span class="num">0.0</span>)];
<span class="kw">let</span> conv = <span class="ty">Convolution</span>::<span class="fn">new</span>(<span class="ty">Shape</span>::Linear { a: x.<span class="fn">len</span>(), b: y.<span class="fn">len</span>() }, &amp;<span class="ty">Tuning</span>::<span class="fn">default</span>())?;
<span class="kw">let mut</span> out = <span class="mac">vec!</span>[<span class="ty">Complex</span>::ZERO; conv.<span class="fn">len</span>()];
<span class="kw">let mut</span> scratch = <span class="mac">vec!</span>[<span class="ty">Complex</span>::ZERO; conv.<span class="fn">scratch_len</span>()];
conv.<span class="fn">mul</span>(&amp;x, &amp;y, &amp;<span class="kw">mut</span> out, &amp;<span class="kw">mut</span> scratch); <span class="cmt">// [4, 13, 22, 15]</span></code></pre>
            <button class="copy-btn" data-copy-target="code-conv">Copy</button>
          </div>
        </div>
      </div>
    `,

    "level2-spec": () => `
      <div class="api-grid">
        <div class="api-card">
          <div class="api-card-head">
            <span class="api-name">SpectrumPlan&lt;'t&gt;</span>
            <span class="pill emerald">TABLE_SLOPE = 4 &middot; SPECTRUM = 4N + 4</span>
          </div>
          <p style="margin:0;color:var(--text-muted);font-size:13.2px;">
            Unified around <code>Shape</code> (<code>Linear</code>, <code>Span</code>, <code>Cyclic</code>). Transform
            operands once into stages'-order spectra with dynamic error bounds, combine linear/bilinear/shifted terms,
            and invert approximately or with an exact integer proof.
          </p>
          <table class="method-table">
            <thead><tr><th>Method</th><th>Internal Action</th></tr></thead>
            <tbody>
              <tr><td><code>new / new_in(shape, ..)</code></td><td>Plans <code>(size, len) = plan_shape(shape)</code>; also <code>cyclic_len</code>, <code>shape</code>, <code>takes</code>.</td></tr>
              <tr><td><code>forward[_real|_i64][_into]</code></td><td>Fused norm/integrality load + zero-padded <code>transform::&lt;FftForward&gt;</code>.</td></tr>
              <tr><td><code>zeroed(storage)</code></td><td>Lazy empty accumulator (<code>reach = 0</code>, zero memory writes).</td></tr>
              <tr><td><code>invert / invert_band</code></td><td>Checks wrap on linear shapes, runs <code>transform::&lt;FftBackward&gt;</code> + SIMD <code>1/size</code> scale.</td></tr>
              <tr><td><code>invert_exact / invert_i64</code></td><td>Certified integer rounding (<code>B &lt; 0.5</code> guaranteed, <code>B + d &lt; 1</code> checked, early exit if <code>B &ge; 1</code>).</td></tr>
            </tbody>
          </table>
        </div>

        <div class="api-card">
          <div class="api-card-head">
            <span class="api-name">Spectrum&lt;'a&gt; &middot; SpectrumStorage &middot; Sign</span>
            <span class="pill emerald">src/spectrum.rs</span>
          </div>
          <table class="method-table">
            <thead><tr><th>Type / Method</th><th>Role</th></tr></thead>
            <tbody>
              <tr><td><code>SpectrumStorage&lt;'a&gt;</code></td><td>Sealed trait for <code>&amp;mut [Complex]</code>, <code>&amp;mut [Complex; N]</code>, <code>&amp;mut Vec&lt;Complex&gt;</code>.</td></tr>
              <tr><td><code>add_assign / sub_assign / add_shifted</code></td><td>Degree-1 linear accumulation (<code>Sign::Plus | Minus</code>), plus <code>neg</code>, <code>scale</code>, <code>scale_complex</code>, <code>shift</code>.</td></tr>
              <tr><td><code>mul_add[_shifted] / mul_sub</code></td><td>Bilinear accumulation with compensated double-double twist roots (<code>&le; BETA_W</code>).</td></tr>
              <tr><td><code>sqr_add[_shifted] / sqr_sub</code></td><td>Single-stream <code>csqr</code> square-accumulate (<code>CSQR_GAMMA = &radic;5 u</code>).</td></tr>
              <tr><td><code>mul_assign / square / mul_conj_* / conj</code></td><td>In-place pointwise ops with fused SIMD <code>(sum_sq, max_sq)</code> tightening; cyclic correlation.</td></tr>
              <tr><td><code>error_bound / norm_bound / clear / copy_from</code></td><td>Tier-1 certified bound <code>B</code>, exactness flags, and zero-FFT lifecycle reuse.</td></tr>
            </tbody>
          </table>
        </div>

        <div class="api-card full">
          <div class="code-block-wrap">
            <pre><code id="code-spec"><span class="kw">use</span> bigbits_fft::{<span class="ty">Complex</span>, <span class="ty">Shape</span>, <span class="ty">Sign</span>, <span class="ty">SpectrumPlan</span>, <span class="ty">Tuning</span>};

<span class="kw">let</span> plan = <span class="ty">SpectrumPlan</span>::<span class="fn">new</span>(<span class="ty">Shape</span>::Span { len: <span class="num">4</span> }, &amp;<span class="ty">Tuning</span>::<span class="fn">default</span>())?;
<span class="kw">let</span> w = plan.<span class="fn">spectrum_len</span>();
<span class="kw">let mut</span> store = <span class="mac">vec!</span>[<span class="ty">Complex</span>::ZERO; <span class="num">3</span> * w];
<span class="kw">let</span> (xs, rest) = store.<span class="fn">split_at_mut</span>(w);
<span class="kw">let</span> (ys, acc) = rest.<span class="fn">split_at_mut</span>(w);
<span class="kw">let</span> (sx, sy) = (plan.<span class="fn">forward</span>(&amp;x, xs), plan.<span class="fn">forward</span>(&amp;y, ys));
<span class="kw">let mut</span> sum = plan.<span class="fn">zeroed</span>(acc);
sum.<span class="fn">mul_add</span>(&amp;sx, &amp;sy);                         <span class="cmt">// + x * y</span>
sum.<span class="fn">sqr_add_shifted</span>(&amp;sy, <span class="num">1</span>, <span class="num">2.0</span>, <span class="ty">Sign</span>::Minus); <span class="cmt">// - 2 * z * y^2</span>
<span class="mac">assert!</span>(sum.<span class="fn">error_bound</span>() &lt; <span class="num">1e-12</span>);
<span class="kw">let mut</span> out = [<span class="num">0i64</span>; <span class="num">4</span>];
plan.<span class="fn">invert_i64</span>(sum, &amp;<span class="kw">mut</span> out)?;               <span class="cmt">// exact [3, -8, -40, -32]</span></code></pre>
            <button class="copy-btn" data-copy-target="code-spec">Copy</button>
          </div>
        </div>
      </div>
    `,

    shared: () => `
      <div class="api-grid">
        <div class="api-card">
          <div class="api-card-head">
            <span class="api-name">Complex</span>
            <span class="pill violet">src/simd.rs &middot; #[repr(C)]</span>
          </div>
          <p style="margin:0;color:var(--text-muted);font-size:13.2px;">
            Two consecutive <code>f64</code> fields (<code>pub re: f64, pub im: f64</code>), 16 bytes, alignment 8.
            Provides <code>ZERO</code>, <code>ONE</code>, <code>new</code>, <code>conj</code>, <code>scale</code>,
            <code>norm_sqr</code>, and full operator traits (<code>+</code>, <code>-</code>, <code>*</code>, unary <code>-</code>,
            <code>+=</code>, <code>-=</code>, <code>*=</code>).
          </p>
        </div>

        <div class="api-card">
          <div class="api-card-head">
            <span class="api-name">FftError</span>
            <span class="pill rose">src/size.rs &middot; #[non_exhaustive]</span>
          </div>
          <p style="margin:0;color:var(--text-muted);font-size:13.2px;">
            Implements <code>Copy</code>, <code>Eq</code>, <code>Display</code>, and <code>core::error::Error</code>
            (works in <code>#![no_std]</code>):
          </p>
          <ul class="arch-list" style="margin:0;">
            <li>FftError::TooLarge { len } &mdash; exceeds usize addressing</li>
            <li>FftError::NotASize { n } &mdash; cyclic n not of form o * 2^k</li>
            <li>FftError::Imprecise { len_a, len_b } &mdash; Product past checked precision bound</li>
            <li>FftError::Unproven { len_a, len_b } &mdash; Product per-call check could not prove exact</li>
            <li>FftError::UnprovenSpectrum { len } &mdash; exact spectrum inversion unproven or non-integer</li>
          </ul>
        </div>

        <div class="api-card full">
          <div class="api-card-head">
            <span class="api-name">Tuning</span>
            <span class="pill blue">src/lib.rs &amp; src/preset.rs</span>
          </div>
          <p style="margin:0;color:var(--text-muted);font-size:13.3px;">
            Generated by the internal <code>tuning!</code> macro so every public field gets a <code>const fn</code>
            getter, a clamping <code>with_*</code> setter, reflection via <code>Tuning::NAMES</code> /
            <code>named()</code> / <code>with_named()</code>, and a <code>Debug</code> impl that prints valid Rust
            constructor syntax (e.g. <code>Tuning::preset(1).with_leaf_log(11)</code>).
          </p>
        </div>
      </div>
    `,
  };

  function initApiExplorer() {
    const tabBtns = Array.from(document.querySelectorAll("#api-tabs .tab-btn"));
    const host = document.getElementById("api-tab-content");

    function showTab(key) {
      tabBtns.forEach((b) => b.classList.toggle("active", b.getAttribute("data-api-tab") === key));
      host.innerHTML = API_TABS[key]();
    }

    tabBtns.forEach((b) => b.addEventListener("click", () => showTab(b.getAttribute("data-api-tab"))));
    showTab("level1");
    return { showTab };
  }

  // ==========================================================================
  // 4. End-to-End API Execution Tracer
  // ==========================================================================

  const PIPELINES = {
    "product-mul": [
      {
        title: "Plan & Validate",
        fn: "Product::new / new_in",
        file: "src/product.rs + src/size.rs",
        summary: "Computes digits = find_product_digits(4 * (len_a + len_b)) so m = digits / 2 is even. Validates out/scratch lengths and either references DYN_FFT_CACHE or builds ProductLent in caller-lent tables.",
        math: "digits = 4 * o * 2^a   |   m = digits / 2 Complex slots",
        buffers: [
          { name: "tables (if new_in)", access: "W", desc: "Writes (m - 1) complex twiddles + recombine_tw_len(m) roots" },
          { name: "a, b, out, scratch", access: "R", desc: "Validated: takes(a.len(), b.len()), scratch >= 2*digits u64" },
        ],
      },
      {
        title: "Trim & Balance A",
        fn: "trim + decompose_packed(a, za)",
        file: "src/product.rs",
        summary: "Strips trailing zero limbs. Splits scratch[..2*digits] as two Complex halves (za[m], zb_buf[m]) via as_complex_mut. Decomposes each u64 limb of A into 4 signed balanced 16-bit digits [-2^15, 2^15) using SIMD (AVX-512 / AVX2 / NEON / Wasm) and packs even/odd digits into (re, im) of za. Keeps highest nonzero digit unsigned.",
        math: "limb -> (d0 + i*d1), (d2 + i*d3) in za[0..2*a.len()], zero-padded to m",
        buffers: [
          { name: "a: &[u64]", access: "R", desc: "Read once linearly; highest nonzero digit kept unsigned" },
          { name: "scratch -> za[..m]", access: "W", desc: "First half of scratch reinterpreted as &mut [Complex]" },
        ],
      },
      {
        title: "Forward DIF (A & B)",
        fn: "transform::<FftForward>(za) + (zb_buf)",
        file: "src/transform.rs",
        summary: "Runs in-place DIF FFT on za, then decomposes B into zb_buf and runs forward DIF on zb_buf. Outer odd stages (7->5->3) run first, then the power-of-two core (fused top_pass_8 or single_layer -> depth-first pass_4 -> narrow_run). Both spectra stay in stages' order — zero bit-reversal!",
        math: "Za = DIF_m(za),  Zb = DIF_m(zb)  in stages' order",
        buffers: [
          { name: "za[..m] & zb_buf[..m]", access: "RW", desc: "In-place DIF transform; zero extra allocation" },
          { name: "tw (Complex tables)", access: "R", desc: "Shared forward root table (cached or lent)" },
        ],
      },
      {
        title: "Real-FFT Recombine",
        fn: "recombine::<false>(za, zb_buf, rec_tw, roots)",
        file: "src/product.rs",
        summary: "Separates packed even/odd transforms Ea, Oa and Eb, Ob directly in stages' order by reading conjugate mirror pairs with load_complex + load_complex_rev across symmetric residue blocks, computes 4*Zc = 4*(Ec + i*Oc), and writes both forward & mirror outputs back into za!",
        math: "Ec = Ea*Eb + Oa*Ob*w_m^k,  Oc = Ea*Ob + Oa*Eb  (scaled x4)",
        buffers: [
          { name: "za[..m]", access: "RW", desc: "Read forward & reverse mirror; overwritten with 4*Zc" },
          { name: "zb_buf[..m] + rec_tw", access: "R", desc: "Read mirror pairs + bit-reversed recombine roots" },
        ],
      },
      {
        title: "Backward DIT",
        fn: "transform::<FftBackward>(za)",
        file: "src/transform.rs",
        summary: "Runs the exact conjugate transpose (DIT with cmul_conj on the same forward twiddle table): power-of-two core bottom-up, then outer odd stages reversed (3->5->7). Because Backward is DIF's transpose, za returns to natural order with value 4*m * (exact 16-bit digit convolution)!",
        math: "za[j] = 4*m * (c_{2j} + i * c_{2j+1})  in natural order",
        buffers: [
          { name: "za[..m]", access: "RW", desc: "In-place inverse DIT; natural order restored automatically" },
          { name: "tw (Complex tables)", access: "R", desc: "Same table via cmul_conj — no inverse table needed" },
        ],
      },
      {
        title: "SIMD Round & i128 Carry",
        fn: "scale_and_accumulate(za, 4*m, limbs)",
        file: "src/product.rs",
        summary: "Single pass over za: multiplies by 1/(4m) and adds ROUND_MAGIC = 3*2^51 via vector fmadd for exact IEEE-754 round-ties-even, extracts 4 signed i64 digits, assembles limb_value in i128 outside the carry chain, propagates carry into out, and returns (or writes) the top limb!",
        math: "total = carry + (d0 + d1<<16 + d2<<32 + d3<<48); out[i] = total as u64; carry = total >> 64",
        buffers: [
          { name: "za[..m]", access: "R", desc: "Read linearly as *const f64 in SIMD chunks" },
          { name: "out: &mut [u64]", access: "W", desc: "Written with exact carried limbs (+ trailing zeros if longer)" },
        ],
      },
    ],

    "product-sqr": [
      {
        title: "Plan & Decompose A",
        fn: "decompose_packed(a, za)",
        file: "src/product.rs",
        summary: "Same balanced 16-bit decomposition into za[..m], but zb_buf is never populated at all! Only one input slice is read and converted.",
        math: "a -> balanced signed 16-bit digits packed in za[..m]",
        buffers: [
          { name: "a: &[u64]", access: "R", desc: "Single operand read once" },
          { name: "za[..m]", access: "W", desc: "Packed Complex input (zb_buf untouched)" },
        ],
      },
      {
        title: "Single Forward DIF",
        fn: "transform::<FftForward>(za)",
        file: "src/transform.rs",
        summary: "Cuts forward FFT work in half compared to mul: only one forward transform of length m runs.",
        math: "Za = DIF_m(za)  (50% fewer forward transforms)",
        buffers: [
          { name: "za[..m]", access: "RW", desc: "In-place DIF into stages' order" },
        ],
      },
      {
        title: "Specialized Square Recombine",
        fn: "recombine::<true>(za, &[], rec_tw, roots)",
        file: "src/product.rs",
        summary: "Const-generic SQR = true skips loading zb completely and uses csqr(ea), csqr(oa), and eo + eo instead of 4 general complex multiplies — cutting both memory traffic and FP ops.",
        math: "Ec = Ea^2 + Oa^2 * w_m^k,   Oc = 2 * Ea * Oa",
        buffers: [
          { name: "za[..m]", access: "RW", desc: "Self-mirror pairs loaded & overwritten in place" },
          { name: "rec_tw + exact_roots", access: "R", desc: "Bit-reversed recombine roots & block anchors" },
        ],
      },
      {
        title: "Backward DIT + SIMD Carry",
        fn: "transform::<FftBackward> + scale_and_accumulate",
        file: "src/transform.rs + src/product.rs",
        summary: "Identical backward DIT + single-pass magic-bias rounding and i128 carry pass into out, yielding bit-exact a^2 limbs.",
        math: "out + top_limb = a * a  (exact)",
        buffers: [
          { name: "za[..m]", access: "RW", desc: "In-place DIT, then streamed for rounding" },
          { name: "out: &mut [u64]", access: "W", desc: "Final carried product limbs" },
        ],
      },
    ],

    "conv-linear": [
      {
        title: "Plan Shape",
        fn: "plan_shape(Shape::Linear | Cyclic)",
        file: "src/convolution.rs",
        summary: "Linear { a, b } sets len = a + b - 1 and size = find_fft_size(len). Cyclic { n } verifies size_parts(n) and sets len = size = n. Chooses direct-in-out path when len == size, or scratch-buffered path when len < size.",
        math: "size = o * 2^k >= len   |   scratch_len = 2 * size Complex",
        buffers: [
          { name: "tables (if new_in)", access: "W", desc: "size - 1 Complex entries in SliceFftTwiddles" },
        ],
      },
      {
        title: "Zero-Pad & Forward DIF",
        fn: "load_complex_padded + transform::<FftForward>",
        file: "src/convolution.rs + src/transform.rs",
        summary: "Copies x into buf_a (or directly into out when len == size), zero-pads to size, and runs forward DIF. For mul (not sqr), copies y into scratch[..size], zero-pads, and runs forward DIF.",
        math: "X = DIF_size(pad(x)),   Y = DIF_size(pad(y))",
        buffers: [
          { name: "buf_a (out or scratch[..size])", access: "RW", desc: "Zero-padded x -> stages'-order spectrum X" },
          { name: "buf_b (scratch second half)", access: "RW", desc: "Zero-padded y -> stages'-order spectrum Y (skipped in sqr)" },
        ],
      },
      {
        title: "Scaled Pointwise Multiply",
        fn: "pointwise_run::<true, SQR>(res, s, 1.0 / size)",
        file: "src/convolution.rs",
        summary: "Fuses the 1/n inverse normalization directly into the SIMD pointwise spectrum multiply (or csqr for sqr), avoiding an extra pass over memory after the inverse transform!",
        math: "Z[k] = (X[k] * Y[k]) * (1 / size)  for all stages'-order slots k",
        buffers: [
          { name: "buf_a", access: "RW", desc: "Overwritten with scaled pointwise product" },
          { name: "buf_b", access: "R", desc: "Streamed once in V::N complex chunks" },
        ],
      },
      {
        title: "Backward DIT (& Prefix Copy)",
        fn: "transform::<FftBackward>(buf_a)",
        file: "src/transform.rs + src/convolution.rs",
        summary: "Runs unscaled backward DIT (already pre-scaled by 1/size!). If len == size (e.g. Cyclic), out is already done with zero copy. If linear len < size, copies buf_a[..len] into out.",
        math: "out[k] = sum_{i+j=k} x[i] * y[j]  (or mod n for Cyclic)",
        buffers: [
          { name: "buf_a", access: "RW", desc: "In-place inverse DIT returns natural order" },
          { name: "out: &mut [Complex]", access: "W", desc: "Final convolution coefficients" },
        ],
      },
    ],

    "spectrum-batch": [
      {
        title: "Transform Shared Operands Once",
        fn: "plan.forward[_real|_i64](&x, xs)",
        file: "src/spectrum.rs",
        summary: "Plans SpectrumPlan::new(Shape::Span | Linear | Cyclic, &t), fuses exact norm/integrality loading with zero-padded transform::<FftForward>, and initializes SpectrumError (a1/a2/ainf, e1/e2/einf) and reach = x.len().",
        math: "sx = DIF_size(x) [a2 = ||x||_2, e2 = rho_f ||x||_2, einf = rho_b ||x||_1]",
        buffers: [
          { name: "xs, ys: SpectrumStorage", access: "W", desc: "Aligned 64B slice of size Complex values; reusable across unlimited terms" },
        ],
      },
      {
        title: "Lazy Zeroed Accumulator",
        fn: "let mut sum = plan.zeroed(acc)",
        file: "src/spectrum.rs",
        summary: "Creates a Spectrum with reach = 0 and SpectrumError::ZERO without touching a single byte of acc; clear() resets an existing spectrum just as cheaply. First accumulation uses const FRESH = true to overwrite directly.",
        math: "sum.reach = 0  =>  is_zero() == true  (zero memory writes)",
        buffers: [
          { name: "acc: SpectrumStorage", access: "R", desc: "Untouched until first accumulation (add_shifted / mul_add / sqr_add)" },
        ],
      },
      {
        title: "Linear, Bilinear, Shifted & Square Sums",
        fn: "add_shifted / mul_add[_shifted] / sqr_add[_shifted] / mul_assign / square",
        file: "src/spectrum.rs & src/bound.rs",
        summary: "Shifted terms factor phases via bit-doubled compensated double-double roots (within BETA_W, bit-identical across backends). Every mutating kernel fuses blocked SIMD (sum_sq, max_sq) reductions to tighten SpectrumError across chained products and cancellation.",
        math: "acc[slot] +/-= scale * term * (t_run_dd[l] * base_dd_{b,h})  |  ||Z||_p <= ||Z~||_p + ||E||_p",
        buffers: [
          { name: "acc (sum.points)", access: "RW", desc: "Overwritten when FRESH=true, FMA-accumulated after with fused norm tightening" },
          { name: "stack t_run[<=1024]", access: "RW", desc: "L1-resident stack buffer filled by root_dd doubling; zero heap" },
        ],
      },
      {
        title: "Invert Approximate or Certified Exact",
        fn: "invert[_band] -> ()  |  invert[_band]_exact / _i64 -> Result",
        file: "src/spectrum.rs",
        summary: "Linear/Span plans assert from + len >= reach; Cyclic plans wrap mod n freely. Exact methods early-exit with FftError::UnprovenSpectrum before backward FFT if B >= 1 or non-integer, guarantee exact rounding for B < 0.5, and certify fl(B + d) < 1 via SIMD rounding-distance check for 0.5 <= B < 1.",
        math: "B = (1 + sigma)(e1 + rho_b * t1) + sigma * a1  |  exact iff B < 0.5 or fl(B + d) < 1",
        buffers: [
          { name: "sum.points", access: "RW", desc: "Consumed by value (in-place DIT); use copy_from to keep a copy" },
          { name: "out / band", access: "W", desc: "Complex or i64 coefficients [from..from+len)" },
        ],
      },
    ],
  };

  function initPipelines() {
    const tabs = Array.from(document.querySelectorAll("#pipeline-tabs .tab-btn"));
    const track = document.getElementById("pipeline-track");
    const detail = document.getElementById("pipeline-detail");
    const prevBtn = document.getElementById("pipe-prev");
    const nextBtn = document.getElementById("pipe-next");

    let curPipe = "product-mul";
    let curStep = 0;

    function render() {
      const steps = PIPELINES[curPipe];
      if (curStep >= steps.length) curStep = 0;
      tabs.forEach((b) => b.classList.toggle("active", b.getAttribute("data-pipe") === curPipe));

      track.innerHTML = steps
        .map(
          (s, i) => `
          <button class="pipe-step ${i === curStep ? "active" : ""}" data-step="${i}">
            <div class="pipe-num">Step ${i + 1} / ${steps.length}</div>
            <div class="pipe-name">${escapeHtml(s.title)}</div>
            <div class="pipe-fn">${escapeHtml(s.fn)}</div>
          </button>`
        )
        .join("");

      track.querySelectorAll(".pipe-step").forEach((btn) => {
        btn.addEventListener("click", () => {
          curStep = Number(btn.getAttribute("data-step"));
          render();
        });
      });

      const s = steps[curStep];
      const bufHtml = s.buffers
        .map((b) => {
          const cls = b.access === "R" ? "access-r" : b.access === "W" ? "access-w" : "access-rw";
          const lbl = b.access === "R" ? "READ" : b.access === "W" ? "WRITE" : "READ / WRITE";
          return `
            <div class="buffer-chip">
              <div class="buffer-chip-head">
                <span>${escapeHtml(b.name)}</span>
                <span class="${cls}">${lbl}</span>
              </div>
              <div style="color:var(--text-muted);font-size:12px;">${escapeHtml(b.desc)}</div>
            </div>`;
        })
        .join("");

      detail.innerHTML = `
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
            <span class="pill cyan">Step ${curStep + 1}: ${escapeHtml(s.title)}</span>
            <span class="pill">${escapeHtml(s.file)}</span>
          </div>
          <div style="font-family:var(--font-mono);font-size:14px;font-weight:700;margin-bottom:8px;">${escapeHtml(s.fn)}</div>
          <p style="margin:0 0 12px;color:var(--text-muted);font-size:13.5px;">${escapeHtml(s.summary)}</p>
          <pre><code>${escapeHtml(s.math)}</code></pre>
        </div>
        <div>
          <div style="font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:var(--text-dim);margin-bottom:8px;">Memory &amp; Buffer Activity</div>
          <div class="buffer-chip-grid">${bufHtml}</div>
        </div>
      `;

      prevBtn.disabled = curStep === 0;
      nextBtn.disabled = curStep === steps.length - 1;
    }

    tabs.forEach((b) =>
      b.addEventListener("click", () => {
        curPipe = b.getAttribute("data-pipe");
        curStep = 0;
        render();
      })
    );
    prevBtn.addEventListener("click", () => {
      if (curStep > 0) {
        curStep--;
        render();
      }
    });
    nextBtn.addEventListener("click", () => {
      if (curStep < PIPELINES[curPipe].length - 1) {
        curStep++;
        render();
      }
    });

    render();
  }

  // ==========================================================================
  // 5. Interactive Plan, Stage Factorization & Buffer Calculator
  // ==========================================================================

  function initCalculator() {
    const modeTabs = Array.from(document.querySelectorAll("#calc-mode-tabs .tab-btn"));
    const inputA = document.getElementById("calc-input-a");
    const sliderA = document.getElementById("calc-slider-a");
    const inputB = document.getElementById("calc-input-b");
    const sliderB = document.getElementById("calc-slider-b");
    const fieldB = document.getElementById("calc-field-b");
    const labelA = document.getElementById("calc-label-a");
    const labelB = document.getElementById("calc-label-b");
    const valA = document.getElementById("calc-val-a");
    const valB = document.getElementById("calc-val-b");
    const archSel = document.getElementById("calc-arch");
    const summaryEl = document.getElementById("calc-summary");
    const stagesEl = document.getElementById("calc-stages");
    const barsEl = document.getElementById("calc-bounds-bars");
    const reuseEl = document.getElementById("calc-reuse-box");

    let mode = "product";

    const ARCH_PROPS = {
      neon: { lanes: 2, topRadix8: true, topRadix8Reach: 4, leafLog: 12, label: "NEON (2)" },
      avx2: { lanes: 4, topRadix8: false, leafLog: 10, label: "AVX2+FMA (4)" },
      avx512: { lanes: 8, topRadix8: true, topRadix8Reach: 0, leafLog: 10, label: "AVX-512F (8)" },
      wasm: { lanes: 2, topRadix8: false, leafLog: 10, label: "Wasm simd128 (2)" },
      scalar: { lanes: 1, topRadix8: false, leafLog: 10, label: "Scalar (1)" },
    };

    function buildCorePills(core, arch) {
      const pills = [];
      if (core <= 1) {
        pills.push({ cls: "rad4", text: "Core: 1 (trivial)" });
        return pills;
      }
      if (core === 2) {
        pills.push({ cls: "rad2", text: "Core: 2-pt butterfly" });
        return pills;
      }
      const twos = trailingZeros(core);
      const oddLog = twos % 2 === 1;
      const effLeafLog = Math.max(4, arch.leafLog & ~1);
      const minQ = arch.lanes <= 4 ? 4 : 16;
      const half = core / 2;
      const fusedRadix8 =
        oddLog &&
        arch.topRadix8 &&
        core / 8 >= minQ &&
        trailingZeros(half) <= effLeafLog + (arch.topRadix8Reach || 0);

      let evenCore = oddLog ? half : core;
      let topDone = false;

      if (fusedRadix8) {
        pills.push({ cls: "fused", text: `top_pass_8 (fused r2+r4, q=${core / 8})` });
        topDone = true;
      } else if (oddLog) {
        pills.push({ cls: "rad2", text: `top_rad2 (h=${half})` });
      }

      if (arch.lanes === 1) {
        const r4Count = Math.max(0, trailingZeros(evenCore) / 2 - 1);
        if (r4Count > 0) pills.push({ cls: "rad4", text: `pass_4 × ${r4Count} (scalar)` });
        if (evenCore >= 4) pills.push({ cls: "narrow", text: "unit_pass_4_scalar" });
      } else if (evenCore < 2 * arch.lanes) {
        pills.push({ cls: "narrow", text: `scalar / narrow_tail (core=${evenCore})` });
      } else {
        const evenLog = trailingZeros(evenCore);
        const dfNote = evenLog > effLeafLog ? `, depth-first @ 2^${effLeafLog}` : "";
        let q = topDone ? evenCore / 16 : evenCore / 4;
        let pass4Count = 0;
        while (q >= minQ) {
          pass4Count++;
          q /= 4;
        }
        if (pass4Count > 0) {
          const fastNote = arch === ARCH_PROPS.avx2 ? " [quad_fast AoS]" : arch === ARCH_PROPS.neon ? " [quad_fast FCMLA]" : "";
          pills.push({ cls: "rad4", text: `pass_4 × ${pass4Count}${fastNote}${dfNote}` });
        }
        const narrowLabel =
          minQ === 4 && (arch === ARCH_PROPS.neon || arch === ARCH_PROPS.wasm || arch === ARCH_PROPS.avx2)
            ? "narrow_radix4 (zero-mul)"
            : `narrow_run (TOP=${minQ / 2})`;
        pills.push({ cls: "narrow", text: narrowLabel });
      }
      return pills;
    }

    function update() {
      const a = Math.max(0, Math.min(1000000, parseInt(inputA.value, 10) || 0));
      const b = Math.max(0, Math.min(1000000, parseInt(inputB.value, 10) || 0));
      valA.textContent = fmtNum(a);
      valB.textContent = fmtNum(b);
      const arch = ARCH_PROPS[archSel.value] || ARCH_PROPS.neon;

      const twoInputs = mode === "product" || mode === "conv-linear";
      fieldB.style.display = twoInputs ? "flex" : "none";
      if (mode === "product") {
        labelA.textContent = "len_a (u64 limbs)";
        labelB.textContent = "len_b (u64 limbs)";
      } else if (mode === "conv-linear") {
        labelA.textContent = "a (Complex points)";
        labelB.textContent = "b (Complex points)";
      } else if (mode === "conv-cyclic") {
        labelA.textContent = "n (cyclic length)";
      } else {
        labelA.textContent = "min_len (coefficients)";
      }

      let transformN = 0;
      let summaryCards = [];
      let boundBars = [];
      let reuseHtml = "";
      let cyclicInvalid = false;

      if (mode === "product") {
        const empty = a === 0 || b === 0;
        const sum = a + b;
        const digits = empty ? 0 : findProductDigits(4 * sum);
        const m = digits / 2;
        transformN = m;
        const outLen = empty ? 0 : sum - 1;
        const tableWords = productTableWords(digits);
        const scratchWords = productScratchWords(digits);
        const nMax = Math.max(a, b);
        const tableBound = 14 * nMax + 49;
        const scratchBound = 20 * nMax + 511;
        const pow2Digits = empty ? 0 : Math.pow(2, Math.ceil(Math.log2(Math.max(4, 4 * sum))));
        const savedPct = pow2Digits > 0 ? Math.max(0, (1 - digits / pow2Digits) * 100) : 0;

        summaryCards = [
          { k: "16-bit Digits / Packed m", v: empty ? "0" : `${fmtNum(digits)} / ${fmtNum(m)}`, sub: empty ? "Empty product" : `m = ${sizeParts(m).odd} × 2^${sizeParts(m).twos} Complex` },
          { k: "out_len()", v: `${fmtNum(outLen)} u64`, sub: formatBytes(outLen * 8) + " (+ top limb)" },
          { k: "table_len() [new_in]", v: `${fmtNum(tableWords)} u64`, sub: formatBytes(tableWords * 8) + ` (rec: ${empty ? 0 : recombineTwLen(m)} C)` },
          { k: "scratch_len()", v: `${fmtNum(scratchWords)} u64`, sub: formatBytes(scratchWords * 8) + ` (za + zb_buf + ${empty ? 0 : leadWords(m)} lead)` },
        ];

        boundBars = [
          { label: `tables: ${fmtNum(tableWords)} / ${fmtNum(tableBound)} u64 (14 * N + 49)`, used: tableWords, max: Math.max(1, tableBound), cls: "amber" },
          { label: `scratch: ${fmtNum(scratchWords)} / ${fmtNum(scratchBound)} u64 (20 * N + 511)`, used: scratchWords, max: Math.max(1, scratchBound), cls: "cyan" },
        ];

        reuseHtml = empty
          ? "<strong>Empty product:</strong> digits = 0, no transforms run, out is zeroed."
          : `<strong>Plan reuse (<code>takes</code>):</strong> This plan multiplies <em>any</em> pair with <code>la + lb &le; ${fmtNum(digits / 4)}</code> limbs (current sum: ${fmtNum(sum)} &rarr; ${fmtNum(digits / 4 - sum)} limbs of free headroom!).<br/><strong>Smooth sizing gain:</strong> Pure power-of-two would require <code>${fmtNum(pow2Digits)}</code> digits (m = ${fmtNum(pow2Digits / 2)}); odd-part <code>${sizeParts(m).odd}</code> saves <strong>${savedPct.toFixed(1)}%</strong> work &amp; scratch!`;
      } else if (mode === "conv-linear") {
        const empty = a === 0 || b === 0;
        const len = empty ? 0 : a + b - 1;
        const size = empty ? 0 : findFftSize(len);
        transformN = size;
        const tableLen = fftTablePoints(size);
        const scratchLen = size === 0 ? 0 : 2 * size + leadPoints(size);
        const nMax = Math.max(a, b);
        const tableBound = 4 * nMax + 18;
        const scratchBound = 6 * nMax + 3;
        const pow2 = empty ? 0 : Math.pow(2, Math.ceil(Math.log2(Math.max(1, len))));
        const savedPct = pow2 > 0 ? Math.max(0, (1 - size / pow2) * 100) : 0;

        summaryCards = [
          { k: "Transform size n", v: fmtNum(size), sub: empty ? "Empty" : `${sizeParts(size).odd} × 2^${sizeParts(size).twos} Complex` },
          { k: "conv.len()", v: `${fmtNum(len)} Complex`, sub: formatBytes(len * 16) },
          { k: "table_len()", v: `${fmtNum(tableLen)} Complex`, sub: formatBytes(tableLen * 16) },
          { k: "scratch_len()", v: `${fmtNum(scratchLen)} Complex`, sub: formatBytes(scratchLen * 16) },
        ];

        boundBars = [
          { label: `tables: ${fmtNum(tableLen)} / ${fmtNum(tableBound)} Complex (4 * N + 18)`, used: tableLen, max: Math.max(1, tableBound), cls: "amber" },
          { label: `scratch: ${fmtNum(scratchLen)} / ${fmtNum(scratchBound)} Complex (6 * N + 3)`, used: scratchLen, max: Math.max(1, scratchBound), cls: "cyan" },
        ];

        reuseHtml = empty
          ? "<strong>Empty shape:</strong> produces 0 coefficients."
          : `<strong>Direct-in-out optimization:</strong> ${len === size ? "<code>len == size</code>, so <code>convolve_raw</code> writes directly in <code>out</code> with zero trailing copy!" : `<code>len (${fmtNum(len)}) &lt; size (${fmtNum(size)})</code>, so transforms run in <code>scratch[..size]</code> then copy prefix into <code>out</code>.`}<br/><strong>Smooth sizing gain:</strong> vs power-of-two <code>${fmtNum(pow2)}</code>, saves <strong>${savedPct.toFixed(1)}%</strong>.`;
      } else if (mode === "conv-cyclic") {
        const parts = sizeParts(a);
        const nextValid = findFftSize(Math.max(1, a));
        if (!parts) {
          cyclicInvalid = true;
          transformN = nextValid;
        } else {
          transformN = a;
        }
        const tableLen = fftTablePoints(transformN);
        const scratchLen = transformN === 0 ? 0 : 2 * transformN + leadPoints(transformN);
        const tableBound = 2 * transformN + 18;
        const scratchBound = 3 * transformN + 3;

        summaryCards = [
          { k: "Shape::Cyclic { n }", v: cyclicInvalid ? `Err(NotASize { n: ${fmtNum(a)} })` : fmtNum(a), sub: cyclicInvalid ? `cyclic_len(${fmtNum(a)}) = ${fmtNum(nextValid)}` : `${parts.odd} × 2^${parts.twos} (Valid)` },
          { k: "conv.len()", v: `${fmtNum(transformN)} Complex`, sub: formatBytes(transformN * 16) },
          { k: "table_len()", v: `${fmtNum(tableLen)} Complex`, sub: formatBytes(tableLen * 16) },
          { k: "scratch_len()", v: `${fmtNum(scratchLen)} Complex`, sub: formatBytes(scratchLen * 16) },
        ];

        boundBars = [
          { label: `tables: ${fmtNum(tableLen)} / ${fmtNum(tableBound)} Complex (TABLE_SLOPE * n / 2 + TABLE_EXTRA = 2n + 18)`, used: tableLen, max: Math.max(1, tableBound), cls: "amber" },
          { label: `scratch: ${fmtNum(scratchLen)} / ${fmtNum(scratchBound)} Complex (SCRATCH_SLOPE * n / 2 + SCRATCH_EXTRA = 3n + 3)`, used: scratchLen, max: Math.max(1, scratchBound), cls: "cyan" },
        ];

        reuseHtml = cyclicInvalid
          ? `<strong>Plan refused!</strong> <code>${fmtNum(a)}</code> is not of the form <code>o * 2^k</code> with <code>o &isin; {1,3,5,7,9,15,21,25,27,45}</code>, so <code>Convolution::new</code> returns <code>Err(FftError::NotASize { n: ${fmtNum(a)} })</code>. Showing factorization for <code>Convolution::cyclic_len(${fmtNum(a)}) = ${fmtNum(nextValid)}</code> instead.`
          : `<strong>Valid cyclic length:</strong> <code>len == size == ${fmtNum(a)}</code>, so <code>mul</code> transforms directly inside <code>out</code> and accepts any inputs with <code>x.len() &le; ${fmtNum(a)}</code> and <code>y.len() &le; ${fmtNum(a)}</code>.`;
      } else {
        // SpectrumPlan (Shape::Span { len: a })
        const size = a === 0 ? 0 : findFftSize(a);
        transformN = size;
        const tableLen = fftTablePoints(size);
        const specLen = size === 0 ? 0 : size + leadPoints(size);
        const tableBound = 2 * a + 18;
        const specBound = 2 * a + 4;
        const pow2 = a === 0 ? 0 : Math.pow(2, Math.ceil(Math.log2(a)));
        const savedPct = pow2 === 0 ? 0 : Math.max(0, (1 - size / pow2) * 100);

        summaryCards = [
          { k: "spectrum_len() / size", v: fmtNum(specLen), sub: size === 0 ? "Empty span (0 Complex)" : `${fmtNum(size)} (${sizeParts(size).odd} × 2^${sizeParts(size).twos}) + ${leadPoints(size)} lead` },
          { k: "plan.len() (Shape::Span)", v: `${fmtNum(a)} coeffs`, sub: formatBytes(a * 16) },
          { k: "table_len()", v: `${fmtNum(tableLen)} Complex`, sub: formatBytes(tableLen * 16) },
          { k: "1 Spectrum storage", v: formatBytes(specLen * 16), sub: `${fmtNum(specLen)} Complex (64B aligned)` },
        ];

        boundBars = [
          { label: `tables: ${fmtNum(tableLen)} / ${fmtNum(tableBound)} Complex (2 * len + 18)`, used: tableLen, max: Math.max(1, tableBound), cls: "amber" },
          { label: `spectrum: ${fmtNum(specLen)} / ${fmtNum(specBound)} Complex (2 * len + 4)`, used: specLen, max: Math.max(1, specBound), cls: "emerald" },
        ];

        reuseHtml = `<strong>Middle-product band safety:</strong> On <code>Shape::Span { len: ${fmtNum(a)} }</code>, <code>invert_band[_exact|_i64](s, from, out)</code> succeeds whenever <code>from + out.len() &le; ${fmtNum(a)}</code> and <code>from + ${fmtNum(a)} &ge; s.reach()</code>; use <code>Shape::Cyclic { n }</code> for wrap-around spectra.<br/><strong>Smooth sizing gain:</strong> vs power-of-two <code>${fmtNum(pow2)}</code>, each stored spectrum uses <strong>${savedPct.toFixed(1)}%</strong> less RAM.`;
      }

      summaryEl.innerHTML = summaryCards
        .map(
          (c) => `
          <div class="stat-box">
            <div class="k">${c.k}</div>
            <div class="v">${escapeHtml(c.v)}</div>
            <div class="sub">${escapeHtml(c.sub)}</div>
          </div>`
        )
        .join("");

      if (transformN === 0) {
        stagesEl.innerHTML = `<span class="stage-pill">Empty plan (0 points, no FFT executed)</span>`;
      } else {
        const { outer, core } = extractStages(transformN);
        const pills = outer.map((st) => ({
          cls: "odd",
          text: `pass_${st.radix} (len=${fmtNum(st.len)}, leg=${fmtNum(st.leg)})`,
        }));
        pills.push(...buildCorePills(core, arch));
        stagesEl.innerHTML = pills
          .map((p, idx) => `${idx > 0 ? '<span class="stage-arrow">&rarr;</span>' : ""}<span class="stage-pill ${p.cls}">${escapeHtml(p.text)}</span>`)
          .join("");
      }

      barsEl.innerHTML = boundBars
        .map((b) => {
          const pct = Math.min(100, (b.used / b.max) * 100);
          return `
            <div class="bar-row">
              <div class="bar-label"><span>${b.label}</span><span>${pct.toFixed(1)}%</span></div>
              <div class="bar-track"><div class="bar-fill ${b.cls}" style="width:${pct.toFixed(1)}%"></div></div>
            </div>`;
        })
        .join("");

      reuseEl.innerHTML = reuseHtml;
    }

    modeTabs.forEach((btn) =>
      btn.addEventListener("click", () => {
        mode = btn.getAttribute("data-calc-mode");
        modeTabs.forEach((b) => b.classList.toggle("active", b === btn));
        update();
      })
    );

    function syncPair(numEl, rngEl) {
      numEl.addEventListener("input", () => {
        rngEl.value = Math.min(Number(rngEl.max), Math.max(Number(rngEl.min), Number(numEl.value) || 0));
        update();
      });
      rngEl.addEventListener("input", () => {
        numEl.value = rngEl.value;
        update();
      });
    }
    syncPair(inputA, sliderA);
    syncPair(inputB, sliderB);
    archSel.addEventListener("change", update);

    document.querySelectorAll(".calc-preset").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pa = btn.getAttribute("data-a");
        const pb = btn.getAttribute("data-b");
        inputA.value = pa;
        sliderA.value = Math.min(Number(sliderA.max), Number(pa));
        inputB.value = pb;
        sliderB.value = Math.min(Number(sliderB.max), Number(pb));
        update();
      });
    });

    update();
  }

  // ==========================================================================
  // 6. Stages'-Order & Conjugate-Mirror Visualizer
  // ==========================================================================

  function initStagesVisualizer() {
    const sizeSel = document.getElementById("stages-size");
    const metaEl = document.getElementById("stages-meta");
    const gridEl = document.getElementById("stages-grid");
    const infoEl = document.getElementById("stages-info");

    let selectedSlot = 2;

    function render() {
      const n = Number(sizeSel.value);
      const { odd, twos, core } = sizeParts(n);
      const bRes = blockResidues(odd);
      const rBlk = residueBlocks(odd);
      if (selectedSlot >= n) selectedSlot = 0;

      const freqs = [];
      const freqToSlot = new Array(n);
      for (let s = 0; s < n; s++) {
        const k = frequency(n, s);
        freqs.push(k);
        freqToSlot[k] = s;
      }

      const selK = freqs[selectedSlot];
      const mirK = (n - selK) % n;
      const mirSlot = freqToSlot[mirK];
      const isSelf = mirSlot === selectedSlot;

      const { outer } = extractStages(n);
      const outerDesc = outer.length ? outer.map((o) => `r${o.radix}`).join(" → ") : "none (pure power of 2)";

      metaEl.innerHTML = `
        <span class="pill cyan">n = ${odd} &times; 2<sup>${twos}</sup> (core = ${core})</span>
        <span class="pill amber">Outer stages: ${outerDesc}</span>
        <span class="pill">BLOCK_RESIDUES = [${bRes.join(", ")}]</span>
        <span class="pill emerald">RESIDUE_BLOCKS = [${rBlk.join(", ")}]</span>
      `;

      // Subtle border tint per odd block
      const blockColors = [
        "var(--cyan-border)",
        "var(--amber-border)",
        "var(--emerald-border)",
        "var(--violet-border)",
        "var(--rose-border)",
        "var(--blue-border)",
      ];

      gridEl.innerHTML = freqs
        .map((k, s) => {
          const blk = Math.floor(s / core);
          const q = s % core;
          let cls = "slot-cell";
          if (s === selectedSlot && isSelf) cls += " is-self";
          else if (s === selectedSlot) cls += " is-selected";
          else if (s === mirSlot) cls += " is-mirror";
          const topBorder = odd > 1 ? `border-top: 3px solid ${blockColors[blk % blockColors.length]};` : "";
          return `
            <button class="${cls}" data-slot="${s}" style="${topBorder}">
              <div class="s-idx">slot ${s}</div>
              <div class="s-freq">k=${k}</div>
              <div class="s-res">b${blk} &middot; q${q}</div>
            </button>`;
        })
        .join("");

      gridEl.querySelectorAll(".slot-cell").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectedSlot = Number(btn.getAttribute("data-slot"));
          render();
        });
      });

      const blk = Math.floor(selectedSlot / core);
      const q = selectedSlot % core;
      const revQ = turnedBits(q, twos);
      const mirBlk = Math.floor(mirSlot / core);
      const mirQ = mirSlot % core;

      infoEl.innerHTML = isSelf
        ? `<strong>Self-conjugate slot ${selectedSlot}:</strong> holds frequency <code>k = ${selK}</code> (<code>${odd} &middot; rev<sub>${twos}</sub>(${q}) + ${bRes[blk]} = ${odd} &middot; ${revQ} + ${bRes[blk]}</code>). Its mirror <code>(${n} - ${selK}) mod ${n} = ${mirK}</code> is itself! In <code>Product::recombine</code>, slots 0 and 1 are handled directly with <code>w = +1</code> and <code>w = -1</code>.`
        : `<strong>Selected slot ${selectedSlot}</strong> (block ${blk}, q=${q}) &rarr; frequency <code>k = ${selK}</code> (<code>k % ${odd} = ${selK % odd}</code>, <code>k / ${odd} = ${Math.floor(selK / odd)} = rev<sub>${twos}</sub>(${q})</code>).<br/>
           <strong>Conjugate mirror slot ${mirSlot}</strong> (block ${mirBlk}, q=${mirQ}) &rarr; frequency <code>(${n} - ${selK}) mod ${n} = ${mirK}</code>. Notice: stepping <code>slot</code> forward by +1 moves its mirror backward by &minus;1 within the mirror range (<code>load_complex</code> + <code>load_complex_rev</code>)!`;
    }

    sizeSel.addEventListener("change", () => {
      selectedSlot = 2;
      render();
    });
    render();
  }

  // ==========================================================================
  // 7. Depth-First Cache Tree Visualizer (core_even_block)
  // ==========================================================================

  function initDepthFirstVisualizer() {
    const coreSel = document.getElementById("df-core");
    const leafSel = document.getElementById("df-leaf");
    const dirSel = document.getElementById("df-dir");
    const explainEl = document.getElementById("df-explain");
    const tlEl = document.getElementById("df-timeline");

    function render() {
      const n = Number(coreSel.value);
      const rawLeafLog = Number(leafSel.value);
      const effLeafLog = Math.max(4, rawLeafLog & ~1);
      const leafLen = Math.pow(2, effLeafLog);
      const log = trailingZeros(n);
      const inv = dirSel.value === "bwd";

      const events = [];
      if (log <= effLeafLog) {
        events.push({ type: "leaf", label: `leaf_even(0..${n})` });
      } else {
        const levels = (log - effLeafLog) / 2;
        for (let at = 0; at < n; ) {
          if (!inv) {
            for (let level = 0; level < levels; level++) {
              const len = n >> (2 * level);
              if ((at & (len - 1)) === 0) {
                events.push({ type: "pass4", label: `pass_4 @${at} (len=${len}, q=${len / 4})` });
              }
            }
          }
          events.push({ type: "leaf", label: `leaf_even @${at} (${leafLen} pts)` });
          at += leafLen;
          if (inv) {
            for (let level = levels - 1; level >= 0; level--) {
              const len = n >> (2 * level);
              if ((at & (len - 1)) === 0) {
                events.push({ type: "pass4", label: `pass_4 @${at - len} (len=${len}, q=${len / 4})` });
              }
            }
          }
        }
      }

      const maxShow = 48;
      const truncated = events.length > maxShow;
      const shown = truncated ? events.slice(0, maxShow) : events;

      explainEl.innerHTML =
        log <= effLeafLog
          ? `Core <code>${fmtNum(n)}</code> (&le; leaf <code>${fmtNum(leafLen)}</code> = ${formatBytes(leafLen * 16)}) fits completely inside one cache leaf: <code>core_even_block</code> jumps straight to <code>leaf_even</code>.`
          : `Core <code>${fmtNum(n)}</code> (${formatBytes(n * 16)}) exceeds leaf <code>${fmtNum(leafLen)}</code> (${formatBytes(leafLen * 16)}, effective even <code>leaf_log = ${effLeafLog}</code>). Runs <strong>${(log - effLeafLog) / 2}</strong> depth-first radix-4 split level(s) across <strong>${n / leafLen}</strong> cache-resident leaves (${events.length} total ops):`;

      tlEl.innerHTML =
        shown
          .map(
            (e, i) =>
              `<span class="df-step ${e.type}"><span class="ord">#${i + 1}</span>${escapeHtml(e.label)}</span>`
          )
          .join("") +
        (truncated ? `<span class="df-step">&hellip; +${events.length - maxShow} more steps</span>` : "");
    }

    coreSel.addEventListener("change", render);
    leafSel.addEventListener("change", render);
    dirSel.addEventListener("change", render);
    render();
  }

  // ==========================================================================
  // 8. Interactive Balanced 16-bit Digit Playground (BigInt exact port)
  // ==========================================================================

  function initBalancedDigitPlayground() {
    const input = document.getElementById("limb-input");
    const carrySel = document.getElementById("limb-carry-in");
    const cardsEl = document.getElementById("digit-cards");
    const proofEl = document.getElementById("digit-proof");

    const MASK64 = (1n << 64n) - 1n;
    const BIAS = 0x8000800080008000n;

    function parseU64(str) {
      const clean = str.trim().replace(/_/g, "");
      if (!clean) return null;
      try {
        const v = BigInt(clean);
        if (v < 0n || v > MASK64) return null;
        return v;
      } catch (_) {
        return null;
      }
    }

    function render() {
      const x = parseU64(input.value);
      const carryIn = BigInt(carrySel.value);
      if (x === null) {
        cardsEl.innerHTML = "";
        proofEl.innerHTML = `<strong>Invalid u64:</strong> Enter a decimal or <code>0x</code> hex integer in <code>[0, 2^64 - 1]</code>.`;
        return;
      }

      // Exact port of balance_limb(x, &mut carry) in src/product.rs:17-22
      const s1 = x + BIAS;
      const c1 = s1 > MASK64 ? 1n : 0n;
      const y1 = s1 & MASK64;
      const s2 = y1 + carryIn;
      const c2 = s2 > MASK64 ? 1n : 0n;
      const y2 = s2 & MASK64;
      const carryOut = c1 | c2;
      const b = y2 ^ BIAS;

      const digits = [];
      for (let k = 0; k < 4; k++) {
        const u16 = Number((b >> BigInt(16 * k)) & 0xffffn);
        const i16 = u16 >= 0x8000 ? u16 - 0x10000 : u16;
        const origU16 = Number((x >> BigInt(16 * k)) & 0xffffn);
        digits.push({ k, i16, origU16 });
      }

      const packSlot = ["za[0].re", "za[0].im", "za[1].re", "za[1].im"];
      cardsEl.innerHTML = digits
        .map(
          (d, idx) => `
          <div class="digit-card">
            <div class="d-lbl">Digit d<sub>${d.k}</sub> (unsigned: ${d.origU16})</div>
            <div class="d-val ${d.i16 < 0 ? "neg" : "pos"}">${d.i16 >= 0 ? "+" : ""}${d.i16}</div>
            <div class="d-pack">Packed &rarr; ${packSlot[idx]}</div>
          </div>`
        )
        .join("");

      const recon =
        BigInt(digits[0].i16) +
        (BigInt(digits[1].i16) << 16n) +
        (BigInt(digits[2].i16) << 32n) +
        (BigInt(digits[3].i16) << 48n) +
        (carryOut << 64n);
      const target = x + carryIn;
      const ok = recon === target;

      proofEl.innerHTML = `
        <strong>Bit-exact verification (${ok ? "MATCH" : "MISMATCH"}):</strong>
        <code>b = (x + BIAS + ${carryIn}) ^ BIAS = 0x${b.toString(16).padStart(16, "0")}</code>,
        outgoing <code>carry = ${carryOut}</code>.<br/>
        <code>d0 + d1&middot;2<sup>16</sup> + d2&middot;2<sup>32</sup> + d3&middot;2<sup>48</sup> + ${carryOut}&middot;2<sup>64</sup> = ${recon.toString()}</code>
        &equiv; <code>limb + carry_in</code> (all 4 digits strictly in <code>[-32768, 32767]</code>!).
        ${carryOut === 1n ? "<br/>Note: If this is the final limb, <code>decompose_packed</code> folds <code>+65536.0</code> into the highest nonzero digit so digit length never grows." : ""}
      `;
    }

    input.addEventListener("input", render);
    carrySel.addEventListener("change", render);
    document.querySelectorAll(".limb-preset").forEach((btn) => {
      btn.addEventListener("click", () => {
        input.value = btn.getAttribute("data-val");
        render();
      });
    });
    render();
  }

  // ==========================================================================
  // 9. Interactive SIMD Backend & Lane-Order Visualizer
  // ==========================================================================

  const SIMD_BACKENDS = {
    neon: {
      name: "AArch64 NEON",
      type: "Neon(float64x2_t)",
      lanes: 2,
      order: [0, 1],
      fma: "Hardware FMA (vfmaq_f64 / vfmsq_f64)",
      topRadix8: true,
      loadNote: "Single hardware deinterleaving instruction vld2q_f64 / vst2q_f64 gives natural order [0, 1].",
      revNote: "load_complex_rev loads z[0] and z[-1] via vld1q_f64 then transposes with vtrn1q_f64 / vtrn2q_f64.",
      splitNote: "H=1 uses vtrn1q_f64 / vtrn2q_f64 (self-inverse). Narrow H=2 uses dedicated zero-mul narrow_radix4.",
      fastHooks: "TOP_RADIX8 = true (32 vector regs) · narrow_radix4 = true · quad_fast = true (FMUL by element + FCMLA; needs the compile-time fcma feature) · SWEEP_16 = false",
      dispatch: "Compile-time Vector = Neon on target_arch = aarch64",
    },
    avx2: {
      name: "x86-64 AVX2 + FMA",
      type: "Avx2(__m256d) / Avx2NoFma",
      lanes: 4,
      order: [0, 2, 1, 3],
      fma: "Hardware FMA (_mm256_fmadd_pd) or unfused Avx2NoFma fallback",
      topRadix8: false,
      loadNote: "In-lane _mm256_unpacklo_pd / unpackhi_pd puts 4 Complex points into [0, 2, 1, 3] order with ZERO cross-lane permutes in wide passes!",
      revNote: "load_complex_rev loads [p-2, p-6], unpacks in-lane, then swaps 128-bit halves with permute2f128(0x01) -> exact [0, 2, 1, 3] mirror order!",
      splitNote: "Under [0, 2, 1, 3], H=2 is in-lane unpacklo/hi and H=1 is permute2f128 (both self-inverse). narrow_radix4 handles 8 Complex/iter.",
      fastHooks: "TOP_RADIX8 = false (16 YMM regs) · quad_fast = true (AoS vfmaddsub + load-port vmovddup) · narrow_radix4 = true · SWEEP_16 = false",
      dispatch: "Compile-time if +avx2,+fma, else core-only CPUID + XCR0 runtime dispatch",
    },
    avx512: {
      name: "x86-64 AVX-512F",
      type: "Avx512(__m512d)",
      lanes: 8,
      order: [0, 4, 1, 5, 2, 6, 3, 7],
      fma: "Hardware FMA (_mm512_fmadd_pd); sign-flip via integer _mm512_xor_si512 (no DQ needed)",
      topRadix8: true,
      loadNote: "In-lane _mm512_unpacklo_pd / unpackhi_pd loads 8 Complex points in [0, 4, 1, 5, 2, 6, 3, 7] order with ZERO cross-lane permutes!",
      revNote: "load_complex_rev unpacks descending loads [p-6, p-14] and reverses 128-bit lanes via _mm512_shuffle_f64x2::<0x1B>.",
      splitNote: "H=4 is in-lane unpacklo/hi; H=1 and H=2 use compile-time generated SPLIT_1/2 and JOIN_1/2 tables with _mm512_permutex2var_pd.",
      fastHooks: "TOP_RADIX8 = true (32 ZMM regs) · min_q = 16 -> narrow_run runs TOP=8 (H=8,4,2,1 in 4 ZMM regs)",
      dispatch: "Compile-time if +avx512f, else runtime CPUID + XCR0 (checks OSXSAVE, ZMM bits 0xe0, FMA, F16C)",
    },
    wasm: {
      name: "WebAssembly simd128",
      type: "Wasm(v128)",
      lanes: 2,
      order: [0, 1],
      fma: "Unfused (f64x2_mul + f64x2_add)",
      topRadix8: false,
      loadNote: "Loads two v128 vectors and deinterleaves via i64x2_shuffle::<0, 2> and <1, 3> into natural order [0, 1].",
      revNote: "load_complex_rev loads v128 at p and p-1 and applies the same <0, 2> / <1, 3> shuffles.",
      splitNote: "H=1 uses i64x2_shuffle::<0, 2> / <1, 3>; custom narrow_radix4 computes 4-point zero-mul butterfly via v128_xor.",
      fastHooks: "TOP_RADIX8 = false · narrow_radix4 = true · quad_fast = false · SWEEP_16 = false",
      dispatch: "Compile-time Vector = Wasm when target_arch = wasm32 & target_feature = simd128",
    },
    scalar: {
      name: "Scalar Fallback",
      type: "f64",
      lanes: 1,
      order: [0],
      fma: "Scalar a * b + c",
      topRadix8: false,
      loadNote: "Direct struct load (*src).re and (*src).im; handles odd tails and targets without SIMD.",
      revNote: "Identical to load_complex for 1 lane.",
      splitNote: "Never enters split/join; leaf_even finishes with unit_pass_4_scalar.",
      fastHooks: "All specialized hooks false; also used in tests via cap_lanes(1) to verify SIMD outputs.",
      dispatch: "Fallback on non-SIMD targets or generic x86-64 CPUs lacking AVX2",
    },
  };

  function initSimdVisualizer() {
    const tabs = Array.from(document.querySelectorAll("#simd-tabs .tab-btn"));
    const host = document.getElementById("simd-detail");

    function render(key) {
      const b = SIMD_BACKENDS[key];
      tabs.forEach((t) => t.classList.toggle("active", t.getAttribute("data-simd") === key));

      const memBoxes = Array.from({ length: b.lanes }, (_, i) =>
        `<div class="lane-box mem">z[${i}]<small>re<sub>${i}</sub>, im<sub>${i}</sub></small></div>`
      ).join("");
      const reBoxes = b.order
        .map((idx, lane) => `<div class="lane-box re">re[${idx}]<small>lane ${lane}</small></div>`)
        .join("");
      const imBoxes = b.order
        .map((idx, lane) => `<div class="lane-box im">im[${idx}]<small>lane ${lane}</small></div>`)
        .join("");
      const revBoxes = b.order
        .map((idx, lane) => `<div class="lane-box rev">z[m-${idx}]<small>lane ${lane}</small></div>`)
        .join("");

      host.innerHTML = `
        <div class="calc-summary" style="margin-bottom:14px;">
          <div class="stat-box"><div class="k">Backend Type</div><div class="v" style="font-size:15px;">${escapeHtml(b.type)}</div><div class="sub">${b.lanes} f64 lane${b.lanes > 1 ? "s" : ""}</div></div>
          <div class="stat-box"><div class="k">Register Lane Order</div><div class="v" style="font-size:15px;">[${b.order.join(", ")}]</div><div class="sub">Zero cross-lane permute</div></div>
          <div class="stat-box"><div class="k">Fused Top Radix-8</div><div class="v" style="font-size:15px;color:${b.topRadix8 ? "var(--emerald)" : "var(--text-muted)"};">${b.topRadix8 ? "ENABLED" : "OFF"}</div><div class="sub">TOP_RADIX8 = ${b.topRadix8}</div></div>
          <div class="stat-box"><div class="k">FMA Support</div><div class="v" style="font-size:13.5px;">${escapeHtml(b.fma.split("(")[0].trim())}</div><div class="sub">${escapeHtml(b.dispatch.split(",")[0])}</div></div>
        </div>

        <div class="simd-lane-diagram">
          <div class="lane-strip">
            <div class="lane-strip-title">Memory (AoS)</div>
            <div class="lane-boxes">${memBoxes}</div>
          </div>
          <div class="lane-strip">
            <div class="lane-strip-title">load_complex .re</div>
            <div class="lane-boxes">${reBoxes}</div>
          </div>
          <div class="lane-strip">
            <div class="lane-strip-title">load_complex .im</div>
            <div class="lane-boxes">${imBoxes}</div>
          </div>
          <div class="lane-strip">
            <div class="lane-strip-title">load_complex_rev</div>
            <div class="lane-boxes">${revBoxes}</div>
          </div>
        </div>

        <div class="grid-2" style="margin-top:16px;">
          <div class="callout violet" style="margin:0;">
            <strong>Wide Load &amp; Mirror Read:</strong><br/>
            ${escapeHtml(b.loadNote)}<br/><br/>
            <strong>Reverse Mirror (<code>Product::recombine</code>):</strong><br/>
            ${escapeHtml(b.revNote)}
          </div>
          <div class="callout" style="margin:0;">
            <strong>Narrow Layers &amp; Fast Hooks:</strong><br/>
            ${escapeHtml(b.splitNote)}<br/><br/>
            <strong>Hooks:</strong> <code>${escapeHtml(b.fastHooks)}</code>
          </div>
        </div>
      `;
    }

    tabs.forEach((t) => t.addEventListener("click", () => render(t.getAttribute("data-simd"))));
    render("neon");
  }

  // ==========================================================================
  // 10. Interactive Tuning Inspector & Debug Formatter
  // ==========================================================================

  const PRESETS = {
    aarch64: { leaf_log: 12, prefetch_from: 65536, prefetch_ahead: 64, line: 128 },
    x86_64: { leaf_log: 10, prefetch_from: 65536, prefetch_ahead: 64, line: 64 },
    wasm: { leaf_log: 10, prefetch_from: null, prefetch_ahead: 0, line: 64 },
  };

  function initTuningWorkbench() {
    const targetTabs = Array.from(document.querySelectorAll("#tuning-target-tabs .tab-btn"));
    const leafEl = document.getElementById("t-leaf");
    const leafVal = document.getElementById("t-leaf-val");
    const pfromEl = document.getElementById("t-pfrom");
    const paheadEl = document.getElementById("t-pahead");
    const paheadVal = document.getElementById("t-pahead-val");
    const lineEl = document.getElementById("t-line");
    const dbgOut = document.getElementById("tuning-debug-out");
    const impactEl = document.getElementById("tuning-impact");

    let curTarget = "aarch64";

    function loadPreset(target) {
      curTarget = target;
      targetTabs.forEach((b) => b.classList.toggle("active", b.getAttribute("data-target") === target));
      const p = PRESETS[target];
      leafEl.value = p.leaf_log;
      pfromEl.value = p.prefetch_from === null ? "none" : String(p.prefetch_from);
      paheadEl.value = p.prefetch_ahead;
      lineEl.value = p.line;
      render();
    }

    function render() {
      const base = PRESETS[curTarget];
      const leaf = Math.min(30, Math.max(4, Number(leafEl.value) || 4));
      const pfrom = pfromEl.value === "none" ? null : Number(pfromEl.value);
      const pahead = Math.min(1 << 20, Math.max(0, Number(paheadEl.value) || 0));
      const line = Math.min(4096, Math.max(8, Number(lineEl.value) || 64));

      leafVal.textContent = leaf;
      paheadVal.textContent = fmtNum(pahead);

      // Exact match of impl Debug for Tuning in src/lib.rs:162-192
      let code = "Tuning::preset(1)";
      if (leaf !== base.leaf_log) code += `.with_leaf_log(${leaf})`;
      if (pfrom !== base.prefetch_from) {
        code += `.with_prefetch_from(${pfrom === null ? "None" : "Some(" + pfrom + ")"})`;
      }
      if (pahead !== base.prefetch_ahead) code += `.with_prefetch_ahead(${pahead})`;
      if (line !== base.line) code += `.with_line(${line})`;

      dbgOut.textContent = code;

      const effLeaf = Math.max(4, leaf & ~1);
      const leafPts = Math.pow(2, effLeaf);
      impactEl.innerHTML =
        `Effective radix-4 cache leaf: <code>2<sup>${effLeaf}</sup> = ${fmtNum(leafPts)}</code> Complex points ` +
        `(<strong>${formatBytes(leafPts * 16)}</strong>). ` +
        `Fused <code>top_pass_8</code> triggers for odd-log2 cores up to <code>${fmtNum(leafPts * 32)}</code> points on NEON (<code>TOP_RADIX8_REACH = 4</code> log2 levels past the leaf) and <code>${fmtNum(leafPts * 2)}</code> on AVX-512 (reach 0). ` +
        `Outer radix-5/7 prefetch: ${pfrom === null ? "<strong>disabled</strong>" : `active for legs &ge; <code>${fmtNum(pfrom)}</code> pts (${fmtNum(pahead)} pts ahead)`}.`;
    }

    targetTabs.forEach((b) => b.addEventListener("click", () => loadPreset(b.getAttribute("data-target"))));
    leafEl.addEventListener("input", render);
    pfromEl.addEventListener("change", render);
    paheadEl.addEventListener("input", render);
    lineEl.addEventListener("change", render);
    loadPreset("aarch64");
  }

  // ==========================================================================
  // 11. Measured Performance Chart (.prof-opt/2026-12-04-small-product/final.md)
  // ==========================================================================

  const PERF_DATA = {
    mul: [
      { limbs: 100, ns: 4551, vsRustfft: 1.44 },
      { limbs: 128, ns: 4769, vsRustfft: 1.19 },
      { limbs: 256, ns: 11063, vsRustfft: 1.10 },
      { limbs: 512, ns: 23055, vsRustfft: 1.17 },
      { limbs: 1024, ns: 52593, vsRustfft: 1.14 },
      { limbs: 2048, ns: 117788, vsRustfft: 1.17 },
      { limbs: 4096, ns: 241034, vsRustfft: 1.20 },
      { limbs: 10000, ns: 691338, vsRustfft: 1.37 },
    ],
    sqr: [
      { limbs: 100, ns: 3222, vsRustfft: 1.42 },
      { limbs: 128, ns: 3367, vsRustfft: 1.17 },
      { limbs: 256, ns: 7724, vsRustfft: 1.08 },
      { limbs: 512, ns: 16020, vsRustfft: 1.13 },
      { limbs: 1024, ns: 36392, vsRustfft: 1.10 },
      { limbs: 2048, ns: 82219, vsRustfft: 1.06 },
      { limbs: 4096, ns: 167380, vsRustfft: 1.21 },
      { limbs: 10000, ns: 476536, vsRustfft: 1.29 },
    ],
  };

  function initPerfChart() {
    const tabs = Array.from(document.querySelectorAll("#perf-tabs .tab-btn"));
    const chart = document.getElementById("perf-chart");

    function render(kind) {
      tabs.forEach((b) => b.classList.toggle("active", b.getAttribute("data-perf") === kind));
      const rows = PERF_DATA[kind];
      chart.innerHTML = rows
        .map((r) => {
          // Relative bar: rustfft = 100%, bigbits-fft = 100 / vsRustfft
          const bbPct = (100 / r.vsRustfft).toFixed(1);
          const rfNs = Math.round(r.ns * r.vsRustfft);
          const fmtNs = (v) => (v >= 1000 ? (v / 1000).toFixed(1) + " µs" : v + " ns");
          return `
            <div class="perf-item">
              <div>${fmtNum(r.limbs)} limbs</div>
              <div class="perf-dual">
                <div class="perf-bar-line">
                  <div class="perf-bar bb" style="width:${bbPct}%"></div>
                  <span style="font-size:11px;color:var(--cyan);">bigbits-fft ${fmtNs(r.ns)}</span>
                </div>
                <div class="perf-bar-line">
                  <div class="perf-bar rf" style="width:100%"></div>
                  <span style="font-size:11px;color:var(--text-dim);">rustfft ~${fmtNs(rfNs)}</span>
                </div>
              </div>
              <div class="perf-ratio">${r.vsRustfft.toFixed(2)}&times; faster</div>
            </div>`;
        })
        .join("");
    }

    tabs.forEach((b) => b.addEventListener("click", () => render(b.getAttribute("data-perf"))));
    render("mul");
  }

  // ==========================================================================
  // 12. Quick Search Index (Jump to any symbol, system, or file)
  // ==========================================================================

  const SEARCH_INDEX = [
    { title: "Product<'t>", desc: "Level 1 big-integer mul & sqr (src/product.rs)", href: "#public-api", apiTab: "level1" },
    { title: "Convolution<'t>", desc: "Level 2 linear & cyclic complex convolution (src/convolution.rs)", href: "#public-api", apiTab: "level2-conv" },
    { title: "Shape", desc: "Shape::Linear | Shape::Cyclic enum (src/convolution.rs)", href: "#public-api", apiTab: "level2-conv" },
    { title: "SpectrumPlan<'t>", desc: "Level 2 reusable spectra & band inversion (src/spectrum.rs)", href: "#public-api", apiTab: "level2-spec" },
    { title: "Spectrum<'a>", desc: "Stages'-order frequency accumulator with reach tracking", href: "#public-api", apiTab: "level2-spec" },
    { title: "SpectrumStorage<'a>", desc: "Sealed trait for caller-lent spectrum slices/Vecs", href: "#public-api", apiTab: "level2-spec" },
    { title: "Sign", desc: "Sign::Plus | Sign::Minus for mul_add_shifted", href: "#public-api", apiTab: "level2-spec" },
    { title: "Complex", desc: "#[repr(C)] f64 complex number (src/simd.rs)", href: "#public-api", apiTab: "shared" },
    { title: "Tuning", desc: "Speed-only machine knobs & target presets (src/lib.rs)", href: "#tuning-nostd" },
    { title: "FftError", desc: "TooLarge | NotASize plan errors (src/size.rs)", href: "#sizing" },
    { title: "FFT_ODD_PARTS", desc: "[1, 3, 5, 7, 9, 15, 21, 25, 27, 45] smooth sizes", href: "#sizing" },
    { title: "find_fft_size / find_product_digits", desc: "Size planner & compile-time SLOPE/EXTRA proofs", href: "#sizing" },
    { title: "transform::<FftForward / FftBackward>", desc: "Zero-reordering DIF/DIT transform engine (src/transform.rs)", href: "#transform" },
    { title: "pass_4 / top_pass_8 / narrow_run", desc: "Radix-4, fused radix-8, and register-resident narrow kernels", href: "#transform" },
    { title: "core_even_block", desc: "Depth-first cache-leaf blocking via leaf_log", href: "#transform" },
    { title: "balance_limb & decompose_packed", desc: "Balanced 16-bit digits & half-length real-FFT packing", href: "#algorithms" },
    { title: "recombine & scale_and_accumulate", desc: "Stages'-order mirror recombination & magic-bias i128 carry", href: "#algorithms" },
    { title: "mul_add_shifted & invert_band", desc: "Factored stack twist table & middle products", href: "#algorithms" },
    { title: "sin_cos_turn & ANCHOR_BLOCK", desc: "Pure-core octant trig & 64-anchored SIMD root fill", href: "#twiddles" },
    { title: "DYN_FFT_CACHE & SliceFftTwiddles", desc: "Global RwLock cache vs zero-heap caller-lent tables", href: "#twiddles" },
    { title: "Lanes & by_arch!", desc: "Scalar, NEON, Wasm, AVX2, AVX-512 & core CPUID+XCR0", href: "#simd" },
    { title: "no_std & Words<N, SLOPE, EXTRA>", desc: "Zero-heap stack allocation & FNV-1a digest verification", href: "#tuning-nostd" },
    { title: "Benchmarks & Cycle Profile", desc: "AArch64 NEON speedups vs rustfft & pass_4 breakdown", href: "#performance" },
  ];

  function initSearch(apiCtrl) {
    const input = document.getElementById("search-input");
    const box = document.getElementById("search-results");

    function render(query) {
      const q = query.trim().toLowerCase();
      if (!q) {
        box.classList.remove("open");
        box.innerHTML = "";
        return;
      }
      const hits = SEARCH_INDEX.filter(
        (item) => item.title.toLowerCase().includes(q) || item.desc.toLowerCase().includes(q)
      ).slice(0, 8);

      if (!hits.length) {
        box.innerHTML = `<div class="search-item"><span class="search-item-desc">No matching symbols or subsystems.</span></div>`;
        box.classList.add("open");
        return;
      }

      box.innerHTML = hits
        .map(
          (h, idx) => `
          <a class="search-item" href="${h.href}" data-hit="${idx}">
            <span class="search-item-title">${escapeHtml(h.title)}</span>
            <span class="search-item-desc">${escapeHtml(h.desc)}</span>
          </a>`
        )
        .join("");
      box.classList.add("open");

      box.querySelectorAll(".search-item").forEach((el) => {
        el.addEventListener("click", () => {
          const hit = hits[Number(el.getAttribute("data-hit"))];
          if (hit && hit.apiTab && apiCtrl) apiCtrl.showTab(hit.apiTab);
          box.classList.remove("open");
          input.value = "";
        });
      });
    }

    input.addEventListener("input", () => render(input.value));
    document.addEventListener("click", (ev) => {
      if (!ev.target.closest(".sidebar-search")) box.classList.remove("open");
    });
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Boot everything once DOM is ready
  document.addEventListener("DOMContentLoaded", () => {
    initChrome();
    initArchMap();
    const apiCtrl = initApiExplorer();
    initPipelines();
    initCalculator();
    initStagesVisualizer();
    initDepthFirstVisualizer();
    initBalancedDigitPlayground();
    initSimdVisualizer();
    initTuningWorkbench();
    initPerfChart();
    initSearch(apiCtrl);
  });
})();
