# 10. Atomic Compositor Algebra (Axioms G1 - G4)

This specification defines the complete, minimal mathematical basis for non-destructive Photoshop-grade compositing, masking, grading, and directional optical blur inside the StockCut Core Engine.

Every visual effect is expressed strictly as a parameter instantiation or algebraic composition of four orthogonal mathematical operators (`G1` - `G4`) plus the existing Porter-Duff hardware algebra (`Axiom E2` in [08_boolean_compositing_and_transitions.md](file:///c:/Users/84352/Desktop/Video/math/08_boolean_compositing_and_transitions.md)). Zero effect-specific branches, zero hardcoded named presets, and zero additional C++ structs are introduced.

---

## 0. Premultiplied Color Space Invariant

Every texture and render target in StockCut stores premultiplied RGBA pixels $p = (c_r, c_g, c_b, a) \in [0, 1]^4$.
Safe branchless unpremultiplication is defined everywhere by:

$$a_{\text{safe}} = \max(a, \epsilon), \qquad \mathbb{1}_{a > \epsilon} \in \{0, 1\}, \qquad \tilde{c} = \operatorname{clamp}_{[0,1]}\!\left(\frac{c}{a_{\text{safe}}} \cdot \mathbb{1}_{a > \epsilon}\right), \qquad \epsilon = 10^{-5}$$

When $a = 0$, $\tilde{c} = (0, 0, 0)$ identically with zero division-by-zero and zero runtime branching.

For any normalized ramp coordinate $q \in [0, 1]$ and smoothness coefficient $h \in [0, 1]$, define the unified ramp interpolant:

$$H_h(q) = (1 - h)\,q + h\,q^2(3 - 2q)$$

- $h = 0$: exact linear identity ramp $H_0(q) = q$.
- $h = 1$: $C^1$-continuous cubic Hermite smoothstep $H_1(q) = 3q^2 - 2q^3$.

---

## 1. Axiom G1: Linear-Projection Level-Set & Boundary-Distribution Operator (`field_transfer`)

Let $\mathbf{w} = (w_r, w_g, w_b, w_a) \in \mathbb{R}^4$ be an arbitrary channel projection covector, $b \in \mathbb{R}$ a scalar bias, $\eta(p) \in \mathbb{R}$ an optional zero-mean spatial scalar perturbation (zero when $\alpha_{\text{noise}} = 0$), $t \in \mathbb{R}$ a level-set threshold, $\sigma \ge 0$ a transition half-width, $\delta \ge 0$ a boundary band half-width, $C_0, C_1, C_e \in \mathbb{R}^4$ the lower, upper, and boundary-contour RGBA states, and $(m, k_a, h, k_s) \in [0, 1]^4$ the RGB preservation, alpha transfer, Hermite smoothness, and source-alpha coupling scalars.

1. **Scalar Field Projection:**
   $$s = \operatorname{clamp}_{[0,1]}\!\big(w_r \tilde{c}_r + w_g \tilde{c}_g + w_b \tilde{c}_b + w_a a + b + \eta(p)\big)$$

2. **Smooth Heaviside Level-Set Partition:**
   $$\sigma_{\text{eff}} = \max(\sigma, \epsilon), \qquad q = \operatorname{clamp}_{[0,1]}\!\left(\frac{s - (t - \sigma_{\text{eff}})}{2\sigma_{\text{eff}}}\right), \qquad u = H_h(q)$$

3. **Distributional Level-Set Boundary Contour (Compactly Supported on $[t - \delta, t + \delta]$):**
   $$e = H_h\!\left(\operatorname{clamp}_{[0,1]}\!\left(1 - \frac{|s - t|}{\max(\delta, \epsilon)}\right) \cdot \mathbb{1}_{\delta > \epsilon}\right)$$

4. **Affine Color, Alpha & Emissive Contour Synthesis:**
   $$C_{\text{ramp}} = C_0 + (C_1 - C_0)\,u$$
   $$\tilde{c}_{\text{base}} = C_{\text{ramp},\text{rgb}} + (\tilde{c} - C_{\text{ramp},\text{rgb}})\,m$$
   $$a_{\text{gate}} = 1 + (a - 1)\,k_s$$
   $$a_{\text{out}} = \operatorname{clamp}_{[0,1]}\!\big(a_{\text{gate}} \cdot (1 + (C_{\text{ramp},a} - 1)\,k_a)\big)$$
   $$a_{\text{edge}} = \operatorname{clamp}_{[0,1]}\!\big(a_{\text{gate}} \cdot \operatorname{clamp}_{[0,1]}(C_{e,a}\,e)\big)$$
   $$a_{\text{final}} = \max(a_{\text{out}},\, a_{\text{edge}}), \qquad c_{\text{out}} = \operatorname{clamp}_{[0,1]}\!\big(\tilde{c}_{\text{base}}\,a_{\text{out}} + (C_{e,\text{rgb}} \cdot g_e)\,a_{\text{edge}}\big)$$

   *Note on emissive contour synthesis:* Where both $a_{\text{out}} > 0$ and $a_{\text{edge}} > 0$, the additive term $(C_{e,\text{rgb}} \cdot g_e)\,a_{\text{edge}}$ (with optional scalar gain $g_e \ge 0$, default $1.0$; pre-scaled into $C_{e,\text{rgb}}$ in CPU `FieldTransferLaw`) intentionally permits super-luminous premultiplied RGB ($c_{\text{out}} > a_{\text{final}}$), yielding physically accurate additive emissive glow under hardware premultiplied SrcOver `(ONE, ONE_MINUS_SRC_ALPHA)`.

### Theorem G1.1 (Exact Emergence of Pointwise Scalar Operators)
With zero branches or effect-specific identifiers, Axiom G1 reduces algebraically to:

| Derived Effect | Exact Parameter Instantiation | Proof / Output |
| :--- | :--- | :--- |
| **Hard Threshold / Ink Stamp** | $\mathbf{w} = \mathbf{w}_{709},\; \sigma \to 0,\; \delta=0,\; C_0=(0,0,0,1),\; C_1=(1,1,1,1),\; m=0,\; k_a=0$ | $\tilde{c}_{\text{out}} = H(Y - t)\,(1,1,1),\; a_{\text{out}} = a$ |
| **Duotone / Two-Stop Ramp** | $\mathbf{w} = \mathbf{w}_{709},\; t=0.5,\; \sigma=0.5,\; h=0,\; m=0,\; k_a=0$ | $\tilde{c}_{\text{out}} = \operatorname{mix}(C_0, C_1, Y),\; a_{\text{out}} = a$ |
| **Linear Levels $[L_0, L_1]$** | $t = \frac{L_0 + L_1}{2},\; \sigma = \frac{L_1 - L_0}{2},\; h=0,\; m=0$ | $u = \operatorname{clamp}(\frac{s - L_0}{L_1 - L_0}, 0, 1)$ |
| **Exact Luma-to-Alpha** | $\mathbf{w} = \mathbf{w}_{709},\; t=0.5,\; \sigma=0.5,\; h=0,\; C_{0,a}=0,\; C_{1,a}=1,\; m=1,\; k_a=1$ | $a_{\text{final}} = a \cdot Y,\; c_{\text{out}} = \tilde{c}\,(a \cdot Y)$ |
| **Inverted Luma-to-Alpha** | $\mathbf{w} = \mathbf{w}_{709},\; t=0.5,\; \sigma=0.5,\; h=0,\; C_{0,a}=1,\; C_{1,a}=0,\; m=1,\; k_a=1$ | $a_{\text{final}} = a \cdot (1 - Y),\; c_{\text{out}} = \tilde{c}\,(a(1-Y))$ |
| **Burning / Glowing Edge Dissolve** | $t(T) : 0 \to 1,\; \sigma=0.04,\; \delta=0.10,\; C_{0,a}=0,\; C_{1,a}=1,\; C_e=(1.5, 0.38, 0.05, 1),\; m=1,\; k_a=1$ | Solid where $s > t+\delta$; glowing ember $C_e$ at $|s-t|<\delta$; eroded to $0$ where $s < t-\delta$ |
| **Alpha Contour / Rim** | $\mathbf{w} = (0,0,0,1),\; \delta > 0,\; C_e = \text{rim},\; m=1,\; k_a=0$ | Emits contour $C_e$ along soft alpha boundary $a = t$ |

---

## 2. Axiom G2: Chromatic Subspace Metric & Selective Partition Operator (`chroma_gate`)

Let $K \in \mathbb{R}^3$ be an arbitrary target color vector, $\beta \in [0, 1]$ the metric interpolation between Euclidean distance and angular hue distance, $\tau \ge 0$ the tolerance radius, $\sigma \ge 0$ the transition softness, $S_{\min} \in [0, 1]$ the minimum chroma floor, $\iota \in [0, 1]$ the complement toggle, $g_{\text{in}} \ge 0$ the matched gain, $(\alpha_{\text{in}}, \alpha_{\text{out}}) \in [0, 1]^2$ the matched and complement alpha factors, $k_{\text{desat}} \in [0, 1]$ the complement desaturation, and $M, F \in [0, 1]^4$ optional recolor / complement tint vectors (channel `.w` = blend weight).

1. **Hybrid Chromatic Metric & Chroma Floor:**
   $$d_{\text{euc}} = \|\tilde{c} - K\|_2, \qquad d_{\text{ang}} = \operatorname{clamp}_{[0,1]}\!\left(1 - \frac{\langle \tilde{c}, K \rangle}{\max(\|\tilde{c}\|_2\,\|K\|_2,\; \epsilon)}\right)$$
   $$d = (1 - \beta)\,d_{\text{euc}} + \beta\,d_{\text{ang}}, \qquad S = \max(\tilde{c}_r, \tilde{c}_g, \tilde{c}_b) - \min(\tilde{c}_r, \tilde{c}_g, \tilde{c}_b)$$

2. **Smooth Indicator Function $\mu \in [0, 1]$:**
   $$\sigma_{\text{eff}} = \max(\sigma, \epsilon)$$
   $$g_d = 1 - H_1\!\left(\operatorname{clamp}_{[0,1]}\!\left(\frac{d - (\tau - \sigma_{\text{eff}})}{2\sigma_{\text{eff}}}\right)\right), \qquad g_s = H_1\!\left(\operatorname{clamp}_{[0,1]}\!\left(\frac{S - (S_{\min} - \sigma_{\text{eff}})}{2\sigma_{\text{eff}}}\right)\right)$$
   $$\mu_0 = g_d \cdot g_s, \qquad \mu = (1 - \iota)\,\mu_0 + \iota\,(1 - \mu_0)$$

3. **Subspace Partition Synthesis:**
   $$\tilde{c}_{\text{in}} = \operatorname{mix}\!\big(\operatorname{clamp}_{[0,1]}(\tilde{c} \cdot g_{\text{in}}),\; M_{\text{rgb}},\; M_a\big)$$
   $$Y = 0.2126\,\tilde{c}_r + 0.7152\,\tilde{c}_g + 0.0722\,\tilde{c}_b$$
   $$\tilde{c}_{\text{out}} = \operatorname{mix}\!\big(\operatorname{mix}(\tilde{c},\; (Y,Y,Y),\; k_{\text{desat}}),\; F_{\text{rgb}},\; F_a\big)$$
   $$\tilde{c}_{\text{final}} = \operatorname{clamp}_{[0,1]}\!\big(\operatorname{mix}(\tilde{c}_{\text{out}}, \tilde{c}_{\text{in}}, \mu)\big), \qquad a_{\text{final}} = a \cdot \operatorname{clamp}_{[0,1]}\!\big(\operatorname{mix}(\alpha_{\text{out}}, \alpha_{\text{in}}, \mu)\big)$$
   $$p_{\text{final}} = (\tilde{c}_{\text{final}}\,a_{\text{final}},\; a_{\text{final}})$$

### Theorem G2.1 (Exact Emergence of Selective Color & Chroma Keying)

| Derived Effect | Exact Parameter Instantiation | Proof / Output |
| :--- | :--- | :--- |
| **Selective-Red B&W** | $K=(1,0,0),\; \beta=1,\; \tau=0.35,\; S_{\min}=0.18,\; k_{\text{desat}}=1,\; \alpha_{\text{in}}=\alpha_{\text{out}}=1$ | Preserves red pixels ($\mu=1$); converts all other hues & grays to BT.709 grayscale ($\mu=0$) |
| **Chroma Key (Green/Blue Screen)** | $K=(0,1,0),\; \beta=0.6,\; \alpha_{\text{in}}=0,\; \alpha_{\text{out}}=1,\; k_{\text{desat}}=0$ | Key color becomes transparent ($a_{\text{final}}=0$); non-key subject unchanged |
| **Color Replacement** | $K = C_{\text{src}},\; M = (C_{\text{dst}}, 1),\; k_{\text{desat}}=0,\; \alpha_{\text{in}}=\alpha_{\text{out}}=1$ | Replaces subspace near $K$ with $C_{\text{dst}}$ |
| **Chromatic Alpha Matte** | $K = C_{\text{target}},\; \alpha_{\text{in}}=1,\; \alpha_{\text{out}}=0$ | Isolates only pixels matching $K$ into alpha channel |

---

## 3. Axiom G3: Affine Vector-Field Directional Convolution (`affine_blur`)

Let $p \in [0, 1]^2$ be normalized texture coordinates, $C = (c_x, c_y)$ the field origin, $\mathbf{d} = (d_x, d_y)$ linear translation displacement, $k_{\text{rad}} \in \mathbb{R}$ radial dilation, $k_{\text{spin}} \in \mathbb{R}$ angular vorticity, $\Delta_{\text{rgb}} \in \mathbb{R}$ chromatic dispersion, $\sigma > 0$ Gaussian width, and $k_{\text{clamp}} \in [0, 1]$ boundary clamp mode.

1. **Affine Velocity Field:**
   $$\mathbf{r}(p) = p - C, \qquad \mathbf{v}(p) = \mathbf{d} + k_{\text{rad}}\,\mathbf{r}(p) + k_{\text{spin}}\,(-r_y(p),\, r_x(p))$$

2. **Symmetric 17-Tap Gaussian Integral along $\mathbf{v}(p)$:**
   $$s_i = \frac{i}{8} \in [-1, 1]\;\;(i = -8 \dots +8), \qquad w_i = \exp\!\left(-\frac{s_i^2}{2\sigma^2}\right)$$
   $$I_{\text{out}}(p) = \frac{\sum_{i=-8}^{8} w_i \, \hat{I}\big(p + s_i\,\mathbf{v}(p)\big)}{\sum_{i=-8}^{8} w_i}$$
   where chromatic dispersion evaluates channel trajectories $R, G, B$ at offsets $(s_i + \Delta_{\text{rgb}}),\, s_i,\, (s_i - \Delta_{\text{rgb}})$ along $\mathbf{v}(p)$ (and alpha at $s_i$), and boundary attenuation is branchless: $\text{mask}(q) = \operatorname{mix}(\mathbb{1}_{q \in [0,1]^2},\; 1,\; k_{\text{clamp}})$.

### Theorem G3.1 (Unification of Optical Motion, Zoom, Spin & Dispersion Blurs)
- **Linear Motion / Whip-Pan Blur:** $k_{\text{rad}} = 0,\; k_{\text{spin}} = 0,\; \mathbf{d} = (\cos\theta, \sin\theta)\cdot r$.
- **Radial Zoom Blur:** $\mathbf{d} = 0,\; k_{\text{spin}} = 0,\; k_{\text{rad}} \neq 0$.
- **Spin / Rotational Blur:** $\mathbf{d} = 0,\; k_{\text{rad}} = 0,\; k_{\text{spin}} \neq 0$.
- **Spiral Vortex + Optical RGB Streak:** $k_{\text{rad}} \neq 0,\; k_{\text{spin}} \neq 0,\; \Delta_{\text{rgb}} \neq 0$.

---

## 4. Axiom G4: Compositional Luma Track Matte & Scoped Backdrop Adjustment Layer

### 4.1 Luma Track Matte = Algebraic Composition $G_1 \circ E_2$
Zero new `Blend` enum values and zero new renderer branches are introduced. Any Luma Track Matte operation between destination accumulator $A$ and source layer $B$ is the exact functional composition of Axiom G1 (linear BT.709 luma $\to$ alpha transfer) followed by hardware Porter-Duff Axiom E2:

$$\text{luma-op}(A, B) \;\equiv\; \text{PD}_{\text{op}}\!\Big(A,\; G_1^{\text{luma}\to\alpha}(B)\Big)$$

$$\text{inv-luma-op}(A, B) \;\equiv\; \text{PD}_{\text{op}}\!\Big(A,\; G_1^{(1-\text{luma})\to\alpha}(B)\Big)$$

Because $G_1$ has `abi=COLOR`, `fuse.cpp` automatically fuses it into the same single GPU fragment pass as any preceding color effect on $B$, and `renderer.cpp` Theorem E2.2 (`AllowAnnihilate` scratch RT) automatically enforces exact outside-quad annihilation for `luma-clip` and `luma-intersect`.

### 4.2 Scoped Backdrop Adjustment Layer
An Adjustment Layer (`type: "adjustment"` or any layer declaring `backdrop-filter`) carries `spec_f::ADJUSTMENT | spec_f::BACKDROP` (bit 10 of existing `Spec::flags`, 0 extra bytes, 0 new structs). Let $B$ be the current framebuffer contents of the enclosing render target (`sceneFbo_` at root, or isolated `div` FBO inside a `div` scope), $F$ be ANY attached filter/shader chain (`filter`, `backdrop-filter`, `field_transfer`, `chroma_gate`, `affine_blur`, or external `.zip` GLSL), and $\alpha_M \in [0, 1]$ the layer opacity/mask coverage:

$$I_{\text{after}} = (1 - \alpha_M)\,B + \alpha_M\,F(B) = \operatorname{mix}\!\big(B,\; F(B),\; \alpha_M\big)$$

On GPU, the tight viewport AABB of the adjustment quad is Y-flip blitted once from `targetFbo` into a pooled tight RT `bgRt` (aligning screen-oriented `targetFbo` into self-dual Y-down `v=0`-at-top UV space), filtered through `execute_item_gpu_spec` with `customInTex = bgRt.tex`, and composited back using hardware constant-alpha interpolation (`GL_CONSTANT_ALPHA`, `GL_ONE_MINUS_CONSTANT_ALPHA` with `glBlendColor(0,0,0,alpha)` when `blend == Normal`) — preserving anti-aliased semi-transparent edges inside isolated `div` scopes with **zero double-compositing**.

---

## 5. Complexity & Architectural Invariants Contract

| Kernel | Location | Runtime `if` | Loops (`for`/`while`) | `Block::get_value` | New Structs |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `law::eval_field_transfer` | `native/property/law.h` | 0 | 0 | 100% (`FieldTransferLaw = Block<24,1>`) | 0 |
| `law::eval_chroma_gate` | `native/property/law.h` | 0 | 0 | 100% (`ChromaGateLaw = Block<24,1>`) | 0 |
| `law::eval_affine_field` | `native/property/law.h` | 0 | 0 | Pure `Vec4f` | 0 |
| `law::eval_gaussian_weight` | `native/property/law.h` | 0 | 0 | Pure scalar | 0 |
| `law::eval_adjustment_mix` | `native/property/law.h` | 0 | 0 | Pure `Vec4f` | 0 |
| `field_transfer` / `chroma_gate` / `affine_blur` | `native/effect/registry.cpp` | Lazy 0B when unused | 17-tap fixed GPU unroll (`affine_blur`) | Auto-fusable in `fuse.cpp`, keyframable via `effects[].tracks` | 0 |
