# Fiber ropes to real-time rods: prior art and validation targets

**Summary.** We found no published work that runs the full learned-rope chain: a fiber- or wire-level rope simulation with contact, friction and stochastic fiber strength, distilled into a learned material model with damage and random strength, then deployed in a real-time interactive rod solver, in the browser or anywhere else. Every link exists on its own. Durville's MULTIFIL simulates up to **1422 individually modelled strands** with contact-friction, but it is quasi-static, implicit, CPU-based and has no stochastic breakage ([HAL](https://hal.archives-ouvertes.fr/hal-00718130)). Sperl et al. 2020 and Feng et al. 2024 homogenize yarn-level cloth into a (neural) energy for fast solvers, but without damage and not for 1D ropes ([ISTA](https://visualcomputing.ist.ac.at/publications/2020/HYLC/), [Feng 2024](https://wanghmin.github.io/publication/feng-2024-nah/Feng-2024-NAH.pdf)). Schommartz et al. 2024 learn a physics-augmented beam potential, but only for elastic behaviour, offline, from 3D cross-section simulations ([arXiv 2407.00640](https://arxiv.org/abs/2407.00640v2)). Li et al. 2025 break strand-bundle tree branches in real time, using a heuristic wood model rather than a derived one ([project](https://storage.googleapis.com/pirk.io/projects/stressful/index.html)). The defensible novelty claim is: "to our knowledge, no prior work derives rope strength and failure statistics from fiber-level simulation with stochastic fiber strength and friction and deploys them in a real-time rope simulator". The learned *random strength* output is a second novel element, because no neural constitutive model that learns a Weibull-type strength distribution was found. For phase 2 validation, the strongest open targets are:

- the Weller et al. nylon bedding-in and dynamic-stiffness laws, with open time-series data;
- a measured UIAA drop curve (9.2 kN at about 160 ms, 1.14 m elongation);
- the BSEE polyester cut-strand tests;
- Milne & McLaren and CMC knot efficiencies;
- Kane's capstan friction coefficients.

The weak spots are D/d strength curves for synthetic rope, break strength versus strain rate, rubber hysteresis percentages, and instrumented snatch-recovery loads. For all four only manufacturer data, snippets, or nothing at all was found.

### Top design lessons

| # | Lesson | Evidence | Phase |
|---|---|---|---|
| 1 | Learn the **material law**, not the dynamics. Keep the rod solver for inextensibility, contact and stability, and learn only energy, stress and history. Learned-law models generalize to new geometries and boundary conditions far better than learned-dynamics baselines. | NCLaw ([PMLR](https://proceedings.mlr.press/v202/ma23a.html)); GNS/MGN rollout drift; NeDO divergence on extreme motion ([GitHub](https://github.com/zhojyu/nedo)) | 2, 3 |
| 2 | Use a scalar **energy NN over Cosserat strain invariants**, with forces and moments obtained as gradients. Add analytic normalization and growth terms so that energy and force are zero at the rest strain and behave correctly at extremes. | Le, Yvonnet & He 2015 ([HAL](https://hal-upec-upem.archives-ouvertes.fr/hal-01165987)); Linden et al. 2023 ([arXiv](https://arxiv.org/abs/2302.02403v2)); Schommartz et al. 2024 ([arXiv](https://arxiv.org/abs/2407.00640v2)) | 2 |
| 3 | Make the energy **convex in the elastic strains** (ICNN) and **C²-smooth** (softplus/SiLU, not ReLU). Train with Sobolev losses on forces, moments and stiffness, not only on energy. Hessian smoothness is what keeps large-step implicit solves stable. | Klein et al. 2022 ([arXiv](https://arxiv.org/abs/2106.14623v2)); Feng et al. 2024; Vlassis & Sun 2021 ([core.ac.uk](https://core.ac.uk/download/395050625.pdf)) | 2, 3 |
| 4 | **Keep chirality.** Ropes have physical tension–twist coupling, so the symmetry constraint must not symmetrize it away. A point-symmetry constraint (rather than transverse isotropy) is one option. | Schommartz et al. 2024; Costello strand theory ([Springer](https://link.springer.com/book/10.1007/978-1-4612-1970-5)) | 2 |
| 5 | Make history variables **explicit and labelled** (plastic strain, damage), exported from the fiber simulation, with thermodynamically admissible evolution and monotone damage. Avoid latent RNN states: they are identifiable only up to a linear transform and are not step-size consistent. | TANN ([arXiv 2005.12183](https://arxiv.org/abs/2005.12183)); Fuhg et al. 2023 ([arXiv](https://arxiv.org/abs/2210.08343v1)); arXiv [2605.14179](https://arxiv.org/pdf/2605.14179); Bonatti & Mohr 2022 ([via Wu & Noels](https://orbi.uliege.be/bitstream/2268/313844/1/2024_CMAME_SCRNN.pdf)) | 2 |
| 6 | **Regularize softening damage** along the rod, with a length scale tied to segment length. Otherwise failure becomes discretization-dependent. | Gradient-enhanced PANN damage ([arXiv 2604.03411](https://arxiv.org/html/2604.03411)) | 2, 3 |
| 7 | Keep **strength statistics parametric**: the network outputs Weibull scale and shape (or a quantile function) conditioned on construction and damage, and strength is sampled once per segment at initialization with weakest-link length scaling. This stays calibratable against fiber-bundle theory. | Learned-model notes, Q3 inference; no NN-Weibull precedent found | 2, 3 |
| 8 | Sample **loading paths**, not only states (GP or random-walk histories with unloading and reloading, combined bend–twist–tension), and add states mined from the target solver. | Logarzo et al. 2021 ([MaRDI](https://portal.mardi4nfdi.de/wiki/Publication:2020776)); Ghavamian & Simone 2019 ([TU Delft](https://repository.tudelft.nl/file/File_f5e4418e-f35c-4ab0-8462-bc2f344d61bf)); Kalina et al. FE-ANN ([arXiv](https://www.doi.org/10.48550/arXiv.2207.01045)) | 1→2 |
| 9 | **Nondimensionalize** inputs and outputs (ε, κD, twist·D, rate × time scale, energy/EA) and condition on geometry, so one network spans diameters. | Schommartz radius-scaling augmentation | 2 |
| 10 | Ship to WGSL as a **small MLP or a distilled analytic/sparse form**, clamp inputs to the training hull, and blend to an analytic fallback outside it. | Feng et al. 2024 (NN → analytic basis); CANN sparse laws ([arXiv 2610.40260](https://arxiv.org/pdf/2610.40260)); NeDO failure mode | 3 |
| 11 | Fiber-level solver: XPBD quaternion Cosserat rods, a direct/Newton solve for stiff fibers, persistent fiber–fiber contact, and "start interpenetrating, push apart" initial geometry. | Kugelstadt & Schömer 2016 ([EG DL](https://diglib.eg.org/handle/10.2312/sca20161234)); Deul et al. 2018 ([RWTH](https://animation.rwth-aachen.de/publication/0557/)); Cirio 2014 [M]; Do, Durville & Davies 2015 ([Ifremer](https://archimer.ifremer.fr/doc/00245/35647)) | 1 |
| 12 | Rope dissipation is **hysteretic (friction-like), not viscous**. Loop area per cycle is roughly frequency-independent, and in drop tests little energy is dissipated before peak force. Model dissipation as interfiber friction or rate-independent hysteresis, not as a Kelvin–Voigt dashpot active from t = 0. | Weller et al. 2015 ([PDF](https://archimer.ifremer.fr/doc/00250/36120/35799.pdf)); Leuthäusser 2015 ([PDF](https://www.sigmadewe.com/fileadmin/user_upload/pdf-Dateien/SEILPHYSIK.pdf)) | 1, 2 |

**Quality legend used throughout.** For related work: **[V]** means bibliographic data was confirmed by a search or page fetch during the research; **[M]** means the item comes from bibliographic memory or prior knowledge and was not re-verified. For validation data: **[PR]** peer-reviewed, full text read; **[PR-abs]** peer-reviewed, only abstract or summary seen; **[STD]** standard or regulation; **[GOV]** government or agency report; **[TECH]** technical report, not peer-reviewed; **[MFR]** manufacturer, distributor or retailer; **[HB]** handbook or national-body guidance; **[CONF]** conference or practitioner test report; **[EDU]** education journal or teaching material; **[LOW]** blog, forum or wiki. **snippet only** means the value came from a search-engine snippet and the page itself was not opened. Percentages or fits marked "derived" were computed by the research notes, not published by the source.

---

## Related work

### Strand theory predicts stiffness and torque coupling, but never strength

Classical strand theory treats each wire as a Love/Kirchhoff thin curved rod wound helically around a core. It predicts the coupled axial–torsional stiffness, wire stresses, inter-wire contact forces and sheave bending, but not fatigue, failure location or strength. Costello's *Theory of Wire Rope* is the canonical form ([Springer](https://link.springer.com/book/10.1007/978-1-4612-1970-5)) [V]. Feyrer's *Wire Ropes* is the empirical counterpart, covering breaking strength, bending-fatigue endurance over sheaves as a regression on tension and D/d, and discard criteria ([Springer 2015](https://www.springer.com/de/book/9783642549953)) [V]. In that literature, strength comes from wire break-load sums with spinning-loss factors or from statistics, not from mechanics. A fiber-level simulator that *predicts* strength and failure location from Weibull fiber strength plus friction is therefore outside what the classical models can do.

The standard experimental benchmark is Utting & Jones. Their 1985 strand tensile tests used conical resin grips that gave full fixity, partial torsional restraint or free ends ([Scilit](https://scilit.com/publications/bd59dd6ac9f6cc5de1353faeb597d1e0)) [V]. Their 1987 two-part *Int. J. Mech. Sci.* papers on 7- and 19-wire strands are [M]. Jiang et al. 1999 validate their concise helical-symmetry FE strand model against "Costello and Utting & Jones", which confirms the pair as the standard reference ([MaRDI](https://portal.mardi4nfdi.de/wiki/Publication:1960861)) [V]. Foti & Martinelli 2016 sit between theory and solid FE: a corotational beam model with wire sliding, friction and hysteretic bending from residual stranding contact forces ([Polimi preprint](https://re.public.polimi.it/bitstream/11311/998141/2/Paper%20IJSS%20-%20Accepted.pdf)) [V].

Solid 3D FE strand models remain limited to short segments of a few dozen wires. Examples are Judge et al. 2012 in LS-DYNA ([Manchester](https://research.manchester.ac.uk/en/publications/full-3d-finite-element-modelling-of-spiral-strand-cables/)) [V] and Stanova et al. 2015 in ABAQUS/Explicit ([BL](https://eld.bl.uk/catalog/100112659611_0x000001)) [V]. These cost limits are the reason beam-per-wire and rod-per-fiber methods exist. The notes propose a validation ladder for our solver. First, the stiffness and torque–twist of a 7-wire strand against Costello and Utting & Jones in the elastic, frictionless limit. Second, bending stiffness that falls from the "stuck" bound to the "slip" bound once friction is exceeded, as in Foti & Martinelli and the Papailiou-type hysteresis (Papailiou 1997 not verified).

### Synthetic-rope models chain levels and fail components, but never resolve fibers

Synthetic-rope models are hierarchical (fibre → yarn → strand → rope), and each level applies helical mechanics with friction. TTI's Fibre Rope Modeller predicts tension–extension and torque–twist from fibre properties and construction. Leech added splices and cyclic modulus, plus a fibre-friction model that depends on contact orientation ([Strathclyde thesis](https://stax.strath.ac.uk/downloads/cc08hf952?locale=en); [Leech 2002, MaRDI](https://portal.mardi4nfdi.de/wiki/Publication:1614098)) [V]. Ghoreishi et al. 2007 give closed-form axial stiffness for 1+6 and multilayer fibrous structures, with good agreement on two tested structures ([Ifremer](https://archimer.ifremer.fr/doc/00000/2595/2210.pdf)) [V].

The closest engineering analogue to our Weibull failure with friction-mediated load recovery is the UT Austin / OTRC model of Rungamornrat, Beltran & Williamson. It tracks component failure and cross-section reconfiguration, and it "accurately predicts the capacity of the damaged ropes" but overestimates failure strain ([OTRC](https://otrc.tamu.edu/research/publications/mechanics-of-materials/polyester-rope-analysis-tool/b169/)) [V]. None of these models simulates individual fibres with stochastic strength across a full rope cross-section. The fibre-bundle statistics that would give the analytical baseline for our Weibull results, Daniels 1945 and Phoenix 1979, were not verified [M].

### Durville's MULTIFIL is the fiber-resolved precedent at about 10³ strands

Durville's implicit FE code represents each fibre as an enriched finite-strain beam. Contact-friction, including self-contact, is detected on intermediate geometries and enforced through contact elements. It has simulated knot tightening in monofilament and multifilament yarns down to a force-free knot ([Comput. Mech. 2012, HAL](https://hal.archives-ouvertes.fr/hal-00673989)) [V]. It has also handled braided synthetic ropes at yarn scale, validated against tensile tests ([Do, Durville & Davies 2015](https://archimer.ifremer.fr/doc/00245/35647)) [V], and ITER cables: 144-strand sub-cables, 237-strand petals validated against a **1422-strand** full cable ([HAL](https://hal.archives-ouvertes.fr/hal-00718130); [Unibo postprint](https://cris.unibo.it/retrieve/1ac5025d-2fa8-4b81-9e83-daa303e57327/104_R_2022_postprint.pdf)) [V]. Do et al. explicitly ruled out filament-level modelling because the rope "includes tens of thousands filaments". A GPU XPBD solver that reaches 10⁴–10⁵ fibers, even with lower accuracy per fiber, is therefore a scale contribution, provided it is anchored to Durville-type results on small cases.

A 2026 study shows that graphics-style discrete elastic rods can match rope-friction experiments. Sabater, Park, Crassous, Neukirch & Reis measured the frictional sliding strength of clove-hitch and capstan configurations with elastomeric rods, metal wires and braided ropes. Both 3D FEM and DER reproduce the superlinear scaling they found ([arXiv 2604.06962](https://arxiv.org/abs/2604.06962)) [V]. This is a direct qualitative target for our knot and capstan scenarios.

### The graphics rod lineage supplies the solver; yarn-level cloth supplies the pipeline

Our phase-1 stack maps onto a well-established lineage.

- **Base formulation.** Kugelstadt & Schömer 2016 couple quaternion segment orientations to positions in PBD, and report more than an order of magnitude speedup over earlier position-based rods ([EG DL](https://diglib.eg.org/handle/10.2312/sca20161234)) [V]. XPBD (Macklin et al. 2016) makes stiffness independent of timestep and iteration count [M].
- **Stiff fibers.** Deul et al. 2018 replace Gauss-Seidel with Newton iterations and a linear-time direct solve over acyclic constraint graphs. This handles rods with tens of thousands of segments, two orders of magnitude faster than original XPBD for stiff, inextensible rods ([RWTH](https://animation.rwth-aachen.de/publication/0557/)) [V]. That matters because fibers are stiff in stretch, where Jacobi/Gauss-Seidel XPBD converges poorly.
- **Recent alternative.** Stable Cosserat Rods (SIGGRAPH 2025) is the newest position-level option ([PDF](https://graphics.cs.utah.edu/research/projects/stable-cosserat-rods/Stable_Cosserat_Rods-SIGGRAPH25.pdf)) (authors and DOI not extracted).
- **Knots and contact.** CoRdE and its adaptive contact model handled knots and tangles at interactive rates ([SCA 2007](https://cg.informatik.uni-freiburg.de/publications/2007_SCA_ropes.pdf); [EG 2008](https://diglib.eg.org/handle/10.2312/CGF.v27i2pp497-506)) [V]. Discrete Elastic Rods ([DOI](https://doi.org/10.1145/1360612.1360662)) [M] is the reduced-coordinate alternative.
- **Many-rod persistent contact.** Kaldor et al. 2008/2010 [M] and Cirio et al. 2014 [M] are the closest analogue to fiber-level rope. Cirio's persistent crossing nodes with sliding DOFs suit twisted rope, where fiber neighbours rarely change.
- **Implementation platform.** NVIDIA Warp provides JIT-compiled CUDA kernels with built-in XPBD and differentiable simulation ([GitHub](https://github.com/NVIDIA/warp)) [M, not fetched].

The direct methodological precedent for "fiber sim → macroscopic material → fast solver" is Sperl, Narain & Wojtan 2020. They fit many periodic yarn-level simulations into a hyperelastic energy for a thin-shell solver, yielding fabric material models without physical test rigs ([DOI](https://doi.org/10.1145/3386569.3392412)) [V]. Feng, Wang, Yang & Xu 2024 add the neural step. They identify smoothness of the NN energy's second derivatives as the key to implicit-solver stability, and they convert the trained network into analytic basis functions to avoid differentiating through it at runtime, for about a two-order-of-magnitude speedup ([ACM](https://dl.acm.org/doi/fullHtml/10.1145/3641519.3657411)) [V]. Neither models damage or 1D ropes.

On the breaking side, graphics practice is weak. Rungjiratananon et al. 2011 note that strain limiting makes string tearing hard and use chain shape matching instead ([PDF](https://web.media.mit.edu/~bandy/string/MIG11string.pdf)) [V]. Hobbyist GPU ropes delete a segment past a fixed stretch, for example `BREAK_THRESHOLD 1.5f` ([METU blog](https://blog.metu.edu.tr/e252216/?p=14)). Li et al. 2025 break strand-bundle branches interactively with Cosserat rods and remeshing, and state that earlier methods did not allow real-time exploration of breaking wood ([DOI](https://doi.org/10.1145/3721238.3730745)) [V]. This contrast is the strongest motivation for a physically derived failure criterion.

### Physics-constrained neural constitutive models give the architecture

The data-driven homogenization line set out the pipeline: micro-simulations, sampled macro-strain paths, and an NN that replaces the RVE call. Le, Yvonnet & He 2015 learned an effective strain-energy density and differentiated it for stress, which is the template for "energy NN → forces by autodiff" ([HAL](https://hal-upec-upem.archives-ouvertes.fr/hal-01165987)). Black-box RNNs captured path dependence, but they extrapolate poorly and are not step-size consistent ([Mozaffar et al. 2019, PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6936363/)). Bonatti & Mohr 2022 showed that GRU surrogates change their answer with strain-increment size. This is a mandatory consideration for a real-time solver with variable or sub-stepped dt.

By 2023–2025 the consensus recipe had settled. A scalar potential is evaluated over invariants for objectivity and symmetry. ICNN convexity gives polyconvexity and hence stability ([Klein et al. 2022](https://arxiv.org/abs/2106.14623v2)). Normalization and growth terms give zero energy and stress at rest ([Linden et al. 2023](https://arxiv.org/abs/2302.02403v2)). Stress comes by autodiff, and internal variables follow a learned rate that respects Clausius–Duhem ([TANN](https://arxiv.org/abs/2005.12183)). Two refinements matter for us. Fuhg et al. 2023 keep the plasticity structure (yield surface, return map) classical and learn only components, reporting extrapolation far outside training data ([arXiv](https://arxiv.org/abs/2210.08343v1)). As'ad, Avery & Farhat 2022 enforce dynamic and material stability and run a woven-fabric canopy in an explicit dynamics code ([NSF PAR](https://par.nsf.gov/servlets/purl/10347759)), which is the closest "textile NN law in explicit dynamics" example. The review by Fuhg, De Lorenzis et al. is the reference map of the field ([arXiv 2405.03658](https://arxiv.org/pdf/2405.03658)). An ICNN trained on discrete fiber-network simulations ([arXiv 2403.13357](https://arxiv.org/html/2403.13357v3)) is the closest "fiber sim → energy NN" analogue in continuum mechanics.

For damage, thermodynamically consistent NN models now exist, mostly as 2024–2026 preprints. Examples are an LSTM dissipation model ([arXiv 2403.18310](https://arxiv.org/pdf/2403.18310)), directional damage PANNs ([Springer 2026](https://link.springer.com/article/10.1007/s00366-026-02442-x)) and gradient-enhanced PANN damage in JAX-FEM ([arXiv 2604.03411](https://arxiv.org/html/2604.03411)). None learns a stochastic strength distribution. Probabilistic work uses GP emulators ([ResearchGate](https://www.researchgate.net/publication/372402853_Functional_order-reduced_Gaussian_Processes_based_machine-learning_emulators_for_probabilistic_constitutive_modelling)) or classical stochastic fiber-network statistics ([arXiv 2110.09307](https://arxiv.org/pdf/2110.09307)). A 2025 review notes that ML fibre-strength models output a single value without uncertainty ([Polymer Composites](https://4spepublications.onlinelibrary.wiley.com/doi/10.1002/pc.71861?af=R)).

For 1D structures, the single closest prior work is Schommartz, Klein, Alzate Cobo & Weeger 2024. It uses a feed-forward potential of beam strains and curvatures, gives forces and moments as gradients, offers transverse-isotropy or point-symmetry options, and adds radius-scaling augmentation for geometry conditioning ([arXiv 2407.00640](https://arxiv.org/abs/2407.00640v2)). It is elastic only, has no history or damage, and is not real-time. A wire-level cable surrogate exists for overhead conductors, but it predicts fatigue stress fields, not a rod law ([BL](https://eld.bl.uk/catalog/100143508221_0x000001)). A US patent claims training an NN on yarn-model strain→stress as a homogenized yarn law ([US8170842B2](https://patents.google.com/patent/US8170842)), so it is prior art to cite.

### Learned simulators are the wrong tool here; learned laws inherit solver stability

There are two families. Learned simulators replace the integrator: GNS and MeshGraphNets [M], the self-supervised energy-loss garment models SNUG and HOOD [M], and the learned optimizer NeDO ([GitHub](https://github.com/zhojyu/nedo)). Learned material laws keep the solver. NCLaw learns elastic and plastic return-map networks inside MPM from a single trajectory, and generalizes to new geometries, boundary conditions and longer horizons, orders of magnitude more accurately out of distribution than learned-dynamics baselines ([PMLR](https://proceedings.mlr.press/v202/ma23a.html)). NeDO reportedly reaches about 65 FPS on a 45k-triangle outfit but diverges on an extreme breakdance sequence at 5 iterations. These figures are from a secondary summary only ([ai-tldr](https://ai-tldr.dev/releases/nvidia-dut-neural-deformable-optimizer/)), but they are a concrete warning about learned components without safeguards.

Robotics deformable-linear-object models learn trajectory dynamics or residuals for one specific cable. DEFORM combines differentiable DER with a learned residual ([arXiv 2406.05931](https://arxiv.org/html/2406.05931v4)). A KU Leuven neural ODE learns interaction forces on a pseudo-rigid chain ([arXiv 2407.03476](https://arxiv.org/html/2407.03476v1)). RopeDreamer reports that GNN/RNN rope models self-intersect and stretch links ([arXiv 2604.28161](https://arxiv.org/html/2604.28161)). None of these transfers across constructions, models damage, or derives from fiber physics. Our design sits in the NCLaw/PANN family, with supervised training data from fiber-level simulations instead of observed motion.

On deployment, no neural *mechanical* constitutive model running in WebGPU/WGSL was found. The nearest precedents are fused neural appearance shaders ([USPTO](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12700165)), mobile-GPU NN inference via shaders ([arXiv 1907.01989](https://arxiv.org/pdf/1907.01989)), and non-learned real-time WebGPU cloth ([arXiv 2507.11794](https://arxiv.org/pdf/2507.11794)), which shows WebGPU compute is sufficient.

### Closest neighbours to the learned-rope chain

| Work | Fiber/micro sim | Learned law | Damage / strength | Real time | Missing vs ours |
|---|---|---|---|---|---|
| Schommartz et al. 2024 ([arXiv](https://arxiv.org/abs/2407.00640v2)) | 3D cross-section FE | PANN beam potential | No | No | Fibers, friction, history, real time |
| Feng et al. 2024 ([ACM](https://dl.acm.org/doi/fullHtml/10.1145/3641519.3657411)) | Yarn-level cloth | Neural homogenized energy, distilled | No | Fast large-step | 1D rope, damage, browser |
| Sperl et al. 2020 ([ISTA](https://visualcomputing.ist.ac.at/publications/2020/HYLC/)) | Periodic yarn sims | Fitted energy | No | Fast | Neural, damage, 1D |
| ICNN fiber networks ([arXiv 2403.13357](https://arxiv.org/html/2403.13357v3)) | Discrete fiber networks | Convex energy NN | No | No | Rods, damage, real time |
| Rungamornrat / Beltran / Williamson ([OTRC](https://otrc.tamu.edu/research/publications/mechanics-of-materials/polyester-rope-analysis-tool/b169/)) | Component-level rope | No | Progressive component failure | No | Fibers, stochastic strength, real time |
| Li et al. 2025 ([DOI](https://doi.org/10.1145/3721238.3730745)) | Strand bundles | No (heuristic wood) | Breaking | Yes | Derived failure law |
| Durville MULTIFIL ([HAL](https://hal.archives-ouvertes.fr/hal-00673989)) | Up to 1422 strands, contact-friction | No | No | No | Stochastic breakage, learning, real time |
| DEFORM ([arXiv](https://arxiv.org/html/2406.05931v4)) | No (real data) | Learned residual on DER | No | Yes | Micro-physics, damage |

---

## Validation targets for phase 2

Simulator scenarios referenced in the "how we use it" lines: **tensile**, **bending over a bar**, **cut fibers**, **cyclic**, **dynamic/drop**, **bungee**, **towing**, **knots**, **capstan**.

### Bending over a sheave: wire rope keeps 50% at D/d = 1 and 95% at D/d = 40

The wire-rope curve derived from the Wire Rope Technical Board is the only well-documented static D/d curve. Its numbers come from a weighted average of 458 tests on 6x19 and 6x37 class ropes. The HMPE values practitioners quote are identical at low D/d, which suggests one generic curve is being reused. No primary numeric D/d efficiency table was found for polyester, nylon, a 1x7 strand, or shock cord.

| Quantity | Value | Conditions | Source | Quality |
|---|---|---|---|---|
| Static efficiency at D/d = 1 | 50% of catalogue MBS | 6x19/6x37 class, static, over pins/thimbles; WRTB average of 458 tests | [Unirope](https://www.unirope.com/relative-service-life-loss-strength-pins-why-multistrand-ropes/) | MFR citing industry data |
| Static efficiency at D/d = 40 | ≥ 95% ("loss of up to 5%") | Same | [Unirope](https://www.unirope.com/relative-service-life-loss-strength-pins-why-multistrand-ropes/) | MFR |
| Efficiency at D/d = 1/2/4/6/8/10/15/20/30/40 | 50/65/75/79/83/86/89/91/93/95% | Crosby table; example: 1/2" rope on 10" sheave → 91% | [Crosby p.380](https://www.thecrosbygroup.com/html/en-US/pdf/pgs/380.pdf) | MFR, **snippet only** (URL returned 404 on 2026-12-12) |
| Efficiency at D/d = 20 | 91% | 1/2" rope, 10" sheave | [Mazzella](https://www.mazzellacompanies.com/Catalog/Wire-Rope/How-Sheave-Size-Affects-Wire-Rope-Strength) | MFR (table is an image) |
| Curve basis | Static test data only, 6x19/6x37 | — | [Certex](https://certex.com/?p=2368) | MFR |
| Approx. remaining strength at D/d = 1/2/4/6/15/25 | 50/65/75/80/88/~100% | Industry approximation for wire rope, chain, synthetic slings | [Vertikal C&A 2025](https://vertikal.net/en/pdf/78083/b952784e/ca_2025_8_p48-51.pdf) | Trade magazine, **snippet only** |
| Relative bending-fatigue life | 10.0 / 3.8 / 1.5 at D/d = 30 / 20 / 14 | Fatigue, not static strength | [Crosby p.380](https://www.thecrosbygroup.com/html/en-US/pdf/pgs/380.pdf) | MFR, **snippet only** |
| Minimum D/d | ASME B30.5 hoist 18, boom hoist 15; 6x36 FW 23, 6x25 FW 26 | Recommendation | [Certex](https://certex.com/?p=2368) | MFR (page partly garbled) |
| Sling rating basis | Wire rope sling rated loads assume D/d ≥ 25 | — | [OSHA](https://www.osha.gov/safe-sling-use/tables-figures) | GOV, **snippet only** |
| HMPE efficiency at D/d = 1 / 2 / ≥ 8 | 50% / ~65% / ~100% | Static bend around fixing | [RYA](https://www.rya.org.uk/knowledge/safety/look-after-yourself/hmpe-rope) | HB |
| Synthetic minimum D/d | Bitts: D ≥ 3d (≥ 4d preferred); sheaves: braided ≥ 8d, twisted/plaited ≥ 10d; groove ≥ 1.10d | Guidance only, no % | [Samson bulletin](https://www.slideshare.net/slideshow/doublebraidinspectionandretirement/53236760) | MFR |
| HMPE sling retention vs D/d | Power-law rise; configurations differ by > 10% at large D/d | 24 mm 12-strand HMPE, basket hitch | [Technical Textiles (China) 2026](https://cjournal.hep.com.cn/1004-7093/CN/PDF/Y2026/V44/I2/28) | PR (Chinese), **snippet only**, no numbers |
| Sharp-edge test (UIAA 108) | 0.75 mm edge (vs 5 mm standard edge); 80 kg, 4.8 m drop, 2.8 m rope, f ≈ 1.7; must hold ≥ 1 fall | Introduced 2002, suspended 2004 (inter-lab discrepancies) | [Edelrid](https://edelrid.com/ch-en/knowledge/knowledge-base/cut-resistance-of-ropes) | MFR |
| Cut length vs load | Doubling 80 → 160 kg cut length by 77.2% (8.9 mm) and 78.4% (10.0 mm); 10.0 mm +22.7% vs 8.9 mm | Edge radius not stated | [Edelrid](https://edelrid.com/ch-en/knowledge/knowledge-base/cut-resistance-of-ropes) | MFR |
| Severed-rope accidents | 128 since 1963 (42 fatal); > 60% sharp edges, ~17% carabiners | — | [Edelrid](https://edelrid.com/ch-en/knowledge/knowledge-base/cut-resistance-of-ropes) | MFR |

**Added in phase 2a** (sources read in full; see notes.md, phase 2a):

| Quantity | Value | Conditions | Source | Quality |
|---|---|---|---|---|
| Fibre-rope efficiency vs D/d | E = 1 − 0.585 (D/d)^−0.669; ~40–50% at "D/d = 1" (a knot) | 2 mm Dyneema 8-strand and Zylon/Dyneema 16-strand, pulleys D 6–100 mm, 3 samples per point, std ~5%; break at the start of the wrap | [Horigome & Endo 2016, Advanced Robotics 30(3) 206–217](https://t2r2.star.titech.ac.jp/rrws/file/CTT100703324/ATD100000413/189.BasicStudyForDriveMechanismWithSyntheticFiberRopeInvestigationOfStrengthReductionByBendingAndTerminalFixationMethod%20second.pdf) | PR, author version |
| Wire-rope fit used by the same paper | E_B = 1 − 0.5/√(D/d) | cites a grommet/shackle source | same | PR (secondary) |
| HMPE basket-hitch bending efficiency, eye & eye sling | 65 / 72.5 / 75 / 80 / 82.5 / 100% at D/d 1 / 2 / 3 / 5 / 8 / 25 | 12-strand HMPE (Plasma); design table, DF 5:1, MBL per CI 1500-2 | [Cortland CI_TL_004_0825](https://cortlandinternational.com/wp-content/uploads/CI_TL_004_0825_Plasma_sling_ratings_lres.pdf) | MFR |
| Same, endless grommet sling | 79 / 88 / 91 / 97 / 100% at D/d 1 / 2 / 3 / 5 / 8 | same | same | MFR |
| Eye over a pin, D/d 0.8–1.1 | 83–99% of catalogue MBS for the termination; failures at the pin top in 3 of 10 | 9/16" and 5/8" 12-strand HMPE, 5 samples each; implies ≥ ~0.41–0.49 per-bend efficiency | Hartter 2004, MSc thesis, Oregon State University | Thesis |
| "~65% at 2:1, ~50% at 1:1" | | synthetic rope | Hartter 2004 citing "Chou, R. and D. Stenvers. 2002. Personal contact" (Samson) | weak: unpublished |

The notes fit the WRTB curve as roughly η ≈ 1 − 0.5/√(D/d). This is a derived fit, not a published formula. It is good at low D/d but underestimates the published 86–95% values by 2–3 points at D/d ≥ 10. Unirope states that relatively small bends, not only 180° wraps, cause considerable loss, but no wrap-angle-dependent data were found.

**How we use it:** *bending over a bar*. Sweep D/d from 1 to 40 and compare the shape of the efficiency curve qualitatively for the 1x7 strand, which is expected to be more D/d sensitive than 6x19. Use the HMPE and Samson values only as lower-quality checks for synthetic ropes. Use the edge and cut-length data as a qualitative check that failure moves to the bend and scales strongly with load.

### Cut strands: polyester loses strength faster than area once cuts exceed about 10%

The MMS/BSEE University of Houston small-scale tests are the only tabulated cut-strand data. They used parallel-lay polyester with 28 subropes, each made of 3 elements, each element made of 9 strands of 20 yarns × 2000 denier. Specimens had potted spike-and-cone terminations and were tested 3 times per condition ([BSEE TAP 407AA](https://bsee.gov/sites/bsee.gov/files/tap-technical-assessment-program/407aa.pdf), GOV). The percentages below were computed by the notes from mid-range values. The extracted table had misaligned captions, so the symmetric/asymmetric label of the element rows is uncertain.

| Quantity | Value | Conditions | Source | Quality |
|---|---|---|---|---|
| Element, intact | 5.03–5.77 kip (100%) | Rope #1 element, 9 strands | [BSEE 407AA](https://bsee.gov/sites/bsee.gov/files/tap-technical-assessment-program/407aa.pdf) | GOV |
| Element, 1 of 9 strands cut | 4.41–4.60 kip (~83%) | 89% area remaining | same | GOV |
| Element, 3 of 9 cut | 2.22–2.59 kip (~45%) | 67% area | same | GOV |
| Element, 5 of 9 cut | 1.39–1.53 kip (~27%) | 44% area | same | GOV |
| Subrope, 5 / 9 / 13 of 27 strands cut | ~96% / ~86% / ~64% | ~81% / ~67% / ~52% area; intact mean ~12.9 kip | same | GOV |
| Rope #2 element, ~15% / ~50% area cut | ~99% / ~62% | Intact mean ~6.9 kip (n = 8) | same | GOV |
| Rope #2 subrope, 1 / 2 / 3 elements cut | ~70% / ~58% / ~29% | Intact 22.14–24.67 kip | same | GOV |
| Net-area model accuracy | Within 0.12% for 1 cut; 16% off for 5 cuts | Model predicted 3.82 kip (3 cuts) and 2.55 kip (5 cuts) | same | GOV |
| Termination effect | Sockets reached only ~64% of the reported subrope UBL | Absolute values are termination-limited | same | GOV |
| Full-scale polyester | A 10% cut generally caused > 10% strength loss | 15 m samples | [BSEE TAP 416](https://www.bsee.gov/research-record/tap-416-damaged-polyester-rope-large-scale-experiment) | GOV, **snippet only** |
| Double-braid load sharing | Standard: core/cover 50/50; core-dependent: core 100% | — | [Samson bulletin](https://www.slideshare.net/slideshow/doublebraidinspectionandretirement/53236760) | MFR |
| Retirement thresholds | ≥ 3 adjacent cut strands: repair/retire; 50% cover wear: retire; 3-strand ≥ 10% wear: retire | Inspection rules, not test data | same | MFR |
| Twist damage | 4 turns per 3 ft → 10–30% strength reduction | — | same | MFR |
| 7-wire steel strand, progressive wire breaks | 1890 → 1502 → 1106 → 782 → 402 N; critical at β = 5/7 broken | 300 mm, from 19x7 hoist rope; wire-count mapping unclear | [Mouhib et al. 2015](https://www.slideshare.net/slideshow/c0441011016-48277372/48277372) | Low-tier journal |
| Core strand (1+6) baseline | σu 1561 MPa, E 189 GPa; 14–71% wires broken; abrupt failure at high damage | Numbers only in figures | [Boudlal et al. 2016](https://www.slideshare.net/iaeme/mechanical-behaviour-of-damaged-central-core-strand-constituting-a-steel-wire-rope-hoist-under-the-effect-of-a-static-load) | Low-tier journal |
| Blast-damaged 7-wire stay strands | Uniform ~5% decrease, not correlated with damage magnitude | — | [FHWA-HRT-17-109](https://www.fhwa.dot.gov/publications/research/infrastructure/structures/bridge/17109/index.cfm) | GOV, **snippet only** |
| Used hoist ropes | Neither area loss nor broken-wire count is a clear strength indicator | Bureau of Mines | [NIOSH stacks](https://stacks.cdc.gov/view/cdc/10066/cdc_10066_DS1.pdf) | GOV, **snippet only** |
| Broken-wire recovery | "Effective stress transfer length" over which a broken wire regains its load | Neutron diffraction | [Exp. Mech. 2012](https://link.springer.com/doi/10.1007/s11340-012-9621-5) | PR (mechanism) |

**How we use it:** *cut fibers* and *tensile*. Reproduce three qualitative patterns:

- residual strength close to the net-area fraction for small symmetric cuts;
- loss faster than area for large or eccentric cuts;
- a finite friction-mediated recovery length in the 1x7 strand.

Specimen length and grip conditions change results, so the simulated specimen must use matching length and end conditions. For the 1x7 strand with one outer wire cut, about 14% of the metallic area is removed, so the derived target is ≤ 86% residual capacity (no clean experimental confirmation found).

### Cyclic loading: nylon beds in by about 6% and its loss per cycle ignores frequency

Weller, Davies, Vickers & Johanning 2015 is the anchor dataset. It tests a 44 mm parallel-strand nylon 6 rope (MBL 466 kN), and supplementary files with full load–extension time series are available ([PDF](https://archimer.ifremer.fr/doc/00250/36120/35799.pdf), PR). François & Davies 2023 add wet polyamide under stochastic loading with a fitted hysteresis model ([PDF](https://archimer.ifremer.fr/doc/00860/97144/106220.pdf), PR). For rubber, only qualitative Mullins statements and one cyclic-softening number exist.

| Quantity | Value | Conditions | Source | Quality |
|---|---|---|---|---|
| Bedding-in residual strain | **5.8% (new), 6.1% (aged)** | 10 cycles 0.4 → 20% MBL (150 s ramp, 300 s hold), then 10.8 h at low load; dry | [Weller 2015](https://archimer.ifremer.fr/doc/00250/36120/35799.pdf) | PR |
| Strain range in bedding-in cycles | 14.7% (new), 15.4% (aged) | 0.4–20% MBL | same | PR |
| First-load softness | ~18% strain at 40% MBL | Dry nylon, first loading (Fig. 15) | same | PR |
| Dynamic stiffness law, new nylon | KrD = EA/MBL = 0.45·(Fmean %MBL) + 1.55 | Mean 2.5–13% MBL; periods 25/50/100 s; last 5 of 25 cycles | same | PR |
| Aged nylon (18 months at sea) | m = 0.40, c = 0.98; EA 16–25% lower | Same | same | PR |
| Polyester law | KrD = 0.33·(%MBL) + 18.5 | Parallel strand, 800 t MBL, mean 6–50% MBL, 100 cycles (François et al. 2010, OTC 20846) | via [Weller 2015](https://archimer.ifremer.fr/doc/00250/36120/35799.pdf) | PR, secondary citation |
| Low-load EA/MBL vs period | 2.1 / 2.0 / 2.2 / 2.4 / 2.5 / 2.6 | 0.4–1.5% MBL; T = 100/50/25/9/6/3 s | same (Table 4) | PR |
| Damping B vs period | 203.9 / 106.0 / 52.7 / 19.4 / 12.7 / 6.6 kN·s/m | Same; B = Ed/(πωX²) | same | PR |
| Cycling evolution | Short-term EA increase and damping decrease, then steady state | New rope (Fig. 8) | same | PR |
| Wet/dry ratio | EA 0.44–0.47, damping 0.46–0.67 (new); 0.48–0.53 and 0.68–0.84 (aged) | 31–32 days soaked | same | PR |
| Wet break load | 100.5% and 96.1% MBL | 1.9 kN/s; 45 days soaked | same | PR |
| Wet PA6 stiffness | Proportional to mean tension, also amplitude-dependent | 15 mm 3-strand, wet BL 70 kN; mean ~13–28% BL; 1 h stochastic loading | [François & Davies 2023](https://archimer.ifremer.fr/doc/00860/97144/106220.pdf) | PR |
| Linear KrD model error | 10–20% of elongation range, vs < 2.5% (max 4.5%) for their model | Same | same | PR |
| Hysteresis model constants | ah = 3.21e-2, bh = 1.73e-3, ph = 0.7 (plus up/down envelope constants in their Table 2) | X in % of length at Fm | same | PR |
| Zero-tension envelope | Extrapolates to about −8% elongation | Relative to length at Fmean | same | PR |
| Polyester rate/amplitude effects | Thermal (hysteretic heating, dry) and vanish when wet | Literature review | same | PR |
| Nylon spring constant after 5 years at sea | About +18% (one double-braid) | USCG CG-D-39-80 | [DTIC ADA087106](https://apps.dtic.mil/sti/tr/pdf/ADA087106.pdf) | TECH, search summary only |
| Nylon hysteresis loss | ~10–20% energy loss | Informal, no test cited | [Sail Delmarva blog](http://sail-delmarva.blogspot.com/2016/09/can-nylon-rope-melt-due-to-load-cycling.html) | LOW |
| Bungee cyclic softening | Stiffness −9.8% from cycle 10 to cycle 100 | MTS tests, several strain rates | [Kockelman & Hubbard 2005](https://link.springer.com/article/10.1007/BF02844016) | PR-abs |
| Rubber Mullins effect | Softening maximal in first cycle, decaying to a stable state | Qualitative | [Semantic Scholar PDF](https://pdfs.semanticscholar.org/bcc2/736598f5fb6401fc09b64f8cbdea74864420.pdf) | PR-abs |

The derived reading of Weller's Table 4 is the most useful single target. B·ω stays at 12.8–13.8 kN/m across a 33× change in frequency. Because Ed = π·B·ω·X², energy dissipated per cycle is essentially frequency-independent, so dissipation is hysteretic or Coulomb-like, while EA rises only about 24%. Evaluating the laws at 10% MBL mean gives KrD ≈ 6.0 for new nylon and ≈ 21.8 for polyester (derived). Both are post-bedding-in values and do not apply to the much softer first loading.

**How we use it:** *cyclic* (and *towing*). Targets:

- about 6% ratcheted permanent strain after 10 cycles to 20% MBL, for the plasticity term;
- KrD rising linearly with mean load at the Weller slopes;
- loop area per cycle constant within about ±5% from 0.01 to 0.33 Hz;
- wet nylon at about half the dry stiffness and damping;
- about 10% stiffness loss over 100 cycles for the rubber/bungee class.

A "dynamic stiffness 2–3× static" statement surfaced only in an unverified search snippet and should not be used.

### Rate effects: stiffness rises weakly, and no break-strength-versus-rate curve exists

| Quantity | Value | Conditions | Source | Quality |
|---|---|---|---|---|
| Nylon EA/MBL vs period | 2.1 → 2.6 (+24%) as T falls 100 → 3 s; B falls 204 → 6.6 kN·s/m | 44 mm nylon 6, 0.4–1.5% MBL, dry | [Weller 2015](https://archimer.ifremer.fr/doc/00250/36120/35799.pdf) | PR |
| Nylon EA at higher mean load | Mostly unchanged across 25/50/100 s; damping falls strongly with load rate 0.65 → 2.6 kN/s (Fig. 7 range ~40–500 kN·s/m) | Mean 2.5–13% MBL | same | PR |
| Wet PA6 period effect | None; a 2.5× slower test gave the same normalized response; F–X peak shift < 0.5% of range ("pseudo-elastic") | 15 mm, 70 kN BL | [François & Davies 2023](https://archimer.ifremer.fr/doc/00860/97144/106220.pdf) | PR |
| Polyester heating | Large-diameter polyester under large strain ranges can heat enough to peel or melt fibre surfaces | Cites Flory et al. 2005, Overington & Leech 1997 | [Weller 2015](https://archimer.ifremer.fr/doc/00250/36120/35799.pdf) | PR (secondary) |
| Wet nylon strength | ~10–15% loss; polyester near rated | — | [Practical Sailor](https://www.practical-sailor.com/sails-rigging-deckgear/polyester-vs-nylon-rode/) | MFR/press |
| Fibre breaking strain vs rate | Rate-dependent; impact is worst case (no number) | Patent background | [USPTO 4426875](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4426875) | TECH |
| Climbing-rope "time-delayed friction" | Little dissipation before peak force; Δt/t1 = 0.157 between force and elongation maxima, then fast relaxation | UIAA drop | [Leuthäusser 2015](https://www.sigmadewe.com/fileadmin/user_upload/pdf-Dateien/SEILPHYSIK.pdf) | TECH |

Creep (added 2026-12-16):

| Quantity | Value | Conditions | Source | Quality |
|---|---|---|---|---|
| Nylon creep rate | 0.16 / 0.21 / 0.28 % strain per decade of time at 25 / 39 / 45 % MBL (0.2 / 0.3 / 0.35 beyond 100 days) | PA6 sub-rope, MBL 40 kN, in water, 424 / 838 / 405 days; nearly proportional to load; 3 h tests give 0.16 / 0.18 / 0.29 | [Ifremer, archimer 89841](https://archimer.ifremer.fr/doc/00786/89841/95786.pdf), table 3 | PR |
| Nylon time-dependent strain | 1.1 / 1.8 / 2.1 %, of 10.4 / 13.4 / 14.1 % total | same tests; about 67 % of the total strain recovered after unloading | same, table 2 | PR |
| Nylon 6.6 braid | 13.3 % total after 17 days at 32 % MBL, ~80 % of it instantaneous | cited in the same paper | same | PR (secondary) |
| Polyester creep rate | 0.10 % per decade | sub-rope in water, load not stated where cited | same | PR (secondary) |
| Gum natural rubber creep | 1-2 % of the deflection per decade | pure-gum vulcanizates | "Creep of Pure-Gum Rubber Vulcanizates from Indentation-Time Measurements" ([record](https://scilit.com/publications/17277b046719a4fd4a0e626d69f74afb)) | PR, **snippet only** |

**How we use it (changed 2026-12-23: the drops of nylon ropes ask for more energy in the first fast loading, not for more stiffness; notes, "Nylon takes up more in its first fast loading"):** *cyclic* and *dynamic/drop*. Target a weak stiffness rate dependence (derived: about 5–10% per decade for dry nylon) and rate-independent hysteresis. Do not add a Kelvin–Voigt dashpot active from t = 0, because it contradicts the drop-test data. The learned model's rate input should be low-sensitivity and regularized, since no rope-level break-strength-versus-strain-rate data exist to calibrate it.

### Drop test: a 10.3 mm rope peaks at 9.2 kN after 160 ms

Leuthäusser 2015 publishes a 0.5 ms-sampled IFT Stuttgart force–time curve and fits it with a Duffing oscillator plus delayed friction. This makes it a ready-made, fully parameterized target ([PDF](https://www.sigmadewe.com/fileadmin/user_upload/pdf-Dateien/SEILPHYSIK.pdf), TECH).

| Quantity | Value | Conditions | Source | Quality |
|---|---|---|---|---|
| Test geometry | 80 kg, free fall 4.6 m (2 × 2.3 m), rope 2.6 m, f = 1.77 | UIAA/EN 892 drop as described by Leuthäusser | [Leuthäusser 2015](https://www.sigmadewe.com/fileadmin/user_upload/pdf-Dateien/SEILPHYSIK.pdf) | TECH |
| Edelrid Cobra 10.3 mm | **Fmax 9.2 kN at t1 ≈ 160 ms; ymax 1.14 m** | IFT Stuttgart 2012, 0.5 ms sampling | same | TECH |
| Beal Joker 9.1 mm | Fmax 8.1 kN; ymax 1.36 m | Same test | same | TECH |
| Static elongation, Cobra | ~7% | Linear oscillator inconsistent (ω_stat 6.7 vs 10.8 s⁻¹ from Fmax) | same | TECH |
| Duffing + delayed friction fit, Cobra | ω1 = 8.6 s⁻¹, ω3 = 4.5 (m·s)⁻¹, δ = 8.6 s⁻¹ | F = k1y + k3y³ + 2mδẏΦ(−ẏ), friction only after peak | same | TECH |
| Duffing fit, Joker | ω1 = 7.1, ω3 = 3.7, δ = 7.4; ω3/ω1 = 0.52 for both ropes | Same | same | TECH |
| Linear Kelvin piecewise fit | δ = ω1 = 9.5 s⁻¹ (near critical) | — | same | TECH |
| Longitudinal wave mode | Rope mass 177 g; 2nd mode 580 rad/s (predicted 574) early, 740 rad/s near Fmax (+27.5%) | — | same | TECH |
| SLS model | Absorbs 38.4% of energy before peak but cannot fit F(t) | — | same | TECH |
| Classic impact formula | Fmax = mg + √(m²g² + 2mg·EA·f) fails when mass and f vary independently | Data for m = 80–137 kg | same | TECH |
| Standard limits | Single rope first fall < 12 kN; half rope < 8 kN with 55 kg | — | [Petzl](https://www.petzl.com/US/en/Sport/What-is-the-impact-force-of-a-rope-) | MFR, search summary |
| Sterling Aero 9.2 mm | First drop 8.3 kN; standard requires ≥ 5 falls, f ≈ 1.7 | Plot is an image | [Sterling](https://sterlingrope.com/sterling-solid/sterling-r-d-report-an-overview-on-drop-testing) | MFR |
| Dynamic elongation limit | < 40% (first fall) | — | [Wikipedia](https://en.wikipedia.org/wiki/Climbing_rope) | Secondary |
| Product elongation | Static 9.0–9.7%, dynamic 32–35% | Several single ropes | Retailer guides | MFR, unverified summary |
| UIAA 101 optional energy test | 100 kg; Lref 2.3 m; free fall 2·Lref (≈ 9.5 m/s); edge ≥ 52 HRC, R 0.75 mm; example **1.72 kJ/m** single rope | UIAA 101 v9.1, based on EN 892:2012+A3:2023 | [UIAA 101 (2025)](https://www.theuiaa.org/documents/safety-standards/UIAA_101-DynamicRopes-2025.pdf) | STD |
| Belay slip model | Rope model including slip through belay device agrees with measured forces | Sports Eng. 1:79–91 (1998) | [Pavier](https://www.taylorfrancis.com/chapters/edit/10.1201/9781003078098-46/derivation-rope-behaviour-model-analysis-forces-developed-rock-climbing-leader-fall-martyn-pavier) | PR-abs |
| Real falls | Belayer movement and rope slip lower peak force vs standard drop | — | [Petzl](https://www.petzl.com/US/en/Sport/Forces-at-work-in-a-real-fall%3FActivityName%3Drock-climbing) | MFR |

Derived energy check: the Cobra fall puts mg(h + ymax) ≈ 4.5 kJ into the rope. The measured F–y loop unloads near zero force over most of the return stroke, so well over half is dissipated in one fall (visual estimate). This compares with small loss in low-amplitude mooring cycling, so hysteresis is strongly amplitude-dependent, and the learned model must capture that. The drop geometry is inconsistent across sources: 4.6 m on 2.6 m (Leuthäusser), 4.8 m on 2.8 m with f ≈ 1.7 (Edelrid, for UIAA 108), and f = 1.7 (Sterling). The EN 892 text itself was not seen.

**How we use it:** *dynamic/drop*. Run 80 kg at f = 1.77 and target:

- Fmax 9.2 kN ± 5% at about 0.16 s and ymax 1.14 m;
- no rebound overshoot (near-critical damping after the peak);
- the softer Joker pair (8.1 kN / 1.36 m) as a second point;
- the second longitudinal mode near 580 rad/s, as a check of mass and wave-speed discretization.

### Measured drop tables: static curve plus drops, and repeated drops (added 2026-12-22)

Second search for measurements that can test the simulator without experiments of our own. Values below were read from the documents' own text and tables; metric values are converted. None of the ropes is one of our four products, so compare behaviour (static curve to peak force, stretch, change from drop to drop), not absolute values.

**PMI, ITRS 2001** ([report](https://web.mit.edu/sp255/www/reference_vault/ITRS_01_FF_report.pdf), TECH, by a rope maker). 162 drops, a new piece of rope each time, figure-8 knots at both ends, load cell at 1 kHz, 176 lb = 79.8 kg. The same ropes have a slow-pull curve, which makes this the best input-to-output test found so far: calibrate the law on the slow pull, then predict the drop. The report does not name the fibre.

| Slow pull, gauge length | 0.78 kN | 2.22 kN | 4.45 kN | 6.67 kN | 8.90 kN | 13.3 kN | Failure |
|---|---|---|---|---|---|---|---|
| 10.6 mm dynamic | 8.2 % | 18.0 % | 28.0 % | 34.0 % | - | - | - |
| 11 mm static | 1.4 % | 3.6 % | 6.4 % | 8.0 % | 9.4 % | 11.2 % | 23.1 kN |
| 10 mm static | 1.6 % | 4.0 % | 7.4 % | 9.2 % | 10.0 % | 12.2 % | 20.0 kN |

| Drop, 79.8 kg, rope 6.1 m | Fall factor 0.25 | 0.5 | 1.0 |
|---|---|---|---|
| 10.6 mm dynamic, peak / max stretch with knots | 2.77 kN / 11.0 % | 3.97 kN / 16.2 % | 5.84 kN / 24.1 % (5.8 m rope) |
| 11 mm static | 4.88 kN / 5.7 % | 8.80 kN / 8.5 % | 13.8 and 14.7 kN / 11.4 and 13.0 % |

Limits: knots take up a large share of the energy and must be modelled (the report has separate knot curves); stretch read to +2/-0 inch; peak force only, no force-time curve. Rope lengths and drop stretch are measured from the rope hanging with the weight on (checked: the report's own slow-pull column follows from its curves only that way), the slow-pull elongations from a 10 lbf load.

**Result (2026-12-23, `tools/pmi_drops.py`, 39 drops of five ropes with peak and stretch in the report's table, nothing fitted):** slow curve plus energy balance gives peaks 14 % too high (+-8 %) and a stretch 30 % too large (+-15 %). At the measured lowest point the slow curve accounts for 64 % of the fall's energy: a fast-loaded rope takes up more than its slow pull says. With the demo's nylon rate factor: peak 17 % too high, stretch 17 %. See docs/notes.md, "Slow pull to drop".

**Virginia Tech drop tower** (TECH, theses): [Pearson 2002](https://vtechworks.lib.vt.edu/handle/10919/30925) ran the drops; [Hennessey 2003](https://vtechworks.lib.vt.edu/handle/10919/9616) re-tabulated them (appendix A) and added sequences of 20 equal drops. Spliced ropes, 5 kHz.

| Rope | Drops in order | Peak force | Loaded phase |
|---|---|---|---|
| 3/4 in polyester round plait, 2.7 m, precycled | 20.4 kg from 1.37 m, three times | 5.43, 5.52, 4.98 kN | 119, 112, 115 ms |
| 3/8 in polyester double braid (XLS), 2.1 m, precycled | 1.22 m with 47.6, 38.6, 29.5, 20.4 kg | 4.40, 5.34, 4.18, 3.34 kN | 150, 144, 137, 124 ms |
| 3/4 in "Ultra Blue", new | 29.5 kg from 1.35 m, five times | 4.2, 5.5, 6.0, 6.9, 5.9 kN | 114, 100, 120, 126, 95 ms |
| 1/2 in HMPE (Amsteel II), precycled | 38.6 kg from 1.42 m, six times | 14.2, 18.1, 19.4, 17.6, 18.7, 19.1 kN | 43-47 ms |

- 20 equal drops on 1/2 in HMPE: peak force rises over the first few drops and then stays nearly constant (tight braid), or rises more slowly (loose braid). Energy loss is largest in the first drops and falls to a steady value.
- **Use for learned versus classic:** a law whose peak keeps climbing drop after drop at constant mass and height is suspect. Our 1 m, 81 kg, 0.5 m scene gives four-drop series of 5.88 to 10.12 kN (learned nylon) and 5.84 to 8.35 kN (classic nylon). The test to run is whether each law levels off by about the fifth drop. These data do not decide it for nylon (the 3/8 in double-braid nylon has static cycles in appendix A but no drop table); the nine-drop test in the next section does better.
- Limits: guide-rod friction slowed the falling plate by an amount the authors corrected with an average factor, so nominal height overstates impact speed; loads are low relative to rope strength.
- **Labelling error in the source:** Hennessey table A.17.1 calls drops 10-16 at 53 in "RP Polyester - New". Table A.11.1 lists the same seven rows as Ultra Blue, and the polyester rope's own table (A.10.1) has only five drops. They are Ultra Blue; do not use them as polyester.

**Smith, crevasse-fall drops** ([PDF](https://mra.org/wp-content/uploads/2016/05/Using_low_stretch_ropesFinal.pdf), TECH): 100 kg, 6 m in service, over a steel pipe edge: 8 mm low-stretch 6.6 kN, 11 mm high-stretch 5.0 kN. Edge friction not measured, so plausibility only.

**Student bungee cord** ([PDF](https://bungeejournal.academic.wlu.edu/files/2014/11/Bungee-Cord-Characteristics-with-Emphasis-on-Elasticity.pdf), EDU, unnamed thin cord, knots, 0.93 m): 0.98 N at 49 % and 1.76 N at 129 %. Loading only; shape check only.

**Found but not readable, so not used:** the Hennessey, Pearson & Plaut 2005 paper (site refuses automated reading); Beverly's MRA paper on stiffening under repeated impacts (no extractable text). Halabi et al. 2023 ([Sci. Rep.](https://doi.org/10.1038/s41598-023-44816-x)) tested about 200 polyester, polypropylene and nylon ropes, mostly 3-strand, 4-20 mm, including 8 mm nylon with 3-5 load cycles; its curves are images and the database is offered by the authors on request.

**Still missing:** load-unload curve of an 8 mm sheathed shock cord, force record of a real bungee jump, drop tests on thin steel strand.

### Nine drops on one 3-strand nylon rope: the closest match to our nylon (added 2026-12-22)

Mehew, Rodgers & Richards 2011, reprinted in [Nylon Highway 58](https://caves.org/wp-content/uploads/Publications/nylon-highway/nh58.pdf) (TECH, caving rope test rig). 100 kg, 80 cm drop on 80 cm of dry new rope (fall factor 1), knotted ends, knots not retied between drops. 10 mm nylon hawser (3-strand laid): 68 g/m, supplier break load 2080 kg; **one sample**, survived nine drops, broke on the tenth. Table 1: peak 7.6 kN on the first and 13.7 kN on the penultimate drop, 140 ms rise. 10 mm polyester hawser (75 g/m, 1590 kg): 10.9 kN, broke on the first or second drop (four samples). Nylon kernmantle (65 g/m, 2700 kg): 8.4 to 16.4 kN over 26 drops.

Our reading of figure 5 (traced from the image; the first peak reads 7.5 against 7.6 kN in the table, the late ones about 5 % low). "Energy back" is from the impulse, v_out = J/m - g T - sqrt(2 g h), as a share of the nominal impact energy; it can pass 100 % because rope that has taken a set falls further than 80 cm. The simulated rows use the same formula, so they carry the same bias.

| Drop | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Measured peak, kN | 7.5 | 10.6 | 11.7 | 12.3 | 12.6 | 12.7 | 12.9 | 13.3 | 13.0 |
| Measured, relative to drop 1 | 1 | 1.40 | 1.55 | 1.63 | 1.67 | 1.69 | 1.71 | 1.76 | 1.73 |
| Classic law, relative | 1 | 1.25 | 1.36 | 1.41 | 1.43 | 1.44 | 1.44 | 1.44 | 1.44 |
| Learned law, relative | 1 | 1.32 | 1.48 | 1.57 | 1.66 | 1.67 | 1.64 | 1.65 | 1.68 |
| Measured energy back, % | 35 | 79 | 95 | 96 | 106 | 106 | 108 | 116 | 110 |
| Classic law, % | 46 | 78 | 92 | 99 | 102 | 103 | 104 | 104 | 104 |
| Learned law, % | 35 | 63 | 80 | 86 | 91 | 94 | 94 | 91 | 92 |

Simulation: `RD_PULSE=1 RD_RUN=0.7 RD_HZ=480 RD_ROPES=nylon_learned` `tools/redrop.ts 33.8 0.8 0.8 9` (classic: 960 Hz, 1.2 s; 6 mm nylon, unbreakable segments; mass scaled by g/m, so the same strain history; learned at 960 Hz within 3 % for the first five drops). Scaled by break load (43.6 kg) the first four drops agree with these ratios, but from the fifth the learned rope passes its own break load, where the model has no data, and the series loses its meaning.

- **Learned law:** right on the first drop (35 % back, measured 35 %) and on the rise of the peak (64-68 % from drop 5 on, measured 67-76 %, level by drop 5). From drop 2 on it gives back 10-25 points less than measured.
- **Classic law:** gives back too much on the first drop (46 %) and its peak climbs only 44 %, but its later energy is closer (within 6 points, 12 at drop 8).
- So neither wins outright: the learned law is better at the first catch and the peaks, the classic one at the later rebounds. The late readings are biased high (above 100 %) for all three rows.
- **Force level: both are too stiff.** The real rope peaks at 37 % of its break load on the first drop and about 65 % at the end; ours at 51 and 86 % (learned), 52 and 75 % (classic), with a half-width of 54 to 35 ms (learned) against 96 to 68 ms measured. The knots on an 80 cm sample stretch a lot and are not in the simulation, so how much of this is the rope law is unknown.
- **The knots decide this test (2026-12-23, `tools/knot_drop.py`).** With the measured figure-8 knot of a rope of the same strength at each end, our nylon laws give 8.7-10.9 kN on the first drop, without knots 12.7-15.7 kN; measured 7.6. The knots take 52-69 % of the energy. So they explain most of the "too stiff" above, and the slow-pull bias of the PMI drops (14-17 %) much of the rest: no evidence left that the rope law itself is too stiff.
- For the same reason the comparison of the two laws above is weak: the first-drop loss and the climb of the peak are largely the knots tightening (the article says so of the climb), and neither simulated row has knots. That the learned law matches both may be a coincidence.
- One sample of another maker's rope, so treat it as a strong hint, not proof.
- The first version of this comparison (2026-12-22) blamed the learned law for losing far too much energy. The law was fine; the chain's fold rule was wrong (docs/notes.md, "The fold rule ate the rebound").

### Spliced lanyards and 1945 nylon: drops without knots (added 2026-12-23)

Sources: [NBSIR 76-1146](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nbsir76-1146.pdf) (1976), Tables A-11
to A-13 and Fig. A-11; Newman & Wheeler, "Impact Strength of Nylon and Sisal Ropes",
J. Res. NBS 35, 417 (1945), Table 6. Both are scans, read by eye and from their text layer.
**Neither has a drop on steel wire rope.**

**1976.** Commercial lanyards, eyes spliced (no knots, no belt), rigid weight falling 6 ft. Peak force in
lbf as measured by a manufacturer, and as NBS calculated it from slow pulls of two samples of each type:

| lanyard (observed break, lbf) | length ft | 250 lb: measured | calculated | 350 lb: measured | calculated |
|---|---|---|---|---|---|
| 1/2 in nylon (5840) | 6 | 2597 | 3319, 2729 | 3896 | 4560, 3726 |
| | 8 | 2277 | 2754, 2287 | 3130 | 3823, 3152 |
| | 10 | 1910 | 2371, 1999 | 3143 | 3322, 2786 |
| 5/8 in nylon (8710, snap hook failed first) | 6 | 2565 | 3314, 3363 | 3410 | 4429, 4341 |
| | 8 | 2465 | 2737, 2826 | 3145 | 3692, 3698 |
| | 10 | 2330 | 2359, 2474 | 2930 | 3212, 3257 |
| 1/2 in polyester (5583) | 6 | 4130, off scale | 4302, 4286 | off scale | 5620, 5581 |
| | 8 | 3762 | 3610, 3617 | off scale | 4736, 4830 |
| | 10 | 3483 | 3154, 3176 | 4582 | 4147, 4163 |

- Slow pull to drop, mean calculated / measured: 1/2 in nylon 1.09, 5/8 in nylon 1.17, polyester 0.93.
- Pulse width at half height: nylon 0.11-0.18 s, polyester 0.07-0.10 s, longer for longer lanyards.
- Stretch at break of the whole lanyard, read off the figure (about +-1 %): 1/2 in nylon 39 and 53 %,
  5/8 in nylon 47 %, 1/2 in polyester 25 and 36 %. Two samples of one type differ by a third.

**1945.** Three-strand 7/16 in nylon, spliced eyes: breaks at 4200 lbf and 52.7 % stretch in a slow pull. In
falls of twice the length it held 254-309 lb (5 ft) and 268-328 lb (10 ft); breaks began at 278 and
298 lb, where the slow curve's energy predicts 247 and 249. So an impact takes some 12-20 % more
energy than the slow curve holds, at about the same stretch. No force was measured.

### Bungee: design strain of 2–3 with peak tension near 3× body weight

| Quantity | Value | Conditions | Source | Quality |
|---|---|---|---|---|
| Design strain, all-rubber cord | 2–3 (200–300%), with safety factor > 10 | Energy model, massless linear spring | [Kockelman & Hubbard 2004](https://link.springer.com/article/10.1007/BF02915920) | PR-abs |
| Typical jump | ~200% stretch; peak tension ~3× jumper weight | Body harness | same | PR-abs |
| Cyclic softening | −9.8% stiffness, cycle 10 → 100 | Several strain rates | [Kockelman & Hubbard 2005](https://link.springer.com/article/10.1007/BF02844016) | PR-abs |
| Model sensitivity | Viscoelasticity matters more than nonlinearity (~0.2% stretch change) | Same | same | PR-abs |
| Minimum stretch | ≥ 2.5× unloaded length within rated weight range | Illinois code | [Ill. Admin. Code §6000.340](https://www.law.cornell.edu/regulations/illinois/Ill-Admin-Code-tit-56-SS-6000.340) | STD |
| Maximum stretch | ≤ 4× unloaded length at max design dynamic load | South Carolina code | [SC Code T52 Ch.19](https://www.scstatehouse.gov/code/t52c019.php) | STD |
| Weight rating | Colour-coded cords by weight range; jumper weighed | Canadian code | [TSSA](https://www.tssa.org/sites/default/files/2023-10/AD-Bungee-Code-SafePractice.pdf) | STD |
| Heavy-cord slack phase | a = g[1 + μ(4 + μ)/8], μ = cord mass / jumper mass; measured slightly below theory | Video 300 fps, accelerometer | [Heck et al. 2010](https://staff.fnwi.uva.nl/a.j.p.heck/Guide_on_modelling/Documents/Understanding_the_physics_of_bungee_jumping.pdf) | EDU |
| Chain-drop experiment | M = 0.125 kg, m = 0.68 kg (μ = 5.4), L = 4.15 m; acceleration rises to ~32 m/s² (~3.3 g) at ~0.55–0.6 s; fall time within 1% of theory | Same | same | EDU |
| Max stretch formula (linear cord) | x_max = mg/K + √(m²g²/K² + 2mgl/K) | Menz 1993 | [Brown PhysNews](http://www.het.brown.edu/people/hahn/PhysNews/PhysicsNews150.html) | Secondary |
| Operator weight limits | 120–130 kg max; another source 35–150 kg | — | Search summaries | LOW, unverified |

Derived consistency check: a near-linear cord at strain 2 with peak force 3 mg stores 3 mgL0, which equals the drop energy mg(L0 + 2L0). The "200% / 3× weight" pair is therefore self-consistent with a low-loss first downstroke.

**How we use it:** *bungee*. For an 80 kg jumper, target peak cord strain about 2 (bounded to 1.5–3.0 by the 2.5–4× regulations) and peak force about 2.4 kN (≈ 3 mg, derived). Use the Heck chain experiment as an exact small-scale reproduction to test cord-mass dynamics (acceleration above g), and use about 10% stiffness loss over 100 cycles as the Mullins-type softening target.

### Snatch recovery: only manufacturer numbers exist, so treat towing as a plausibility check

| Quantity | Value | Conditions | Source | Quality |
|---|---|---|---|---|
| Kinetic rope stretch | Up to ~30%; nylon snatch strap 15–20% | Double-braid nylon | [Oztrail](https://www.oztrail.com.au/blogs/ultimate-4wd-guide-for-essential-gear-and-safety/kinetic-rope-vs-snatch-strap-which-dynamic-tool-is-best-for-your-rig) | MFR |
| Stretch claims | 30–40% (splicers); iRopes "up to 30–35%", static strap < 8% | — | [iRopes](https://www.iropes.com/blog/insights-4/the-ultimate-kinetic-energy-recovery-rope-guide-250); search summary | MFR, low reliability (internally inconsistent page) |
| Sizing rule | MBS 2–3× vehicle weight (ARB via forum); 3–4× (Bubba Rope); ≥ 1.5× GVW; 2.3–3.1× GVW with WLL = MBS/3 (iRopes) | — | [4x4community](https://www.4x4community.co.za/forum/showthread.php/295424-How-much-Force-Load-doing-a-Snatch-recovery); [offroadhandbook](https://offroadhandbook.com/kinetic-rope-vs-snatch-strap-vs-tow-strap/) | LOW / MFR |
| Product example | AEV 7/8": MBS 29,000 lb (~129 kN), WLL 7,250 lb (4:1) | — | [AEV](https://aev-conversions.com/products/aev-kinetic-recovery-rope) | MFR |
| Product example | Superwinch 1" × 30 ft rated 10,000 lb | — | [Superwinch](https://www.superwinch.com/products/kinetic-recovery-rope) | MFR |
| Peak force claim | Kinetic recovery peaks "2–3×" static pull | No data | [Rhino USA](https://www.rhinousainc.com/blogs/news/kinetic-recovery-rope-explained) | MFR, unverified |
| Shock reduction claim | "Up to 45%" lower than a snatch strap | "Club tests", no method | Search summary | LOW |
| Mooring snatch field data | Up to 52.2 kN (11.2% MBL), mean 0.8–1.28% MBL | 30 min buoy series, 44 mm nylon | [Weller 2015](https://archimer.ifremer.fr/doc/00250/36120/35799.pdf) | PR |

The notes give a derived linear-rope estimate, F_peak ≈ v·√(m·k), with these inputs: a 2,500 kg vehicle, a 9 m rope with MBS ≈ 74 kN and about 25% strain at MBS (k ≈ 33 kN/m), and 3 m/s closing speed. The result is about 27 kN, roughly 37% MBS and 1.1× vehicle weight. This is a model estimate, not a measurement.

**How we use it:** *towing*. Run snatch events with nylon parameters taken from the Weller/François data: bedding-in, wet stiffness about half of dry, rate-independent loop area. Check that peak force over MBS lands plausibly inside the 2–4× sizing margins, and that stretch at MBS is in the 20–40% band. Do not present the towing result as validated against measured recoveries.

### Knots: figure-8 loops keep 70–84%, bowlines 58–75%, HMPE far less

| Quantity | Value | Conditions | Source | Quality |
|---|---|---|---|---|
| Bowline / double bowline / perfection / figure-8 loop | 0.66 / 0.63 / 0.60 / 0.76 (3-strand); 0.62 / 0.64 / 0.55 / 0.84 (braid-on-braid) | 8 mm Liros polyester; MBS 12.56 / 14.42 kN; bedded-in 3× to 10% MBS; 1 mm/s; ≥ 5 tests; SE ~3% | [Milne & McLaren 2006](https://strathprints.strath.ac.uk/5697/6/strathprints005697.pdf) | PR |
| 2-tuck eye splice | 0.73 (slipped); ≥ 3 tucks broke at near-full strength | Same | same | PR |
| Failure location | Figure-8 and perfection loops fail where the standing part enters the knot | High-speed camera | same | PR |
| Bowline (1987 / nylon 2008 / polyester 2014) | 67% / 75% / 58% | 12.5 mm kernmantle; CI-1800, 4" drums, 38–150 mm/min; ≥ 5 samples | [CMC/ITRS 2023](https://rocorescue.com/wp-content/uploads/2025/02/Rescue-Knot-Efficiency-2023.pdf) | CONF |
| Figure-8 loop-to-end | 80% / 77% / 70% | Same | same | CONF |
| Double fisherman | 79% / 79% / 80% | Same | same | CONF |
| Figure-8 bend | 81% / 57% / 66% | Same | same | CONF |
| Inline 8 end-to-end | — / 51% / 49% | Same | same | CONF |
| Average efficiency vs diameter (2023, 487 tests) | 54% (9.5 mm), 60% (11 mm T-rated), 54% (11 mm G-rated), 65% (12.5 mm) | Kernmantle, various sheath/core | same | CONF |
| Climbing ropes, all knots | Reduction ≤ 43% | EN 565/566 reference; 300/500 mm/min; 3 tests; 23 °C / 50% RH | [Edelrid](https://edelrid.com/fr-fr/knowledge/knowledge-base/strength-reduction-of-textile-materials-by-knots) | MFR |
| Aramid / Dyneema-core / Dyneema webbing | Average reduction ~64% / ~62% / ~54% | Same | same | MFR |
| HMPE overhand | Up to 80% reduction; 10 mm rated 5000 kg failed at 1750 kg | — | [RYA](https://www.rya.org.uk/knowledge/safety/look-after-yourself/hmpe-rope) | HB |
| Knots generally | Up to 50% loss | — | [Samson](https://www.slideshare.net/slideshow/doublebraidinspectionandretirement/53236760) | MFR |
| Bowline / figure-8 on harness | 70–75% / 75–80% | Handout | [Mountaineers](https://mountaineers.org/about/vision-leadership/board-of-directors/committees/branch-leadership-committee/outdoor-leadership-committee/resource-center/2017-leadership-conference-materials/nick-block-2017-handout) | Club handout, **snippet only** |
| Clove hitch / capstan sliding strength | Superlinear scaling; reproduced by FEM and DER | Elastomer rods, wires, braided ropes | [Sabater et al. 2026](https://arxiv.org/abs/2604.06962) | Preprint [V], no numbers extracted |

The spread between studies for the same knot (bowline 58–75%) is as large as the spread between knots, so validate against ranges. Efficiency is consistently higher for more compliant fibres (polyester/nylon 55–84%) than for HMPE/aramid (about 35–46%). Bend-induced strain at the knot entry combined with fibre strain-to-failure should reproduce this.

**How we use it:** *knots*. Tie figure-8 loop, bowline and double fisherman in the polyester class and target 0.70–0.84, 0.58–0.75 and about 0.80. Check that failure occurs at the standing part entering the knot. Check that efficiency drops when fiber strain-to-failure is lowered toward HMPE values, and rises with diameter.

### Capstan friction: polyester-covered rope on metal sits at μ ≈ 0.21–0.29

| Quantity | Value | Conditions | Source | Quality |
|---|---|---|---|---|
| μs / μk, new polyester-surfaced arborist ropes on Al and steel rings | μs 0.21–0.29, μk 0.20–0.28 | 180° wrap, T1 = 353 N, ~1.5 m pull; 11.1–12.7 mm 3/12/16/24-strand; SE 0.002–0.004 | [Kane 2007](https://auf.isa-arbor.com/content/33/1/31.full.pdf) | PR |
| Example: Arbor-Plex 12-strand | μs 0.24 / 0.26, μk 0.21 / 0.23 | Polished Al / steel | same | PR |
| Example: Safety Blue 3-strand | μs 0.23 / 0.25, μk 0.21 / 0.23 | Polished Al / steel | same | PR |
| Used ropes (≥ 2 yr) | μs 0.25–0.34, μk 0.25–0.33 | Wear overrides ring-roughness effect | same | PR |
| μk / μs | 0.93 average (cf. ~0.90 wire rope, Nabijou & Hobbs 1995; 0.80 guideline, Slater 1977) | — | same | PR |
| Ring roughness | Raw Al 1.8 µm, polished Al 0.4 µm, steel 1.4 µm; roughness was the best predictor of μ | — | same | PR |
| Radius independence | T2/T1 = 2.0 at 180° (μs ≈ 0.22) on 7, 8, 10 and 12 mm stainless maillons | 8 mm Technora/polyester sheath, ~0.1 kN | [Over The Edge Rescue](https://overtheedgerescue.com/rope-rescue/smallerradiusmorefriction/) | BLOG, single measurement |
| Polyester on wooden piling | ~0.40–0.42 | Conditions not given | [Practical Sailor](https://www.practical-sailor.com/sails-rigging-deckgear/unwrapping-the-revealing-capstan-equation/) | Trade, unsourced |
| Dyneema / blended cover on aluminium | ~0.085 / 0.16 | — | same | Trade, unsourced |
| Polyester on aluminium drum | 0.20–0.22 (text) vs 0.4 (table) | Internally inconsistent | same | Trade |
| Wet capstan friction | More than half of rope–capstan pairs showed higher μ when wet | US Navy study | [DTIC ADA036718](https://apps.dtic.mil/sti/pdfs/ADA036718.pdf) | GOV, **snippet only** |
| Arborist block effective friction | 0.049–0.99, non-linear with load | Device friction, not surface μ | [Donzelli 1999](https://urbanforestrysouth.org/resources/library/citations/Citation.2004-09-29.1017) | PR abstract |

**How we use it:** *capstan* and *bending over a bar*. Wrap the rope 180° on a rigid cylinder and check T2/T1 = exp(μθ) for input μs ≈ 0.22–0.29 and μk/μs ≈ 0.93. Check that the ratio does not change with cylinder radius at low load. Check that a learned "worn" state raises μ by about 0.05–0.08. Treat the HMPE (≈ 0.085) and wood (≈ 0.40) values as order-of-magnitude checks only.

---

## Conclusion

The literature splits cleanly. Engineering rope mechanics knows how to *validate* (Utting & Jones, Weller, BSEE, Milne & McLaren) but not how to run fast. Graphics knows how to run fast but breaks ropes with arbitrary thresholds. Neural constitutive modelling has converged on a physics-augmented energy architecture, but has never been fed fiber-level rope data, never learned a strength distribution, and never shipped to a browser. The learned-rope project's contribution is therefore the *connection*, and its credibility depends on two things. First, phase 1 must reproduce the classical strand baselines and the BSEE cut-strand trends before any learning happens. Second, phase 2 must be validated against amplitude-dependent, rate-insensitive hysteresis, which several of the most-cited simple models (linear KrD, Kelvin–Voigt, the classic impact formula) demonstrably fail.

A useful reframing for the paper: in the current evidence, rope dissipation is better explained by interfiber friction than by viscosity. Loop area is constant across a 33× frequency range, little energy is dissipated before peak force in a drop, and stiffness rises only about 24% over the same band. That is a mechanism the fiber-level simulator models natively, and it gives the learned model a physically motivated, rate-independent hysteresis structure to inherit.

## Gaps and unverified citations

**Validation-data gaps (no usable data found):**

- No numeric D/d strength-efficiency curve for polyester (8-plait/braided), 3-strand nylon, a 1x7 strand, or shock cord. No wrap-angle-dependent static strength data. Feyrer and the US Navy Wire-Rope Handbook ([DTIC ADA955305](https://apps.dtic.mil/sti/pdfs/ADA955305.pdf), [ADA955309](https://apps.dtic.mil/sti/pdfs/ADA955309.pdf)) contain D/d sections whose numbers were not extracted.
- No kN residual-strength values for ropes over carabiners of varying radius. No edge or bend data for rubber.
- No peer-reviewed residual strength versus cut fraction for 3-strand nylon or 8-plait polyester. The OTC 2006 "Residual Strength of Damaged Polyester Rope" paper and Cordage Institute guidance were inaccessible. ISO 4309 discard numbers were not retrieved.
- No open break-strength-versus-strain-rate data for nylon or polyester rope. No yarn-level high-rate data.
- No numeric rubber loss factor (tan δ), per-bounce energy loss, or Mullins first-cycle percentage for shock cord or bungee. Kockelman & Hubbard full texts were not accessed. No commercial jump-cord load–extension curve, and no BERSA code text.
- No instrumented snatch-recovery peak loads. No kinetic-rope standard. Cordage Institute CI-1500/1501 and ISO 18692 numbers were not retrieved.
- Polyester Syrope/DNV-RP-E305 coefficients, Pham et al. 2019 α/β/γ for nylon ([SINTEF poster](https://sintef.no/globalassets/project/eera-deepwind-2025/posters/substructures_mathis_feuvrie_dynamicstiffness.pdf), extracted text garbled), Del Vecchio 1992, Chailleux & Davies, and Bitting 1980 numeric tables were not extracted.
- No peer-reviewed knot data for 3-strand nylon, or clove-hitch and overhand efficiencies in nylon/polyester. Edelrid per-knot tables are images.
- No peer-reviewed rope-on-wood/bark μ. Kotek & Neruda 2025 ([J. For. Sci.](https://jfs.agriculturejournals.cz/pdfs/jfs/2025/02/02.pdf)) values not extracted. No nylon-on-steel μ. No pressure or speed dependence numbers: the Sports Eng. 2013 paper ([DOI](https://link.springer.com/article/10.1007/s12283-013-0147-6)) was paywalled, and the Samson CoF bulletin was encrypted. No steel-wire-on-sheave or rubber-on-surface μ.
- EN 892 full text was not seen. The static elongation limits commonly quoted for single and half ropes, and the exact drop geometry, are unconfirmed from a primary source.
- Utting & Jones data tables, and Durville MULTIFIL runtimes and DOF counts, were not extracted. These are needed for quantitative phase-1 strand baselines.

**Related-work gaps:** no NN that learns a Weibull/stochastic strength distribution; no fiber/wire-level → learned rope or cable constitutive law; no neural constitutive inference benchmark in WebGPU/WGSL. Commercial real-time cable tools (Fraunhofer IPS Cable Simulation, Algoryx AGX, Vortex) were not searched for failure models.

**Data-consistency issues found while writing:**

- The rate-effects note gives an engagement speed of "about 4.4 m/s" for the UIAA drop. That conflicts with √(2g·4.6 m) ≈ 9.5 m/s, the value stated in the UIAA 101 energy-test row, so 9.5 m/s was used and the 4.4 m/s figure was dropped.
- Kockelman & Hubbard 2004 (Sports Eng. 7) and 2005 (Sports Eng. 8) are both listed with pages 89–96. Check the page ranges.
- BSEE 407AA percentages were computed from mid-range values, and the symmetric/asymmetric labels of the element rows are uncertain.
- In Mouhib et al., the mapping of residual loads to broken-wire count is not explicit.
- Practical Sailor and iRopes pages are internally inconsistent.
- The η ≈ 1 − 0.5/√(D/d) fit, the B·ω rate-independence result, the KrD values at 10% MBL, the bungee and drop energy checks, and the snatch peak estimate are derived in the research notes, not published.

**Snippet-only or abstract-only sources (values not confirmed on the page):** Crosby p.380 table (404 at fetch); Vertikal 2025; OSHA D/d 25; Marlow HM12 D:d 3; Technical Textiles (China) 2026; CI 2025 HMPE sling abstract; BSEE TAP 416; OTRC full-scale damaged polyester; FHWA-HRT-17-109; Bureau of Mines (NIOSH); J. Mech. Sci. Tech. 2023 broken-wire paper; Mountaineers handout; DTIC ADA036718 wet capstan; MDPI J. Mar. Sci. Eng. 12(8):1435; the "dynamic stiffness 2–3× static" statement; Bitting/DTIC ADA087106 (+18%); Petzl impact limits; retailer climbing-rope elongations; bungee operator weight limits; splicer stretch claims 30–40%; "up to 45%" shock reduction; Rhino USA "2–3×" claim; the Sports Eng. 2013 friction paper; [PR-abs] Kockelman & Hubbard 2004 and 2005, Pavier 1998, the Mullins-effect paper and the PMC rubber-spring paper ([PMC10751862](https://pmc.ncbi.nlm.nih.gov/articles/PMC10751862/)). The Zenodo 2022 braided-rope-over-sheave model ([Zenodo](https://zenodo.org/record/7400501)) and the Ifremer HMPE bend-over-sheave work ([PDF](https://archimer.ifremer.fr/doc/00470/58128/112881.pdf)) are attributed from search summaries only. NeDO performance figures come from a secondary summary only.

**Citations marked [M] or "prior knowledge, not re-verified" (check before citing in a paper):**

- **Strand mechanics:** Utting & Jones 1987, *IJMS* 29(9) Parts I/II (DOIs 10.1016/0020-7403(87)90033-6 / 90034-8); Cardou & Jolicoeur 1997, *Appl. Mech. Rev.* (10.1115/1.3101684); Ghoreishi, Messager, Cartraud & Davies 2007, *IJMS* (10.1016/j.ijmecsci.2007.03.014); Stanova et al. 2011, "Computer modelling of wire strands and ropes" Parts I/II; the "Zhou" strand FE paper (not identified); Papailiou 1997.
- **Durville and fibre-bundle theory:** Durville 2005 *J. Mater. Sci.*, 2010 *IJMF* and 2018 *IJSS*; Daniels 1945 (10.1098/rspa.1945.0011); Phoenix 1979, *Text. Res. J.* 49(7).
- **Graphics rods and cloth:** XPBD, Macklin et al. 2016 (10.1145/2994258.2994272); Bergou et al. 2008 DER (10.1145/1360612.1360662) and 2010 Discrete Viscous Threads; Pai 2002 STRANDS; Bertails et al. 2006 Super-Helices; Kaldor et al. 2008 (10.1145/1360612.1360664) and 2010; Cirio et al. 2014 (10.1145/2661229.2661279); Sperl et al. 2022 production fabrics (10.1145/3528223.3530167); Brown, Latombe & Montgomery 2004; Li et al. 2021 C-IPC; Umetani et al. 2014; the NVIDIA Warp GitHub link (not fetched); Stable Cosserat Rods (authors and DOI not extracted).
- **Neural constitutive and learned simulators:** Frankel et al. 2019 ([arXiv 1901.10669](https://arxiv.org/abs/1901.10669)); Linka et al. 2021 CANN (10.1016/j.jcp.2020.110010) and Linka & Kuhl 2023 (10.1016/j.cma.2022.115731); Vlassis & Sun 2021 DOI; GNS ([arXiv 2002.09405](https://arxiv.org/abs/2002.09405)); MeshGraphNets ([arXiv 2010.03409](https://arxiv.org/abs/2010.03409)); SNUG ([arXiv 2204.02219](https://arxiv.org/abs/2204.02219)); HOOD ([arXiv 2212.07242](https://arxiv.org/abs/2212.07242)); NeDO venue (repository lists only `@misc`); the author list of "Mechanics-Aware Modeling of Cloth Appearance" ([arXiv 1904.11116](https://arxiv.org/pdf/1904.11116)).
- **Other notes:** the Le, Yvonnet & He 2015 DOI has a typo on HAL (nme.1586 vs catalogue nme.4953). Several 2026 arXiv preprints (2604.03411, 2605.14179, 2604.28161, 2611.23563, 2605.12790, 2605.19104, 2610.40260, 2610.09822) were seen at abstract or snippet level only. arXiv 2610.20614 (fracture ML) surfaced but was not read.
