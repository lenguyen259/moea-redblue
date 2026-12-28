/-
  MoeaRedBlueProofs.lean
  Formal mathematical verification of MOEA-RedBlue formulas and invariants
  in pure Lean 4 (v4.37.1, zero external dependencies, zero sorry, standard axioms only).

  Sections 1-7 are the 19 theorems of the first version, unchanged. Sections 8-13 add 17 theorems
  (V2.1-V2.17): when f1 is and is not submodular, stealth costs in any linearly ordered commutative ring,
  crossover size, whole-front hypervolume monotonicity, what a heuristic attack does and does not
  show about a defense, and the optimality criterion and bounds behind the exact Blue-Team lock.
  These are statements about the mathematical model. The Python code is tested, not verified.

  First version (19 theorems):
  1. Exact equivalence between the multi-path product formula for f1(S) and the
     vectorized sparse matrix-vector count condition (M_QP @ broken_paths == path_counts),
     including the non-empty-query specialization matching RetrievalSimulator.
  2. Exact Ratio-Greedy sparse marginal-gain identity (M_QP @ M_PE_unbroken):
     a query transitions from not-disrupted under S to disrupted under e :: S
     iff rem_paths(q) > 0 and newly_broken_paths(q, e) == rem_paths(q).
  3. Boundedness (0 <= disruptedCount <= |Q|), monotonicity (S1 ⊆ S2 -> f1(S1) <= f1(S2)),
     empty-set zero property (f1(∅) = 0), and constructive non-submodularity proof
     on a 2-path fallback query.
  4. Deduplicated set-based Stealth Cost f2(S): lower bound f2(S) >= |dedup S|,
     strict monotonicity on inserting a new element (e ∉ S), and additivity over
     disjoint sets.
  5. Strict partial order (irreflexivity, asymmetry, transitivity) of Pareto dominance
     for (maximize f1, minimize f2).
  6. Explicit Set-Based Crossover (inter S1 S2 ++ T with T ⊆ symDiff S1 S2) lock
     preservation invariant.
  7. Blue-Team lock feasibility antitonicity AND exact max-f1 optimal blast radius
     antitonicity over any finite feasible candidate family (D1 ⊆ D2 -> max f1 under D2 <= under D1).
  8. Exact 2D Hypervolume positivity and Pareto-dominance monotonicity.
-/

namespace MoeaRedBlue

-- ============================================================================
-- Section 1: Blast Radius with Multi-Path Fallback (f1) & Vectorized Equivalence
-- ============================================================================

/-- Indicator: path `p` is broken by attack set `S` iff `p ∩ S ≠ ∅`. -/
def pathBroken (S : List Nat) (p : List Nat) : Bool :=
  p.any (fun e => S.contains e)

/-- Indicator as Nat (0 or 1). -/
def pathBrokenNat (S : List Nat) (p : List Nat) : Nat :=
  if pathBroken S p then 1 else 0

/-- Formal product definition: ∏_{p ∈ P(q)} I[p ∩ S ≠ ∅]. -/
def queryDisruptedProd (S : List Nat) : List (List Nat) → Nat
  | [] => 1
  | p :: ps => pathBrokenNat S p * queryDisruptedProd S ps

/-- Vectorized sparse count: (M_QP @ broken_paths)[q] = ∑_{p ∈ P(q)} I[p ∩ S ≠ ∅]. -/
def brokenPathCount (S : List Nat) : List (List Nat) → Nat
  | [] => 0
  | p :: ps => pathBrokenNat S p + brokenPathCount S ps

/-- Vectorized equality check: broken_per_query[q] == path_counts[q]. -/
def queryDisruptedVec (S : List Nat) (paths : List (List Nat)) : Nat :=
  if brokenPathCount S paths == paths.length then 1 else 0

theorem brokenPathCount_le_length (S : List Nat) :
    ∀ paths : List (List Nat), brokenPathCount S paths ≤ paths.length
  | [] => Nat.le_refl 0
  | p :: ps => by
    simp only [brokenPathCount, List.length_cons, pathBrokenNat]
    have ih := brokenPathCount_le_length S ps
    cases pathBroken S p <;> simp <;> omega

theorem queryDisruptedProd_le_one (S : List Nat) :
    ∀ paths : List (List Nat), queryDisruptedProd S paths ≤ 1
  | [] => Nat.le_refl 1
  | p :: ps => by
    simp only [queryDisruptedProd, pathBrokenNat]
    have ih := queryDisruptedProd_le_one S ps
    cases pathBroken S p <;> simp <;> omega

/-- Theorem 1: Exact equivalence between the formal product formula and the
    vectorized sparse matrix-vector count condition `broken_per_query == path_counts`. -/
theorem vectorized_eq_product (S : List Nat) :
    ∀ paths : List (List Nat),
      queryDisruptedVec S paths = queryDisruptedProd S paths
  | [] => by
    simp [queryDisruptedVec, brokenPathCount, queryDisruptedProd]
  | p :: ps => by
    have ih := vectorized_eq_product S ps
    have hle := brokenPathCount_le_length S ps
    simp only [queryDisruptedVec, brokenPathCount, queryDisruptedProd,
               List.length_cons, pathBrokenNat] at ih ⊢
    by_cases hb : pathBroken S p = true
    · simp only [hb, ↓reduceIte, Nat.one_mul]
      have heq : (1 + brokenPathCount S ps == ps.length + 1) =
                 (brokenPathCount S ps == ps.length) := by
        cases h : (brokenPathCount S ps == ps.length)
        · simp only [beq_eq_false_iff_ne] at h ⊢
          omega
        · simp only [beq_iff_eq] at h ⊢
          omega
      rw [heq]
      exact ih
    · simp only [hb]
      have hne : (brokenPathCount S ps == ps.length + 1) = false := by
        simp only [beq_eq_false_iff_ne]
        omega
      simp [hne]

/-- Theorem 1b: Non-empty query specialization matching `RetrievalSimulator.__init__`. -/
theorem vectorized_eq_product_nonempty (S : List Nat) (paths : List (List Nat))
    (_hne : paths ≠ []) :
    queryDisruptedVec S paths = queryDisruptedProd S paths :=
  vectorized_eq_product S paths

-- ============================================================================
-- Section 2: Ratio-Greedy Exact Sparse Marginal-Gain Identity (M_QP @ M_PE_unbroken)
-- ============================================================================

/-- Number of remaining unbroken paths for a query: `rem_paths_q = path_counts - broken_per_q`. -/
def unbrokenPathCount (S : List Nat) : List (List Nat) → Nat
  | [] => 0
  | p :: ps => (if pathBroken S p then 0 else 1) + unbrokenPathCount S ps

/-- Number of paths of query `q` that are unbroken under `S` AND contain `e`:
    this is exact entry `(M_QP @ M_PE_unbroken)[q, e]`. -/
def newlyBrokenByEdge (S : List Nat) (e : Nat) : List (List Nat) → Nat
  | [] => 0
  | p :: ps =>
      (if !pathBroken S p && p.contains e then 1 else 0) + newlyBrokenByEdge S e ps

theorem pathBroken_cons (e : Nat) (S p : List Nat) :
    pathBroken (e :: S) p = (p.contains e || pathBroken S p) := by
  induction p with
  | nil => rfl
  | cons x xs ih =>
    simp only [pathBroken, List.any_cons, List.contains_cons] at ih ⊢
    rw [ih]
    have hcomm : (x == e) = (e == x) := by simp [BEq.beq, eq_comm]
    rw [hcomm]
    cases (e == x) <;> cases (S.contains x) <;> cases (xs.contains e) <;> rfl

theorem broken_plus_unbroken (S : List Nat) :
    ∀ paths : List (List Nat),
      brokenPathCount S paths + unbrokenPathCount S paths = paths.length
  | [] => rfl
  | p :: ps => by
    have ih := broken_plus_unbroken S ps
    simp only [brokenPathCount, unbrokenPathCount, pathBrokenNat, List.length_cons]
    cases pathBroken S p <;> simp <;> omega

theorem broken_cons_eq_add_newly (S : List Nat) (e : Nat) :
    ∀ paths : List (List Nat),
      brokenPathCount (e :: S) paths = brokenPathCount S paths + newlyBrokenByEdge S e paths
  | [] => rfl
  | p :: ps => by
    have ih := broken_cons_eq_add_newly S e ps
    simp only [brokenPathCount, newlyBrokenByEdge, pathBrokenNat, pathBroken_cons]
    cases hS : pathBroken S p <;> cases he : p.contains e <;> simp <;> omega

/-- Theorem 2: Exact Ratio-Greedy Sparse Marginal-Gain Identity (`M_QP @ M_PE_unbroken`).
    Adding edge `e` to `S` newly disrupts query `paths` (i.e., `queryDisruptedProd S paths = 0`
    and `queryDisruptedProd (e :: S) paths = 1`) IF AND ONLY IF
    `unbrokenPathCount S paths > 0 ∧ newlyBrokenByEdge S e paths = unbrokenPathCount S paths`. -/
theorem ratio_greedy_marginal_identity (S : List Nat) (e : Nat) (paths : List (List Nat)) :
    (queryDisruptedProd S paths = 0 ∧ queryDisruptedProd (e :: S) paths = 1) ↔
    (unbrokenPathCount S paths > 0 ∧ newlyBrokenByEdge S e paths = unbrokenPathCount S paths) := by
  rw [← vectorized_eq_product S paths, ← vectorized_eq_product (e :: S) paths]
  simp only [queryDisruptedVec]
  have hsum := broken_plus_unbroken S paths
  have hcons := broken_cons_eq_add_newly S e paths
  rw [hcons]
  constructor
  · intro ⟨h0, h1⟩
    have hb_ne : brokenPathCount S paths ≠ paths.length := by
      intro heq
      simp [heq] at h0
    have hb_eq : brokenPathCount S paths + newlyBrokenByEdge S e paths = paths.length := by
      cases h : (brokenPathCount S paths + newlyBrokenByEdge S e paths == paths.length)
      · simp [h] at h1
      · exact eq_of_beq h
    omega
  · intro ⟨hpos, heq⟩
    have hb_ne : (brokenPathCount S paths == paths.length) = false := by
      simp only [beq_eq_false_iff_ne]
      omega
    have hb_eq : (brokenPathCount S paths + newlyBrokenByEdge S e paths == paths.length) = true := by
      simp only [beq_iff_eq]
      omega
    simp [hb_ne, hb_eq]

-- ============================================================================
-- Section 3: Blast Radius Properties (Boundedness, Monotonicity, Non-Submodularity)
-- ============================================================================

/-- Total number of disrupted queries across query set `Q` (numerator of f1(S)). -/
def disruptedCount (S : List Nat) : List (List (List Nat)) → Nat
  | [] => 0
  | q :: qs => queryDisruptedProd S q + disruptedCount S qs

/-- Theorem 3: Boundedness — `0 ≤ disruptedCount(S, Q) ≤ |Q|`, hence `0 ≤ f1(S) ≤ 1`. -/
theorem f1_bounded (S : List Nat) :
    ∀ Q : List (List (List Nat)), disruptedCount S Q ≤ Q.length
  | [] => Nat.le_refl 0
  | q :: qs => by
    simp only [disruptedCount, List.length_cons]
    have hq := queryDisruptedProd_le_one S q
    have hqs := f1_bounded S qs
    omega

/-- Subset predicate for lists of hyperedge indices. -/
def SubList (S1 S2 : List Nat) : Prop :=
  ∀ e, S1.contains e = true → S2.contains e = true

theorem pathBroken_mono {S1 S2 : List Nat} (hsub : SubList S1 S2) (p : List Nat) :
    pathBroken S1 p = true → pathBroken S2 p = true := by
  intro h
  simp only [pathBroken, List.any_eq_true] at h ⊢
  rcases h with ⟨e, he_mem, he_in⟩
  exact ⟨e, he_mem, hsub e he_in⟩

theorem pathBrokenNat_mono {S1 S2 : List Nat} (hsub : SubList S1 S2) (p : List Nat) :
    pathBrokenNat S1 p ≤ pathBrokenNat S2 p := by
  simp only [pathBrokenNat]
  cases h1 : pathBroken S1 p
  · simp
  · rw [pathBroken_mono hsub p h1]
    exact Nat.le_refl 1

theorem queryDisruptedProd_mono {S1 S2 : List Nat} (hsub : SubList S1 S2) :
    ∀ paths : List (List Nat), queryDisruptedProd S1 paths ≤ queryDisruptedProd S2 paths
  | [] => Nat.le_refl 1
  | p :: ps => by
    simp only [queryDisruptedProd]
    exact Nat.mul_le_mul (pathBrokenNat_mono hsub p) (queryDisruptedProd_mono hsub ps)

/-- Theorem 4: Monotonicity of Blast Radius f1 — if S1 ⊆ S2 then f1(S1) <= f1(S2). -/
theorem f1_monotone {S1 S2 : List Nat} (hsub : SubList S1 S2) :
    ∀ Q : List (List (List Nat)), disruptedCount S1 Q ≤ disruptedCount S2 Q
  | [] => Nat.le_refl 0
  | q :: qs => by
    simp only [disruptedCount]
    exact Nat.add_le_add (queryDisruptedProd_mono hsub q) (f1_monotone hsub qs)

theorem pathBroken_empty (p : List Nat) : pathBroken [] p = false := by
  induction p with
  | nil => rfl
  | cons x xs ih => simp [pathBroken, List.any_cons]

/-- Theorem 5: Empty attack set disrupts zero queries whenever every query has >= 1 path. -/
theorem f1_empty_zero :
    ∀ Q : List (List (List Nat)), (∀ q ∈ Q, q ≠ []) → disruptedCount [] Q = 0
  | [], _ => rfl
  | q :: qs, hne => by
    have hq_ne : q ≠ [] := hne q (by simp)
    cases q with
    | nil => exact absurd rfl hq_ne
    | cons p ps =>
      have hqs := f1_empty_zero qs (fun x hx => hne x (by simp [hx]))
      simp [disruptedCount, queryDisruptedProd, pathBrokenNat, pathBroken_empty, hqs]

/-- Theorem 6: Constructive proof that Multi-Path Fallback f1 is NOT submodular.
    On a single query q with 2 disjoint paths p1=[0,1], p2=[2,3]:
      disrupted({0}) = 0, disrupted({2}) = 0, disrupted({0,2}) = 1.
    Hence marginal gain of adding 0 to {2} is 1 > 0 = marginal gain of adding 0 to ∅. -/
theorem multipath_fallback_non_submodular :
    let q : List (List Nat) := [[0, 1], [2, 3]]
    let Q : List (List (List Nat)) := [q]
    disruptedCount [] Q = 0 ∧
    disruptedCount [0] Q = 0 ∧
    disruptedCount [2] Q = 0 ∧
    disruptedCount [0, 2] Q = 1 ∧
    disruptedCount [0, 2] Q - disruptedCount [2] Q >
      disruptedCount [0] Q - disruptedCount [] Q := by
  decide

-- ============================================================================
-- Section 4: Deduplicated Set-Based Stealth Cost (f2)
-- ============================================================================

/-- Deduplicate a list of hyperedge indices (faithful model of Python `frozenset` / `_normalize_indices`). -/
def dedup : List Nat → List Nat
  | [] => []
  | e :: es => if es.contains e then dedup es else e :: dedup es

/-- Raw sum over a list of hyperedge indices. -/
def stealthCostRaw (cost : Nat → Nat) : List Nat → Nat
  | [] => 0
  | e :: es => cost e + stealthCostRaw cost es

/-- Set-based stealth cost f2(S) = ∑_{e ∈ dedup(S)} cost(e). -/
def stealthCostSet (cost : Nat → Nat) (S : List Nat) : Nat :=
  stealthCostRaw cost (dedup S)

theorem stealthCostRaw_lower_bound (cost : Nat → Nat) (hpos : ∀ e, cost e ≥ 1) :
    ∀ S : List Nat, stealthCostRaw cost S ≥ S.length
  | [] => Nat.le_refl 0
  | e :: es => by
    simp only [stealthCostRaw, List.length_cons]
    have he := hpos e
    have hes := stealthCostRaw_lower_bound cost hpos es
    omega

/-- Theorem 7: Set-based lower bound — if every edge has cost >= 1, f2(S) >= |dedup S|. -/
theorem f2_set_lower_bound_card (cost : Nat → Nat) (hpos : ∀ e, cost e ≥ 1) (S : List Nat) :
    stealthCostSet cost S ≥ (dedup S).length :=
  stealthCostRaw_lower_bound cost hpos (dedup S)

/-- Theorem 8: Set-based strict monotonicity — inserting a genuinely NEW hyperedge `e ∉ S`
    strictly increases f2(S). -/
theorem f2_set_strict_mono_insert (cost : Nat → Nat) (hpos : ∀ e, cost e ≥ 1)
    (e : Nat) (S : List Nat) (hnotin : S.contains e = false) :
    stealthCostSet cost (e :: S) > stealthCostSet cost S := by
  have hdedup : dedup (e :: S) = e :: dedup S := by
    simp only [dedup, hnotin, Bool.false_eq_true, ↓reduceIte]
  simp only [stealthCostSet, hdedup, stealthCostRaw]
  have he := hpos e
  omega

/-- Theorem 9: Inserting a duplicate hyperedge `e ∈ S` leaves set-based f2(S) unchanged. -/
theorem f2_set_idempotent_insert (cost : Nat → Nat) (e : Nat) (S : List Nat)
    (hin : S.contains e = true) :
    stealthCostSet cost (e :: S) = stealthCostSet cost S := by
  have hdedup : dedup (e :: S) = dedup S := by
    simp only [dedup, hin, ↓reduceIte]
  simp only [stealthCostSet, hdedup]

/-- Disjointness predicate for two hyperedge sets. -/
def DisjointLists (S1 S2 : List Nat) : Prop :=
  ∀ e, S1.contains e = true → S2.contains e = false

theorem dedup_append_disjoint :
    ∀ S1 S2 : List Nat, DisjointLists S1 S2 →
      dedup (S1 ++ S2) = dedup S1 ++ dedup S2
  | [], S2, _ => rfl
  | e :: es, S2, hdisj => by
    have he_not_S2 : S2.contains e = false := hdisj e (by simp)
    have hdisj_es : DisjointLists es S2 := by
      intro x hx
      apply hdisj x
      simp only [List.contains_cons, hx, Bool.or_true]
    have ih := dedup_append_disjoint es S2 hdisj_es
    have hcont : (es ++ S2).contains e = es.contains e := by
      rw [List.contains_append, he_not_S2, Bool.or_false]
    simp only [List.cons_append, dedup, hcont]
    cases es.contains e <;> simp [ih]

theorem stealthCostRaw_append (cost : Nat → Nat) :
    ∀ S1 S2 : List Nat,
      stealthCostRaw cost (S1 ++ S2) = stealthCostRaw cost S1 + stealthCostRaw cost S2
  | [], S2 => by simp [stealthCostRaw]
  | e :: es, S2 => by
    simp only [List.cons_append, stealthCostRaw]
    rw [stealthCostRaw_append cost es S2]
    omega

/-- Theorem 10: Set-based additivity over disjoint hyperedge sets. -/
theorem f2_set_disjoint_union (cost : Nat → Nat) {S1 S2 : List Nat}
    (hdisj : DisjointLists S1 S2) :
    stealthCostSet cost (S1 ++ S2) = stealthCostSet cost S1 + stealthCostSet cost S2 := by
  unfold stealthCostSet
  rw [dedup_append_disjoint S1 S2 hdisj, stealthCostRaw_append]

-- ============================================================================
-- Section 5: Pareto Dominance Strict Partial Order (max f1, min f2)
-- ============================================================================

/-- Objective vector (f1, f2): maximize f1, minimize f2. -/
def paretoDominates (a b : Int × Int) : Prop :=
  (a.1 ≥ b.1 ∧ a.2 ≤ b.2) ∧ (a.1 > b.1 ∨ a.2 < b.2)

/-- Theorem 11: Irreflexivity of Pareto dominance. -/
theorem dominates_irrefl (a : Int × Int) : ¬ paretoDominates a a := by
  unfold paretoDominates
  omega

/-- Theorem 12: Asymmetry of Pareto dominance. -/
theorem dominates_asymm {a b : Int × Int} :
    paretoDominates a b → ¬ paretoDominates b a := by
  unfold paretoDominates
  omega

/-- Theorem 13: Transitivity of Pareto dominance. -/
theorem dominates_trans {a b c : Int × Int} :
    paretoDominates a b → paretoDominates b c → paretoDominates a c := by
  unfold paretoDominates
  omega

-- ============================================================================
-- Section 6: Explicit Set-Based Crossover & Blue-Team Defense Lock Invariants
-- ============================================================================

/-- Disjointness of attack set S from locked Blue-Team defense set D. -/
def RespectsLock (D S : List Nat) : Prop :=
  ∀ e, S.contains e = true → D.contains e = false

/-- Explicit set intersection `S1 ∩ S2`. -/
def setInter (S1 S2 : List Nat) : List Nat :=
  S1.filter (fun e => S2.contains e)

/-- Explicit symmetric difference `S1 ⊕ S2`. -/
def setSymDiff (S1 S2 : List Nat) : List Nat :=
  S1.filter (fun e => !S2.contains e) ++ S2.filter (fun e => !S1.contains e)

/-- Explicit Set-Based Crossover offspring: `(S1 ∩ S2) ∪ T` where `T ⊆ S1 ⊕ S2`. -/
def crossoverOffspring (S1 S2 T : List Nat) : List Nat :=
  setInter S1 S2 ++ T

theorem contains_setInter {S1 S2 : List Nat} {e : Nat}
    (h : (setInter S1 S2).contains e = true) :
    S1.contains e = true ∧ S2.contains e = true := by
  simp only [setInter, List.contains_iff_exists_mem_beq, List.mem_filter] at h ⊢
  rcases h with ⟨a, ⟨ha1, ha2⟩, hae⟩
  have heq : e = a := eq_of_beq hae
  subst heq
  exact ⟨⟨e, ha1, beq_self_eq_true e⟩, ha2⟩

theorem contains_setSymDiff {S1 S2 : List Nat} {e : Nat}
    (h : (setSymDiff S1 S2).contains e = true) :
    S1.contains e = true ∨ S2.contains e = true := by
  simp only [setSymDiff, List.contains_append, Bool.or_eq_true,
             List.contains_iff_exists_mem_beq, List.mem_filter] at h ⊢
  rcases h with ⟨a, ⟨ha1, _⟩, hae⟩ | ⟨a, ⟨ha2, _⟩, hae⟩
  · left; exact ⟨a, ha1, hae⟩
  · right; exact ⟨a, ha2, hae⟩

/-- Theorem 14: Explicit Set-Based Crossover `(S1 ∩ S2) ∪ T` (for any `T ⊆ S1 ⊕ S2`)
    strictly preserves Blue-Team lock compliance. -/
theorem crossover_preserves_lock {D S1 S2 T : List Nat}
    (h1 : RespectsLock D S1)
    (h2 : RespectsLock D S2)
    (hT : SubList T (setSymDiff S1 S2)) :
    RespectsLock D (crossoverOffspring S1 S2 T) := by
  intro e he
  simp only [crossoverOffspring, List.contains_append, Bool.or_eq_true] at he
  rcases he with h_inter | h_in_T
  · exact h1 e (contains_setInter h_inter).1
  · rcases contains_setSymDiff (hT e h_in_T) with he1 | he2
    · exact h1 e he1
    · exact h2 e he2

/-- Theorem 15: Feasibility antitonicity under expanding Blue-Team defense lock `D1 ⊆ D2`. -/
theorem blueteam_lock_feasibility_antitone {D1 D2 S : List Nat}
    (hsub : SubList D1 D2)
    (hS : RespectsLock D2 S) :
    RespectsLock D1 S := by
  intro e heS
  have hnotD2 := hS e heS
  cases hD1 : D1.contains e
  · rfl
  · have hD2 := hsub e hD1
    rw [hD2] at hnotD2
    exact absurd hnotD2 (by decide)

/-- Boolean lock check matching `RespectsLock`. -/
def respectsLockBool (D S : List Nat) : Bool :=
  S.all (fun e => !D.contains e)

theorem respectsLockBool_antitone {D1 D2 : List Nat} (hsub : SubList D1 D2) (S : List Nat) :
    respectsLockBool D2 S = true → respectsLockBool D1 S = true := by
  intro h
  simp only [respectsLockBool, List.all_eq_true, Bool.not_eq_true'] at h ⊢
  intro e he
  have hnotD2 := h e he
  cases hD1 : D1.contains e
  · rfl
  · have hD2 := hsub e hD1
    rw [hD2] at hnotD2
    exact absurd hnotD2 (by decide)

/-- Maximum disrupted query count achieved over a finite family of candidate attack sets. -/
def maxDisruptedOver (Q : List (List (List Nat))) : List (List Nat) → Nat
  | [] => 0
  | S :: rest => max (disruptedCount S Q) (maxDisruptedOver Q rest)

/-- Theorem 16: Exact Blue-Team Optimal Blast Radius Antitonicity.
    For ANY finite family `F` of candidate attack sets (e.g., all subsets of size `1..K_max`),
    expanding the locked defense set `D1 ⊆ D2` can NEVER increase the optimal blast radius:
      `max_{S ∈ F, S ∩ D2 = ∅} f1(S) ≤ max_{S ∈ F, S ∩ D1 = ∅} f1(S)`. -/
theorem blueteam_max_f1_antitone {D1 D2 : List Nat} (hsub : SubList D1 D2)
    (Q : List (List (List Nat))) :
    ∀ F : List (List Nat),
      maxDisruptedOver Q (F.filter (respectsLockBool D2)) ≤
      maxDisruptedOver Q (F.filter (respectsLockBool D1))
  | [] => Nat.le_refl 0
  | S :: rest => by
    have ih := blueteam_max_f1_antitone hsub Q rest
    simp only [List.filter_cons]
    cases h2 : respectsLockBool D2 S
    · cases h1 : respectsLockBool D1 S
      · simp only [Bool.false_eq_true, ↓reduceIte]
        exact ih
      · simp only [Bool.false_eq_true, ↓reduceIte, maxDisruptedOver]
        omega
    · have h1 : respectsLockBool D1 S = true := respectsLockBool_antitone hsub S h2
      simp only [h1, ↓reduceIte, maxDisruptedOver]
      omega

-- ============================================================================
-- Section 7: Exact 2D Hypervolume Positivity & Pareto-Dominance Monotonicity
-- ============================================================================

/-- Exact 2D Hypervolume summation for a front sorted by ascending f2
    (hence increasing f1) relative to reference point (prev_f1, ref_f2). -/
def hv2dSum (ref_f2 : Nat) (prev_f1 : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | (f1, f2) :: rest =>
      (f1 - prev_f1) * (ref_f2 - f2) + hv2dSum ref_f2 f1 rest

/-- Theorem 17: Exact 2D Hypervolume is strictly positive when the head is valid. -/
theorem hv2d_pos_of_valid_head {ref_f2 prev_f1 f1 f2 : Nat}
    (rest : List (Nat × Nat))
    (hf1 : prev_f1 < f1)
    (hf2 : f2 < ref_f2) :
    0 < hv2dSum ref_f2 prev_f1 ((f1, f2) :: rest) := by
  simp only [hv2dSum]
  have h1 : 0 < f1 - prev_f1 := Nat.sub_pos_of_lt hf1
  have h2 : 0 < ref_f2 - f2 := Nat.sub_pos_of_lt hf2
  have hmul : 0 < (f1 - prev_f1) * (ref_f2 - f2) := Nat.mul_pos h1 h2
  omega

/-- Theorem 18: Pareto-dominance monotonicity of 2D Hypervolume.
    If point `a` weakly Pareto-dominates point `b` (`a.1 ≥ b.1` and `a.2 ≤ b.2`),
    then `HV([b]) ≤ HV([a])`. -/
theorem hv2d_single_monotone {ref_f2 : Nat} {a b : Nat × Nat}
    (hf1 : b.1 ≤ a.1) (hf2 : a.2 ≤ b.2) :
    hv2dSum ref_f2 0 [b] ≤ hv2dSum ref_f2 0 [a] := by
  simp only [hv2dSum, Nat.sub_zero, Nat.add_zero]
  have hcost : ref_f2 - b.2 ≤ ref_f2 - a.2 := Nat.sub_le_sub_left hf2 ref_f2
  exact Nat.mul_le_mul hf1 hcost

end MoeaRedBlue

-- Axiom hygiene verification (strictly standard Lean axioms only)
#print axioms MoeaRedBlue.vectorized_eq_product
#print axioms MoeaRedBlue.vectorized_eq_product_nonempty
#print axioms MoeaRedBlue.ratio_greedy_marginal_identity
#print axioms MoeaRedBlue.f1_bounded
#print axioms MoeaRedBlue.f1_monotone
#print axioms MoeaRedBlue.f1_empty_zero
#print axioms MoeaRedBlue.multipath_fallback_non_submodular
#print axioms MoeaRedBlue.f2_set_lower_bound_card
#print axioms MoeaRedBlue.f2_set_strict_mono_insert
#print axioms MoeaRedBlue.f2_set_idempotent_insert
#print axioms MoeaRedBlue.f2_set_disjoint_union
#print axioms MoeaRedBlue.dominates_irrefl
#print axioms MoeaRedBlue.dominates_asymm
#print axioms MoeaRedBlue.dominates_trans
#print axioms MoeaRedBlue.crossover_preserves_lock
#print axioms MoeaRedBlue.blueteam_lock_feasibility_antitone
#print axioms MoeaRedBlue.blueteam_max_f1_antitone
#print axioms MoeaRedBlue.hv2d_pos_of_valid_head
#print axioms MoeaRedBlue.hv2d_single_monotone

-- ============================================================================
-- V2 ADDITIONS (sections 8-13). Everything above is unchanged from V1.
-- ============================================================================

namespace MoeaRedBlue

-- Section 8: When is f1 submodular?  (corrects Proposition 1 of the first version)

/-- Diminishing returns, written without subtraction:
    `f(B+e) - f(B) ≤ f(A+e) - f(A)` for all `A ⊆ B`, `e ∉ B`. -/
def Submodular (f : List Nat → Nat) : Prop :=
  ∀ (A B : List Nat) (e : Nat), SubList A B → B.contains e = false →
    f (e :: B) + f A ≤ f (e :: A) + f B

/-- V2.1: with one path per query (`m_q = 1`), f1 IS submodular (maximum coverage). -/
theorem single_path_submodular :
    ∀ Q : List (List (List Nat)), (∀ q ∈ Q, ∃ p, q = [p]) →
      Submodular (fun S => disruptedCount S Q)
  | [], _ => by intro A B e _ _; simp [disruptedCount]
  | q :: qs, h => by
    intro A B e hsub hB
    have ih := single_path_submodular qs (fun x hx => h x (by simp [hx])) A B e hsub hB
    obtain ⟨p, rfl⟩ := h q (by simp)
    have hm := pathBroken_mono hsub p
    simp only [disruptedCount, queryDisruptedProd, pathBrokenNat, pathBroken_cons,
      Nat.mul_one] at ih ⊢
    cases hA : pathBroken A p <;> cases hB' : pathBroken B p <;> cases p.contains e <;>
      simp_all <;> omega

theorem prod_eq_one_iff (S : List Nat) :
    ∀ q : List (List Nat), queryDisruptedProd S q = 1 ↔ ∀ p ∈ q, pathBroken S p = true
  | [] => by simp [queryDisruptedProd]
  | p :: ps => by
    have ih := prod_eq_one_iff S ps
    simp only [queryDisruptedProd, pathBrokenNat, List.mem_cons, forall_eq_or_imp]
    cases hp : pathBroken S p <;> simp [ih]

theorem prod_zero_of_ne_one {S : List Nat} {q : List (List Nat)}
    (h : queryDisruptedProd S q ≠ 1) : queryDisruptedProd S q = 0 := by
  have := queryDisruptedProd_le_one S q
  omega

/-- From any hitting set, delete edges until two edges are jointly necessary. -/
theorem synergy_exists (q : List (List Nat))
    (hcommon : ∀ e, ∃ p ∈ q, p.contains e = false) :
    ∀ (n : Nat) (S : List Nat), S.length = n → queryDisruptedProd S q = 1 →
      ∃ a b R, SubList (a :: b :: R) S ∧ queryDisruptedProd (a :: b :: R) q = 1 ∧
        queryDisruptedProd (a :: R) q = 0 ∧ queryDisruptedProd (b :: R) q = 0 := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro S hlen hhit
    match S, hlen, hhit with
    | [], _, hhit =>
      obtain ⟨p, hp, _⟩ := hcommon 0
      have := (prod_eq_one_iff [] q).1 hhit p hp
      simp [pathBroken_empty] at this
    | [a], _, hhit =>
      obtain ⟨p, hp, hpa⟩ := hcommon a
      have := (prod_eq_one_iff [a] q).1 hhit p hp
      rw [pathBroken_cons, hpa, pathBroken_empty] at this
      simp at this
    | a :: b :: R, hlen, hhit =>
      simp only [List.length_cons] at hlen
      by_cases h1 : queryDisruptedProd (b :: R) q = 1
      · obtain ⟨x, y, T, hs, h⟩ := ih (R.length + 1) (by omega) (b :: R) (by simp) h1
        refine ⟨x, y, T, ?_, h⟩
        intro e he
        have := hs e he
        simp only [List.contains_cons, Bool.or_eq_true] at this ⊢
        exact Or.inr this
      · by_cases h2 : queryDisruptedProd (a :: R) q = 1
        · obtain ⟨x, y, T, hs, h⟩ := ih (R.length + 1) (by omega) (a :: R) (by simp) h2
          refine ⟨x, y, T, ?_, h⟩
          intro e he
          have := hs e he
          simp only [List.contains_cons, Bool.or_eq_true] at this ⊢
          rcases this with h | h
          · exact Or.inl h
          · exact Or.inr (Or.inr h)
        · exact ⟨a, b, R, fun e he => he, hhit, prod_zero_of_ne_one h2, prod_zero_of_ne_one h1⟩

theorem flatten_hits (q : List (List Nat)) (hne : ∀ p ∈ q, p ≠ []) :
    queryDisruptedProd q.flatten q = 1 := by
  rw [prod_eq_one_iff]
  intro p hp
  obtain ⟨x, xs, rfl⟩ := List.exists_cons_of_ne_nil (hne p hp)
  simp only [pathBroken, List.any_eq_true]
  exact ⟨x, by simp, by simp only [List.contains_iff_mem, List.mem_flatten]; exact ⟨_, hp, by simp⟩⟩

theorem prod_untouched (S : List Nat) :
    ∀ q : List (List Nat), (∀ p ∈ q, ∀ e ∈ p, S.contains e = false) →
      queryDisruptedProd S q = queryDisruptedProd [] q
  | [], _ => rfl
  | p :: ps, h => by
    have ih := prod_untouched S ps (fun x hx => h x (by simp [hx]))
    have hp : pathBroken S p = false := by
      simp only [pathBroken, List.any_eq_false]
      intro e he
      rw [h p (by simp) e he]; decide
    simp only [queryDisruptedProd, pathBrokenNat, hp, pathBroken_empty, ih]

theorem count_untouched (S : List Nat) :
    ∀ Q : List (List (List Nat)), (∀ q ∈ Q, ∀ p ∈ q, ∀ e ∈ p, S.contains e = false) →
      disruptedCount S Q = disruptedCount [] Q
  | [], _ => rfl
  | q :: qs, h => by
    simp only [disruptedCount]
    rw [prod_untouched S q (h q (by simp)), count_untouched S qs (fun x hx => h x (by simp [hx]))]

theorem count_append (S : List Nat) :
    ∀ X Y : List (List (List Nat)),
      disruptedCount S (X ++ Y) = disruptedCount S X + disruptedCount S Y
  | [], Y => by simp [disruptedCount]
  | q :: qs, Y => by simp only [List.cons_append, disruptedCount, count_append S qs Y]; omega

/-- V2.2 (general non-submodularity). f1 is NOT submodular as soon as the workload
    contains one query `q` with non-empty paths and no edge common to all its paths,
    whose edges are not used by the other queries. Two disjoint paths are a special case. -/
theorem non_submodular_of_no_common_edge
    (X Y : List (List (List Nat))) (q : List (List Nat))
    (hne : ∀ p ∈ q, p ≠ [])
    (hcommon : ∀ e, ∃ p ∈ q, p.contains e = false)
    (hsep : ∀ q' ∈ X ++ Y, ∀ p ∈ q', ∀ e ∈ p, q.flatten.contains e = false) :
    ¬ Submodular (fun S => disruptedCount S (X ++ q :: Y)) := by
  intro hsm
  obtain ⟨a, b, R, hsub, hab, ha, hb⟩ :=
    synergy_exists q hcommon _ q.flatten rfl (flatten_hits q hne)
  -- `a` is not already in `b :: R`, otherwise `b :: R` would hit every path
  have hnot : (b :: R).contains a = false := by
    cases h : (b :: R).contains a
    · rfl
    · exfalso
      have hs : SubList (a :: b :: R) (b :: R) := by
        intro e he
        rw [List.contains_cons, Bool.or_eq_true] at he
        rcases he with he | he
        · rw [eq_of_beq he]; exact h
        · exact he
      have := queryDisruptedProd_mono hs q
      omega
  have hR : queryDisruptedProd R q = 0 := by
    have hs : SubList R (b :: R) := by
      intro e he; simp only [List.contains_cons, he, Bool.or_true]
    have := queryDisruptedProd_mono hs q
    omega
  have rest : ∀ S, SubList S (a :: b :: R) → ∀ Z, (∀ q' ∈ Z, q' ∈ X ++ Y) →
      disruptedCount S Z = disruptedCount [] Z := by
    intro S hS Z hZ
    apply count_untouched
    intro q' hq' p hp e he
    cases h : S.contains e
    · rfl
    · have h1 := hsub e (hS e h)
      rw [hsep q' (hZ q' hq') p hp e he] at h1
      exact absurd h1 (by decide)
  have hX : ∀ q' ∈ X, q' ∈ X ++ Y := fun _ h => List.mem_append_left _ h
  have hY : ∀ q' ∈ Y, q' ∈ X ++ Y := fun _ h => List.mem_append_right _ h
  have sub1 : SubList (b :: R) (a :: b :: R) := by
    intro e he; rw [List.contains_cons, he, Bool.or_true]
  have sub2 : SubList (a :: R) (a :: b :: R) := by
    intro e he
    simp only [List.contains_cons, Bool.or_eq_true] at he ⊢
    rcases he with h | h
    · exact Or.inl h
    · exact Or.inr (Or.inr h)
  have sub3 : SubList R (b :: R) := by
    intro e he; rw [List.contains_cons, he, Bool.or_true]
  have sub4 : SubList R (a :: b :: R) := fun e he => sub1 e (sub3 e he)
  have key := hsm R (b :: R) a sub3 hnot
  simp only [count_append, disruptedCount, hab, ha, hb, hR,
    rest _ (fun _ h => h) X hX, rest _ (fun _ h => h) Y hY,
    rest _ sub1 X hX, rest _ sub1 Y hY, rest _ sub2 X hX, rest _ sub2 Y hY,
    rest _ sub4 X hX, rest _ sub4 Y hY] at key
  omega

/-- V2.3 (The first version's Proposition 1, read as "for all workloads with m_q ≥ 2", is FALSE).
    Every query below has two distinct paths, yet f1 is submodular:
    q = {1}, {1,2}: breaking the first path already breaks the second. -/
theorem multipath_can_be_submodular :
    Submodular (fun S => disruptedCount S [[[1], [1, 2]]]) := by
  intro A B e hsub hB
  have h1 := hsub 1
  simp only [disruptedCount, queryDisruptedProd, pathBrokenNat, pathBroken, List.any_cons,
    List.any_nil, Bool.or_false, List.contains_cons]
  cases hA1 : A.contains 1 <;> cases hB1 : B.contains 1 <;> cases (1 == e) <;> simp_all

/-- V2.4 (even two DISJOINT paths in some query are not enough for the whole workload).
    q1 = {1},{2} alone is non-submodular; adding q2 = {1,2},{1,2,3} makes the sum submodular. -/
theorem disjoint_paths_can_be_submodular :
    Submodular (fun S => disruptedCount S [[[1], [2]], [[1, 2], [1, 2, 3]]]) := by
  intro A B e hsub hB
  have h1 := hsub 1
  have h2 := hsub 2
  have h12 : (1 == e) = true → (2 == e) = false := by
    intro h; have := eq_of_beq h; subst this; rfl
  simp only [disruptedCount, queryDisruptedProd, pathBrokenNat, pathBroken, List.any_cons,
    List.any_nil, Bool.or_false, List.contains_cons]
  cases hA1 : A.contains 1 <;> cases hB1 : B.contains 1 <;>
  cases hA2 : A.contains 2 <;> cases hB2 : B.contains 2 <;>
  cases h1e : (1 == e) <;> cases h2e : (2 == e) <;> simp_all <;>
  (try (cases A.contains 3 <;> cases B.contains 3 <;> cases (3 == e) <;> simp_all))

-- Section 9: Stealth cost with non-integer costs
-- V1 uses `cost : Nat → Nat`, but c(e) = 1 + α ln(1 + d(e)) is real. The statements
-- below hold in every linearly ordered commutative ring, of which ℝ and ℚ are examples.

section OrderedCost
variable {α : Type} [Lean.Grind.CommRing α] [LE α] [LT α] [Std.LawfulOrderLT α]
  [Std.IsLinearOrder α] [Lean.Grind.OrderedRing α]

attribute [local instance] Lean.Grind.Semiring.natCast

def costSum (cost : Nat → α) : List Nat → α
  | [] => 0
  | e :: es => cost e + costSum cost es

/-- f2(S) = ∑_{e ∈ dedup S} c(e), with ordered-ring-valued c. -/
def f2 (cost : Nat → α) (S : List Nat) : α := costSum cost (dedup S)

/-- V2.5: f2(S) ≥ |S|. -/
theorem f2_ge_card (cost : Nat → α) (h : ∀ e, 1 ≤ cost e) (S : List Nat) :
    (((dedup S).length : Nat) : α) ≤ f2 cost S := by
  unfold f2
  induction dedup S with
  | nil =>
    simp only [costSum, List.length_nil, Lean.Grind.Semiring.natCast_zero]
    exact Std.IsPreorder.le_refl _
  | cons e es ih =>
    have := h e
    simp only [costSum, List.length_cons, Lean.Grind.Semiring.natCast_succ]
    grind

/-- V2.6: adding a new edge strictly increases f2. -/
theorem f2_strict_mono (cost : Nat → α) (h : ∀ e, 1 ≤ cost e) (e : Nat) (S : List Nat)
    (hn : S.contains e = false) : f2 cost S < f2 cost (e :: S) := by
  have := h e
  simp only [f2, dedup, hn, Bool.false_eq_true, ↓reduceIte, costSum]
  grind

omit [LE α] [LT α] [Std.LawfulOrderLT α] [Std.IsLinearOrder α] [Lean.Grind.OrderedRing α] in
/-- V2.7: adding an edge already in S changes nothing. -/
theorem f2_idempotent (cost : Nat → α) (e : Nat) (S : List Nat)
    (hin : S.contains e = true) : f2 cost (e :: S) = f2 cost S := by
  simp only [f2, dedup, hin, ↓reduceIte]

omit [LE α] [LT α] [Std.LawfulOrderLT α] [Std.IsLinearOrder α] [Lean.Grind.OrderedRing α] in
/-- V2.8: f2 is additive on disjoint sets. -/
theorem f2_disjoint_union (cost : Nat → α) {S1 S2 : List Nat} (hd : DisjointLists S1 S2) :
    f2 cost (S1 ++ S2) = f2 cost S1 + f2 cost S2 := by
  unfold f2
  rw [dedup_append_disjoint S1 S2 hd]
  induction dedup S1 with
  | nil => simp only [List.nil_append, costSum]; grind
  | cons e es ih => simp only [List.cons_append, costSum, ih]; grind

end OrderedCost

/-- The hypotheses of Section 9 are satisfiable: ℚ is an instance. -/
example (cost : Nat → Rat) (h : ∀ e, 1 ≤ cost e) (S : List Nat) :
    ((dedup S).length : Rat) ≤ f2 cost S := f2_ge_card cost h S

-- Section 10: Crossover also respects 1 ≤ |S'| ≤ K_max (V1 proves only the lock part)

/-- V2.9: size feasibility of `(S1 ∩ S2) ++ T`. -/
theorem crossover_size {K : Nat} {S1 S2 T : List Nat}
    (hK : (setInter S1 S2).length + T.length ≤ K)
    (hpos : setInter S1 S2 ≠ [] ∨ T ≠ []) :
    1 ≤ (crossoverOffspring S1 S2 T).length ∧ (crossoverOffspring S1 S2 T).length ≤ K := by
  simp only [crossoverOffspring, List.length_append]
  refine ⟨?_, hK⟩
  rcases hpos with h | h <;> have := List.length_pos_iff.2 h <;> omega

-- Section 11: Hypervolume of a whole front (V1 proves monotonicity for one point only)

/-- Height of the dominated region above f1-level `i` (f1 in units of one query). -/
def hvCol (ref : Nat) : List (Nat × Nat) → Nat → Nat
  | [], _ => 0
  | (a, c) :: r, i => max (if i < a then ref - c else 0) (hvCol ref r i)

/-- Sum of `g lo + ... + g (lo + n - 1)`. -/
def sumFrom (g : Nat → Nat) (lo : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => g lo + sumFrom g (lo + 1) n

/-- Area of the UNION of dominated boxes, for any finite set of points, in any order. -/
def hvExact (ref X : Nat) (A : List (Nat × Nat)) : Nat := sumFrom (hvCol ref A) 0 X

theorem le_hvCol {ref : Nat} {b : Nat × Nat} {i : Nat} :
    ∀ {B : List (Nat × Nat)}, b ∈ B → (if i < b.1 then ref - b.2 else 0) ≤ hvCol ref B i
  | (a, c) :: r, h => by
    simp only [hvCol]
    rcases List.mem_cons.1 h with rfl | h
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (le_hvCol h) (Nat.le_max_right _ _)

theorem hvCol_mono {ref : Nat} {B : List (Nat × Nat)} (i : Nat) :
    ∀ A : List (Nat × Nat), (∀ a ∈ A, ∃ b ∈ B, a.1 ≤ b.1 ∧ b.2 ≤ a.2) →
      hvCol ref A i ≤ hvCol ref B i
  | [], _ => Nat.zero_le _
  | (x, c) :: r, h => by
    simp only [hvCol]
    apply Nat.max_le.2
    refine ⟨?_, hvCol_mono i r (fun a ha => h a (by simp [ha]))⟩
    obtain ⟨b, hb, h1, h2⟩ := h (x, c) (by simp)
    refine Nat.le_trans ?_ (le_hvCol (i := i) hb)
    simp only at h1 h2
    split <;> split <;> omega

theorem sumFrom_mono {g h : Nat → Nat} (hgh : ∀ i, g i ≤ h i) :
    ∀ n lo, sumFrom g lo n ≤ sumFrom h lo n
  | 0, _ => Nat.le_refl 0
  | n + 1, lo => Nat.add_le_add (hgh lo) (sumFrom_mono hgh n (lo + 1))

/-- V2.10: if every point of front A is weakly dominated by some point of front B,
    then HV(A) ≤ HV(B). -/
theorem hv_front_monotone {ref X : Nat} {A B : List (Nat × Nat)}
    (h : ∀ a ∈ A, ∃ b ∈ B, a.1 ≤ b.1 ∧ b.2 ≤ a.2) :
    hvExact ref X A ≤ hvExact ref X B :=
  sumFrom_mono (fun i => hvCol_mono i A h) X 0

/-- Strictly increasing in f1 and non-decreasing in f2, starting above `prev`. -/
def SortedFront : Nat → List (Nat × Nat) → Prop
  | _, [] => True
  | prev, (a, c) :: r => prev < a ∧ (∀ b ∈ r, c ≤ b.2) ∧ SortedFront a r

theorem hvCol_le {ref c : Nat} (i : Nat) :
    ∀ r : List (Nat × Nat), (∀ b ∈ r, c ≤ b.2) → hvCol ref r i ≤ ref - c
  | [], _ => Nat.zero_le _
  | (a, d) :: r, h => by
    simp only [hvCol]
    apply Nat.max_le.2
    refine ⟨?_, hvCol_le i r (fun b hb => h b (by simp [hb]))⟩
    have := h (a, d) (by simp)
    simp only at this
    split <;> omega

theorem sumFrom_const {g : Nat → Nat} {k : Nat} :
    ∀ n lo, (∀ i, lo ≤ i → i < lo + n → g i = k) → sumFrom g lo n = n * k
  | 0, _, _ => by simp [sumFrom]
  | n + 1, lo, h => by
    simp only [sumFrom]
    rw [h lo (by omega) (by omega), sumFrom_const n (lo + 1) (fun i h1 h2 => h i (by omega) (by omega)),
      Nat.succ_mul]
    omega

theorem sumFrom_add (g : Nat → Nat) :
    ∀ n m lo, sumFrom g lo (n + m) = sumFrom g lo n + sumFrom g (lo + n) m
  | 0, m, lo => by simp [sumFrom]
  | n + 1, m, lo => by
    have ih := sumFrom_add g n m (lo + 1)
    rw [show n + 1 + m = (n + m) + 1 by omega]
    simp only [sumFrom, ih]
    rw [show lo + 1 + n = lo + (n + 1) by omega]
    omega

theorem sumFrom_congr {g h : Nat → Nat} :
    ∀ n lo, (∀ i, lo ≤ i → g i = h i) → sumFrom g lo n = sumFrom h lo n
  | 0, _, _ => rfl
  | n + 1, lo, H => by
    simp only [sumFrom]
    rw [H lo (Nat.le_refl _), sumFrom_congr n (lo + 1) (fun i hi => H i (by omega))]

/-- V2.11: the sweep formula `hv2dSum` used in V1 equals the union-of-boxes area on any
    sorted front, so V2.10 applies to that formula too. Costs are natural numbers here; the reported
    hypervolume uses real costs, for which this file proves nothing. -/
theorem hv2dSum_eq_hvExact (ref : Nat) :
    ∀ (A : List (Nat × Nat)) (prev n : Nat), SortedFront prev A →
      (∀ a ∈ A, a.1 ≤ prev + n) →
      hv2dSum ref prev A = sumFrom (hvCol ref A) prev n
  | [], prev, n, _, _ => by
    rw [sumFrom_const (g := hvCol ref []) (k := 0) n prev (fun _ _ _ => rfl)]; simp [hv2dSum]
  | (a, c) :: r, prev, n, hs, hX => by
    obtain ⟨hlt, hc, hs'⟩ := hs
    have ha : a ≤ prev + n := hX (a, c) (by simp)
    have ih := hv2dSum_eq_hvExact ref r a (prev + n - a) hs'
      (fun b hb => by have := hX b (by simp [hb]); omega)
    have hsplit : n = (a - prev) + (prev + n - a) := by omega
    rw [hsplit, sumFrom_add]
    have hrw : prev + (a - prev) = a := by omega
    rw [hrw]
    have h1 : sumFrom (hvCol ref ((a, c) :: r)) prev (a - prev) = (a - prev) * (ref - c) := by
      apply sumFrom_const
      intro i _ hi
      have := hvCol_le (ref := ref) i r hc
      simp only [hvCol]
      rw [ite_eq_left (by omega)]
      omega
    have h2 : sumFrom (hvCol ref ((a, c) :: r)) a (prev + n - a) =
        sumFrom (hvCol ref r) a (prev + n - a) := by
      apply sumFrom_congr
      intro i hi
      simp only [hvCol]
      rw [ite_eq_right (by omega)]
      omega
    rw [h1, h2, ← ih]
    simp only [hv2dSum]

-- Section 12: What a heuristic attack does and does not show about a defense

theorem le_maxDisrupted (Q : List (List (List Nat))) {S : List Nat} :
    ∀ {F : List (List Nat)}, S ∈ F → disruptedCount S Q ≤ maxDisruptedOver Q F
  | X :: r, h => by
    simp only [maxDisruptedOver]
    rcases List.mem_cons.1 h with rfl | h
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (le_maxDisrupted Q h) (Nat.le_max_right _ _)

/-- Optimal blast radius under lock D over the candidate family F. -/
def opt (Q : List (List (List Nat))) (F : List (List Nat)) (D : List Nat) : Nat :=
  maxDisruptedOver Q (F.filter (respectsLockBool D))

/-- V2.12: any attack a heuristic finds is only a LOWER bound on the optimum. -/
theorem heuristic_is_lower_bound (Q : List (List (List Nat))) {F : List (List Nat)}
    {D S : List Nat} (hS : S ∈ F) (hD : respectsLockBool D S = true) :
    disruptedCount S Q ≤ opt Q F D :=
  le_maxDisrupted Q (List.mem_filter.2 ⟨hS, hD⟩)

/-- V2.13: a NEGATIVE measured reduction certifies that the no-defense attack was not
    optimal. (S1: attack found with lock D1; S2: attack found with the larger lock D2.) -/
theorem negative_reduction_certifies_suboptimal (Q : List (List (List Nat)))
    {F : List (List Nat)} {D1 D2 S1 S2 : List Nat} (hsub : SubList D1 D2)
    (h2 : S2 ∈ F) (hD2 : respectsLockBool D2 S2 = true)
    (hneg : disruptedCount S1 Q < disruptedCount S2 Q) :
    disruptedCount S1 Q < opt Q F D1 :=
  Nat.lt_of_lt_of_le hneg
    (Nat.le_trans (heuristic_is_lower_bound Q h2 hD2) (blueteam_max_f1_antitone hsub Q F))

/-- V2.14: a sound certificate for a defense. If `U` is a proven UPPER bound on the optimum
    after locking (e.g. an exact MILP bound), the true drop is at least `f(S1) - U`. -/
theorem certified_reduction (Q : List (List (List Nat))) {F : List (List Nat)}
    {D1 D2 S1 : List Nat} {U : Nat}
    (h1 : S1 ∈ F) (hD1 : respectsLockBool D1 S1 = true) (hU : opt Q F D2 ≤ U) :
    disruptedCount S1 Q - U ≤ opt Q F D1 - opt Q F D2 := by
  have := heuristic_is_lower_bound Q h1 hD1
  omega

-- Section 13: Exact Blue-Team lock (the basis of `optimal_lock` in src/blue_team.py)

theorem opt_le_iff (Q : List (List (List Nat))) (D : List Nat) (t : Nat) :
    ∀ F : List (List Nat),
      opt Q F D ≤ t ↔ ∀ S ∈ F, respectsLockBool D S = true → disruptedCount S Q ≤ t
  | [] => by simp [opt, maxDisruptedOver]
  | S :: rest => by
    have ih := opt_le_iff Q D t rest
    simp only [opt] at ih ⊢
    simp only [List.filter_cons, List.mem_cons, forall_eq_or_imp]
    cases h : respectsLockBool D S
    · simp only [Bool.false_eq_true, ↓reduceIte, false_implies, true_and]
      exact ih
    · simp only [↓reduceIte, maxDisruptedOver, true_implies, ← ih]
      omega

/-- V2.15 (hitting-set characterisation). With lock `D` the best attack disrupts at most `t`
    queries IF AND ONLY IF `D` meets every feasible attack that disrupts more than `t`. -/
theorem lock_optimal_iff_hits (Q : List (List (List Nat))) (F : List (List Nat))
    (D : List Nat) (t : Nat) :
    opt Q F D ≤ t ↔
      ∀ S ∈ F, t < disruptedCount S Q → ∃ e ∈ S, D.contains e = true := by
  rw [opt_le_iff]
  constructor
  · intro h S hS hgt
    cases hr : respectsLockBool D S
    · simp only [respectsLockBool, List.all_eq_false, Bool.not_eq_true', Bool.not_eq_false] at hr
      exact hr
    · have := h S hS hr
      omega
  · intro h S hS hr
    apply Nat.le_of_not_lt
    intro hgt
    obtain ⟨e, he, hD⟩ := h S hS hgt
    simp only [respectsLockBool, List.all_eq_true, Bool.not_eq_true'] at hr
    rw [hr e he] at hD
    exact absurd hD (by decide)

/-- Pairwise disjoint attacks. -/
def PairwiseDisjoint : List (List Nat) → Prop
  | [] => True
  | S :: rest => (∀ T ∈ rest, ∀ e ∈ S, e ∉ T) ∧ PairwiseDisjoint rest

/-- A set meeting `n` pairwise disjoint sets has at least `n` elements. -/
theorem disjoint_hits_length :
    ∀ (P : List (List Nat)) (D : List Nat), PairwiseDisjoint P →
      (∀ S ∈ P, ∃ e ∈ S, D.contains e = true) → P.length ≤ D.length
  | [], _, _, _ => Nat.zero_le _
  | S :: rest, D, hP, hhit => by
    obtain ⟨hS, hrest⟩ := hP
    obtain ⟨e, heS, heD⟩ := hhit S (by simp)
    have hmem : e ∈ D := by simpa using heD
    have hhit' : ∀ T ∈ rest, ∃ x ∈ T, (D.erase e).contains x = true := by
      intro T hT
      obtain ⟨x, hxT, hxD⟩ := hhit T (by simp [hT])
      refine ⟨x, hxT, ?_⟩
      have hne : x ≠ e := fun h => hS T hT e heS (h ▸ hxT)
      have hxm : x ∈ D := by simpa using hxD
      simpa using (List.mem_erase_of_ne hne).2 hxm
    have ih := disjoint_hits_length rest (D.erase e) hrest hhit'
    have hlen := List.length_erase_of_mem hmem
    have hpos := List.length_pos_of_mem hmem
    simp only [List.length_cons]
    omega

/-- V2.16 (lower-bound certificate). If more than `|D|` pairwise disjoint feasible attacks each
    disrupt more than `t` queries, then the residual under `D` is more than `t`, whatever `D` is. -/
theorem disjoint_attacks_lower_bound (Q : List (List (List Nat))) (F P : List (List Nat))
    (D : List Nat) (t : Nat) (hdisj : PairwiseDisjoint P)
    (hP : ∀ S ∈ P, S ∈ F ∧ t < disruptedCount S Q) (hcard : D.length < P.length) :
    t < opt Q F D := by
  apply Nat.lt_of_not_le
  intro hle
  have hhit := (lock_optimal_iff_hits Q F D t).1 hle
  have := disjoint_hits_length P D hdisj (fun S hS => hhit S (hP S hS).1 (hP S hS).2)
  omega

/-- V2.17 (residual cut). The unlocked part of any attack is still available to the attacker:
    if `S \ D` is a feasible candidate, the residual is at least what `S \ D` disrupts. -/
theorem residual_cut (Q : List (List (List Nat))) (F : List (List Nat)) (D S : List Nat)
    (hF : S.filter (fun e => !D.contains e) ∈ F) :
    disruptedCount (S.filter (fun e => !D.contains e)) Q ≤ opt Q F D := by
  have h := (opt_le_iff Q D (opt Q F D) F).1 (Nat.le_refl _) _ hF
  apply h
  simp only [respectsLockBool, List.all_eq_true, List.mem_filter]
  intro e he
  exact he.2

end MoeaRedBlue

#print axioms MoeaRedBlue.single_path_submodular
#print axioms MoeaRedBlue.non_submodular_of_no_common_edge
#print axioms MoeaRedBlue.multipath_can_be_submodular
#print axioms MoeaRedBlue.disjoint_paths_can_be_submodular
#print axioms MoeaRedBlue.f2_ge_card
#print axioms MoeaRedBlue.f2_strict_mono
#print axioms MoeaRedBlue.f2_idempotent
#print axioms MoeaRedBlue.f2_disjoint_union
#print axioms MoeaRedBlue.crossover_size
#print axioms MoeaRedBlue.hv_front_monotone
#print axioms MoeaRedBlue.hv2dSum_eq_hvExact
#print axioms MoeaRedBlue.heuristic_is_lower_bound
#print axioms MoeaRedBlue.negative_reduction_certifies_suboptimal
#print axioms MoeaRedBlue.certified_reduction
#print axioms MoeaRedBlue.lock_optimal_iff_hits
#print axioms MoeaRedBlue.disjoint_attacks_lower_bound
#print axioms MoeaRedBlue.residual_cut
