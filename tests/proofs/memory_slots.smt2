(set-logic QF_LIA)

; 1. Temporal slot bijection in prepare_memory_conditioned_features (sam2_base.py:331)
; For num_maskmem = 7: t_pos in [0, 6] maps to slot = 6 - t_pos.
; Prove range safety and injectivity (conditioning slot 6 never collides with tracked slots 0..5).
(push)
(declare-const M Int)
(declare-const t1 Int)
(declare-const t2 Int)
(assert (= M 7))
(assert (<= 0 t1))
(assert (< t1 M))
(assert (<= 0 t2))
(assert (< t2 M))
(define-fun slot ((t Int)) Int (- (- M 1) t))
(assert (or
    (< (slot t1) 0)
    (>= (slot t1) M)
    (and (not (= t1 t2)) (= (slot t1) (slot t2)))
))
(check-sat)
(pop)

; 2. _prune_history retention safety (video_predictor.py:681-707 vs sam2_base.py:321-345)
; Prove that every spatial memory frame and pointer frame queried by frame_idx
; was retained (not evicted and not stripped of maskmem_features) by _prune_history
; at prev_frame (frame_idx - 1 for forward, frame_idx + 1 for reverse).
(push)
(declare-const M Int)
(declare-const P Int)
(declare-const frame_idx Int)
(declare-const reverse Bool)
(declare-const t_pos Int)
(declare-const t_diff Int)
(assert (>= M 2))
(assert (>= P 2))
(assert (<= 1 t_pos))
(assert (< t_pos M))
(assert (<= 1 t_diff))
(assert (< t_diff P))

(define-fun spatial_keep () Int (- M 1))
(define-fun pointer_keep () Int (- P 1))
(define-fun prev_frame () Int (ite reverse (+ frame_idx 1) (- frame_idx 1)))
(define-fun queried_spatial () Int
    (ite reverse (+ frame_idx (- M t_pos)) (- frame_idx (- M t_pos))))
(define-fun queried_ptr () Int
    (ite reverse (+ frame_idx t_diff) (- frame_idx t_diff)))
(define-fun age ((cur Int) (k Int)) Int
    (ite reverse (- k cur) (- cur k)))

(define-fun age_spatial_at_prev () Int (age prev_frame queried_spatial))
(define-fun age_ptr_at_prev () Int (age prev_frame queried_ptr))

(assert (or
    (< age_spatial_at_prev 0)
    (>= age_spatial_at_prev spatial_keep)
    (< age_ptr_at_prev 0)
    (>= age_ptr_at_prev pointer_keep)
))
(check-sat)
(pop)

; 3. Conditioning-frame pointer distance sign & RoPE key count partitioning (sam2_base.py, transformer.py)
(push)
(declare-const frame_idx Int)
(declare-const cond_t Int)
(declare-const reverse Bool)
(declare-const k_grids Int)
(declare-const num_ptr Int)
(assert (>= k_grids 0))
(assert (>= num_ptr 0))
(assert (ite reverse (>= cond_t frame_idx) (<= cond_t frame_idx)))
(define-fun sign () Int (ite reverse (- 1) 1))
(define-fun ptr_dist () Int (ite reverse (- cond_t frame_idx) (- frame_idx cond_t)))
(define-fun total_k () Int (+ (* 1024 k_grids) num_ptr))
(define-fun num_k_rope () Int (- total_k num_ptr))
(assert (or
    (< ptr_dist 0)
    (< num_ptr 0)
    (> num_ptr total_k)
    (not (= (mod num_k_rope 1024) 0))
))
(check-sat)
(pop)
