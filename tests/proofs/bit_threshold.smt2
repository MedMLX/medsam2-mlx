(set-logic QF_BV)

; IEEE-754 FP32 bit-pattern classification for:
; - positive_fp32_mask (_ops.py:32-41)
; - medsam2_background (_ops.py:434-438)

(define-fun mag ((b (_ BitVec 32))) (_ BitVec 32)
    (bvand b #x7fffffff))

(define-fun sign ((b (_ BitVec 32))) (_ BitVec 32)
    (bvlshr b (_ bv31 32)))

(define-fun is_nan ((b (_ BitVec 32))) Bool
    (bvugt (mag b) #x7f800000))

(define-fun is_subnormal ((b (_ BitVec 32))) Bool
    (and (bvugt (mag b) #x00000000) (bvult (mag b) #x00800000)))

(define-fun pos_mask ((b (_ BitVec 32))) Bool
    (and
        (= (sign b) #x00000000)
        (bvugt (mag b) #x00000000)
        (bvule (mag b) #x7f800000)))

(define-fun bg_mask ((b (_ BitVec 32))) Bool
    (or
        (= (mag b) #x00000000)
        (and (not (= (sign b) #x00000000)) (bvule (mag b) #x7f800000))))

(declare-const b (_ BitVec 32))

; 1. Signed zeros (+0.0, -0.0) are background, never positive
(push)
(assert (or (= b #x00000000) (= b #x80000000)))
(assert (or (pos_mask b) (not (bg_mask b))))
(check-sat)
(pop)

; 2. Positive subnormals are never flushed to background: pos_mask=true, bg_mask=false
(push)
(assert (= (sign b) #x00000000))
(assert (is_subnormal b))
(assert (or (not (pos_mask b)) (bg_mask b)))
(check-sat)
(pop)

; 3. Negative subnormals are background: pos_mask=false, bg_mask=true
(push)
(assert (not (= (sign b) #x00000000)))
(assert (is_subnormal b))
(assert (or (pos_mask b) (not (bg_mask b))))
(check-sat)
(pop)

; 4. NaNs are excluded by both pos_mask and bg_mask
(push)
(assert (is_nan b))
(assert (or (pos_mask b) (bg_mask b)))
(check-sat)
(pop)

; 5. +-Inf match IEEE > 0 and <= 0 semantics
(push)
(assert (or
    (not (pos_mask #x7f800000))
    (bg_mask #x7f800000)
    (pos_mask #xff800000)
    (not (bg_mask #xff800000))
))
(check-sat)
(pop)

; 6. Mutual exclusion and exact non-NaN trichotomy across all 2^32 bit patterns
(push)
(assert (or
    (and (pos_mask b) (bg_mask b))
    (not (= (or (pos_mask b) (bg_mask b)) (not (is_nan b))))
))
(check-sat)
(pop)
