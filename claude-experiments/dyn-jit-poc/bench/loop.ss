(define (run)
  (let loop ((i 0) (total 0))
    (if (< i 100000000) (loop (+ i 1) (+ total (modulo i 7))) total)))
(display (run)) (newline)
